"""Shared WindowedDataset + train/eval helpers (used by train_local.py and
train_fedavg_per_location.py). Every model in this pipeline trains on ONE
district at a time (station_indices=[i]) -- there is no cross-district
pooling anywhere in this module."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from model_lstm_plain import masked_mse_loss, masked_mae, masked_rmse, masked_mape


class WindowedDataset(Dataset):
    def __init__(self, npz_path, feat_mean=None, feat_std=None, station_indices=None):
        d = np.load(npz_path, allow_pickle=True)
        self.X = d["X"].astype(np.float32)
        self.X_mask = d["X_mask"].astype(bool)
        self.Y = d["Y"].astype(np.float32)
        self.Y_mask = d["Y_mask"].astype(bool)

        # station_indices: e.g. [12] for a single district (per-location FL) --
        # slice BEFORE computing standardization stats, so stats reflect only
        # this subset's own observed values, not the whole org's
        if station_indices is not None:
            self.X = self.X[:, :, station_indices, :]
            self.X_mask = self.X_mask[:, :, station_indices, :]
            self.Y = self.Y[:, :, station_indices, :]
            self.Y_mask = self.Y_mask[:, :, station_indices, :]

        n_features = self.X.shape[-1]
        if feat_mean is None:
            # mean/std over OBSERVED values only, from THIS split (train stats
            # are then reused for test -- caller passes feat_mean/feat_std)
            flat_x = self.X.reshape(-1, n_features)
            flat_mask = self.X_mask.reshape(-1, n_features)
            self.feat_mean = np.zeros(n_features, dtype=np.float32)
            self.feat_std = np.ones(n_features, dtype=np.float32)
            for f in range(n_features):
                vals = flat_x[flat_mask[:, f], f]
                if len(vals) > 0:
                    self.feat_mean[f] = vals.mean()
                    self.feat_std[f] = max(vals.std(), 1e-6)
        else:
            self.feat_mean, self.feat_std = feat_mean, feat_std

        Xn = (self.X - self.feat_mean) / self.feat_std
        self.X = np.where(self.X_mask, Xn, 0.0).astype(np.float32)

        self.pm25_mean, self.pm25_std = self.feat_mean[0], self.feat_std[0]
        Yn = (self.Y - self.pm25_mean) / self.pm25_std
        self.Y = np.where(self.Y_mask, Yn, 0.0).astype(np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (torch.from_numpy(self.X[idx]), torch.from_numpy(self.X_mask[idx]),
                torch.from_numpy(self.Y[idx]), torch.from_numpy(self.Y_mask[idx]))


_GATES = ("input", "forget", "candidate", "output")


def weight_rows(state_dict, **tags):
    """Flatten an LSTM+head state_dict into long-format rows for CSV export.

    PyTorch stores the four LSTM gates CONCATENATED into single tensors of
    4*hidden rows, stacked in the order [input, forget, candidate, output].
    This splits them back out and labels each row with its gate, so exported
    values line up with the gate equations rather than with an opaque 64-row
    block. Non-gated tensors (the linear head) get an empty gate label.

    Returns a list of dicts: {**tags, param, gate, row, col, value}.
    """
    rows = []
    # hidden size from the recurrent weight (hidden x hidden per gate); only LSTM tensors (4 x hidden rows) are
    # split into gates -- GRU (3 x hidden) and Transformer tensors are exported as plain rows
    hidden = state_dict["lstm.weight_hh_l0"].shape[1] if "lstm.weight_hh_l0" in state_dict else None
    for name, t in state_dict.items():
        arr = t.detach().cpu().numpy()
        gated = hidden is not None and name.startswith("lstm.") and arr.shape[0] == 4 * hidden
        flat = arr.reshape(arr.shape[0], -1) if arr.ndim > 1 else arr.reshape(-1, 1)
        for i in range(flat.shape[0]):
            for j in range(flat.shape[1]):
                rows.append({**tags, "param": name,
                             "gate": _GATES[i // hidden] if gated else "",
                             "row": i % hidden if gated else i,
                             "col": j, "value": float(flat[i, j])})
    return rows


def make_optimizer(name, params, lr):
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr)
    return torch.optim.Adam(params, lr=lr)


def run_epoch(model, loader, optimizer, device, train=True, global_params=None, mu=0.0):
    """global_params/mu: FedProx proximal term. If global_params is given and
    mu > 0, adds (mu/2) * ||local_weights - global_params||^2 to the loss
    used for backprop, pulling local training back toward global_params --
    but the RETURNED/logged loss is always the plain data loss (masked MSE),
    so logged numbers stay comparable across mu values. Default mu=0.0 means
    this is a complete no-op -- train_local.py and any mu=0 FedAvg run behave
    exactly as before."""
    model.train() if train else model.eval()
    total, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for X, X_mask, Y, Y_mask in loader:
            X, X_mask, Y, Y_mask = [t.to(device) for t in (X, X_mask, Y, Y_mask)]
            pred = model(X, X_mask)
            data_loss = masked_mse_loss(pred, Y, Y_mask)
            loss = data_loss
            if train and global_params is not None and mu > 0:
                prox = sum(((p - global_params[name].to(device)) ** 2).sum()
                           for name, p in model.named_parameters())
                loss = data_loss + (mu / 2) * prox
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += data_loss.item()
            n += 1
    return total / max(n, 1)


def evaluate(model, loader, device, pm25_mean, pm25_std):
    """MAE/RMSE/MAPE in original PM2.5 units (de-standardized). Every model in
    this pipeline is trained on a single district (N=1 in the loader), so this
    already IS that district's metric -- no separate per-district breakdown
    is needed."""
    model.eval()
    preds, trues, masks = [], [], []
    with torch.no_grad():
        for X, X_mask, Y, Y_mask in loader:
            X, X_mask = X.to(device), X_mask.to(device)
            preds.append(model(X, X_mask).cpu().numpy())
            trues.append(Y.numpy())
            masks.append(Y_mask.numpy())
    pred = np.concatenate(preds) * pm25_std + pm25_mean
    true = np.concatenate(trues) * pm25_std + pm25_mean
    mask = np.concatenate(masks)
    pred_t, true_t, mask_t = torch.from_numpy(pred), torch.from_numpy(true), torch.from_numpy(mask)
    return (masked_mae(pred_t, true_t, mask_t),
            masked_rmse(pred_t, true_t, mask_t),
            masked_mape(pred_t, true_t, mask_t))


def save_csv(rows, path, append=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not (append and path.exists())
    with open(path, "a" if append else "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            w.writeheader()
        w.writerows(rows)


def load_district_names(prepared_dir, org, n_expected):
    """Reads {prepared_dir}/{org}_stations.csv (written by prepare_data.py) to
    label per-district MAE rows with real district/station names, in the same
    order as the N axis in the windowed arrays. Returns a list of length
    n_expected; falls back to 'district_0', 'district_1', ... if unavailable
    or the row count doesn't match."""
    if prepared_dir is None:
        return [f"district_{i}" for i in range(n_expected)]
    path = Path(prepared_dir) / f"{org}_stations.csv"
    if not path.exists():
        return [f"district_{i}" for i in range(n_expected)]
    import pandas as pd
    names = pd.read_csv(path)["station"].tolist()
    if len(names) != n_expected:
        return [f"district_{i}" for i in range(n_expected)]
    return names
