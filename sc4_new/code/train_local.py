"""SC4 new -- Local baseline (no FL), per district GROUP. One client (BMA or OpenAQ) trains a SEPARATE LSTM for
EACH of the 6 groups, using ONLY its own data of that group. Group i's model never sees group j's model, and the two
clients never share anything. 100 epochs; the final-epoch model is tested on the client's own group test data.
The code below is identical to SC2 / SC4 (there each model is one of the 50 zones); only this text was changed.

Usage (run_sc3_new.py builds the full command):
    python code/train_local.py --windowed_dir data/group/sc4_nearest --org bma --prepared_dir data/group/prepared \
        --epochs 100 --hidden_dim 8 --batch_size 32 --dropout 0.3 --lr 0.001 --outdir ...
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from model_lstm_plain import PlainLSTM
from common_train import (WindowedDataset, run_epoch, evaluate, save_csv, make_optimizer, load_district_names,
                          train_val_datasets, BestCheckpoint, set_train_loss)


def train_one_district(train_npz, test_npz, station_idx, args, device, wdir=None, log_path=None):
    t_start = time.perf_counter()
    train_ds, val_ds = train_val_datasets(train_npz, [station_idx], args.val_frac, args.val_gap)
    test_ds = WindowedDataset(test_npz, feat_mean=train_ds.feat_mean, feat_std=train_ds.feat_std,
                              station_indices=[station_idx])
    if len(train_ds) == 0 or len(test_ds) == 0:
        return None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    train_eval_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False) if val_ds is not None else None

    n_features = train_ds.X.shape[-1]
    lookahead = train_ds.Y.shape[1]
    model = PlainLSTM(n_features, args.hidden_dim, args.num_layers, lookahead, args.dropout,
                      residual=args.residual).to(device)
    opt = make_optimizer(args.optimizer, model.parameters(), args.lr)

    best = BestCheckpoint() if val_loader is not None else None
    epoch_rows = [] if log_path is not None else None
    for _ep in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, opt, device, train=True)
        if best is not None:
            # validation MSE (standardised) after every epoch -- RNG-guarded like the logs
            _rng = torch.get_rng_state()
            try:
                best.update(model, run_epoch(model, val_loader, None, device, train=False), _ep)
            finally:
                torch.set_rng_state(_rng)
        if wdir is not None:
            torch.save(model.state_dict(), wdir / f"epoch_{_ep:03d}.pt")
        if epoch_rows is not None:
            # RNG-guarded: this district's epoch loop shares the RNG stream with
            # every district that follows it in the outer loop, so an unguarded
            # evaluation pass here would shift all of them.
            _rng = torch.get_rng_state()
            try:
                test_loss = run_epoch(model, test_loader, None, device, train=False)
                e_mae, e_rmse, e_mape = evaluate(model, test_loader, device,
                                                 train_ds.pm25_mean, train_ds.pm25_std)
                et_mae, et_rmse, et_mape = evaluate(model, train_eval_loader, device,
                                                    train_ds.pm25_mean, train_ds.pm25_std)
            finally:
                torch.set_rng_state(_rng)
            epoch_rows.append({"epoch": _ep, "train_loss": train_loss, "test_loss": test_loss,
                               "train_mae": et_mae, "train_rmse": et_rmse, "train_mse": et_rmse ** 2, "train_mape": et_mape,
                               "test_mae": e_mae, "test_rmse": e_rmse, "test_mse": e_rmse ** 2, "test_mape": e_mape})
    if epoch_rows is not None:
        save_csv(epoch_rows, log_path)

    val_metrics = {}
    if best is not None:
        best.restore(model)       # test is scored at the epoch chosen on validation
        _rng = torch.get_rng_state()
        try:
            _, v_rmse, _ = evaluate(model, val_loader, device, train_ds.pm25_mean, train_ds.pm25_std)
        finally:
            torch.set_rng_state(_rng)
        val_metrics = {"best_epoch": best.step, "val_mse": v_rmse ** 2}

    mae, rmse, mape = evaluate(model, test_loader, device, train_ds.pm25_mean, train_ds.pm25_std)
    # RNG-guarded: districts are trained in a loop sharing one global RNG stream,
    # so an unguarded extra pass here would shift every SUBSEQUENT district.
    _rng = torch.get_rng_state()
    try:
        t_mae, t_rmse, t_mape = evaluate(model, train_eval_loader, device,
                                         train_ds.pm25_mean, train_ds.pm25_std)
    finally:
        torch.set_rng_state(_rng)
    n_valid = int(train_ds.Y_mask.sum())
    train_time_sec = time.perf_counter() - t_start
    metrics = {"n_train_windows": len(train_ds), "n_train_valid_targets": n_valid,
               "n_test": len(test_ds),
               "train_mae": t_mae, "train_rmse": t_rmse, "train_mse": t_rmse ** 2, "train_mape": t_mape,
               "test_mae": mae, "test_rmse": rmse, "test_mse": rmse ** 2, "test_mape": mape,
               **val_metrics, "train_time_sec": round(train_time_sec, 3)}
    return metrics, model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--windowed_dir", default="./windowed")
    p.add_argument("--org", default="bma")
    p.add_argument("--epochs", type=int, default=40,
                    help="Default 40 = rounds(20) x local_epochs(2), matching "
                         "train_fedavg_per_location.py's default training budget "
                         "so local vs FL comparisons aren't confounded by unequal training time.")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--hidden_dim", type=int, default=16)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1,
                    help="Dropout applied to the LSTM's final hidden state before the "
                         "prediction head. Set to 0 to disable.")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", default="./results_local")
    p.add_argument("--prepared_dir", default=None,
                    help="Optional path to prepared/ (from prepare_data.py) -- if given, "
                         "output rows are labeled with real station names.")
    p.add_argument("--per_epoch_log", action="store_true",
                    help="Also write {org}_{district}_training_log.csv per district, with "
                         "one row per epoch: train_loss/test_loss (masked MSE, standardized) "
                         "and train_mae/rmse/mape, test_mae/rmse/mape (raw ug/m3). Off by "
                         "default -- adds two extra evaluation passes per epoch per district.")
    p.add_argument("--save_weights", action="store_true",
                    help="Also write {org}_weights/{district}/epoch_XXX.pt for every "
                         "epoch of every district. Off by default -- 50 districts x "
                         "50 epochs is 2500 files per org. torch.save consumes no RNG, "
                         "so enabling it does not change any metric.")
    p.add_argument("--residual", action="store_true",
                    help="Predict the change from the last observed PM2.5 and add it back "
                         "(persistence is the starting point). Off = original model.")
    p.add_argument("--val_frac", type=float, default=0.0,
                    help="Hold out the last fraction of the training windows (chronological) as "
                         "validation and score test at the best validation epoch. 0 = off (original).")
    p.add_argument("--val_gap", type=int, default=24,
                    help="Windows dropped between train and validation (no input/target overlap).")
    p.add_argument("--save_models", action="store_true",
                    help="Save each district's model checkpoint. Off by default -- "
                         "an org with ~50 districts means ~50 checkpoint files.")
    p.add_argument("--loss", choices=("mse", "huber"), default="mse", help="Training loss (backprop only).")
    p.add_argument("--huber_delta", type=float, default=1.0, help="Huber threshold in standardized units.")
    p.add_argument("--zones", default="", help="Space-separated zone names to train; empty = all zones.")
    args = p.parse_args()
    set_train_loss(args.loss, args.huber_delta)

    # cuDNN determinism -- matters only on GPU; CPU is already fully deterministic
    # given the fixed torch.manual_seed() calls below
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wd = Path(args.windowed_dir)
    train_npz = wd / f"{args.org}_train.npz"
    test_npz = wd / f"{args.org}_test.npz"

    n_districts = np.load(train_npz)["X"].shape[2]
    names = load_district_names(args.prepared_dir, args.org, n_districts)
    print(f"{args.org}: {n_districts} districts -- training ONE independent model per district")

    outdir = Path(args.outdir)
    rows = []
    t_script_start = time.perf_counter()
    for i in range(n_districts):
        if args.zones and names[i] not in args.zones.split():
            continue
        # same seed reset before EVERY district (and matched in
        # train_fedavg_per_location.py) so both scripts start each district
        # from identical initial weights -- isolates the effect of FedAvg
        # itself rather than confounding it with different random inits
        torch.manual_seed(args.seed)
        wdir = None
        if args.save_weights:
            wdir = Path(args.outdir) / f"{args.org}_weights" / str(names[i])
            wdir.mkdir(parents=True, exist_ok=True)
        log_path = None
        if args.per_epoch_log:
            log_path = outdir / f"{args.org}_{names[i]}_training_log.csv"
        result = train_one_district(train_npz, test_npz, i, args, device, wdir=wdir, log_path=log_path)
        if result is None:
            print(f"[{args.org}/{names[i]}] SKIPPED -- no usable train/test windows")
            continue
        metrics, model = result
        rows.append({"method": "local", "org": args.org, "district": names[i],
                     "district_index": i, **metrics})
        print(f"[{args.org}/{names[i]}] test_MAE={metrics['test_mae']:.4f}  "
              f"({metrics['train_time_sec']:.2f}s)")
        if args.save_models:
            models_dir = outdir / f"{args.org}_local_models"
            models_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), models_dir / f"{names[i]}.pt")
    total_time_sec = time.perf_counter() - t_script_start

    out_path = outdir / f"{args.org}_local_per_district_mae.csv"
    save_csv(rows, out_path)
    print(f"Saved -> {out_path}")
    print(f"[{args.org}] Total wall-clock time: {total_time_sec:.2f}s for {len(rows)} district(s) "
          f"({total_time_sec / max(len(rows), 1):.2f}s/district avg)")


if __name__ == "__main__":
    main()
