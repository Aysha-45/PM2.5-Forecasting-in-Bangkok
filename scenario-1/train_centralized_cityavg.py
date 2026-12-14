"""Scenario 1, centralized with cross-source inputs: one model per org, trained
on that org's city-wide windows with the OTHER org's PM2.5 added as an input
(windowed_cityavg_cross/, built by build_windows_cityavg_cross.py):

  bma    : weather + coverage + BMA PM2.5 + OpenAQ PM2.5  -> BMA PM2.5 (t+1)
  openaq : weather + coverage + OpenAQ PM2.5 + BMA PM2.5  -> OpenAQ PM2.5 (t+1)

Copy of train_local_cityavg.py; only the input windows differ. Defaults =
Table I, Scenario 1 (h32 b32 lr 0.001 dropout 0.1, 100 epochs). Both orgs are
trained in one run, each from the same seed (as separate local runs would be).

Usage: python train_centralized_cityavg.py --seed 42 \
    --outdir ./results_central_cityavg/h32_b32_d0.1_lr0.001/s42
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model_lstm_plain import PlainLSTM
from common_train import WindowedDataset, run_epoch, evaluate, save_csv, make_optimizer, weight_rows


def train_org(org, args, device, outdir):
    torch.manual_seed(args.seed)   # each org starts from the same seed, as in separate local runs
    wd = Path(args.windowed_dir)
    train_ds = WindowedDataset(wd / f"{org}_train.npz")
    test_ds = WindowedDataset(wd / f"{org}_test.npz",
                              feat_mean=train_ds.feat_mean, feat_std=train_ds.feat_std)
    print(f"{org}: train={len(train_ds)} test={len(test_ds)} windows, "
          f"{train_ds.X.shape[-1]} input features (incl. the other org's PM2.5)")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    # shuffle=False view of the train split, used ONLY for diagnostics
    train_eval_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False)

    n_features = train_ds.X.shape[-1]
    lookahead = train_ds.Y.shape[1]
    model = PlainLSTM(n_features, args.hidden_dim, args.num_layers, lookahead, args.dropout, args.cell).to(device)
    opt = make_optimizer(args.optimizer, model.parameters(), args.lr)

    wrows = [] if args.save_weights else None
    t_start = time.perf_counter()
    log = []
    for epoch in range(1, args.epochs + 1):
        t_epoch = time.perf_counter()
        train_loss = run_epoch(model, train_loader, opt, device, train=True)
        epoch_time_sec = time.perf_counter() - t_epoch
        mae, rmse, mape = evaluate(model, test_loader, device, train_ds.pm25_mean, train_ds.pm25_std)
        # Diagnostics, RNG-guarded (as in train_local_cityavg.py)
        _rng = torch.get_rng_state()
        try:
            t_mae, t_rmse, t_mape = evaluate(model, train_eval_loader, device,
                                             train_ds.pm25_mean, train_ds.pm25_std)
            test_loss = run_epoch(model, test_loader, None, device, train=False)
            train_loss_eval = run_epoch(model, train_eval_loader, None, device, train=False)
        finally:
            torch.set_rng_state(_rng)
        if wrows is not None:
            wrows += weight_rows(model.state_dict(), epoch=epoch, org=org)
        log.append({"epoch": epoch, "epoch_time_sec": round(epoch_time_sec, 4),
                    "train_loss": train_loss,
                    "train_loss_eval": train_loss_eval, "test_loss": test_loss,
                    "train_mae": t_mae, "train_rmse": t_rmse,
                    "train_mse": t_rmse ** 2, "train_mape": t_mape,
                    "test_mae": mae, "test_rmse": rmse,
                    "test_mse": rmse ** 2, "test_mape": mape})
        print(f"[central {org}] epoch {epoch:3d}  train_loss={train_loss:.4f}  test_MSE={rmse ** 2:.4f}", flush=True)
        if args.save_epoch_pt:                       # .pt backup every epoch (re-test without retraining)
            (outdir / f"{org}_weights").mkdir(exist_ok=True)
            torch.save(model.state_dict(), outdir / f"{org}_weights" / f"epoch_{epoch:03d}.pt")
    train_time_sec = time.perf_counter() - t_start

    save_csv(log, outdir / f"{org}_central_cityavg_epoch_log.csv")
    final = log[-1]
    torch.save(model.state_dict(), outdir / f"{org}_central_cityavg_model.pt")
    if wrows is not None:
        save_csv(wrows, outdir / f"{org}_central_cityavg_weights.csv")
    print(f"[central {org}] FINAL test MSE={final['test_mse']:.4f}  ({train_time_sec:.2f}s)")
    return {"method": "centralized", "org": org, "seed": args.seed,
            "n_train_windows": len(train_ds), "n_train_valid_targets": int(train_ds.Y_mask.sum()),
            "n_test": len(test_ds),
            "train_mae": final["train_mae"], "train_rmse": final["train_rmse"],
            "train_mse": final["train_mse"], "train_mape": final["train_mape"],
            "test_mae": final["test_mae"], "test_rmse": final["test_rmse"],
            "test_mse": final["test_mse"], "test_mape": final["test_mape"],
            "train_loss": final["train_loss"], "train_loss_eval": final["train_loss_eval"],
            "test_loss": final["test_loss"], "train_time_sec": round(train_time_sec, 3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--windowed_dir", default="./windowed_cityavg_cross")
    p.add_argument("--orgs", default="bma openaq")
    # defaults = Table I, Scenario 1
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--hidden_dim", type=int, default=32)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cell", choices=("lstm", "gru", "transformer"), default="lstm", help="recurrent layer (default lstm, as in the thesis)")
    p.add_argument("--save_weights", action=argparse.BooleanOptionalAction, default=False,
                    help="Also write the per-epoch weights CSV (off by default).")
    p.add_argument("--save_epoch_pt", action="store_true",
                   help="Also save the model .pt after every epoch in <outdir>/<org>_weights/ (off by default)")
    p.add_argument("--outdir", required=True)
    args = p.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = [train_org(org, args, device, outdir) for org in args.orgs.split()]
    save_csv(rows, outdir / "summary.csv")
    print(f"Saved -> {outdir / 'summary.csv'}")


if __name__ == "__main__":
    main()
