"""Scenario 1, without FL: ONE model per org, trained on that org's
city-wide (all-district mask-weighted average) PM2.5 series. No per-district
models -- this predicts the WHOLE CITY's PM2.5 for that org.

Usage: python train_local_cityavg.py --windowed_dir ./windowed_cityavg --org bma \
    --epochs 50 --outdir ./results_local_cityavg
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model_lstm_plain import PlainLSTM
from common_train import WindowedDataset, run_epoch, evaluate, save_csv, make_optimizer, weight_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--windowed_dir", default="./windowed_cityavg")
    p.add_argument("--org", default="bma")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--hidden_dim", type=int, default=16)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cell", choices=("lstm", "gru", "transformer"), default="lstm", help="recurrent layer (default lstm, as in the thesis)")
    p.add_argument("--save_weights", action=argparse.BooleanOptionalAction, default=True,
                    help="Write the per-epoch weights CSV alongside the existing "
                         "outputs. ON by default; pass --no-save_weights to skip it. "
                         "Exporting a state_dict consumes no RNG, so toggling this "
                         "does not change any metric.")
    p.add_argument("--save_epoch_pt", action="store_true",
                    help="Save the state_dict after every epoch as weights_pt/epoch###.pt. "
                         "About 10x smaller than the weights CSV for the same information; "
                         "torch.save consumes no RNG, so metrics are unchanged.")
    p.add_argument("--outdir", default="./results_local_cityavg")
    args = p.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wd = Path(args.windowed_dir)
    train_ds = WindowedDataset(wd / f"{args.org}_train.npz")
    test_ds = WindowedDataset(wd / f"{args.org}_test.npz",
                              feat_mean=train_ds.feat_mean, feat_std=train_ds.feat_std)
    print(f"{args.org}: train={len(train_ds)} test={len(test_ds)} windows (city-wide, N=1)")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    # shuffle=False view of the train split, used ONLY for diagnostics
    train_eval_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False)

    n_features = train_ds.X.shape[-1]
    lookahead = train_ds.Y.shape[1]
    model = PlainLSTM(n_features, args.hidden_dim, args.num_layers, lookahead, args.dropout, args.cell).to(device)
    opt = make_optimizer(args.optimizer, model.parameters(), args.lr)

    wrows = [] if args.save_weights else None
    pt_dir = Path(args.outdir) / "weights_pt" if args.save_epoch_pt else None
    if pt_dir is not None:
        pt_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    log = []
    for epoch in range(1, args.epochs + 1):
        t_epoch = time.perf_counter()
        train_loss = run_epoch(model, train_loader, opt, device, train=True)
        # timed BEFORE the diagnostic passes below, so epoch_time_sec is the cost of
        # training one epoch, not of training plus the extra logging evaluations
        epoch_time_sec = time.perf_counter() - t_epoch
        mae, rmse, mape = evaluate(model, test_loader, device, train_ds.pm25_mean, train_ds.pm25_std)
        # Diagnostics, RNG-guarded: any DataLoader iterator draws a base seed on
        # creation, so an unguarded pass here would shift every LATER epoch and
        # this script would stop reproducing runs made before these lines existed.
        _rng = torch.get_rng_state()
        try:
            t_mae, t_rmse, t_mape = evaluate(model, train_eval_loader, device,
                                             train_ds.pm25_mean, train_ds.pm25_std)
            test_loss = run_epoch(model, test_loader, None, device, train=False)
            # train_loss above is measured with dropout ACTIVE and while the
            # weights are still being updated mid-epoch, so it is inflated and
            # NOT comparable to the eval-mode test_loss -- plotting the two
            # against each other makes the test curve look better than it is.
            # train_loss_eval is a clean eval-mode pass at the epoch's final
            # weights, matching how test_loss is measured (and matching the
            # column train_fedavg_cityavg.py already logs).
            train_loss_eval = run_epoch(model, train_eval_loader, None,
                                        device, train=False)
        finally:
            torch.set_rng_state(_rng)
        if wrows is not None:
            wrows += weight_rows(model.state_dict(), epoch=epoch, org=args.org)
        if pt_dir is not None:
            torch.save(model.state_dict(), pt_dir / f"{args.org}_epoch{epoch:03d}.pt")
        # MSE is squared from RMSE rather than measured in its own pass:
        # masked_rmse is the sqrt of the masked MSE over the same mask and
        # denominator, so squaring is exact and costs no extra pass (an extra
        # pass would also need RNG guarding, see above).
        log.append({"epoch": epoch, "epoch_time_sec": round(epoch_time_sec, 4),
                    "train_loss": train_loss,
                    "train_loss_eval": train_loss_eval, "test_loss": test_loss,
                    "train_mae": t_mae, "train_rmse": t_rmse,
                    "train_mse": t_rmse ** 2, "train_mape": t_mape,
                    "test_mae": mae, "test_rmse": rmse,
                    "test_mse": rmse ** 2, "test_mape": mape})
        print(f"[{args.org}] epoch {epoch:3d}  train_loss={train_loss:.4f}  test_MAE={mae:.4f}")
    train_time_sec = time.perf_counter() - t_start

    outdir = Path(args.outdir)
    save_csv(log, outdir / f"{args.org}_cityavg_epoch_log.csv")

    final = log[-1]
    n_valid = int(train_ds.Y_mask.sum())
    save_csv([{"method": "local", "org": args.org, "n_train_windows": len(train_ds),
               "n_train_valid_targets": n_valid, "n_test": len(test_ds),
               "train_mae": final["train_mae"], "train_rmse": final["train_rmse"],
               "train_mse": final["train_mse"], "train_mape": final["train_mape"],
               "test_mae": final["test_mae"], "test_rmse": final["test_rmse"],
               "test_mse": final["test_mse"], "test_mape": final["test_mape"],
               "train_loss": final["train_loss"], "train_loss_eval": final["train_loss_eval"],
               "test_loss": final["test_loss"],
               "train_time_sec": round(train_time_sec, 3)}],
              outdir / "summary.csv", append=True)
    torch.save(model.state_dict(), outdir / f"{args.org}_cityavg_model.pt")
    if wrows is not None:
        wpath = outdir / f"{args.org}_cityavg_weights.csv"
        save_csv(wrows, wpath)
        print(f"[{args.org}] weights -> {wpath.name}  ({len(wrows)} rows)")
    print(f"[{args.org}] FINAL test MAE={final['test_mae']:.4f}  ({train_time_sec:.2f}s)")


if __name__ == "__main__":
    main()
