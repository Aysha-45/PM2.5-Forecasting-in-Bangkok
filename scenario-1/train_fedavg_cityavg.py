"""Scenario 1, with FL: FedAvg between exactly 2 clients -- BMA's city-wide
model and OpenAQ's city-wide model. No per-district matching needed (unlike
scenario-2's per-location FedAvg) since each org now has exactly ONE series.

Usage: python train_fedavg_cityavg.py --windowed_dir ./windowed_cityavg \
    --rounds 20 --local_epochs 2 --outdir ./results_fedavg_cityavg
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model_lstm_plain import PlainLSTM
from common_train import WindowedDataset, run_epoch, evaluate, save_csv, make_optimizer, weight_rows
from fl_common import get_param_dict, set_param_dict, fedavg_aggregate

ORGS = ("bma", "openaq")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--windowed_dir", default="./windowed_cityavg")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local_epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--hidden_dim", type=int, default=16)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    p.add_argument("--mu", type=float, default=0.0,
                    help="FedProx proximal term strength. 0 (default) = plain FedAvg, "
                         "no behavior change.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cell", choices=("lstm", "gru", "transformer"), default="lstm", help="recurrent layer (default lstm, as in the thesis)")
    p.add_argument("--save_weights", action=argparse.BooleanOptionalAction, default=True,
                    help="Write the per-round weights CSV alongside the existing "
                         "outputs. ON by default; pass --no-save_weights to skip it. "
                         "Exporting a state_dict consumes no RNG, so toggling this "
                         "does not change any metric.")
    p.add_argument("--save_epoch_pt", action="store_true",
                    help="Save each client's state_dict after every round as "
                         "weights_pt/{org}_round###.pt. About 10x smaller than the "
                         "weights CSV; torch.save consumes no RNG.")
    p.add_argument("--finetune_epochs", type=int, default=0,
                    help="Personalised FL: after the last round, each client trains "
                         "on ITS OWN data for this many epochs with no aggregation "
                         "and no proximal term, starting from the final global model. "
                         "0 (default) reproduces plain FedAvg/FedProx exactly -- the "
                         "phase runs after all federated work, so federated metrics "
                         "are bit-identical either way. Results are written as extra "
                         "rows with method='personalized'.")
    p.add_argument("--outdir", default="./results_fedavg_cityavg")
    args = p.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wd = Path(args.windowed_dir)
    train_ds, test_ds, train_loader, test_loader = {}, {}, {}, {}
    train_eval_loader = {}   # shuffle=False view of the train split, for diagnostics only
    n_features = lookahead = None
    for org in ORGS:
        train_ds[org] = WindowedDataset(wd / f"{org}_train.npz")
        test_ds[org] = WindowedDataset(wd / f"{org}_test.npz",
                                        feat_mean=train_ds[org].feat_mean, feat_std=train_ds[org].feat_std)
        train_loader[org] = DataLoader(train_ds[org], batch_size=args.batch_size, shuffle=True)
        test_loader[org] = DataLoader(test_ds[org], batch_size=args.batch_size, shuffle=False)
        # shuffle=False: never iterate train_loader for logging -- doing so would
        # consume the global RNG and shift the training trajectory
        train_eval_loader[org] = DataLoader(train_ds[org], batch_size=args.batch_size, shuffle=False)
        n_features = train_ds[org].X.shape[-1]
        lookahead = train_ds[org].Y.shape[1]
        print(f"{org}: train={len(train_ds[org])} test={len(test_ds[org])} windows (city-wide, N=1)")

    # weight by each org's own city-wide valid-target count (not equal, not
    # per-district -- there's only one series per org now)
    n_valid = {org: int(train_ds[org].Y_mask.sum()) for org in ORGS}

    init_model = PlainLSTM(n_features, args.hidden_dim, args.num_layers, lookahead, args.dropout, args.cell).to(device)
    init_state = get_param_dict(init_model)
    models, opts = {}, {}
    for org in ORGS:
        models[org] = PlainLSTM(n_features, args.hidden_dim, args.num_layers, lookahead, args.dropout, args.cell).to(device)
        set_param_dict(models[org], init_state)
        opts[org] = make_optimizer(args.optimizer, models[org].parameters(), args.lr)

    wrows = {org: [] for org in ORGS} if args.save_weights else None
    pt_dir = Path(args.outdir) / "weights_pt" if args.save_epoch_pt else None
    if pt_dir is not None:
        pt_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    round_log = {org: [] for org in ORGS}
    for rnd in range(1, args.rounds + 1):
        t_round = time.perf_counter()
        # FedProx: snapshot the round's starting global weights (identical for
        # both clients right now) before local training. mu=0 => no-op == FedAvg.
        global_params = get_param_dict(models[ORGS[0]]) if args.mu > 0 else None
        # capture the per-epoch data loss (run_epoch returns the PLAIN masked MSE,
        # excluding the prox term, so it stays comparable across mu values)
        epoch_losses = {org: [] for org in ORGS}
        for _ in range(args.local_epochs):
            for org in ORGS:
                epoch_losses[org].append(
                    run_epoch(models[org], train_loader[org], opts[org], device, train=True,
                              global_params=global_params, mu=args.mu))

        param_dicts = [get_param_dict(models[org]) for org in ORGS]
        weights = [max(n_valid[org], 1) for org in ORGS]
        averaged = fedavg_aggregate(param_dicts, weights=weights)
        for org in ORGS:
            set_param_dict(models[org], averaged)

        # timed BEFORE the per-org evaluations, so round_time_sec is local training
        # plus aggregation only, not the logging passes
        round_time_sec = time.perf_counter() - t_round
        for org in ORGS:
            mae, rmse, mape = evaluate(models[org], test_loader[org], device,
                                        train_ds[org].pm25_mean, train_ds[org].pm25_std)
            # NOTE: train_loss here is the MEAN of the per-epoch losses seen DURING
            # local training, not a clean pass at the round's final parameters --
            # unlike scenario-2, whose train_loss is a separate evaluation pass.
            train_loss = sum(epoch_losses[org]) / len(epoch_losses[org])

            # Extra diagnostics. Snapshot/restore the RNG around them: every
            # DataLoader iterator draws a base seed on creation, so an unguarded
            # evaluation pass would shift the trajectory and this script would stop
            # reproducing the metrics of runs made before these lines were added.
            _rng = torch.get_rng_state()
            try:
                t_mae, t_rmse, t_mape = evaluate(models[org], train_eval_loader[org], device,
                                                  train_ds[org].pm25_mean, train_ds[org].pm25_std)
                test_loss = run_epoch(models[org], test_loader[org], None, device, train=False)
                train_loss_eval = run_epoch(models[org], train_eval_loader[org], None,
                                            device, train=False)
            finally:
                torch.set_rng_state(_rng)

            if wrows is not None:
                wrows[org] += weight_rows(models[org].state_dict(), round=rnd, org=org)
            if pt_dir is not None:
                torch.save(models[org].state_dict(), pt_dir / f"{org}_round{rnd:03d}.pt")
            # MSE is squared from RMSE rather than measured in its own pass:
            # masked_rmse is the sqrt of the masked MSE over the same mask and
            # denominator, so squaring is exact and costs no extra pass (an
            # extra pass would also need RNG guarding, see above).
            round_log[org].append({"round": rnd, "round_time_sec": round(round_time_sec, 4),
                                   "train_loss": train_loss,
                                   "train_loss_eval": train_loss_eval, "test_loss": test_loss,
                                   "train_mae": t_mae, "train_rmse": t_rmse,
                                   "train_mse": t_rmse ** 2, "train_mape": t_mape,
                                   "test_mae": mae, "test_rmse": rmse,
                                   "test_mse": rmse ** 2, "test_mape": mape})
        print(f"round {rnd:3d}  bma_MAE={round_log['bma'][-1]['test_mae']:.4f}  "
              f"openaq_MAE={round_log['openaq'][-1]['test_mae']:.4f}")
    train_time_sec = time.perf_counter() - t_start

    # ---------------------------------------------------------------- personalisation
    # Each client continues from the final GLOBAL model on its own data only.
    # No aggregation, no proximal term: this is the standard FedAvg+fine-tune
    # ("personalised FL") answer to a strong client being dragged down by a weak one.
    personal, ft_log = {}, {org: [] for org in ORGS}
    if args.finetune_epochs > 0:
        t_ft = time.perf_counter()
        for org in ORGS:
            # fresh optimizer: the Adam state from the federated rounds refers to
            # parameters that were repeatedly overwritten by averaging
            ft_opt = make_optimizer(args.optimizer, models[org].parameters(), args.lr)
            for ep in range(1, args.finetune_epochs + 1):
                tr = run_epoch(models[org], train_loader[org], ft_opt, device, train=True)
                _rng = torch.get_rng_state()
                try:
                    mae, rmse, mape = evaluate(models[org], test_loader[org], device,
                                               train_ds[org].pm25_mean, train_ds[org].pm25_std)
                    t_mae, t_rmse, t_mape = evaluate(models[org], train_eval_loader[org], device,
                                                     train_ds[org].pm25_mean, train_ds[org].pm25_std)
                    te_loss = run_epoch(models[org], test_loader[org], None, device, train=False)
                    tr_loss = run_epoch(models[org], train_eval_loader[org], None, device, train=False)
                finally:
                    torch.set_rng_state(_rng)
                ft_log[org].append({"finetune_epoch": ep, "train_loss": tr,
                                    "train_loss_eval": tr_loss, "test_loss": te_loss,
                                    "train_mae": t_mae, "train_rmse": t_rmse,
                                    "train_mse": t_rmse ** 2, "train_mape": t_mape,
                                    "test_mae": mae, "test_rmse": rmse,
                                    "test_mse": rmse ** 2, "test_mape": mape})
            personal[org] = ft_log[org][-1]
            print(f"[personalised {org}] {args.finetune_epochs} epochs  "
                  f"test_MAE {round_log[org][-1]['test_mae']:.4f} -> {personal[org]['test_mae']:.4f}")
        ft_time_sec = time.perf_counter() - t_ft

    outdir = Path(args.outdir)
    rows = []
    for org in ORGS:
        save_csv(round_log[org], outdir / f"{org}_cityavg_fedavg_round_log.csv")
        final = round_log[org][-1]
        # train_loss stays the mean of the local-training epochs (see the NOTE
        # above); train_loss_eval is the clean pass at the round's final weights
        # and is the one comparable to local's train_loss.
        rows.append({"method": "fedavg", "org": org, "n_train_windows": len(train_ds[org]),
                     "n_train_valid_targets": n_valid[org], "n_test": len(test_ds[org]),
                     "train_mae": final["train_mae"], "train_rmse": final["train_rmse"],
                     "train_mse": final["train_mse"], "train_mape": final["train_mape"],
                     "test_mae": final["test_mae"], "test_rmse": final["test_rmse"],
                     "test_mse": final["test_mse"], "test_mape": final["test_mape"],
                     "train_loss": final["train_loss"], "train_loss_eval": final["train_loss_eval"],
                     "test_loss": final["test_loss"],
                     "train_time_sec": round(train_time_sec, 3)})
        torch.save(models[org].state_dict(), outdir / f"{org}_cityavg_fedavg_model.pt")
        if wrows is not None:
            wpath = outdir / f"{org}_cityavg_fedavg_weights.csv"
            save_csv(wrows[org], wpath)
            print(f"[{org}] weights -> {wpath.name}  ({len(wrows[org])} rows)")
    for org in ORGS:
        if org in personal:
            f = personal[org]
            save_csv(ft_log[org], outdir / f"{org}_cityavg_finetune_log.csv")
            rows.append({"method": "personalized", "org": org,
                         "n_train_windows": len(train_ds[org]),
                         "n_train_valid_targets": n_valid[org], "n_test": len(test_ds[org]),
                         "train_mae": f["train_mae"], "train_rmse": f["train_rmse"],
                         "train_mse": f["train_mse"], "train_mape": f["train_mape"],
                         "test_mae": f["test_mae"], "test_rmse": f["test_rmse"],
                         "test_mse": f["test_mse"], "test_mape": f["test_mape"],
                         "train_loss": f["train_loss"], "train_loss_eval": f["train_loss_eval"],
                         "test_loss": f["test_loss"],
                         "train_time_sec": round(train_time_sec + ft_time_sec, 3)})
            torch.save(models[org].state_dict(),
                       outdir / f"{org}_cityavg_personalized_model.pt")
    save_csv(rows, outdir / "summary.csv")
    print(f"FINAL: {[(r['org'], round(r['test_mae'], 4)) for r in rows]}  ({train_time_sec:.2f}s)")


if __name__ == "__main__":
    main()
