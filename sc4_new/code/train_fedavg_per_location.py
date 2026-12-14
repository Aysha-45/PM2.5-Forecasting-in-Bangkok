"""SC4 new -- FL per district GROUP (FedAvg / FedProx). One separate FL run for each of the 6 groups
(Central, Eastern, Northern Bangkok, Northern Thonburi, Southern Bangkok, Southern Thonburi; list and order in
matched_groups.csv). For group j there are 2 clients: BMA (its group-j data) and OpenAQ (its group-j data).
Raw data never leaves a client. Each round:
  2. both clients train 2 local epochs from the current global model on their own group-j data
     (FedProx adds (mu/2)*||w - w_global||^2; mu = 0 is FedAvg)
  3. both upload their model parameters
  4. the server averages them (weighted by each client's number of observed training targets) and sends the
     average back
50 rounds; the final-round model is tested on each client's own group-j test data.
The code below is identical to SC2 / SC4 (there each FL run is one of the 50 zones); only this text was changed.

Usage (run_sc3_new.py builds the full command):
    python code/train_fedavg_per_location.py --windowed_dir data/group/sc4_nearest --matched_csv matched_groups.csv \
        --rounds 50 --local_epochs 2 --hidden_dim 16 --batch_size 32 --dropout 0.3 --lr 0.01 --mu 0.1 --outdir ...
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from model_lstm_plain import PlainLSTM
from common_train import (WindowedDataset, run_epoch, evaluate, save_csv, make_optimizer,
                          train_val_datasets, BestCheckpoint, set_train_loss)
from fl_common import get_param_dict, set_param_dict, fedavg_aggregate

ORGS = ("bma", "openaq")


def train_one_location(loc, bma_idx, openaq_idx, windowed_dir, args, device, round_log=None,
                        wroot=None):
    t_start = time.perf_counter()
    idx = {"bma": [bma_idx], "openaq": [openaq_idx]}
    train_ds, test_ds, train_loader, test_loader = {}, {}, {}, {}
    val_ds, val_loader = {}, {}
    train_eval_loader = {}   # shuffle=False view of the train split, for --round_log only
    n_features = lookahead = None
    for org in ORGS:
        train_ds[org], val_ds[org] = train_val_datasets(Path(windowed_dir) / f"{org}_train.npz", idx[org],
                                                        args.val_frac, args.val_gap)
        if val_ds[org] is not None:
            val_loader[org] = DataLoader(val_ds[org], batch_size=args.batch_size, shuffle=False)
        test_ds[org] = WindowedDataset(Path(windowed_dir) / f"{org}_test.npz",
                                        feat_mean=train_ds[org].feat_mean, feat_std=train_ds[org].feat_std,
                                        station_indices=idx[org])
        train_loader[org] = DataLoader(train_ds[org], batch_size=args.batch_size, shuffle=True)
        test_loader[org] = DataLoader(test_ds[org], batch_size=args.batch_size, shuffle=False)
        # shuffle=False: iterating a shuffled loader would consume the global RNG
        # and shift the training trajectory, so logging must never use train_loader
        train_eval_loader[org] = DataLoader(train_ds[org], batch_size=args.batch_size, shuffle=False)
        n_features = train_ds[org].X.shape[-1]
        lookahead = train_ds[org].Y.shape[1]

    if any(len(train_ds[org]) == 0 or len(test_ds[org]) == 0 for org in ORGS):
        return None

    # weight by THIS LOCATION's own observed-target count per org -- NOT the
    # org's total window count (which is identical across every district in
    # the same org, since windowing runs on a shared timeline; using it here
    # would silently make every location's weighting ~50/50 regardless of how
    # much real data that specific location actually has in each org)
    n_valid = {org: int(train_ds[org].Y_mask.sum()) for org in ORGS}

    init_model = PlainLSTM(n_features, args.hidden_dim, args.num_layers, lookahead, args.dropout,
                           residual=args.residual).to(device)
    init_state = get_param_dict(init_model)
    models, opts = {}, {}
    # validation-based checkpoint per client: each client keeps the round whose
    # aggregated model is best on ITS OWN validation data (same rule as local)
    best = {org: BestCheckpoint() for org in ORGS} if val_loader else None
    for org in ORGS:
        models[org] = PlainLSTM(n_features, args.hidden_dim, args.num_layers, lookahead, args.dropout,
                                residual=args.residual).to(device)
        set_param_dict(models[org], init_state)
        opts[org] = make_optimizer(args.optimizer, models[org].parameters(), args.lr)

    for _round in range(1, args.rounds + 1):
        # FedProx: snapshot the CURRENT global weights (this round's starting
        # point, identical for both clients right now) BEFORE local training
        # perturbs them -- local training is then penalized for drifting away
        # from this snapshot. mu=0 (default) makes this a no-op == plain FedAvg.
        global_params = get_param_dict(models[ORGS[0]]) if args.mu > 0 else None
        for _e in range(args.local_epochs):
            for org in ORGS:
                run_epoch(models[org], train_loader[org], opts[org], device, train=True,
                          global_params=global_params, mu=args.mu)
        param_dicts = [get_param_dict(models[org]) for org in ORGS]
        weights = [max(n_valid[org], 1) for org in ORGS]
        averaged = fedavg_aggregate(param_dicts, weights=weights)
        for org in ORGS:
            set_param_dict(models[org], averaged)
        if best is not None:
            _rng = torch.get_rng_state()
            try:
                for org in ORGS:
                    best[org].update(models[org], run_epoch(models[org], val_loader[org], None, device,
                                                            train=False), _round)
            finally:
                torch.set_rng_state(_rng)

        if wroot is not None:
            for org in ORGS:
                d = wroot / f"{org}_weights" / str(loc)
                d.mkdir(parents=True, exist_ok=True)
                torch.save(models[org].state_dict(), d / f"round_{_round:02d}.pt")

        if round_log is not None:
            # Snapshot/restore the global RNG around the whole logging block.
            # Every DataLoader iterator draws a base seed on creation
            # (torch.empty(...).random_()), independently of shuffle= or
            # num_workers, so an evaluation pass DOES advance the RNG. Without
            # this guard, --round_log would silently shift the training
            # trajectory and the run would no longer reproduce the summary
            # metrics of a run without the flag.
            _rng = torch.get_rng_state()
            try:
                # train_loss/test_loss: masked-MSE in STANDARDIZED units, so the
                # two splits share one axis (and stay comparable across mu, since
                # run_epoch always returns the plain data loss, never the prox term).
                # test_mae/rmse/mape: de-standardized ug/m3, matching the columns
                # scenario-1 writes in {org}_cityavg_fedavg_round_log.csv so the
                # two scenarios' round logs can be plotted against each other.
                for org in ORGS:
                    # train_* and test_* are BOTH de-standardized (ug/m3) and both
                    # measured at the CURRENT parameters, so their difference is a
                    # clean generalization gap. Do not compare them to *_loss, which
                    # is masked MSE in standardized space.
                    t_mae, t_rmse, t_mape = evaluate(models[org], train_eval_loader[org], device,
                                                     train_ds[org].pm25_mean, train_ds[org].pm25_std)
                    r_mae, r_rmse, r_mape = evaluate(models[org], test_loader[org], device,
                                                     train_ds[org].pm25_mean, train_ds[org].pm25_std)
                    round_log[org].append({
                        "location": loc, "round": _round, "mu": args.mu,
                        "train_loss": run_epoch(models[org], train_eval_loader[org], None,
                                                device, train=False),
                        "test_loss": run_epoch(models[org], test_loader[org], None,
                                               device, train=False),
                        "train_mae": t_mae, "train_rmse": t_rmse, "train_mse": t_rmse ** 2, "train_mape": t_mape,
                        "test_mae": r_mae, "test_rmse": r_rmse, "test_mse": r_rmse ** 2, "test_mape": r_mape,
                    })
            finally:
                torch.set_rng_state(_rng)

    result = {}
    train_time_sec = time.perf_counter() - t_start
    for org in ORGS:
        val_metrics = {}
        if best is not None:
            best[org].restore(models[org])   # test is scored at the round chosen on validation
        global_metrics = {}
        if args.finetune_epochs > 0:
            # Personalised FL (as train_fedavg_cityavg.py): the client continues from the global model on its own
            # data only, no aggregation and no proximal term. Fresh optimizer: the Adam state from the rounds refers
            # to parameters that averaging kept overwriting. With a validation split, the epoch (0 = global model
            # unchanged) is chosen on the client's own validation data.
            g_mae, g_rmse, g_mape = evaluate(models[org], test_loader[org], device,
                                             train_ds[org].pm25_mean, train_ds[org].pm25_std)
            global_metrics = {"global_test_mae": g_mae, "global_test_rmse": g_rmse, "global_test_mse": g_rmse ** 2,
                              "global_test_mape": g_mape}
            ft_opt = make_optimizer(args.optimizer, models[org].parameters(), args.lr)
            ft_best = BestCheckpoint() if best is not None else None
            if ft_best is not None:
                ft_best.update(models[org], run_epoch(models[org], val_loader[org], None, device, train=False), 0)
            for _ep in range(1, args.finetune_epochs + 1):
                run_epoch(models[org], train_loader[org], ft_opt, device, train=True)
                if wroot is not None:
                    torch.save(models[org].state_dict(), wroot / f"{org}_weights" / str(loc) / f"finetune_{_ep:02d}.pt")
                if ft_best is not None:
                    ft_best.update(models[org], run_epoch(models[org], val_loader[org], None, device, train=False), _ep)
            if ft_best is not None:
                ft_best.restore(models[org])
                global_metrics["best_finetune_epoch"] = ft_best.step
        if best is not None:
            _rng = torch.get_rng_state()
            try:
                _, v_rmse, _ = evaluate(models[org], val_loader[org], device,
                                        train_ds[org].pm25_mean, train_ds[org].pm25_std)
            finally:
                torch.set_rng_state(_rng)
            val_metrics = {"best_round": best[org].step, "val_mse": v_rmse ** 2}
        mae, rmse, mape = evaluate(models[org], test_loader[org], device,
                                    train_ds[org].pm25_mean, train_ds[org].pm25_std)
        result[org] = {"location": loc, "org": org, "mu": args.mu, "n_train_windows": len(train_ds[org]),
                       "n_train_valid_targets": n_valid[org], "n_test": len(test_ds[org]),
                       "test_mae": mae, "test_rmse": rmse, "test_mse": rmse ** 2, "test_mape": mape,
                       **global_metrics, **val_metrics, "train_time_sec": round(train_time_sec, 3)}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--windowed_dir", default="./windowed")
    p.add_argument("--matched_csv", required=True)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local_epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--hidden_dim", type=int, default=16)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1,
                    help="Dropout applied to the LSTM's final hidden state before the "
                         "prediction head. Set to 0 to disable.")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    p.add_argument("--mu", type=float, default=0.0,
                    help="FedProx proximal term strength. 0 (default) = plain FedAvg, "
                         "no behavior change. >0 penalizes local training for drifting "
                         "from the round's starting global weights.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--residual", action="store_true",
                    help="Predict the change from the last observed PM2.5 and add it back "
                         "(persistence is the starting point). Off = original model.")
    p.add_argument("--val_frac", type=float, default=0.0,
                    help="Hold out the last fraction of each client's training windows as "
                         "validation; each client's test score uses its best validation round. 0 = off.")
    p.add_argument("--val_gap", type=int, default=24,
                    help="Windows dropped between train and validation (no input/target overlap).")
    p.add_argument("--finetune_epochs", type=int, default=0,
                    help="Personalised FL: after the last round, each client trains on ITS OWN data for this many "
                         "epochs (no aggregation, no proximal term); test_* then score the fine-tuned model and "
                         "global_test_* the global model before it. 0 (default) = plain FedAvg/FedProx, unchanged.")
    p.add_argument("--save_weights", action="store_true",
                    help="Also write {org}_weights/{location}/round_XX.pt after every "
                         "aggregation. Off by default -- 50 locations x 20 rounds x 2 "
                         "orgs is 2000 files. torch.save consumes no RNG, so enabling "
                         "it does not change any metric.")
    p.add_argument("--round_log", action="store_true",
                    help="Also write {org}_fedavg_round_log.csv (one per org, mirroring "
                         "scenario-1's layout): location, round, train_loss, test_loss, "
                         "train_mae/rmse/mape, test_mae/rmse/mape after every aggregation. Adds an "
                         "evaluation pass per round (~20%% slower) but draws no randomness, "
                         "so the final metrics are bit-identical to a run without it.")
    p.add_argument("--outdir", default="./results_fedavg_location")
    p.add_argument("--loss", choices=("mse", "huber"), default="mse", help="Training loss (backprop only).")
    p.add_argument("--huber_delta", type=float, default=1.0, help="Huber threshold in standardized units.")
    args = p.parse_args()
    set_train_loss(args.loss, args.huber_delta)

    # cuDNN determinism -- matters only on GPU; CPU is already fully deterministic
    # given the fixed torch.manual_seed() calls below
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    matched = pd.read_csv(args.matched_csv)
    print(f"{len(matched)} matched location(s) to train")

    rows, skipped = [], []
    round_log = {org: [] for org in ORGS} if args.round_log else None
    t_script_start = time.perf_counter()
    for _, r in matched.iterrows():
        loc, bma_idx, openaq_idx = r["station"], int(r["bma_index"]), int(r["openaq_index"])
        # reset seed before EVERY location (matched in train_local.py) so both
        # scripts start each district from identical initial weights -- isolates
        # the effect of FedAvg itself rather than confounding it with different
        # random inits between the local run and this run for the same district
        torch.manual_seed(args.seed)
        result = train_one_location(loc, bma_idx, openaq_idx, args.windowed_dir, args, device,
                                    round_log=round_log,
                                    wroot=Path(args.outdir) if args.save_weights else None)
        if result is None:
            skipped.append(loc)
            print(f"[{loc}] SKIPPED -- no usable train/test windows in one org")
            continue
        for org in ORGS:
            rows.append(result[org])
        print(f"[{loc}] bma_MAE={result['bma']['test_mae']:.4f}  openaq_MAE={result['openaq']['test_mae']:.4f}  "
              f"({result['bma']['train_time_sec']:.2f}s for both clients)")
    total_time_sec = time.perf_counter() - t_script_start

    outdir = Path(args.outdir)
    n_locations = len(rows) // 2  # 2 rows (bma, openaq) per matched location
    if rows:
        out_path = outdir / "per_location_fedavg_summary.csv"
        save_csv(rows, out_path)
        print(f"Saved -> {out_path}")
    if round_log is not None:
        # one file per org, mirroring scenario-1's {org}_cityavg_fedavg_round_log.csv
        for org in ORGS:
            if round_log[org]:
                rl_path = outdir / f"{org}_fedavg_round_log.csv"
                save_csv(round_log[org], rl_path)
                print(f"Saved -> {rl_path}  ({len(round_log[org])} rows)")
    if skipped:
        print(f"Skipped {len(skipped)} location(s): {skipped}")
    print(f"Total wall-clock time: {total_time_sec:.2f}s for {n_locations} location(s) "
          f"({total_time_sec / max(n_locations, 1):.2f}s/location avg)")


if __name__ == "__main__":
    main()
