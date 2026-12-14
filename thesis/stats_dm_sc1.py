"""Diebold-Mariano test, SC1 (city-wide), Local vs FedAvg (LSTM, thesis models), 1 / 6 / 24 h, BMA and OpenAQ. No training:
the saved final models (4 seeds) forecast the fixed test windows, exactly as sc1_table_fixed_test.py / sc1_eval_fixed_horizon.py.
  loss per test window t = mean over its observed target hours of the squared error (MSE) or absolute error (MAE)
  d_t = mean over the 4 seeds of [loss_FedAvg(t) - loss_Local(t)]      (d < 0: FedAvg lower error)
  DM = mean(d) / sqrt(HAC variance / T): Newey-West (Bartlett) with lag L = max(H - 1, floor(4 (T/100)^(2/9))), because
  hourly errors are autocorrelated and the H-hour windows overlap; Harvey-Leybourne-Newbold small-sample correction;
  two-sided p from Student t with T - 1 df.
Check: MSE / MAE per seed recomputed here vs thesis per-seed files.
    cd <project> && python3 -u thesis/stats_dm_sc1.py 2>&1 | tee thesis/stats_dm_sc1.log
-> thesis/stats_dm_sc1.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import t as student_t
from torch.utils.data import DataLoader

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P / "scenario-1"))
from common_train import WindowedDataset
from model_lstm_plain import PlainLSTM

SEEDS, HID, DROP = (7, 42, 123, 2024), 32, 0.1
R1 = P / "scenario-1/runs/h32_b32"


def paths(H, s, org):
    if H == 1:
        return (R1 / f"final_local_e100_s{s}_h32_b32_d0.1_adam_lr0.001/{org}_cityavg_model.pt",
                R1 / f"final_fl_r50le2_s{s}_h32_b32_d0.1_adam_lr0.001_mu0/{org}_cityavg_fedavg_model.pt")
    R = P / f"scenario-1/runs/h32b32_lr0.001_dr0.1_h{H}"
    return R / f"local/s{s}/{org}_cityavg_model.pt", R / f"fl/s{s}_mu0/{org}_cityavg_fedavg_model.pt"


def forecast(pt, tr, te):  # -> pred, true (windows x H) in PM2.5 units, mask
    m = PlainLSTM(tr.X.shape[-1], HID, 1, tr.Y.shape[1], DROP)
    m.load_state_dict(torch.load(pt, map_location="cpu")); m.eval()
    out = []
    with torch.no_grad():
        for X, Xm, _, _ in DataLoader(te, batch_size=512):
            out.append(m(X, Xm).numpy())
    pred = np.concatenate(out)[..., 0, 0] * tr.pm25_std + tr.pm25_mean
    true = te.Y[..., 0, 0] * tr.pm25_std + tr.pm25_mean
    return pred, true, te.Y_mask[..., 0, 0]


def dm(d, H):
    T = len(d); L = max(H - 1, int(np.floor(4 * (T / 100) ** (2 / 9))))
    x = d - d.mean()
    v = x @ x / T + 2 * sum((1 - k / (L + 1)) * (x[k:] @ x[:-k]) / T for k in range(1, L + 1))
    stat = d.mean() / np.sqrt(v / T)
    stat *= np.sqrt((T + 1 - 2 * H + H * (H - 1) / T) / T)          # Harvey-Leybourne-Newbold
    return stat, 2 * student_t.sf(abs(stat), T - 1), L


ref1 = pd.read_csv(P / "sc1_fixed_test/table_metrics_per_seed.csv", dtype={"mu": str})
rows, worst = [], 0.0
for H in (1, 6, 24):
    W = P / ("sc1_fixed_test/windowed_cityavg" + ("" if H == 1 else f"_h{H}"))
    for org, CL in (("bma", "BMA"), ("openaq", "OpenAQ")):
        tr = WindowedDataset(W / f"{org}_train.npz")
        te = WindowedDataset(W / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std)
        loss = {k: {"mse": [], "mae": []} for k in ("Local", "FedAvg")}
        for s in SEEDS:
            for k, pt in zip(("Local", "FedAvg"), paths(H, s, org)):
                pred, true, mask = forecast(pt, tr, te)
                e = np.where(mask, pred - true, 0.0)
                n = mask.sum(1)
                loss[k]["mse"].append((e ** 2).sum(1) / np.maximum(n, 1))
                loss[k]["mae"].append(np.abs(e).sum(1) / np.maximum(n, 1))
                # check vs the thesis per-seed values (masked over all targets)
                mse_all = (e ** 2).sum() / mask.sum()
                if H == 1:
                    r = ref1[(ref1.org == org) & (ref1.seed == s) & ((ref1.method == "local") if k == "Local" else ((ref1.method == "FedAvg") & (ref1.mu == "0")))]
                    ref = r.mse.iloc[0]
                else:
                    E = pd.read_csv(P / f"sc1_fixed_test/eval_h{H}_per_seed.csv")
                    ref = E[(E.org == org) & (E.seed == s) & (E.method == ("Local" if k == "Local" else "FedAvg mu=0"))].new_mse.iloc[0]
                worst = max(worst, abs(mse_all - ref) / ref)
        keep = mask.sum(1) > 0                                      # windows with at least one observed target
        for met in ("mse", "mae"):
            a = np.mean(loss["Local"][met], axis=0)[keep]; b = np.mean(loss["FedAvg"][met], axis=0)[keep]
            stat, p, L = dm(b - a, H)
            rows.append({"horizon_h": H, "client": CL, "metric": met.upper(), "n_windows": int(keep.sum()), "hac_lag": L,
                         "Local_mean_window_loss": round(a.mean(), 3), "FedAvg_mean_window_loss": round(b.mean(), 3),
                         "windows_FedAvg_lower_%": round(100 * (b < a).mean(), 1), "DM_stat": round(stat, 3), "p_value": p,
                         "sig_0.05": "yes" if p < 0.05 else "no",
                         "lower_error": "FedAvg" if stat < 0 else "Local"})

print(f"check: per-seed MSE recomputed vs thesis per-seed files: max relative diff {worst:.1e}\n")
D = pd.DataFrame(rows)
D.to_csv(P / "thesis/stats_dm_sc1.csv", index=False)
out = D.copy(); out["p_value"] = out.p_value.map(lambda v: f"{v:.2g}" if v < 0.001 else f"{v:.3f}")
pd.set_option("display.width", 220)
print("Diebold-Mariano, SC1 LSTM, FedAvg vs Local (loss per test window, mean over 4 seeds). DM < 0: FedAvg lower error.\n")
print(out.to_string(index=False))
print("\nsaved ->", P / "thesis/stats_dm_sc1.csv")
