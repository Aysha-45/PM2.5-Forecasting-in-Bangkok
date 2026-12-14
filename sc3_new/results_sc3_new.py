"""SC3 new (GROUP level) results: per district group and the mean of the 6 groups, Local vs FedAvg / FedProx, test
MSE / RMSE / MAE / MAPE (PM2.5 units), mean over the seeds finished for BOTH Local and that FL method (partial results
stay like for like). Final epoch / round as saved by the runs. No training.

    python results_sc3_new.py 2>&1 | tee results_sc3_new.log        # m 1..6 x 1 / 6 / 24 h (finished runs only)
    python results_sc3_new.py --m 1 --horizon 1
-> results_sc3_new_m{m list}_h{horizon list}.csv, e.g. results_sc3_new_m1_h1.csv (one row per m, horizon, client, group,
   method); separate files per m never overwrite each other
"""
import argparse
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
M = ["test_mse", "test_rmse", "test_mae", "test_mape"]
FL = (("0", "FedAvg"), ("0.01", "FedProx 0.01"), ("0.1", "FedProx 0.1"), ("1.0", "FedProx 1.0"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--horizon", type=int, nargs="+", default=[1, 6, 24])
    p.add_argument("--runs_root", default=str(HERE / "runs"), help="folder holding sc3_m{m}/h{H}/ (m 0 = no partner input)")
    p.add_argument("--out_dir", default=str(HERE))
    a = p.parse_args()
    groups = pd.read_csv(HERE / "data/group/prepared/bma_stations.csv").set_index("station").group
    out = []
    for m in a.m:
        for h in a.horizon:
            R = Path(a.runs_root) / f"sc3_m{m}" / f"h{h}"
            for org in ("bma", "openaq"):
                L = {s: pd.read_csv(f).set_index("district")[M] for s in ("7", "42", "123", "2024")
                     if (f := R / f"local_s{s}_{org}" / f"{org}_local_per_district_mae.csv").exists()}
                if not L:
                    continue
                meth = {"Local": (L, list(L))}
                for mu, name in FL:
                    F = {}
                    for s in L:
                        f = R / f"fl_s{s}_mu{mu}" / "per_location_fedavg_summary.csv"
                        if f.exists():
                            d = pd.read_csv(f)
                            F[s] = d[d.org == org].set_index("location")[M]
                    if F:
                        meth[name] = (F, list(F))
                print(f"\nSC3 new m={m} {org.upper()} {h} h  (MSE / RMSE / MAE / MAPE)")
                for g in list(groups.index) + ["ALL 6"]:
                    line = []
                    for name, (D, seeds) in meth.items():
                        v = sum(D[s] for s in seeds) / len(seeds)
                        v = v.mean() if g == "ALL 6" else v.loc[g]
                        out.append({"m": m, "horizon_h": h, "client": org, "group": groups.get(g, g), "method": name,
                                    "seeds": len(seeds), **{k: round(v[k], 4) for k in M}})
                        line.append(f"{name} {v.test_mse:.2f}/{v.test_rmse:.2f}/{v.test_mae:.2f}/{v.test_mape:.1f}")
                    print(f"  {groups.get(g, g):18s} " + " | ".join(line))
    if out:                     # file name carries m and horizon, so separate runs per m never overwrite each other
        name = f"results_sc3_new_m{'-'.join(map(str, a.m))}_h{'-'.join(map(str, a.horizon))}.csv"
        pd.DataFrame(out).to_csv(Path(a.out_dir) / name, index=False)
        print(f"\nsaved -> {name}")
    else:
        print("no finished runs yet")


if __name__ == "__main__":
    main()
