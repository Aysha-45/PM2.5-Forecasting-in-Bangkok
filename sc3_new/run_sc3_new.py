"""SC3 new (GROUP level): the 6 district groups are the forecasting units; own 7 features = group averages, target =
group-average PM2.5, + ONE extra feature = average PM2.5 of the m most-correlated other groups (heatmap ranking,
per client; m 1..5), or for m = 6 of all six groups (own group + the other 5).
Inputs from build_sc3_new.py (data/group/sc3_m{m}{,_h6,_h24}).
Same configuration as SC2 (scenario-2/run_sc2_horizons.sh, all horizons): FL h16 b32 lr 0.01 dropout 0.3 Adam,
50 rounds x 2 local epochs; Local BMA h8 b32 lr 0.001 dropout 0.3, Local OpenAQ h16 b32 lr 0.01 dropout 0.3, Adam,
100 epochs; FedAvg (mu 0) and FedProx (mu 0.01, 0.1, 1.0); seeds 7, 42, 123, 2024 (seed 7 first). No personalised
fine-tuning (--finetune_epochs not passed = 0, as in SC2). Every run keeps per-epoch / per-round logs and .pt weights,
and writes its own .log (first lines: start time + the exact command). Finished runs are skipped, so the same command
resumes after a stop. Works on Windows, macOS and Linux. (Based on sc4_run/run_sc4.py.)

EACH m RUNS SEPARATELY: the sets run one after the other in the order 1 h (m1, m2, .. m6), then 6 h (m1..m6),
then 24 h (m1..m6). A set = one m at one horizon = 24 runs (Local BMA / OpenAQ + FedAvg + FedProx 0.01 / 0.1 / 1.0,
4 seeds), --par of them at a time. When a set is finished its results are written at once, before the next set starts:
    logs/run_m{m}_h{H}.log        every run of that set (done / FAILED, minutes)
    logs/results_m{m}_h{H}.log    results_sc3_new.py output for that set
    results_sc3_new_m{m}_h{H}.csv per group and mean of the 6 groups, all methods

    pip install -r requirements.txt
    python run_sc3_new.py --horizon 1 --par 8                 # m 1..6 at 1 h, one m after the other
    python run_sc3_new.py --horizon 6 24 --par 8              # m 1..6 at 6 h, then at 24 h
    python run_sc3_new.py --par 8                             # everything (1, 6, 24 h)
    python run_sc3_new.py --m 3 --horizon 1 --par 8           # one set only
    python run_sc3_new.py --horizon 1 --dry                   # list the sets and runs only
-> runs/sc3_m{m}/h{H}/{local_s*_org, fl_s*_mu*}/ (+ .log), logs/, results_sc3_new_m{m}_h{H}.csv
"""
import argparse, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
RUNS = HERE / "runs"
FL_CFG = ["--batch_size", "32", "--hidden_dim", "16", "--dropout", "0.3", "--lr", "0.01", "--optimizer", "adam"]
LOCAL_CFG = {"bma": ["--batch_size", "32", "--hidden_dim", "8", "--dropout", "0.3", "--lr", "0.001", "--optimizer", "adam"],
             "openaq": ["--batch_size", "32", "--hidden_dim", "16", "--dropout", "0.3", "--lr", "0.01", "--optimizer", "adam"]}
_lock, _log = threading.Lock(), None


def say(msg):
    """print to the console AND to the current set's log file"""
    with _lock:
        print(msg, flush=True)
        if _log is not None:
            _log.write(msg + "\n"); _log.flush()


def jobs(m, h, seeds, mus):
    # m = 0: NO partner input -- the group's own 7 features only (data/group/windowed{,_h6,_h24}, written by
    # build_sc3_new.py); the same runs serve SC3 and SC4 (no partners -> no ranking).
    W = HERE / "data" / "group" / ((f"sc3_m{m}" if m else "windowed") + ("" if h == 1 else f"_h{h}"))
    assert (W / "bma_train.npz").exists(), f"missing inputs {W} (run build_sc3_new.py first)"
    D = RUNS / f"sc3_m{m}" / f"h{h}"
    for s in seeds:
        for org in ("openaq", "bma"):
            o = D / f"local_s{s}_{org}"
            if not (o / f"{org}_local_per_district_mae.csv").exists():
                yield o, ["code/train_local.py", "--windowed_dir", W, "--org", org,
                          "--prepared_dir", HERE / "data" / "group" / "prepared",
                          "--epochs", "100", *LOCAL_CFG[org], "--seed", s, "--per_epoch_log", "--save_models", "--save_weights",
                          "--outdir", o]
        for mu in mus:
            o = D / f"fl_s{s}_mu{mu}"
            if not (o / "per_location_fedavg_summary.csv").exists():
                yield o, ["code/train_fedavg_per_location.py", "--windowed_dir", W, "--matched_csv", HERE / "matched_groups.csv",
                          "--rounds", "50", "--local_epochs", "2", *FL_CFG, "--mu", mu, "--seed", s, "--round_log", "--save_weights",
                          "--outdir", o]


def run(job):
    o, args = job
    o.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    t = time.time()
    with open(str(o) + ".log", "w") as f:
        # first lines of every run log: start time + the full command (all hyperparameters of this run)
        f.write(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}\ncommand: {' '.join(map(str, args))}\n"); f.flush()
        r = subprocess.run([sys.executable, "-u", *map(str, args)], cwd=HERE, stdout=f, stderr=subprocess.STDOUT, env=env)
    say(f"{time.strftime('%H:%M:%S')}  {'done  ' if r.returncode == 0 else 'FAILED'} {o} "
        f"({(time.time() - t) / 60:.0f} min){'' if r.returncode == 0 else '  -> see ' + str(o) + '.log'}")
    return r.returncode


def main():
    global _log
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6], choices=(0, 1, 2, 3, 4, 5, 6))
    p.add_argument("--horizon", type=int, nargs="+", default=[1, 6, 24], choices=(1, 6, 24))
    p.add_argument("--par", type=int, default=6, help="runs at the same time (each uses 1 CPU thread)")
    p.add_argument("--seeds", default="7 42 123 2024")
    p.add_argument("--mus", default="0 0.01 0.1 1.0")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--runs_root", default=str(HERE / "runs"), help="output root (runs/sc3_m{m}/h{H}); e.g. a non-iCloud folder")
    p.add_argument("--logs_dir", default=str(HERE / "logs"))
    a = p.parse_args()
    global RUNS, LOGS
    RUNS, LOGS = Path(a.runs_root), Path(a.logs_dir)
    sets = [(h, m, list(jobs(m, h, a.seeds.split(), a.mus.split()))) for h in a.horizon for m in a.m]
    if a.dry:
        for h, m, J in sets:
            print(f"set m{m} {h} h: {len(J)} runs")
            for o, _ in J:
                print("   ", o)
        print(f"{len(sets)} sets, {sum(len(J) for _, _, J in sets)} runs")
        return
    LOGS.mkdir(exist_ok=True)
    print(f"{len(sets)} sets (each m separately), {sum(len(J) for _, _, J in sets)} runs, {a.par} at a time, "
          f"started {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    failed = 0
    for h, m, J in sets:
        with open(LOGS / f"run_m{m}_h{h}.log", "a") as _log:
            say(f"=== set m{m} {h} h: {len(J)} runs to do, {a.par} at a time, started {time.strftime('%Y-%m-%d %H:%M:%S')}")
            with ThreadPoolExecutor(a.par) as ex:
                codes = list(ex.map(run, J))
            failed += len(codes) - codes.count(0)
            say(f"=== set m{m} {h} h finished {time.strftime('%Y-%m-%d %H:%M:%S')}: {codes.count(0)} ok, "
                f"{len(codes) - codes.count(0)} failed")
        _log = None
        with open(LOGS / f"results_m{m}_h{h}.log", "w") as f:     # results of this set, before the next set starts
            r = subprocess.run([sys.executable, "-u", "results_sc3_new.py", "--m", str(m), "--horizon", str(h),
                                "--runs_root", str(RUNS), "--out_dir", str(LOGS)],
                               cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            f.write(r.stdout)
        print(r.stdout, flush=True)
    print(f"all sets finished {time.strftime('%Y-%m-%d %H:%M:%S')}, {failed} failed runs")


if __name__ == "__main__":
    main()
