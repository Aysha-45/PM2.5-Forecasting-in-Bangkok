#!/usr/bin/env python
"""
Parallel sweep runner for the h8/b8 experiments.

Runs the full sweep (local + FedAvg) across many CPU cores at once.
Each job is pinned to a single thread (these models are tiny, so 1 thread
per job is actually FASTER than 8, and it lets us run ~14 jobs at once).

  sweep: opt {sgd,adam} x lr {0.001,0.01,0.1} x dropout {0.1,0.2,0.3}
         x seed {7,42,123,2024}
    local: 2 orgs (bma, openaq) per combo, epochs 100      -> 72 units
    fedavg: mu {0,0.01,0.1,1.0}, rounds 50, local_epochs 2 -> 288 units
  All results saved under ./h8_b8/  (matches the existing h16_b16/ layout)

Resumable: a unit whose summary.csv already has both rows is skipped, so you
can re-run this safely after a crash / power cut without redoing finished work.

Usage:
    python run_parallel.py                 # auto workers (cpu_count - 2)
    python run_parallel.py --workers 12
    python run_parallel.py --dry-run       # just list what would run

  Other windows (e.g. a 24 h horizon) go to their own results folder:
    python run_parallel.py --hidden 32 --batch 32 --windowed_dir ./windowed_cityavg_h24 \
        --root_suffix _h24 --optimizers adam      # -> ./h32_b32_h24/
"""
import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ROOT and LOGDIR depend on hidden/batch and are set in main() from the args.
ROOT = Path("./h8_b8")
WINDOWED = "./windowed_cityavg"
LOGDIR = ROOT / "logs"

LR_MAP = {"0.001": "lr0001", "0.01": "lr0.01", "0.1": "lr0.1"}
DR_MAP = {"0.1": "d01", "0.2": "d02", "0.3": "d03"}
OPTIMIZERS = ["sgd", "adam"]
SEEDS = [7, 42, 123, 2024]
MUS = ["0", "0.01", "0.1", "1.0"]

# One thread per subprocess (faster for these tiny models + enables parallelism)
CHILD_ENV = dict(os.environ)
CHILD_ENV.update(
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
)


def is_done(outdir: Path, expected_rows: int) -> bool:
    """A unit counts as finished if its summary.csv already has all data rows."""
    s = outdir / "summary.csv"
    if not s.exists():
        return False
    try:
        lines = [ln for ln in s.read_text().splitlines() if ln.strip()]
    except OSError:
        return False
    return len(lines) >= expected_rows + 1  # +1 for the header


def build_units(hidden, batch):
    """Return a list of work units. Each unit is a list of commands to run
    sequentially (local units run bma then openaq into the same folder)."""
    H, B = str(hidden), str(batch)
    hb = f"h{H}_b{B}"  # tag used in every folder name, e.g. h16_b8
    units = []
    for opt in OPTIMIZERS:
        for lr, lrtag in LR_MAP.items():
            for dr, drtag in DR_MAP.items():
                for s in SEEDS:
                    # ---- local (bma + openaq share one folder -> sequential) ----
                    lodir = ROOT / f"final_local_e100_s{s}_{hb}_{drtag}_{opt}_{lrtag}"
                    local_cmds = [
                        [sys.executable, "train_local_cityavg.py",
                         "--windowed_dir", WINDOWED, "--org", org,
                         "--epochs", "100", "--lr", lr, "--hidden_dim", H,
                         "--batch_size", B, "--dropout", dr,
                         "--optimizer", opt, "--seed", str(s),
                         "--outdir", str(lodir)]
                        for org in ("bma", "openaq")
                    ]
                    units.append({
                        "name": lodir.name, "kind": "LOCAL",
                        "outdir": lodir, "cmds": local_cmds, "expected": 2,
                    })

                    # ---- fedavg (one process trains both orgs) ----
                    for mu in MUS:
                        fdir = ROOT / f"final_fl_r50le2_s{s}_{hb}_{drtag}_{opt}_{lrtag}_mu{mu}"
                        fed_cmd = [sys.executable, "train_fedavg_cityavg.py",
                                   "--windowed_dir", WINDOWED,
                                   "--rounds", "50", "--local_epochs", "2",
                                   "--lr", lr, "--hidden_dim", H,
                                   "--batch_size", B, "--dropout", dr,
                                   "--optimizer", opt, "--mu", mu,
                                   "--seed", str(s), "--outdir", str(fdir)]
                        units.append({
                            "name": fdir.name, "kind": "FEDAVG",
                            "outdir": fdir, "cmds": [fed_cmd], "expected": 2,
                        })
    return units


# --- progress state (guarded by a lock) ---
_lock = threading.Lock()
_done = 0
_failed = []


def run_unit(unit, total, start_time):
    global _done
    outdir = unit["outdir"]
    # run_unit only ever gets not-done units, so any existing folder here is a
    # partial/interrupted attempt -- wipe it so append-mode CSVs start clean.
    if outdir.exists():
        shutil.rmtree(outdir, ignore_errors=True)
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = LOGDIR / f"{unit['name']}.log"
    ok = True
    with open(log_path, "w", encoding="utf-8") as log:
        for cmd in unit["cmds"]:
            log.write("$ " + " ".join(cmd) + "\n")
            log.flush()
            r = subprocess.run(cmd, env=CHILD_ENV, stdout=log,
                               stderr=subprocess.STDOUT)
            if r.returncode != 0:
                ok = False
                break
    with _lock:
        _done += 1
        n = _done
        elapsed = time.time() - start_time
        rate = n / elapsed if elapsed else 0
        eta_min = (total - n) / rate / 60 if rate else 0
        status = "ok " if ok else "FAIL"
        if not ok:
            _failed.append(unit["name"])
        print(f"[{n:3d}/{total}] {status} {unit['kind']:6s} {unit['name']}  "
              f"(elapsed {elapsed/60:5.1f}m, eta {eta_min:5.1f}m)", flush=True)
    return ok


def main():
    global ROOT, LOGDIR, WINDOWED, OPTIMIZERS
    ap = argparse.ArgumentParser()
    default_workers = max(1, (os.cpu_count() or 4) - 2)
    ap.add_argument("--hidden", type=int, default=8,
                    help="hidden_dim (default 8)")
    ap.add_argument("--batch", type=int, default=8,
                    help="batch_size (default 8)")
    ap.add_argument("--workers", type=int, default=default_workers,
                    help=f"parallel jobs (default {default_workers})")
    ap.add_argument("--dry-run", action="store_true",
                    help="list units and exit")
    ap.add_argument("--windowed_dir", default=WINDOWED,
                    help=f"windows to train on (default {WINDOWED})")
    ap.add_argument("--root_suffix", default="",
                    help="appended to the results folder, e.g. _h24 -> ./h32_b32_h24/")
    ap.add_argument("--optimizers", nargs="+", choices=("sgd", "adam"), default=OPTIMIZERS,
                    help="optimizers to sweep (default: sgd adam)")
    args = ap.parse_args()
    if args.windowed_dir != WINDOWED and not args.root_suffix:
        raise SystemExit("--windowed_dir differs from the default: also give --root_suffix "
                         "(e.g. _h24) so these results never mix with the default folders")

    # Results grouped under ./h<hidden>_b<batch>/  (e.g. h16_b8/)
    WINDOWED, OPTIMIZERS = args.windowed_dir, list(args.optimizers)
    ROOT = Path(f"./h{args.hidden}_b{args.batch}{args.root_suffix}")
    LOGDIR = ROOT / "logs"
    all_units = build_units(args.hidden, args.batch)
    todo = [u for u in all_units if not is_done(u["outdir"], u["expected"])]
    skipped = len(all_units) - len(todo)

    print(f"Config: hidden={args.hidden} batch={args.batch}  windows={WINDOWED}  "
          f"optimizers={' '.join(OPTIMIZERS)}  ->  {ROOT}")
    print(f"Total units: {len(all_units)}  |  already done: {skipped}  |  "
          f"to run: {len(todo)}  |  workers: {args.workers}")
    if args.dry_run:
        for u in todo:
            print(f"  {u['kind']:6s} {u['name']}")
        return
    if not todo:
        print("Nothing to do -- everything is already finished.")
        return
    LOGDIR.mkdir(parents=True, exist_ok=True)

    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_unit, u, len(todo), start) for u in todo]
        for _ in as_completed(futs):
            pass

    total_min = (time.time() - start) / 60
    print(f"\nDone. {len(todo)} units in {total_min:.1f} min "
          f"({total_min/60:.2f} h).")
    if _failed:
        print(f"FAILED ({len(_failed)}): see {LOGDIR}/<name>.log")
        for name in _failed:
            print("  " + name)
    else:
        print("All units succeeded.")


if __name__ == "__main__":
    main()
