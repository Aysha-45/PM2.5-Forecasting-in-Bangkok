#!/bin/bash
# Scenario 2 on the fixed data at longer horizons: Local, FedAvg/FedProx and Centralized, 4 seeds, same configurations and
# budget as the 1 h runs (100 epochs, or 50 rounds x 2 local epochs). Windows: sc2_fixed_test/windowed_h{6,24},
# sc2_fixed_test/centralized_ownweather_h{6,24}. Each run writes its own log; finished runs are skipped on a restart.
#
#     cd scenario-2 && caffeinate -i bash run_sc2_horizons.sh
#     PAR=4 HORIZONS="6" bash run_sc2_horizons.sh     # fewer parallel runs / one horizon
#     NO_CENTRAL=1 HORIZONS="6" bash run_sc2_horizons.sh   # Local and FL only
#     ONLY_FL=1 FL_LR=0.001 SEEDS="7" HORIZONS="6" bash run_sc2_horizons.sh   # FL at another learning rate (fl_lr0.001_*)
#     ROOT=sc2_fixed_test/horizons_curves ...   # new folder (finished runs in ROOT are skipped). Per-epoch/round logs are always saved.
#     DRY=1 bash run_sc2_horizons.sh                  # only list the jobs
PY=/opt/miniconda3/bin/python3
PAR=${PAR:-6}
HORIZONS=${HORIZONS:-"6 24"}
SEEDS=${SEEDS:-"7 42 123 2024"}
FL_LR=${FL_LR:-0.01}
FLTAG=""; [ "$FL_LR" != "0.01" ] && FLTAG="_lr$FL_LR"
ROOT=${ROOT:-sc2_fixed_test/horizons}
MATCH=matched_stuck12/matched_stations.csv
PREP=sc2_fixed_test/prepared
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

jobs_list() {
  for h in $HORIZONS; do
    W=sc2_fixed_test/windowed_h$h; C=sc2_fixed_test/centralized_ownweather_h$h; D=$ROOT/h$h
    for s in $SEEDS; do
      for mu in 0 0.01 0.1 1.0; do      # FedAvg (mu 0) and FedProx: h16 b32 lr 0.01 dropout 0.3
        o=$D/fl${FLTAG}_s${s}_mu$mu
        [ -f "$o/per_location_fedavg_summary.csv" ] || echo "mkdir -p $o && $PY -u train_fedavg_per_location.py --windowed_dir $W --matched_csv $MATCH --rounds 50 --local_epochs 2 --batch_size 32 --hidden_dim 16 --dropout 0.3 --lr $FL_LR --optimizer adam --mu $mu --seed $s --round_log --save_weights --outdir $o > $o.log 2>&1"
      done
      [ -n "$ONLY_FL" ] && continue
      for cfg in "bma 8 0.001" "openaq 16 0.01"; do      # Local: same configurations as the 1 h runs
        set -- $cfg; o=$D/local_s${s}_$1
        [ -f "$o/$1_local_per_district_mae.csv" ] || echo "mkdir -p $o && $PY -u train_local.py --windowed_dir $W --org $1 --prepared_dir $PREP --epochs 100 --batch_size 32 --hidden_dim $2 --dropout 0.3 --lr $3 --optimizer adam --seed $s --save_models --per_epoch_log --save_weights --outdir $o > $o.log 2>&1"
      done
      [ -n "$NO_CENTRAL" ] && continue
      for cfg in "bma 8" "openaq 16"; do                 # Centralized: lr 0.001 dropout 0.3
        set -- $cfg; o=$D/central_s${s}_$1
        [ -f "$o/$1_local_per_district_mae.csv" ] || echo "mkdir -p $o && $PY -u train_local.py --windowed_dir $C --org $1 --prepared_dir $PREP --epochs 100 --batch_size 32 --hidden_dim $2 --dropout 0.3 --lr 0.001 --optimizer adam --seed $s --save_models --per_epoch_log --save_weights --outdir $o > $o.log 2>&1"
      done
    done
  done
}

if [ -n "$DRY" ]; then jobs_list; exit 0; fi
mkdir -p "$ROOT"
echo "$(jobs_list | wc -l) runs, $PAR at a time; logs in $ROOT"
jobs_list | tr '\n' '\0' | xargs -0 -n 1 -P "$PAR" sh -c   # not -I: macOS limits its replacement to 255 bytes
echo "finished: $(date)"
