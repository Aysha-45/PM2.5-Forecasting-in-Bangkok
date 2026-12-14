#!/bin/bash
# SC2 6 h rerun WITH saved weights: the remaining FL settings (FedAvg mu 0, FedProx mu 0.01 / 1.0) and Local BMA / OpenAQ,
# same configurations as run_sc2_horizons.sh (FL h16 b32 lr 0.01 dr 0.3, 50 rounds x 2; Local BMA h8 lr 0.001 dr 0.3,
# Local OpenAQ h16 lr 0.01 dr 0.3, 100 epochs), seeds 7 42 123 2024. FedProx mu 0.1 runs separately (run_sc2_h6_weights.sh).
# PAR runs at a time (default 4, next to the 4 mu 0.1 runs = 8 cores). Per-round / per-epoch logs + weights saved.
# Finished runs are skipped. Output: sc2_fixed_test/horizons/h6_weights/ (original h6/ untouched).
#     cd scenario-2 && caffeinate -dims bash run_sc2_h6_weights_rest.sh >> sc2_fixed_test/horizons/run_h6_weights_rest.log 2>&1
PY=/opt/miniconda3/bin/python3
PAR=${PAR:-4}
D=sc2_fixed_test/horizons/h6_weights; W=sc2_fixed_test/windowed_h6
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p $D
jobs_list() {
  for s in 7 42 123 2024; do
    for mu in 0 0.01 1.0; do
      o=$D/fl_s${s}_mu$mu
      [ -f "$o/per_location_fedavg_summary.csv" ] || echo "mkdir -p $o && $PY -u train_fedavg_per_location.py --windowed_dir $W --matched_csv matched_stuck12/matched_stations.csv --rounds 50 --local_epochs 2 --batch_size 32 --hidden_dim 16 --dropout 0.3 --lr 0.01 --optimizer adam --mu $mu --seed $s --round_log --save_weights --outdir $o > $o.log 2>&1"
    done
    for cfg in "bma 8 0.001" "openaq 16 0.01"; do
      set -- $cfg; o=$D/local_s${s}_$1
      [ -f "$o/$1_local_per_district_mae.csv" ] || echo "mkdir -p $o && $PY -u train_local.py --windowed_dir $W --org $1 --prepared_dir sc2_fixed_test/prepared --epochs 100 --batch_size 32 --hidden_dim $2 --dropout 0.3 --lr $3 --optimizer adam --seed $s --save_models --per_epoch_log --save_weights --outdir $o > $o.log 2>&1"
    done
  done
}
echo "=== start $(date): $(jobs_list | wc -l | tr -d ' ') runs, $PAR at a time ==="
jobs_list | tr '\n' '\0' | xargs -0 -n 1 -P "$PAR" sh -c
echo "=== finished $(date) ==="
