#!/bin/bash
# SC2 6 h FedProx mu = 0.1 rerun WITH saved weights (the original 6 h runs saved no weights), for the observed-vs-forecast
# figure. Same configuration as run_sc2_horizons.sh: h16 b32 lr 0.01 dropout 0.3 adam, 50 rounds x 2 local epochs,
# windows sc2_fixed_test/windowed_h6, 4 seeds in parallel. Per-round logs + weights saved; the original
# sc2_fixed_test/horizons/h6/ is not touched.
#     cd scenario-2 && caffeinate -dims bash run_sc2_h6_weights.sh >> sc2_fixed_test/horizons/run_h6_weights.log 2>&1
PY=/opt/miniconda3/bin/python3
D=sc2_fixed_test/horizons/h6_weights
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p $D
echo "=== start $(date) ==="
for s in 7 42 123 2024; do
  o=$D/fl_s${s}_mu0.1
  [ -f "$o/per_location_fedavg_summary.csv" ] && { echo "skip $o (done)"; continue; }
  mkdir -p $o
  $PY -u train_fedavg_per_location.py --windowed_dir sc2_fixed_test/windowed_h6 --matched_csv matched_stuck12/matched_stations.csv \
      --rounds 50 --local_epochs 2 --batch_size 32 --hidden_dim 16 --dropout 0.3 --lr 0.01 --optimizer adam \
      --mu 0.1 --seed $s --round_log --save_weights --outdir $o > $o.log 2>&1 &
  echo "started seed $s -> $o.log"
done
wait
echo "=== finished $(date) ==="
