#!/bin/bash
# Resume of the SC2 centralized 6 h / 24 h runs (run_sc2_horizons.sh, Centralized part).
# Identical commands and configuration (BMA h8, OpenAQ h16, lr 0.001, dropout 0.3, 100 epochs, seeds 7 42 123 2024);
# only the input windows are read from a copy OUTSIDE iCloud ($W), rebuilt with build_windows_centralized.py
# --own_weather from SC2 windows identical to sc2_fixed_test/windowed_h{6,24} (three originals were iCloud-only and
# would not download; every comparable rebuilt file was byte-identical to the original). Finished runs are skipped.
#     cd scenario-2 && HORIZONS="6" W=<copy> PAR=4 nohup caffeinate -i bash run_sc2_central_h6_h24_resume.sh > sc2_fixed_test/horizons/run_central_h6_h24_resume_console.log 2>&1 &
PY=/opt/miniconda3/bin/python3
PAR=${PAR:-4}
W=${W:?set W to the folder holding centralized_ownweather_h6 / _h24}
D=sc2_fixed_test/horizons
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
jobs_list() {
  for h in ${HORIZONS:-6 24}; do
    for s in 7 42 123 2024; do
      for cfg in "bma 8" "openaq 16"; do
        set -- $cfg; o=$D/h$h/central_s${s}_$1
        [ -f "$o/$1_local_per_district_mae.csv" ] || echo "mkdir -p $o && $PY -u train_local.py --windowed_dir $W/centralized_ownweather_h$h --org $1 --prepared_dir sc2_fixed_test/prepared --epochs 100 --batch_size 32 --hidden_dim $2 --dropout 0.3 --lr 0.001 --optimizer adam --seed $s --save_models --per_epoch_log --save_weights --outdir $o > $o.log 2>&1"
      done
    done
  done
}
echo "$(date): $(jobs_list | wc -l | tr -d ' ') runs to do, $PAR at a time"
jobs_list | tr '\n' '\0' | xargs -0 -n 1 -P "$PAR" sh -c
echo "finished: $(date)"
