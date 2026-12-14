#!/bin/bash
# Waits until the 4 SC2 6 h FedProx mu 0.1 runs have finished, then resumes the paused remaining 6 h runs (SIGCONT).
D=sc2_fixed_test/horizons/h6_weights
until [ "$(ls $D/fl_s{7,42,123,2024}_mu0.1/per_location_fedavg_summary.csv 2>/dev/null | wc -l | tr -d ' ')" = 4 ]; do sleep 60; done
echo "$(date): mu 0.1 runs done -> resuming the remaining 6 h runs"
pkill -CONT -f "xargs -0 -n 1 -P 4 sh -c"
pkill -CONT -f -- "--mu (0|0\.01|1\.0) --seed"
pkill -CONT -f "train_local.py --windowed_dir sc2_fixed_test/windowed_h6"
