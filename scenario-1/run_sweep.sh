#!/usr/bin/env bash
#
# Full FedAvg / local sweep over optimizer x learning-rate x dropout x seed.
# 2 opt * 3 lr * 3 dropout * 4 seeds = 72 combos.
# Each combo runs 2 local jobs (bma, openaq) + 4 FedAvg jobs (mu in 0,0.01,0.1,1.0)
# => 432 training runs total. Expect many hours on CPU.

set -uo pipefail   # -u: error on unset vars.  (no -e: one failed run should not abort the whole sweep)

for OPT in sgd adam; do
  # Each entry: "<lr value> <lr tag used in the output dir name>"
  for CFG in "0.001 lr0001" "0.01 lr0.01" "0.1 lr0.1"; do
    read -r LR LRTAG <<< "$CFG"

    # Each entry: "<dropout value> <dropout tag>"
    for CFG2 in "0.1 d01" "0.2 d02" "0.3 d03"; do
      read -r DR DRTAG <<< "$CFG2"

      for s in 7 42 123 2024; do

        # ---- Local (single-org) baselines ----
        for org in bma openaq; do
          python train_local_cityavg.py \
            --windowed_dir ./windowed_cityavg \
            --org "$org" \
            --epochs 100 \
            --lr "$LR" \
            --hidden_dim 8 \
            --batch_size 8 \
            --dropout "$DR" \
            --optimizer "$OPT" \
            --seed "$s" \
            --outdir "./final_local_e100_s${s}_h8_b8_${DRTAG}_${OPT}_${LRTAG}"
        done

        # ---- Federated (FedAvg / FedProx via mu) ----
        for mu in 0 0.01 0.1 1.0; do
          python train_fedavg_cityavg.py \
            --windowed_dir ./windowed_cityavg \
            --rounds 50 \
            --local_epochs 2 \
            --lr "$LR" \
            --hidden_dim 8 \
            --batch_size 8 \
            --dropout "$DR" \
            --optimizer "$OPT" \
            --mu "$mu" \
            --seed "$s" \
            --outdir "./final_fl_r50le2_s${s}_h8_b8_${DRTAG}_${OPT}_${LRTAG}_mu${mu}"
        done

      done
    done
  done
done
