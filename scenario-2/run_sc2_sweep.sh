#!/usr/bin/env bash
# Scenario-2 sweep. Every setting is overridable from the command line, e.g.
#
#   ROUNDS=35 LOCAL_EPOCHS_TOTAL=70 ./run_sc2_sweep.sh
#   HIDDEN=32 BATCH=32 MUS="0 0.01" ./run_sc2_sweep.sh
#   WORKERS=4 ./run_sc2_sweep.sh            # run 4 jobs at once
#   SEEDS="7 42" DRY=1 ./run_sc2_sweep.sh   # print the commands, run nothing
#
# Defaults are carried over from the Scenario-1 grid search:
#   alpha=0.001  (zero divergence in 216 SC1 runs; 5.6-9.7% at alpha=0.01)
#   p=0.1, adam, h16_b16 (SC1 BMA local optimum), budget matched local<->FL.
set -uo pipefail

# One thread per child process. Without this, every PyTorch job grabs all cores
# and parallel workers fight each other -- slower than running sequentially.
# (SC1's run_parallel.py does the same.)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

PY="${PY:-/opt/miniconda3/bin/python3}"
WINDOWED="${WINDOWED:-./windowed_stuck12}"
MATCHED="${MATCHED:-./matched_stuck12/matched_stations.csv}"
# Labels local output rows with real district names (bangbon, bangkapi, ...)
# instead of district_0, district_1 -- matching how the FL script names them,
# so local and federated results can be joined per district.
PREPARED="${PREPARED:-./prepared_stuck12}"

HIDDEN="${HIDDEN:-16}"
BATCH="${BATCH:-16}"
LR="${LR:-0.001}"
DROPOUT="${DROPOUT:-0.1}"
OPT="${OPT:-adam}"
LAYERS="${LAYERS:-1}"
SEEDS="${SEEDS-7 42 123 2024}"
MUS="${MUS-0 0.01 0.1}"      # MUS="" runs local only
# 1 = --residual: predict the change from the last observed PM2.5 (persistence +
# learned correction). Runs go to *_res folders so they never mix with the others.
RESIDUAL="${RESIDUAL:-0}"
RES_TAG=""; [ "$RESIDUAL" = "1" ] && RES_TAG="_res"

LOCAL_EPOCHS_TOTAL="${LOCAL_EPOCHS_TOTAL:-100}"   # local budget
ROUNDS="${ROUNDS:-50}"                            # FL rounds
LOCAL_EPOCHS="${LOCAL_EPOCHS:-2}"                 # FL local epochs per round
                                                  # ROUNDS x LOCAL_EPOCHS should
                                                  # equal LOCAL_EPOCHS_TOTAL
TAG="${TAG:-h${HIDDEN}b${BATCH}_a${LR}_p${DROPOUT}_${OPT}${RES_TAG}}"
# All results for one architecture live in their own folder, mirroring how
# scenario-1 groups runs under h16_b16/, h32_b32/, etc.
OUTROOT="${OUTROOT:-./config_runs/h${HIDDEN}b${BATCH}${RES_TAG}}"
# Saving: 1 = on, 0 = off.
#   SAVE_WEIGHTS -- every epoch/round checkpoint (~98 MB, ~5000 files per run)
#   SAVE_MODELS  -- final checkpoint per district (local only, 50 files per run)
#   LOGS         -- per-epoch / per-round metric logs
SAVE_WEIGHTS="${SAVE_WEIGHTS:-1}"
SAVE_MODELS="${SAVE_MODELS:-1}"
LOGS="${LOGS:-1}"
WORKERS="${WORKERS:-1}"
DRY="${DRY:-0}"

budget_fl=$(( ROUNDS * LOCAL_EPOCHS ))
if [ "$budget_fl" -ne "$LOCAL_EPOCHS_TOTAL" ]; then
  echo "WARNING: budgets differ -- local ${LOCAL_EPOCHS_TOTAL} epochs vs FL"
  echo "         ${ROUNDS} x ${LOCAL_EPOCHS} = ${budget_fl}. Comparison will be confounded."
fi

L_FLAGS=""; F_FLAGS=""
[ "$LOGS" = "1" ]         && L_FLAGS="$L_FLAGS --per_epoch_log" && F_FLAGS="$F_FLAGS --round_log"
[ "$SAVE_WEIGHTS" = "1" ] && L_FLAGS="$L_FLAGS --save_weights"  && F_FLAGS="$F_FLAGS --save_weights"
[ "$SAVE_MODELS" = "1" ]  && L_FLAGS="$L_FLAGS --save_models"
[ "$RESIDUAL" = "1" ]     && L_FLAGS="$L_FLAGS --residual"      && F_FLAGS="$F_FLAGS --residual"

JOBS=()   # each entry: outdir<TAB>command
add() { JOBS+=("$1"$'\t'"$2"); }

for S in $SEEDS; do
  for ORG in bma openaq; do
    OUT="${OUTROOT}/sc2_local_${TAG}_e${LOCAL_EPOCHS_TOTAL}_s${S}_${ORG}"
    add "$OUT" "$PY train_local.py --windowed_dir $WINDOWED --org $ORG \
--epochs $LOCAL_EPOCHS_TOTAL --batch_size $BATCH --hidden_dim $HIDDEN \
--num_layers $LAYERS --dropout $DROPOUT --lr $LR --optimizer $OPT \
--seed $S --prepared_dir $PREPARED --outdir $OUT $L_FLAGS"
  done
done

for MU in $MUS; do
  for S in $SEEDS; do
    OUT="${OUTROOT}/sc2_fl_${TAG}_r${ROUNDS}le${LOCAL_EPOCHS}_s${S}_mu${MU}"
    add "$OUT" "$PY train_fedavg_per_location.py --windowed_dir $WINDOWED \
--matched_csv $MATCHED --rounds $ROUNDS --local_epochs $LOCAL_EPOCHS \
--batch_size $BATCH --hidden_dim $HIDDEN --num_layers $LAYERS \
--dropout $DROPOUT --lr $LR --optimizer $OPT --seed $S --mu $MU \
--outdir $OUT $F_FLAGS"
  done
done

mkdir -p "$OUTROOT"
echo "outdir : $OUTROOT"
echo "config : h=$HIDDEN b=$BATCH lr=$LR dropout=$DROPOUT opt=$OPT residual=$RESIDUAL"
echo "budget : local ${LOCAL_EPOCHS_TOTAL} epochs | FL ${ROUNDS} rounds x ${LOCAL_EPOCHS} = ${budget_fl}"
echo "seeds  : $SEEDS     mus: $MUS"
echo "saving : weights=$SAVE_WEIGHTS models=$SAVE_MODELS logs=$LOGS"
echo "jobs   : ${#JOBS[@]}   workers: $WORKERS"
echo

run_job() {
  local out cmd
  out="${1%%$'\t'*}"; cmd="${1#*$'\t'}"
  # Finished = EITHER summary file present. Checked separately: `ls a b` fails
  # unless BOTH exist, which previously misread finished local runs as partial.
  if compgen -G "$out"/*per_district_mae.csv >/dev/null 2>&1 \
     || [ -f "$out/per_location_fedavg_summary.csv" ] \
     || [ -f "$out/summary.csv" ]; then
    echo "[skip] $out"; return 0
  fi
  # DRY must never modify anything -- this check comes BEFORE any removal.
  if [ "$DRY" = "1" ]; then
    [ -d "$out" ] && echo "[dry ] would REMOVE partial $out"
    echo "[dry ] $cmd"; return 0
  fi
  if [ -d "$out" ]; then
    echo "[redo] $out  (partial, no summary -- removing)"; rm -rf "$out"
  fi
  echo "[run ] $out  ($(date '+%H:%M:%S'))"
  eval "$cmd" > "${out}.log" 2>&1 \
    && echo "[ok  ] $out  ($(date '+%H:%M:%S'))" \
    || echo "[FAIL] $out -- see ${out}.log"
}

if [ "$WORKERS" -le 1 ]; then
  for j in "${JOBS[@]}"; do run_job "$j"; done
else
  for j in "${JOBS[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$WORKERS" ]; do sleep 5; done
    run_job "$j" &
  done
  wait
fi
echo "DONE $(date '+%F %H:%M:%S')"
