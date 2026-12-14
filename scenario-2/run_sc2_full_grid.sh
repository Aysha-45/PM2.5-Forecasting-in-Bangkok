#!/usr/bin/env bash
# Scenario-2 grid search, two sizes:
#   GRID=24 (default): hidden {16,32}   x batch {16,32}   x lr {0.001,0.01}     x dropout {0.1,0.2,0.3}
#   GRID=81          : hidden {8,16,32} x batch {8,16,32} x lr {0.001,0.01,0.1} x dropout {0.1,0.2,0.3}
#                      (the same grid as Scenario 1)
#
# The 9 combos already done are skipped:
#   h16b32 lr0.01  dr{0.1,0.2,0.3} | h16b32 lr0.001 dr{0.1,0.2,0.3}
#   h16b16 lr0.001 dr0.1           | h32b32 lr0.001 dr{0.1,0.3}
# so GRID=24 runs 15 combos and GRID=81 runs 72.
#
# Run order (stop at any point and the most useful combos are done first):
#   1. hidden {16,32} x batch {16,32}, lr 0.001          (= the 24-grid, lr 0.001)
#   2. hidden {16,32} x batch {16,32}, lr 0.01           (= the 24-grid, lr 0.01)
#   3. GRID=81 only: hidden 8 / batch 8 cells, lr 0.001 and 0.01
#   4. GRID=81 only: every cell at lr 0.1
#
# Each combo = 4 seeds x (local bma + local openaq + FL mu 0/0.01/0.1/1.0) = 24 runs,
# via run_sc2_sweep.sh, which skips any run that already has its summary file.
#
# Usage (inside scenario-2/):
#   DRY=1 ./run_sc2_full_grid.sh                 # preview the 24-grid, run nothing
#   WORKERS=16 ./run_sc2_full_grid.sh            # run the 24-grid (15 combos)
#   GRID=81 WORKERS=16 ./run_sc2_full_grid.sh    # run the 81-grid (72 combos)
#   LRS="0.001" WORKERS=16 ./run_sc2_full_grid.sh  # only combos with lr 0.001
set -uo pipefail
cd "$(dirname "$0")"

GRID="${GRID:-24}"
LRS="${LRS:-}"                   # optional filter, e.g. "0.001" or "0.001 0.01"
WORKERS="${WORKERS:-16}"
DRY="${DRY:-0}"
MUS="${MUS-0 0.01 0.1 1.0}"
SWEEP="${SWEEP:-./run_sc2_sweep.sh}"

# hidden batch lr dropout
DONE="16 32 0.01 0.1
16 32 0.01 0.2
16 32 0.01 0.3
16 32 0.001 0.1
16 32 0.001 0.2
16 32 0.001 0.3
16 16 0.001 0.1
32 32 0.001 0.1
32 32 0.001 0.3"

CORE="16x32 32x32 16x16 32x16"          # hidden x batch
EXTRA="8x32 8x16 16x8 32x8 8x8"

emit() {  # $1 = lrs, $2 = hidden x batch cells
  local lr hb dr
  for lr in $1; do for hb in $2; do for dr in 0.1 0.2 0.3; do
    echo "${hb%x*} ${hb#*x} $lr $dr"
  done; done; done
}

case "$GRID" in
  24) ALL=$(emit "0.001" "$CORE"; emit "0.01" "$CORE") ;;
  81) ALL=$(emit "0.001" "$CORE"; emit "0.01" "$CORE"
            emit "0.001 0.01" "$EXTRA"; emit "0.1" "$CORE $EXTRA") ;;
  *) echo "GRID must be 24 or 81 (got '$GRID')"; exit 1 ;;
esac

COMBOS=""
while read -r H B LR DR; do
  grep -qxF "$H $B $LR $DR" <<< "$DONE" && continue
  if [ -n "$LRS" ] && ! tr ' ' '\n' <<< "$LRS" | grep -qxF -- "$LR"; then continue; fi
  COMBOS+="$H $B $LR $DR"$'\n'
done <<< "$ALL"
COMBOS="${COMBOS%$'\n'}"
[ -z "$COMBOS" ] && { echo "nothing to run"; exit 0; }

n=$(printf '%s\n' "$COMBOS" | wc -l | tr -d ' ')
echo "SC2 grid=$GRID: $n combo(s) to run ($((n * 24)) runs), lrs='${LRS:-all}', mus='$MUS', workers=$WORKERS, dry=$DRY"
i=0
while read -r H B LR DR; do
  i=$((i + 1))
  echo
  echo "=== [$i/$n] h${H} b${B} lr${LR} dropout${DR}  -> ./h${H}b${B}  ($(date '+%F %H:%M:%S'))"
  HIDDEN="$H" BATCH="$B" LR="$LR" DROPOUT="$DR" MUS="$MUS" OUTROOT="./config_runs/h${H}b${B}" \
    WORKERS="$WORKERS" SAVE_WEIGHTS=0 DRY="$DRY" "$SWEEP" < /dev/null
done <<< "$COMBOS"
echo
echo "SC2 grid=$GRID finished $(date '+%F %H:%M:%S')"
