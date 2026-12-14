#!/bin/bash
# SC1 with a small Transformer encoder (width 32, 4 heads, 1 layer, ff 64) instead of the LSTM, everything else as the thesis SC1 runs: h32 b32 lr 0.001 dropout 0.1 Adam,
# Local 100 epochs, FedAvg (mu = 0) 50 rounds x 2 local epochs, Centralized (cross-source) 100 epochs,
# horizons 1 / 6 / 24 h, seeds 7 42 123 2024, fixed test windows (sc1_fixed_test/). Per-epoch/round logs + .pt per epoch/round.
#     cd scenario-1 && bash run_sc1_transformer.sh 2>&1 | tee runs_transformer/run_sc1_transformer_console.log
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
OUT=$PROJ/scenario-1/runs_transformer
COMMON="--hidden_dim 32 --batch_size 32 --lr 0.001 --dropout 0.1 --optimizer adam --cell transformer --save_epoch_pt"
one() {
  KIND=$1; H=$2; S=$3
  [ "$H" = 1 ] && SUF="" || SUF="_h$H"
  W=$PROJ/sc1_fixed_test/windowed_cityavg$SUF; WC=$PROJ/sc1_fixed_test/windowed_cityavg_cross$SUF
  O=$OUT/h$H/$KIND/s$S; mkdir -p $O; LOG=$O/train.log
  echo "start $(date '+%Y-%m-%d %H:%M:%S')" > $LOG
  cd $PROJ/scenario-1
  case $KIND in
    local)   for ORG in bma openaq; do
               CMD="python3 -u train_local_cityavg.py --windowed_dir $W --org $ORG --epochs 100 --seed $S $COMMON --outdir $O"
               echo "command: $CMD" >> $LOG; OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $CMD >> $LOG 2>&1 || break
             done ;;
    fedavg)  CMD="python3 -u train_fedavg_cityavg.py --windowed_dir $W --rounds 50 --local_epochs 2 --mu 0 --seed $S $COMMON --outdir $O"
             echo "command: $CMD" >> $LOG; OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $CMD >> $LOG 2>&1 ;;
    central) CMD="python3 -u train_centralized_cityavg.py --windowed_dir $WC --epochs 100 --seed $S $COMMON --outdir $O"
             echo "command: $CMD" >> $LOG; OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $CMD >> $LOG 2>&1 ;;
  esac
  rc=$?; echo "end $(date '+%Y-%m-%d %H:%M:%S') rc=$rc" >> $LOG
  echo "$(date '+%H:%M:%S') $KIND h$H s$S $([ $rc -eq 0 ] && echo done || echo FAILED)"
}
export -f one; export OUT PROJ COMMON
mkdir -p $OUT
for K in fedavg local central; do for H in 1 6 24; do for S in 7 42 123 2024; do echo "$K $H $S"; done; done; done \
  | xargs -P 6 -L 1 bash -c 'one $0 $1 $2'
echo "ALL FINISHED $(date '+%H:%M:%S')"
