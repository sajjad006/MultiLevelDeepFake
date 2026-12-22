#!/usr/bin/env bash
# control_fav3.sh -- "isn't coalition training just modality dropout?" (FakeAVCeleb, 3-s crop, uniform allocation + Nash)
#   gtu_coalk1  : supervise ONE random coalition per clip (structured scale/modality dropout, identifiable labels)
#   gtu_coalfull: supervise all coalitions with the FULL 4-class label (= dropout without identifiable targets)
#   gt_noAsent  : Shapley-guided pruning -- drop A_sent, the only player with negative credit on VALIDATION
#   compare with gt_uniform_c3 (exhaustive + identifiable), gtu_nocoal_c3, gtu_plain_c3 (control_fav.sh)
set -uo pipefail
FAV_STORE=${FAV_STORE:-/root/store_fav}; RUNS=${RUNS:-runs}; PAR=${PAR:-2}; WORKERS=${WORKERS:-6}; SEEDS=${SEEDS:-2}; CROP=${CROP:-3}
VARIANTS=${VARIANTS:-"noAsent coalfull coalk1"}     # priority order; drop coalk1 first if GPU is short
TRAIN_EXTRA=${TRAIN_EXTRA:-}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p logs
R="$RUNS/fav"; SPLIT="$R/gt_s0/split.json"; C="c${CROP//./p}"
seq_s() { seq 0 $(( $1 - 1 )); }
throttle() { while (( $(jobs -rp | wc -l) >= PAR )); do sleep 15; done; }
run() {
  local name=$1 seed=$2; shift 2
  local out="$R/${name}_s${seed}" lock="$R/${name}_s${seed}/.running"
  [[ -f "$out/test_metrics.json" ]] && return
  [[ -f $lock ]] && kill -0 "$(cat "$lock")" 2>/dev/null && { echo "[busy] $out"; return; }
  mkdir -p "$out"; echo $BASHPID > "$lock"; echo "[run] $out $*"
  python train.py --store "$FAV_STORE" --workers $WORKERS --out "$out" --seed "$seed" --select macro_f1 \
         --split_file "$SPLIT" --crop_sec "$CROP" "$@" $TRAIN_EXTRA > "logs/fav_${name}_s${seed}.log" 2>&1 \
    || echo "[FAIL] $out (see logs/fav_${name}_s${seed}.log)"
  rm -f "$lock"
}
U="--fusion shapley --alloc uniform --nash"
has() { [[ " $VARIANTS " == *" $1 "* ]]; }
for s in $(seq_s $SEEDS); do
  has noAsent  && { throttle; run gt_noAsent_$C   $s --fusion shapley --nash --drop_players A_sent & }  # negative val credit
  has coalfull && { throttle; run gtu_coalfull_$C $s $U --coal_label full & }
  has coalk1   && { throttle; run gtu_coalk1_$C   $s $U --coal_k 1 & }
done
wait
md=results_fav_control3.md; rm -f $md
echo "## coalition training vs dropout (fav, ${CROP}s, uniform allocation)" >> $md
python aggregate.py --md $md --table --runs "$R/gt_uniform_${C}_s[0-9]*" "$R/gtu_coalk1_${C}_s[0-9]*" \
   "$R/gtu_coalfull_${C}_s[0-9]*" "$R/gtu_nocoal_${C}_s[0-9]*" "$R/gtu_plain_${C}_s[0-9]*" > /dev/null
echo -e "\n## Shapley-guided pruning (fav, ${CROP}s): remove the player with negative validation credit" >> $md
python aggregate.py --md $md --table --runs "$R/gt_${C}_s[0-9]*" "$R/gt_noAsent_${C}_s[0-9]*" "$R/gt_scales01_${C}_s[0-9]*" > /dev/null
echo "done -> $md"
