#!/usr/bin/env bash
# control_fav.sh -- length-controlled protocol for FakeAVCeleb: every clip is cut to one fixed CROP-second window
# inside the span where both audio and video exist, so clip duration / A-V length mismatch / slot counts carry no
# label information (metadata alone reach ~75% 4-class bal. acc on the uncontrolled data: tools/shortcut_check.py).
#
#   CROP=3 bash scripts/control_fav.sh          # 3 s keeps 97% of test clips; residual leak 34.5% (chance 25%)
#   ABL=1 (default) also runs the 2x2 {coalition training x Nash} and the sync ablations under the same protocol
# Same split as everything else (runs/fav/gt_s0/split.json); clips shorter than CROP are excluded and counted.
# Resumable. Tables -> results_fav_control.md
set -uo pipefail
FAV_STORE=${FAV_STORE:-/workspace/store_fav}
RUNS=${RUNS:-runs}; PAR=${PAR:-2}; WORKERS=${WORKERS:-6}; SEEDS=${SEEDS:-3}; CROP=${CROP:-3}; ABL=${ABL:-1}
TRAIN_EXTRA=${TRAIN_EXTRA:-}; EVAL_EXTRA=${EVAL_EXTRA:-}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p logs
ds=fav; R="$RUNS/$ds"; SPLIT="$R/gt_s0/split.json"; C="c${CROP//./p}${SUFFIX:-}"       # SUFFIX=a + TRAIN_EXTRA="--xlsr_name xlsr_canon": canonical-audio runs
[[ -f $SPLIT ]] || { echo "missing $SPLIT"; exit 1; }
seq_s() { seq 0 $(( $1 - 1 )); }
throttle() { while (( $(jobs -rp | wc -l) >= PAR )); do sleep 15; done; }
run() {
  local name=$1 seed=$2; shift 2
  local out="$R/${name}_s${seed}" lock="$R/${name}_s${seed}/.running"
  [[ -f "$out/test_metrics.json" ]] && return
  [[ -f $lock ]] && kill -0 "$(cat "$lock")" 2>/dev/null && { echo "[busy] $out"; return; }
  mkdir -p "$out"; echo $BASHPID > "$lock"; echo "[run] $out $*"
  python train.py --store "$FAV_STORE" --workers $WORKERS --out "$out" --seed "$seed" --select macro_f1 \
         --split_file "$SPLIT" --crop_sec "$CROP" "$@" $TRAIN_EXTRA > "logs/${ds}_${name}_s${seed}.log" 2>&1 \
    || echo "[FAIL] $out (see logs/${ds}_${name}_s${seed}.log)"
  rm -f "$lock"
}
ev() {
  local r=$1 tag=$2; shift 2
  [[ -f "$r/best.pt" && ! -f "$r/eval_$tag/metrics.json" ]] || return 0
  python evaluate.py --run "$r" --tag "$tag" "$@" $EVAL_EXTRA > "logs/eval_${ds}_$(basename $r)_$tag.log" 2>&1 \
    || echo "[FAIL] eval $r $tag"
}
GT="--fusion shapley --nash"
for s in $(seq_s $SEEDS); do
  throttle; run gt_$C          $s $GT &
  throttle; run moe_$C         $s &
  throttle; run fuse_concat_$C $s --fusion concat &
  throttle; run fuse_xattn_$C  $s --fusion xattn &
  throttle; run gt_uniform_$C  $s $GT --alloc uniform &
  throttle; run gt_nonash_$C   $s --fusion shapley &
done
if (( ABL )); then
  U="--fusion shapley --alloc uniform"
  for s in $(seq_s $SEEDS); do
    throttle; run gtu_nocoal_$C   $s $U --nash --lambda_coal 0 &
    throttle; run gtu_nonash_$C   $s $U &
    throttle; run gtu_plain_$C    $s $U --lambda_coal 0 --lambda_uni 0 &
    throttle; run gt_nosync_$C    $s $GT --no_sync &
    throttle; run gt_noentropy_$C $s $GT --no_entropy &
  done
fi
wait
for name in gt moe; do for s in $(seq_s $SEEDS); do        # missing-modality ceiling test: should now sit near 50%
  ev "$R/${name}_${C}_s$s" drop_a --drop_modality a
  ev "$R/${name}_${C}_s$s" drop_v --drop_modality v
done; done

md=results_fav_control.md; rm -f $md
echo "## length-controlled protocol (fav, ${CROP}s window)" >> $md
python aggregate.py --md $md --table --runs "$R/gt_${C}_s[0-9]*" "$R/moe_${C}_s[0-9]*" "$R/fuse_concat_${C}_s[0-9]*" \
   "$R/fuse_xattn_${C}_s[0-9]*" "$R/gt_uniform_${C}_s[0-9]*" "$R/gt_nonash_${C}_s[0-9]*" > /dev/null
if (( ABL )); then
  echo -e "\n## 2x2 at uniform allocation + sync ablation (fav, ${CROP}s window)" >> $md
  python aggregate.py --md $md --table --runs "$R/gt_uniform_${C}_s[0-9]*" "$R/gtu_nocoal_${C}_s[0-9]*" "$R/gtu_nonash_${C}_s[0-9]*" \
     "$R/gtu_plain_${C}_s[0-9]*" "$R/gt_${C}_s[0-9]*" "$R/gt_nosync_${C}_s[0-9]*" "$R/gt_noentropy_${C}_s[0-9]*" > /dev/null
fi
echo "" >> $md
for name in gt moe; do for t in drop_a drop_v; do
  python aggregate.py --md $md --runs "$R/${name}_${C}_s[0-9]*" --eval $t --name "$name / $t (${CROP}s)" > /dev/null
done; done
echo "done -> $md"
