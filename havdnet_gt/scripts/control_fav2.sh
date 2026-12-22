#!/usr/bin/env bash
# control_fav2.sh -- second batch under the same 3-s length-controlled protocol (run after control_fav.sh).
#   A  does synchronization help GENERALISATION? unseen lip-sync generator (wav2lip held out): gt vs gt_nosync vs moe
#   B  multi-scale claim: single-scale and single-modality models
#   C  seeds 3-4 for gt / gt_uniform / gt_nonash (the variance claim needs 5 seeds)
#   bash scripts/control_fav2.sh            (BLOCKS="A B C" by default; e.g. BLOCKS="A" to run one block)
set -uo pipefail
FAV_STORE=${FAV_STORE:-/workspace/store_fav}
RUNS=${RUNS:-runs}; PAR=${PAR:-2}; WORKERS=${WORKERS:-6}; SEEDS=${SEEDS:-3}; CROP=${CROP:-3}; BLOCKS=${BLOCKS:-"A B C"}
TRAIN_EXTRA=${TRAIN_EXTRA:-}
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
GT="--fusion shapley --nash"
has() { [[ " $BLOCKS " == *" $1 "* ]]; }
if has A; then for s in $(seq_s $SEEDS); do
  throttle; run lomo_wav2lip_gt_$C       $s $GT --holdout_method wav2lip &
  throttle; run lomo_wav2lip_gtnosync_$C $s $GT --no_sync --holdout_method wav2lip &
  throttle; run lomo_wav2lip_moe_$C      $s --holdout_method wav2lip &
done; fi
if has B; then for s in $(seq_s $SEEDS); do
  for k in 0 1 2; do throttle; run gt_scale${k}_$C $s $GT --scales $k & done
  throttle; run gt_scales01_$C $s $GT --scales 0,1 &
  for mod in v a; do throttle; run gt_mod${mod}_$C $s --fusion shapley --modality $mod & done   # no Nash: one modality = no bargaining partner; compare with gt_nonash
done; fi
if has C; then for s in 3 4; do
  throttle; run gt_$C         $s $GT &
  throttle; run gt_uniform_$C $s $GT --alloc uniform &
  throttle; run gt_nonash_$C  $s --fusion shapley &
done; fi
wait

md=results_fav_control2.md; rm -f $md
echo "## main GT variants, 5 seeds (fav, ${CROP}s)" >> $md
python aggregate.py --md $md --table --runs "$R/gt_${C}_s[0-9]*" "$R/gt_uniform_${C}_s[0-9]*" "$R/gt_nonash_${C}_s[0-9]*" > /dev/null
echo -e "\n## scale / modality ablation (fav, ${CROP}s; 0=syllable 1=word 2=sentence)" >> $md
python aggregate.py --md $md --table --runs "$R/gt_${C}_s[0-9]*" "$R/gt_scale0_${C}_s[0-9]*" "$R/gt_scale1_${C}_s[0-9]*" \
   "$R/gt_scale2_${C}_s[0-9]*" "$R/gt_scales01_${C}_s[0-9]*" "$R/gt_nonash_${C}_s[0-9]*" "$R/gt_modv_${C}_s[0-9]*" \
   "$R/gt_moda_${C}_s[0-9]*" > /dev/null
python tools/holdout_table.py "$R" >> $md 2>/dev/null || true
echo "done -> $md"
