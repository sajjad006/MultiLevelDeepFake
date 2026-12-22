#!/usr/bin/env bash
# followup_fav.sh -- what does the cooperative game actually contribute? Run AFTER run_all.sh has printed "done".
#
#   bash scripts/followup_fav.sh               # 2x2 control at uniform allocation: {coalition training} x {Nash bargaining}
#   (SYNC=1 default) + gt_nosync / gt_noentropy, 3 seeds each
#   PROMOTE=1 bash scripts/followup_fav.sh     # + full protocol for gt_uniform (5 seeds, robustness, missing modality, LOMO)
#                                      #   -- only if VALIDATION prefers it (tools/val_compare.py)
# Resumable, same conventions as run_all.sh. Tables -> results_fav_followup.md
set -uo pipefail
FAV_STORE=${FAV_STORE:-/workspace/store_fav}
RUNS=${RUNS:-runs}; PAR=${PAR:-2}; WORKERS=${WORKERS:-6}; SEEDS=${SEEDS:-5}; ABL_SEEDS=${ABL_SEEDS:-3}
TRAIN_EXTRA=${TRAIN_EXTRA:-}; EVAL_EXTRA=${EVAL_EXTRA:-}; PROMOTE=${PROMOTE:-0}; SYNC=${SYNC:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p logs
ds=fav; R="$RUNS/$ds"; SPLIT="$R/gt_s0/split.json"
[[ -f $SPLIT ]] || { echo "missing $SPLIT -- run run_all.sh first"; exit 1; }
seq_s() { seq 0 $(( $1 - 1 )); }
throttle() { while (( $(jobs -rp | wc -l) >= PAR )); do sleep 15; done; }
run() {  # run <name> <seed> [train args...]
  local name=$1 seed=$2; shift 2
  local out="$R/${name}_s${seed}" lock="$R/${name}_s${seed}/.running"
  [[ -f "$out/test_metrics.json" ]] && return
  [[ -f $lock ]] && kill -0 "$(cat "$lock")" 2>/dev/null && { echo "[busy] $out"; return; }
  mkdir -p "$out"; echo $BASHPID > "$lock"; echo "[run] $out $*"
  python train.py --store "$FAV_STORE" --workers $WORKERS --out "$out" --seed "$seed" --select macro_f1 \
         --split_file "$SPLIT" "$@" $TRAIN_EXTRA > "logs/${ds}_${name}_s${seed}.log" 2>&1 \
    || echo "[FAIL] $out (see logs/${ds}_${name}_s${seed}.log)"
  rm -f "$lock"
}
ev() {
  local r=$1 tag=$2; shift 2
  [[ -f "$r/best.pt" && ! -f "$r/eval_$tag/metrics.json" ]] || return 0
  python evaluate.py --run "$r" --tag "$tag" "$@" $EVAL_EXTRA > "logs/eval_${ds}_$(basename $r)_$tag.log" 2>&1 \
    || echo "[FAIL] eval $r $tag"
}

U="--fusion shapley --alloc uniform"
# ---- 2x2 at uniform allocation (gt_uniform = coalition ON, Nash ON already exists)
for s in $(seq_s $ABL_SEEDS); do
  throttle; run gtu_nocoal $s $U --nash --lambda_coal 0 &                 # coalition OFF, Nash ON (V-only/A-only aux kept)
  throttle; run gtu_nonash $s $U &                                        # coalition ON,  Nash OFF
  throttle; run gtu_plain  $s $U --lambda_coal 0 --lambda_uni 0 &         # coalition OFF, Nash OFF: mean-of-tokens
done
# ---- does synchronization matter at all? (learned s_k means barely differ between classes)
if (( SYNC )); then
  for s in $(seq_s $ABL_SEEDS); do
    throttle; run gt_nosync    $s --fusion shapley --nash --no_sync &
    throttle; run gt_noentropy $s --fusion shapley --nash --no_entropy &
  done
fi
if (( PROMOTE )); then
  for s in $(seq $ABL_SEEDS $(( SEEDS - 1 ))); do throttle; run gt_uniform $s $U --nash & done
  for m in faceswap fsgan wav2lip rtvc; do for s in $(seq_s $ABL_SEEDS); do
    throttle; run lomo_${m}_gtu $s $U --nash --holdout_method $m &
  done; done
fi
wait
if (( PROMOTE )); then
  for s in $(seq_s $SEEDS); do
    r="$R/gt_uniform_s$s"
    for p in 40,0,0 80,0,0 0,80,0 0,160,0 0,0,0.1 0,0,0.3; do ev "$r" "pert_${p//,/_}" --perturb "$p"; done
    for c in crf35 scale50 snr10 snr5; do
      [[ -f "${FAV_STORE}_$c/.done" ]] && ev "$r" "$c" --store "${FAV_STORE}_$c" || echo "[skip] $c store not built"
    done
    ev "$r" drop_a --drop_modality a
    ev "$r" drop_v --drop_modality v
  done
fi

# ---- tables
md=results_fav_followup.md; rm -f $md
echo "## 2x2 control at uniform allocation: coalition training x Nash bargaining (fav)" >> $md
python aggregate.py --md $md --table --runs "$R/gt_uniform_s[0-9]*" "$R/gtu_nocoal_s[0-9]*" "$R/gtu_nonash_s[0-9]*" \
   "$R/gtu_plain_s[0-9]*" "$R/gt_s[0-9]*" "$R/moe_s[0-9]*" "$R/fuse_concat_s[0-9]*" > /dev/null
echo -e "\n## synchronization ablation (fav)" >> $md
python aggregate.py --md $md --table --runs "$R/gt_s[0-9]*" "$R/gt_nosync_s[0-9]*" "$R/gt_noentropy_s[0-9]*" > /dev/null
echo -e "\n## unseen generators (fav; overall test metrics -- unseen-vs-real AUC is in holdout{})" >> $md
LO=(); for d in $(ls -d $R/lomo_*_s0 2>/dev/null); do LO+=("${d%_s0}_s[0-9]*"); done
(( ${#LO[@]} )) && python aggregate.py --md $md --table --runs "${LO[@]}" > /dev/null
if (( PROMOTE )); then
  echo -e "\n## robustness: gt_uniform (fav)" >> $md
  for t in $(ls -d $R/gt_uniform_s0/eval_* 2>/dev/null | xargs -n1 basename | sed 's/eval_//'); do
    python aggregate.py --md $md --runs "$R/gt_uniform_s[0-9]*" --eval $t --name "gt_uniform / $t" > /dev/null
  done
fi
python tools/val_compare.py "$R" gt_uniform gtu_nocoal gtu_nonash gtu_plain gt gt_softmax gt_conf gt_nonash moe fuse_concat \
   > results_fav_valcompare.txt 2>&1
python tools/holdout_table.py "$R" >> $md 2>/dev/null || true
echo "done -> $md, results_fav_valcompare.txt"
