#!/usr/bin/env bash
# final_fav.sh -- everything FakeAVCeleb still needs so that EVERY paper table uses the final 3-s protocol.
#   BLOCKS (default all):
#     E  eval-only, light GPU (safe to run next to pgf.sh):
#          robustness of gt_c3 / moe_c3 (alignment jitter, AV offset, dropped words, CRF35, 0.5x, SNR 10/5),
#          missing-modality evals for the coalition-label comparison, latency table
#     S  seeds: moe / concat / xattn to 5 seeds, fuse_transformer_c3 x5, gtu_coalfull_c3 to 5 seeds   (13 runs)
#     L  unseen generators under the crop: faceswap, fsgan, rtvc x {gt, moe} x 2 seeds                 (12 runs)
#     X  cross-demographic: train on one ethnicity x gender, test on all (paper's ethnicity table)     (10 runs)
#   E first (next to pgf.sh):  BLOCKS=E PAR=1 bash scripts/final_fav.sh ;  S and L after pgf.sh:  BLOCKS="S L" bash scripts/final_fav.sh
set -uo pipefail
FAV_STORE=${FAV_STORE:-/root/store_fav}; FAV_MANIFEST=${FAV_MANIFEST:-fav_manifest.csv}
RUNS=${RUNS:-runs}; PAR=${PAR:-2}; WORKERS=${WORKERS:-6}; CROP=${CROP:-3}; BLOCKS=${BLOCKS:-"E S L X"}
TRAIN_EXTRA=${TRAIN_EXTRA:-}; EVAL_EXTRA=${EVAL_EXTRA:-}
S_SEEDS=${S_SEEDS-"3 4"}; TF_SEEDS=${TF_SEEDS-"0 1 2 3 4"}; COALFULL_SEEDS=${COALFULL_SEEDS-"2 3 4"}   # baseline seeds (set "" to skip)
L_METHODS=${L_METHODS-"faceswap fsgan rtvc"}; L_SEEDS=${L_SEEDS-"0 1"}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p logs
R="$RUNS/fav"; SPLIT="$R/gt_s0/split.json"; C="c${CROP//./p}"
has() { [[ " $BLOCKS " == *" $1 "* ]]; }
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
ev() {
  local r=$1 tag=$2; shift 2
  [[ -f "$r/best.pt" && ! -f "$r/eval_$tag/metrics.json" ]] || return 0
  python evaluate.py --run "$r" --tag "$tag" "$@" $EVAL_EXTRA > "logs/eval_fav_$(basename $r)_$tag.log" 2>&1 \
    || echo "[FAIL] eval $r $tag"
}
GT="--fusion shapley --nash"; U="--fusion shapley --alloc uniform --nash"
PERT="40,0,0 80,0,0 0,80,0 0,160,0 0,0,0.1 0,0,0.3"

if has S; then
  for s in $S_SEEDS; do
    throttle; run moe_$C         $s &
    throttle; run fuse_concat_$C $s --fusion concat &
    throttle; run fuse_xattn_$C  $s --fusion xattn &
  done
  for s in $TF_SEEDS; do throttle; run fuse_transformer_$C $s --fusion transformer & done
  for s in $COALFULL_SEEDS; do throttle; run gtu_coalfull_$C $s $U --coal_label full & done
fi
if has L; then
  for m in $L_METHODS; do for s in $L_SEEDS; do
    throttle; run lomo_${m}_gt_$C  $s $GT --holdout_method $m &
    throttle; run lomo_${m}_moe_$C $s --holdout_method $m &
  done; done
fi
if has X; then
  for eth in "African" "Asian (East)" "Asian (South)" "Caucasian (American)" "Caucasian (European)"; do for gen in men women; do
    throttle; run "xdemo_$(echo "$eth" | tr -cd 'A-Za-z')_${gen}_$C" 0 $GT --train_groups "$eth|$gen" &
  done; done
fi
wait
if has E; then
  for name in gt moe; do for s in 0 1 2 3 4; do
    r="$R/${name}_${C}_s$s"
    for p in $PERT; do ev "$r" "pert_${p//,/_}" --perturb "$p"; done
    for c in crf35 scale50 snr10 snr5; do
      [[ -f "${FAV_STORE}_$c/.done" ]] && ev "$r" "$c" --store "${FAV_STORE}_$c" || echo "[skip] ${FAV_STORE}_$c not built"
    done
  done; done
  for name in gt moe gt_uniform gt_nonash gtu_coalfull gtu_plain fuse_concat fuse_xattn fuse_transformer; do for s in 0 1 2 3 4; do
    ev "$R/${name}_${C}_s$s" drop_a --drop_modality a
    ev "$R/${name}_${C}_s$s" drop_v --drop_modality v
  done; done
  if [[ ! -f latency_final.md && -f "$R/gt_${C}_s0/best.pt" ]]; then
    runs=(); for n in gt moe fuse_concat fuse_xattn fuse_transformer; do [[ -f "$R/${n}_${C}_s0/best.pt" ]] && runs+=("$R/${n}_${C}_s0"); done
    man=(); [[ -f "$FAV_MANIFEST" ]] && man=(--manifest "$FAV_MANIFEST" --n 20)
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python latency.py --run "${runs[@]}" "${man[@]}" > logs/latency_final.log 2>&1 && cp latency.md latency_final.md \
      || echo "[FAIL] latency (see logs/latency_final.log)"
  fi
fi

# ------------------------------------------------------------------ tables (only rows that exist are printed)
md=results_fav_final.md; rm -f $md
echo "## Table: main comparison, FakeAVCeleb, identity-grouped split, ${CROP}s window" >> $md
python aggregate.py --md $md --table --runs "$R/gt_${C}_s[0-9]*" "$R/moe_${C}_s[0-9]*" "$R/fuse_concat_${C}_s[0-9]*" \
   "$R/fuse_xattn_${C}_s[0-9]*" "$R/fuse_transformer_${C}_s[0-9]*" > /dev/null
echo -e "\n## Table: what the cooperative game contributes (uniform allocation)" >> $md
python aggregate.py --md $md --table --runs "$R/gt_uniform_${C}_s[0-9]*" "$R/gtu_coalfull_${C}_s[0-9]*" "$R/gtu_nonash_${C}_s[0-9]*" \
   "$R/gtu_nocoal_${C}_s[0-9]*" "$R/gtu_plain_${C}_s[0-9]*" > /dev/null
echo -e "\n## Table: GT design choices (allocation, bargaining, sync, entropy, pruning)" >> $md
python aggregate.py --md $md --table --runs "$R/gt_${C}_s[0-9]*" "$R/gt_uniform_${C}_s[0-9]*" "$R/gt_nonash_${C}_s[0-9]*" \
   "$R/gt_nosync_${C}_s[0-9]*" "$R/gt_noentropy_${C}_s[0-9]*" "$R/gt_noAsent_${C}_s[0-9]*" > /dev/null
echo -e "\n## Table: scales and modalities" >> $md
python aggregate.py --md $md --table --runs "$R/gt_${C}_s[0-9]*" "$R/gt_scale0_${C}_s[0-9]*" "$R/gt_scale1_${C}_s[0-9]*" \
   "$R/gt_scale2_${C}_s[0-9]*" "$R/gt_scales01_${C}_s[0-9]*" "$R/gt_modv_${C}_s[0-9]*" "$R/gt_moda_${C}_s[0-9]*" > /dev/null
echo -e "\n## Table: robustness (gt vs moe, ${CROP}s)" >> $md
for name in gt moe; do for t in $(for p in $PERT; do echo "pert_${p//,/_}"; done) crf35 scale50 snr10 snr5; do
  python aggregate.py --md $md --runs "$R/${name}_${C}_s[0-9]*" --eval $t --name "$name / $t" > /dev/null
done; done
echo -e "\n## Table: missing modality at test time (4-class ceiling with one modality = 50%)" >> $md
for name in gt moe gt_uniform gt_nonash gtu_coalfull gtu_plain fuse_concat fuse_xattn fuse_transformer; do for t in drop_a drop_v; do
  python aggregate.py --md $md --runs "$R/${name}_${C}_s[0-9]*" --eval $t --name "$name / $t" > /dev/null
done; done
python tools/missing_rescore.py "$R" gt_$C moe_$C gt_uniform_$C gt_nonash_$C gtu_coalfull_$C gtu_plain_$C fuse_concat_$C fuse_xattn_$C fuse_transformer_$C >> $md 2>/dev/null || true
python tools/holdout_table.py "$R" >> $md 2>/dev/null || true
python tools/xdemo_matrix.py "$R" "$C" >> $md 2>/dev/null || true
[[ -f latency_final.md ]] && { echo -e "\n## Table: cost" >> $md; cat latency_final.md >> $md; }
echo "done -> $md"
