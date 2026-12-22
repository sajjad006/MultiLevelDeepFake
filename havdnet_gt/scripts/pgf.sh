#!/usr/bin/env bash
# pgf.sh -- PolyGlotFake under the FINAL protocol (source-video + face-merged groups, 3-s crop, binary metrics).
#   STAGES="check"  first: split + shortcut / audio-trace checks (CPU, ~15 min) -> send pgf_checks.txt
#   then:  STAGES="main lomo xlang xdata" bash scripts/pgf.sh
#     main  : gt + 3 baselines x SEEDS (3); sync / coalition / Nash ablations x ABL_SEEDS (2); PRUNE=1 adds gt_noAsent
#     lomo  : unseen lip-sync (videoretalking, wav2lip) + unseen TTS (5)           (gt, moe x LOMO_SEEDS=1)
#     xlang : train on ONE language, test on all 7 -> cross-lingual matrix          (7 runs)
#     xdata : FAV->PGF and PGF->FAV zero-shot (evaluations only) + missing-modality evals
# Prerequisite: tools/pgf_finalize_groups.py has been run on the store. Resumable. Tables -> results_pgf_final.md
set -uo pipefail
PGF_STORE=${PGF_STORE:-/root/store_pgf}; FAV_STORE=${FAV_STORE:-/root/store_fav}
RUNS=${RUNS:-runs}; PAR=${PAR:-2}; WORKERS=${WORKERS:-6}; SEEDS=${SEEDS:-3}; ABL_SEEDS=${ABL_SEEDS:-3}; LOMO_SEEDS=${LOMO_SEEDS:-2}; CROP=${CROP:-3}
LOMO_METHODS=${LOMO_METHODS:-"videoretalking wav2lip xtts bark vallex tacotron microtts"}
STAGES=${STAGES:-"check"}; TRAIN_EXTRA=${TRAIN_EXTRA:-}; EVAL_EXTRA=${EVAL_EXTRA:-}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p logs
R="$RUNS/pgf"; SPLIT="$R/split.json"; C="c${CROP//./p}"; mkdir -p "$R"
has() { [[ " $STAGES " == *" $1 "* ]]; }
seq_s() { seq 0 $(( $1 - 1 )); }
throttle() { while (( $(jobs -rp | wc -l) >= PAR )); do sleep 15; done; }
run() {
  local name=$1 seed=$2; shift 2
  local out="$R/${name}_s${seed}" lock="$R/${name}_s${seed}/.running"
  [[ -f "$out/test_metrics.json" ]] && return
  [[ -f $lock ]] && kill -0 "$(cat "$lock")" 2>/dev/null && { echo "[busy] $out"; return; }
  mkdir -p "$out"; echo $BASHPID > "$lock"; echo "[run] $out $*"
  python train.py --store "$PGF_STORE" --workers $WORKERS --out "$out" --seed "$seed" --select bin_auc --group_by group \
         --split_file "$SPLIT" --crop_sec "$CROP" "$@" $TRAIN_EXTRA > "logs/pgf_${name}_s${seed}.log" 2>&1 \
    || echo "[FAIL] $out (see logs/pgf_${name}_s${seed}.log)"
  rm -f "$lock"
}
ev() {
  local r=$1 tag=$2; shift 2
  [[ -f "$r/best.pt" && ! -f "$r/eval_$tag/metrics.json" ]] || return 0
  python evaluate.py --run "$r" --tag "$tag" "$@" $EVAL_EXTRA > "logs/eval_$(basename $(dirname $r))_$(basename $r)_$tag.log" 2>&1 \
    || echo "[FAIL] eval $r $tag"
}
GT="--fusion shapley --nash"; U="--fusion shapley --alloc uniform"

if has check; then
  [[ -f $SPLIT ]] || python tools/make_split_file.py --store "$PGF_STORE" --group_by group --out "$SPLIT"
  { echo "### split"; python tools/make_split_file.py --store "$PGF_STORE" --group_by group --out /tmp/_pgf_split_check.json
    echo "### metadata shortcut (whole clip)"; python tools/shortcut_check.py --store "$PGF_STORE" --split "$SPLIT"
    echo "### inside the crop window"; python tools/shortcut_check.py --store "$PGF_STORE" --split "$SPLIT" --crop_sec 3,4
    echo "### audio traces, model view, ${CROP}s window"
    python tools/audio_trace_check.py --store "$PGF_STORE" --split "$SPLIT" --per_class 800 --workers 24 --view model --crop_sec "$CROP"
  } 2>&1 | grep -v RuntimeWarning | tee pgf_checks.txt
fi
[[ -f $SPLIT ]] || { echo "run STAGES=check first"; exit 1; }

if has main; then
  for s in $(seq_s $SEEDS); do                                             # headline comparison
    throttle; run gt_$C          $s $GT &
    throttle; run moe_$C         $s &
    throttle; run fuse_concat_$C $s --fusion concat &
    throttle; run fuse_xattn_$C  $s --fusion xattn &
    throttle; run fuse_transformer_$C $s --fusion transformer &
  done
  for s in $(seq_s $ABL_SEEDS); do                                         # the ablations that must replicate
    throttle; run gt_nosync_$C   $s $GT --no_sync &                        # does sync matter for dubbed lip-sync?
    throttle; run gtu_plain_$C   $s $U --lambda_coal 0 --lambda_uni 0 &    # no coalition training
    throttle; run gt_nonash_$C   $s --fusion shapley &                     # no bargaining
    [[ -n "${PRUNE:-}" ]] && { throttle; run gt_noAsent_$C $s $GT --drop_players A_sent & }   # PRUNE=1 if it wins on FAV
  done
fi
if has lomo; then for s in $(seq_s $LOMO_SEEDS); do
  for m in $LOMO_METHODS; do
    throttle; run lomo_${m}_gt_$C  $s $GT --holdout_method $m &
    throttle; run lomo_${m}_moe_$C $s --holdout_method $m &
  done
done; fi
if has xlang; then
  for L in English French Spanish Russian Chinese Arabic Japanese; do
    throttle; run xlang_${L}_$C 0 $GT --train_filter "language=$L" &
  done
fi
wait
if has xdata; then
  for name in gt moe fuse_concat fuse_xattn fuse_transformer; do for s in $(seq_s $SEEDS); do
    ev "$RUNS/fav/${name}_${C}_s$s" to_pgf --store "$PGF_STORE" --split all
    ev "$R/${name}_${C}_s$s"        to_fav --store "$FAV_STORE" --split all
  done; done
  for name in gt moe fuse_concat fuse_xattn fuse_transformer gtu_plain; do for s in $(seq_s $SEEDS); do
    ev "$R/${name}_${C}_s$s" drop_a --drop_modality a
    ev "$R/${name}_${C}_s$s" drop_v --drop_modality v
  done; done
fi

md=results_pgf_final.md; rm -f $md
echo "## PolyGlotFake, ${CROP}s window (binary columns are the meaningful ones: every fake is class 3)" >> $md
python aggregate.py --md $md --table --runs "$R/gt_${C}_s[0-9]*" "$R/moe_${C}_s[0-9]*" "$R/fuse_concat_${C}_s[0-9]*" \
   "$R/fuse_xattn_${C}_s[0-9]*" "$R/fuse_transformer_${C}_s[0-9]*" "$R/gt_nosync_${C}_s[0-9]*" "$R/gtu_plain_${C}_s[0-9]*" "$R/gt_nonash_${C}_s[0-9]*" \
   "$R/gt_noAsent_${C}_s[0-9]*" > /dev/null
python tools/holdout_table.py "$R" >> $md 2>/dev/null || true
python tools/xlang_matrix.py "$R" xlang_ "$C" >> $md 2>/dev/null || true
python tools/lang_table.py "$R/gt_${C}_s[0-9]*" "$R/moe_${C}_s[0-9]*" >> $md 2>/dev/null || true
echo -e "\n## zero-shot cross-dataset (binary)" >> $md
for name in gt moe fuse_concat fuse_xattn fuse_transformer; do
  python aggregate.py --md $md --runs "$RUNS/fav/${name}_${C}_s[0-9]*" --eval to_pgf --name "FAV->PGF $name" > /dev/null
  python aggregate.py --md $md --runs "$R/${name}_${C}_s[0-9]*" --eval to_fav --name "PGF->FAV $name" > /dev/null
done
for name in gt moe fuse_concat fuse_xattn fuse_transformer gtu_plain; do for t in drop_a drop_v; do
  python aggregate.py --md $md --runs "$R/${name}_${C}_s[0-9]*" --eval $t --name "PGF $name / $t" > /dev/null
done; done
[[ -f pgf_checks.txt ]] && { echo -e "\n## reference: content-free classifiers (pgf_checks.txt)" >> $md; grep -E "ALL features|av_len_diff|residual leak|real vs fully fake" pgf_checks.txt >> $md; }
echo "done -> $md"
