#!/usr/bin/env bash
# ext_lf.sh -- LipForensics as an external baseline under our protocol (same splits, same 3-s window).
#   STAGES (default "setup prep zeroshot train compare"):
#     setup    : clone LipForensics + download the released FF++ checkpoint (needs internet on the pod)
#     prep     : CPU mouth crops for FAV and PGF (resumable; ~1-1.5 h each with 16 workers; safe next to GPU jobs)
#     zeroshot : released FF++ weights on our FAV / PGF test sets (no training)
#     train    : fine-tune on FAV and PGF, SEEDS (3) each, PAR (2) at a time -- waits for other GPU scripts first
#     compare  : tables -> results_ext.md
set -uo pipefail
FAV_STORE=${FAV_STORE:-/root/store_fav}; PGF_STORE=${PGF_STORE:-/root/store_pgf}; RUNS=${RUNS:-runs}
LF=${LF:-$HOME/LipForensics}; PREP_WORKERS=${PREP_WORKERS:-16}; WORKERS=${WORKERS:-6}; PAR=${PAR:-2}; SEEDS=${SEEDS:-3}
STAGES=${STAGES:-"setup prep zeroshot train compare"}
has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p logs
FSPLIT=$RUNS/fav/gt_s0/split.json; PSPLIT=$RUNS/pgf/split.json
X="python tools/ext_lipforensics.py"

if has setup; then
  [[ -d $LF ]] || git clone --depth 1 https://github.com/ahaliassos/LipForensics.git "$LF"
  mkdir -p "$LF/models/weights"
  if [[ ! -s $LF/models/weights/lipforensics_ff.pth ]]; then
    pip install -q gdown && gdown 1wfZnxZpyNd5ouJs0LjVls7zU0N_W73L7 -O "$LF/models/weights/lipforensics_ff.pth" \
      || { echo "[FAIL] checkpoint download: fetch it by hand from the LipForensics README link into $LF/models/weights/"; exit 1; }
  fi
  ls -l "$LF/models/weights/lipforensics_ff.pth"
fi
if has prep; then
  $X prep --store "$FAV_STORE" --split "$FSPLIT" --lf_repo "$LF" --workers $PREP_WORKERS 2>&1 | tee logs/ext_prep_fav.log
  $X prep --store "$PGF_STORE" --split "$PSPLIT" --lf_repo "$LF" --workers $PREP_WORKERS 2>&1 | tee logs/ext_prep_pgf.log
fi
waitgpu() { while pgrep -f "bash (pgf|final_fav).sh" >/dev/null || pgrep -f "train.py" >/dev/null; do sleep 300; done; }
if has zeroshot; then
  waitgpu
  [[ -f $RUNS/fav/ext_lipforensics_ff_zeroshot/test_metrics.json ]] || \
    $X eval --store "$FAV_STORE" --split "$FSPLIT" --lf_repo "$LF" --out $RUNS/fav/ext_lipforensics_ff_zeroshot > logs/ext_zs_fav.log 2>&1
  [[ -f $RUNS/pgf/ext_lipforensics_ff_zeroshot/test_metrics.json ]] || \
    $X eval --store "$PGF_STORE" --split "$PSPLIT" --lf_repo "$LF" --out $RUNS/pgf/ext_lipforensics_ff_zeroshot > logs/ext_zs_pgf.log 2>&1
  tail -n 1 logs/ext_zs_fav.log logs/ext_zs_pgf.log
fi
if has train; then
  waitgpu
  jobs_=()
  for s in $(seq 0 $((SEEDS - 1))); do
    jobs_+=("fav $FAV_STORE $FSPLIT $s" "pgf $PGF_STORE $PSPLIT $s")
  done
  for j in "${jobs_[@]}"; do
    read -r ds st sp s <<< "$j"
    out=$RUNS/$ds/ext_lipforensics_c3_s$s
    [[ -f $out/test_metrics.json ]] && continue
    while (( $(jobs -rp | wc -l) >= PAR )); do sleep 30; done
    echo "[run] $out"
    $X train --store "$st" --split "$sp" --lf_repo "$LF" --out "$out" --seed $s --workers $WORKERS > logs/ext_${ds}_s$s.log 2>&1 \
      || echo "[FAIL] $out (see logs/ext_${ds}_s$s.log)" &
  done
  wait
fi
if has compare; then
  { python tools/ext_compare.py $RUNS/fav --ours gt_c3 moe_c3 fuse_concat_c3 fuse_xattn_c3 fuse_transformer_c3 \
        --ext ext_lipforensics_c3 ext_lipforensics_ff_zeroshot
    python tools/ext_compare.py $RUNS/pgf --ours gt_c3 moe_c3 fuse_concat_c3 fuse_xattn_c3 fuse_transformer_c3 \
        --ext ext_lipforensics_c3 ext_lipforensics_ff_zeroshot; } > results_ext.md
  cat results_ext.md
fi
