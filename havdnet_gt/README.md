# `havdnet_gt/`: code for the FG 2027 paper

This folder holds the implementation behind *Game-Theoretic Fusion of Multi-Level Audio-Visual Evidence for Deepfake Detection* (IEEE FG 2027). Inside the code the proposed model is called **HAVDNet-GT**. The project overview, figures and results are in the [main README](../README.md).

Run every command from this folder: the modules import each other by file name.

## Files

| File | Role |
|---|---|
| `preprocess.py` | Turns raw video into a per-frame feature store: ffmpeg → WhisperX words → syllables, MediaPipe crops, CLIP / ArcFace / XLSR-53 features. |
| `data.py` | Dataset over the feature store. Handles segment pooling, identity-disjoint splits, the fixed 3-s window (`crop_sec`) and simulated alignment errors. |
| `havdnet_v2.py` | The model: encoders, entropy dynamics, synchronization scores, and every fusion variant (`shapley` = proposed, `moe`, `concat`, `xattn`, `transformer`). |
| `game_theory.py` | The cooperative game (`ShapleyFusion`): coalition masks, the exact Shapley matrix, coalition losses. Also Nash bargaining over objectives (`NashMTL`). |
| `train.py` | Training, with early stopping on validation macro-F1 or AUC. Writes `best.pt`, `split.json`, `test_metrics.json` and predictions. |
| `evaluate.py` | Re-evaluates a run: other store, zero-shot transfer, a missing modality, alignment perturbations. |
| `engine.py`, `common.py` | Metrics (balanced accuracy, macro-F1, AUC, EER), breakdowns, shared constants. |
| `aggregate.py`, `tables.py` | Mean ± std over seeds → markdown tables. |
| `latency.py` | Parameter count, GFLOPs, ms per clip, and a per-stage preprocessing cost breakdown. |
| `progress.py` | Read-only live dashboard for long experiment runs. |
| `scripts/` | Experiment drivers (see [Reproducing the paper](#reproducing-the-paper)). |
| `tools/` | Manifest builders, the shortcut checks and the table builders listed below. |
| `splits/fakeavceleb_identity_split.json` | The identity-disjoint FakeAVCeleb split used in the paper (15,534 / 1,714 / 4,276 clips). |

## 1. Install

```bash
pip install -r ../requirements.txt      # plus ffmpeg on PATH
```

Plumbing check on CPU with synthetic videos (about 10 minutes):

```bash
python tools/make_synthetic.py /tmp/syn
python preprocess.py all --manifest /tmp/syn/fav_manifest.csv --store /tmp/syn_store --smoke_test
python train.py --store /tmp/syn_store --out /tmp/r --fusion shapley --nash --allow_smoke \
                --epochs 3 --bs 8 --workers 0 --device cpu --test_size 0.25 --val_frac 0.2
```

## 2. Manifests

```bash
# FakeAVCeleb v1.2 (reads meta_data.csv)
python tools/make_manifest_fakeavceleb.py --root /data/FakeAVCeleb_v1.2 --out fav_manifest.csv

# PolyGlotFake: inspect the layout first, then write the manifest
python tools/make_manifest_polyglotfake.py --root /data/PolyGlotFake --inspect
python tools/make_manifest_polyglotfake.py --root /data/PolyGlotFake --out pgf_manifest.csv
# after preprocessing: merge source-video groups that show the same face (ArcFace cosine > 0.4)
python tools/pgf_finalize_groups.py --manifest pgf_manifest.csv --store /data/store_pgf
```

**PolyGlotFake grouping matters.** Every fake is a translation of a real source clip, so splits must be grouped by source video (`--group_by group`). Otherwise the same face and scene leak across train and test.

## 3. Preprocessing

```bash
python preprocess.py all --manifest fav_manifest.csv --store /data/store_fav
python preprocess.py status --store /data/store_fav
```

There are two stages, and `all` runs them at the same time:

| Stage | What runs |
|---|---|
| `asr` | ffmpeg audio (16 kHz mono) → WhisperX `large-v3-turbo` with forced word alignment → language-aware syllables → `align.json` |
| `features` | MediaPipe FaceLandmarker once per frame (tracking mode), then three crops per frame: lips 96×48, face 224×224, ArcFace-aligned 112×112. CLIP ViT-B/32, ArcFace R50 and XLSR-53 then run in large GPU batches. |

- **Per-frame store.** Features are stored per frame, and word/syllable pooling happens inside the DataLoader. That is why the timing-robustness tests need no re-extraction. The store takes about 2.5 MB per 10 s of video.
- **Syllables by language.** pyphen for en/fr/es/ru, one unit per character for Chinese, kana morae for Japanese, and duration-based pseudo-syllables (≈5 per second) for Arabic.
- **Resumable.** Every stage can be restarted. Failures are written to `<store>/<key>/{feat,asr}_error.txt` and retried on the next run.
- **Corrupted test stores.** Compression and noise stores re-encode the test videos first (`--crf 35`, `--scale 0.5`, `--snr 10|5`) and then run the same pipeline.

## 4. Train the proposed model

These are the settings of the paper's main FakeAVCeleb runs:

```bash
python train.py --store /data/store_fav --out runs/fav/gt_c3_s0 \
    --split_file splits/fakeavceleb_identity_split.json \
    --fusion shapley --nash --crop_sec 3 --samples_per_epoch 6000 \
    --epochs 20 --patience 5 --select macro_f1 --seed 0
```

| Flag | Meaning |
|---|---|
| `--fusion shapley` | Coalition-game fusion. The alternatives are `moe`, `concat`, `xattn` and `transformer`. |
| `--nash` | Nash-bargaining combination of the AV, visual and audio objectives (recomputed every 4 steps, `--nash_every`). |
| `--crop_sec 3` | Shortcut-controlled protocol: one fixed 3-s window inside the span where both streams exist. Its position is random in training and centred in evaluation. |
| `--alloc proportional\|uniform\|softmax` | How Shapley credit becomes fusion weights. The positive-Shapley rule is `proportional`. |
| `--coal_label marginal\|full` | Identifiable coalition targets (`marginal`) or the full 4-class label for every coalition (`full`, the same as modality dropout). |
| `--value info\|conf` | Characteristic function. `info` = log C − H(pθ(·∣S)). |
| `--scales 0,1,2`, `--modality av\|v\|a`, `--no_sync` | Level, modality and synchronization ablations. |
| `--holdout_method <gen>` | Unseen-generator protocol. |
| `--train_filter language=<L>`, `--train_groups "<eth>\|<gender>"` | Single-language and single-subgroup training. |

For PolyGlotFake use `--group_by group --select bin_auc`. Its results are binary, because every PolyGlotFake fake manipulates both modalities.

> **Note on the coalition value.** The paper's proposed model scores coalitions with the *observable value* of Eq. (10). Under that value, each coalition's prediction is spread over the label events it can actually observe. That implementation is not part of this release yet. The `--value info` option implements the four-class entropy value log C − H(pθ(·∣S)), which is the "four-class entropy" row of Table IV.

## 5. Evaluate

```bash
python evaluate.py --run runs/fav/gt_c3_s0 --drop_modality a  --tag drop_a      # missing audio
python evaluate.py --run runs/fav/gt_c3_s0 --perturb 40,0,0   --tag jitter40    # sigma_ms, shift_ms, drop_p
python evaluate.py --run runs/fav/gt_c3_s0 --store /data/store_fav_crf35 --tag crf35
python evaluate.py --run runs/fav/gt_c3_s0 --store /data/store_pgf --split all --tag to_pgf   # zero-shot
python aggregate.py --md results.md --table --runs "runs/fav/gt_c3_s[0-9]*" "runs/fav/moe_c3_s[0-9]*"
```

## Reproducing the paper

Set the store paths first, because the drivers default to `/root/store_fav` and `/root/store_pgf`:

```bash
export FAV_STORE=/data/store_fav PGF_STORE=/data/store_pgf FAV_MANIFEST=fav_manifest.csv PGF_MANIFEST=pgf_manifest.csv
mkdir -p runs/fav/gt_s0 && cp splits/fakeavceleb_identity_split.json runs/fav/gt_s0/split.json   # drivers read the split here
```

For PolyGlotFake, write the split once with `tools/make_split_file.py --store $PGF_STORE --group_by group --out runs/pgf/split.json`.

| Paper | Driver |
|---|---|
| Table I (content-free classifiers) | `tools/shortcut_check.py`, `tools/audio_trace_check.py` |
| Table II (fusion strategies), Table IV (game ablations) | `scripts/control_fav.sh`, `scripts/control_fav3.sh`, `scripts/followup_fav.sh` |
| Table III (levels / modalities), seeds 3–4 | `scripts/control_fav2.sh` |
| Table V (missing modality), robustness, unseen generators, latency | `scripts/final_fav.sh` (+ `tools/missing_rescore.py`, `tools/holdout_table.py`) |
| Tables VI, VII, A1 (PolyGlotFake, zero-shot, languages) | `scripts/pgf.sh` (+ `tools/lang_table.py`, `tools/xlang_matrix.py`) |
| Table VIII (Shapley credit) | stored in each run's `test_metrics.json` → `shapley_stats` (`tools/game_diag.py`) |
| Table A2 (demographics) | `scripts/final_fav.sh`, `tools/xdemo_matrix.py` |
| LipForensics external baseline | `scripts/ext_lf.sh`, `tools/ext_lipforensics.py`, `tools/ext_compare.py` |
| Whole-clip (no window) runs | `scripts/run_all.sh` |

Run each driver from this folder, e.g. `PAR=2 bash scripts/control_fav.sh`. All of them are resumable: finished runs are skipped. Each run takes about 20–40 minutes on one RTX 3090 / A6000 with cached features.
