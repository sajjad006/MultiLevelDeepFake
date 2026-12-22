# `legacy/neurips/`: earlier version (HAVDNet-W)

This folder keeps the first version of the project, written for a NeurIPS submission. It is here for reference only. **It did not produce any result in the FG 2027 paper.** For the paper's code, see [`havdnet_gt/`](../../havdnet_gt).

The model and the pipeline differ from the FG version in several ways.

## Model and training

| | NeurIPS version (here) | FG 2027 version (`havdnet_gt/`) |
|---|---|---|
| Fusion | Attention-style "game-theoretic" gate (`GameTheoreticFusion`) and a sync-conditioned MoE (`model_new.py`) | A cooperative game over 6 evidence sources, learned on all 64 coalitions; exact Shapley weights; Nash bargaining |
| Data | Whole clips, demographic folders of FakeAVCeleb | Identity-disjoint splits with a fixed 3-s window (shortcut-controlled); FakeAVCeleb + PolyGlotFake |
| Storage | One JPEG per frame (`processed_multiscale/`) | Per-frame feature store, pooled on the fly |

## Feature pipeline

| | NeurIPS version (here) | FG 2027 version (`havdnet_gt/`) |
|---|---|---|
| Finest level | Phoneme / syllable (wav2vec2 phoneme CTC, tried and dropped) | Syllable (WhisperX words + language-aware syllabification) |
| Face crops | 96 px, upsampled for CLIP | 224 px from the full-resolution frame; ArcFace gets a 5-point-aligned 112 px face |

## Files

| Path | Contents |
|---|---|
| `havdnet_w.py`, `train_havdnet_w.py`, `test_havdnet.py` | HAVDNet-W: model, training (demographic subsets), testing (cross-demographic, ablations, threshold sweep) |
| `model_new.py`, `train_new.py` | Later NeurIPS-era variant with a sync-conditioned mixture of experts and a contrastive AV loss |
| `preprocessing/` | Successive versions of the multi-scale FakeAVCeleb preprocessor (`optimized_preprocessor.py` is the last) |
| `diagnostics/` | One-off checks of the phoneme and syllable extraction |
