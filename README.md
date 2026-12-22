<div align="center">

# Game-Theoretic Fusion of Multi-Level Audio-Visual Evidence for Deepfake Detection

**Sajjad Ahmed Shaaz**<sup>1,\*</sup> · **Saptarshi Pani**<sup>1,\*</sup> · **Rajdeep Pal**<sup>2</sup> · **Sergei Romanov**<sup>3</sup> · **Dmitrii Kaplun**<sup>3,†</sup> · **Ram Sarkar**<sup>1</sup>

<sup>1</sup>Jadavpur University, Kolkata, India  
<sup>2</sup>St Thomas' College of Engineering and Technology, Kolkata, India  
<sup>3</sup>Intelligent Devices Institute, St. Petersburg Electrotechnical University "LETI", Russia  
<sup>\*</sup>Equal contribution · <sup>†</sup>Corresponding author

**IEEE International Conference on Automatic Face and Gesture Recognition (FG) 2027**

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/FG2027_GameTheoretic_MultiLevel_AV_Deepfake.pdf)
[![Conference](https://img.shields.io/badge/IEEE%20FG-2027-1f6feb.svg)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)

</div>

<p align="center">
  <img src="assets/fig2_architecture.png" width="100%" alt="Architecture of the proposed framework">
</p>

## TL;DR

Most audio-visual deepfake detectors only say *real* or *fake*, and merge the face and the voice with a heuristic fusion rule. This work does three things differently:

1. **Multi-level alignment.** Audio and visual evidence are aligned at three temporal levels: **syllable** (lip motion), **word** (facial dynamics) and **phrase** (identity). Every visual sample is anchored to the speech timing.
2. **A real cooperative game.** The six evidence sources (2 modalities × 3 levels) are the **players**. A value network is trained on **all 64 coalitions**, each supervised by and valued for what it can actually observe. The **exact Shapley values** of this learned game give per-source attributions, the fusion weights, and a **provable zero weight for a missing modality**.
3. **One model, three answers.** The same model detects fakes, says **which modality was manipulated** (RVRA / RVFA / FVRA / FVFA) and recognizes the **visual forgery method**.

Public benchmarks can be partly solved from clip length and audio-file format. We therefore evaluate under a **shortcut-controlled protocol**: identity-disjoint splits and a fixed 3-s window.

## Highlights

| | |
|---|---|
| **96.7 %** four-class balanced accuracy on FakeAVCeleb | **5.9–8.7 points** above concatenation, cross-attention, transformer and MoE fusion of *identical* features |
| **98.6 %** binary AUC, **2.57 %** EER | **95.0 %** forgery-method accuracy (5-way) |
| **88.8 % / 88.9 %** zero-shot AUC FakeAVCeleb ⇄ PolyGlotFake | baselines reach at most 72.2 % / 76.3 % |
| With the audio removed, it lands **at the 50 % information-theoretic ceiling** | the baselines fall below the ceiling, and the MoE's binary decision inverts (AUC 31.8 %) |
| **≥ 98.6 %** AUC on each of 7 languages (PolyGlotFake) | 3.15 M trainable parameters, 14.0 GFLOPs per clip |

---

## Contents

- [Method](#method)
  - [1. Multi-level audio-visual alignment](#1-multi-level-audio-visual-alignment)
  - [2. Encoders](#2-encoders)
  - [3. Synchronization scores](#3-synchronization-scores)
  - [4. Game-theoretic fusion](#4-game-theoretic-fusion)
  - [5. Training objective](#5-training-objective)
- [Shortcut-controlled protocol](#shortcut-controlled-protocol)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Citation](#citation)

---

## Method

<p align="center">
  <img src="assets/fig1_workflow.png" width="80%" alt="Overall workflow">
  <br><em>Overall workflow. The video is split into a visual branch (OpenCV + MediaPipe Face Mesh) and an audio branch (FFmpeg + WhisperX). Both are segmented at the phrase, word and syllable level, then fused and classified.</em>
</p>

```mermaid
flowchart LR
    V[("Input video")] --> FF["FFmpeg<br/>16 kHz mono"]
    V --> CV["OpenCV frames<br/>+ MediaPipe Face Mesh"]
    FF --> WX["WhisperX<br/>word timestamps"]
    WX --> SY["Syllables<br/>(proportional split)"]
    WX --> T{{"Segments: 1-s slots,<br/>words, syllables"}}
    SY --> T
    FF --> XL["wav2vec 2.0 XLSR-53<br/>(frozen, whole waveform)"]
    T -. "timestamps → frame indices" .-> CV
    CV --> AF["Phrase: ArcFace R50<br/>aligned face 112×112"]
    CV --> CL["Word: CLIP ViT-B/32<br/>face 224×224 + adapter"]
    CV --> LC["Syllable: Lip CNN + GRU<br/>lips 96×48"]
    XL --> AG["Layer groups<br/>L17–24 / L8–16 / L1–7"]
    T --> AG
    AF & CL & LC & AG --> TOK["6 evidence tokens<br/>V/A × phr/word/syl"]
    AF & CL & LC & AG --> SYNC["3 sync scores s_k<br/>(entropy dynamics)"]
    TOK --> GAME["Coalition game<br/>64 coalitions → Shapley φ"]
    SYNC --> GAME
    GAME --> CLS["Classifier Φ<br/>RVRA / RVFA / FVRA / FVFA"]
    GAME --> MH["Method head<br/>forgery method"]
```

### 1. Multi-level audio-visual alignment

WhisperX (`large-v3-turbo`) gives word timestamps. Each word is split into syllables in proportion to their character length. Every boundary is mapped to frame indices, f = round(t · r<sub>v</sub>), so *every visual sample is taken at a time point found in the audio*.

| Level | Temporal unit | Visual input | Visual encoder | Audio (XLSR-53 layers) |
|---|---|---|---|---|
| **Phrase** (identity) | fixed 1-s slot | ArcFace-aligned face, 112×112, 1 per slot | frozen ArcFace R50 → 512-d | L17–24 (most linguistic) |
| **Word** (facial dynamics) | WhisperX word | face crop, 224×224, 4 frames per word | frozen CLIP ViT-B/32 + residual adapter, mean ∥ std → 1024-d | L8–16 |
| **Syllable** (lip dynamics) | syllable inside a word | lip crop, 96×48, 5 frames per syllable | 3-block CNN + GRU → 128-d | L1–7 (most acoustic) |

Syllabification is language-aware: pyphen for en/fr/es/ru, characters for Chinese, kana morae for Japanese, and duration-based pseudo-syllables for Arabic.

### 2. Encoders

The whole waveform goes once through a frozen **wav2vec 2.0 XLSR-53**, so every segment keeps its acoustic context. A segment's audio embedding is the mean over its layer group G<sub>k</sub> and the 40-ms frames inside the segment:

$$z_a^{(k)} = \frac{1}{|G_k|\,|\tau|}\sum_{\ell\in G_k}\sum_{t\in\tau} Z_t^{(\ell)}$$

For each level, the visual and audio embeddings are averaged over the clip's segments. Each average is then projected to d = 256 with a linear layer and LayerNorm. This gives **six evidence tokens**:

$$\mathcal N = \{V_{\text{phr}}, V_{\text{word}}, V_{\text{syl}}, A_{\text{phr}}, A_{\text{word}}, A_{\text{syl}}\}$$

### 3. Synchronization scores

Each level also yields an audio-visual synchronization score s<sub>k</sub> ∈ [0, 1] and a validity flag ν<sub>k</sub>. It is built in three steps:

1. **Entropy trajectories.** A differentiable **sample entropy** runs over sliding windows of segment features, per channel group, for the visual and the audio stream.
2. **Agreement metrics.** Three metrics compare the two trajectories: **correlation**, **phase-locking value** (Hilbert phase) and **soft-DTW**.
3. **Learned gate.** A softmax gate combines the three metrics: s<sub>k</sub> = Σ<sub>j</sub> π<sub>j</sub> μ<sub>j</sub>.

The score has no loss of its own. It is learned end to end.

### 4. Game-theoretic fusion

The tokens are not independent witnesses. For example, the word- and syllable-level audio tokens often carry the same evidence of a cloned voice. Cooperative game theory answers exactly this: how much credit does each player deserve, given everything the others already reveal?

```mermaid
flowchart LR
    X["6 tokens x_i"] --> M["All 2^6 = 64 coalition masks<br/>absent players → learned placeholder"]
    M --> G["Shared value network g_θ<br/>(one batched pass)"]
    G --> P["p_θ(· | S) for every S"]
    P --> VAL["Coalition value v(S)<br/>information about what S observes"]
    VAL --> SH["Exact Shapley φ = vᵀW<br/>(W ∈ R^{64×6}, no sampling)"]
    SH --> W["Positive-Shapley weights<br/>w_i ∝ max(φ_i, 0) + ε"]
    W --> F["f = Σ w_i x_i"]
    F --> C["Classifier Φ([f; s; ν; w])"]
    P -. "L_coal: observable targets" .-> G
```

**Step 1: predict from a coalition.** For a coalition S ⊆ 𝒩, every token outside S is replaced by a learned placeholder x<sub>i</sub><sup>∅</sup>. A synchronization score s<sub>k</sub> is visible only if S contains *both* V<sub>k</sub> and A<sub>k</sub>. The coalition's prediction is

$$p_\theta(\cdot\mid S) = \mathrm{Softmax}\big(g_\theta([h_S;\tilde s_S;\tilde\nu_S;m_S])\big),\qquad h_S=\mathrm{LN}\Big(\tfrac16\sum_i m_{S,i}x_i+(1-m_{S,i})x_i^{\varnothing}\Big)$$

**Step 2: train each coalition on what it can see.** A visual-only coalition cannot know whether the audio is fake. It is therefore trained only on the event it can identify:

| Coalition | Target set E<sub>S</sub>(y) for y = FVRA | Question answered |
|---|---|---|
| visual-only (S ⊆ 𝒩<sub>V</sub>) | {FVRA, FVFA} | Is the video fake? |
| audio-only (S ⊆ 𝒩<sub>A</sub>) | {RVRA, FVRA} | Is the audio fake? |
| both modalities | {FVRA} | Full four-class label |

The coalition loss rewards the total probability placed on the target set:

$$\mathcal L_{\text{coal}} = \frac1{63}\sum_{S\neq\varnothing} -\log\sum_{c\in E_S(y)} p_\theta(c\mid S)$$

**Step 3: value of a coalition.** The value of S is the information its prediction carries about what S can observe. The probability of each observable event is spread evenly over its classes, which gives the distribution p̄<sub>S</sub>:

$$v(S) = \log C - H(\bar p_S)$$

For a two-modality coalition, v(S) ranges from 0 to log 4 ≈ 1.39 nats. For a single-modality coalition, it ranges from 0 to log 2, its information about its own modality's label. The empty coalition has v(∅) = 0.

**Step 4: exact Shapley credit.** The Shapley value is a player's marginal contribution, averaged over all 720 joining orders:

$$\phi_i=\sum_{S\subseteq\mathcal N\setminus\{i\}}\frac{|S|!\,(|\mathcal N|-|S|-1)!}{|\mathcal N|!}\big[v(S\cup\{i\})-v(S)\big]$$

For six players, φ = vᵀW is a fixed linear map of the 64 values. It is computed exactly and matches brute-force enumeration to 3 × 10⁻¹⁵.

**Step 5: fusion.** Only positive credit is shared, w<sub>i</sub> ∝ max(φ<sub>i</sub>, 0) + ε, and f = Σ w<sub>i</sub>x<sub>i</sub>. A classifier Φ receives q = [f; s; ν; w] ∈ ℝ²⁶⁸ and outputs RVRA / RVFA / FVRA / FVFA. A method head on f identifies the visual forgery method.

> **Proposition 1** (for every clip).
> **(a) Efficiency:** Σ<sub>i</sub> φ<sub>i</sub> = v(𝒩); the credits decompose exactly what the full evidence reveals.
> **(b) Null player:** an unavailable modality gets φ<sub>i</sub> = 0 and w<sub>i</sub> = 0, so missing modalities need no retraining or imputation.
> **(c) Identifiability:** with observable targets, a single-modality coalition has no incentive to guess the other modality's label from dataset correlations.

### 5. Training objective

The objectives are L<sub>AV</sub> = L<sub>cls</sub> + 0.3 L<sub>meth</sub> + L<sub>coal</sub>, plus the losses L<sub>V</sub> and L<sub>A</sub> of the full visual and full audio coalitions. The three are combined with the **Nash bargaining solution** (Nash-MTL): d\* = Σ<sub>j</sub> α<sub>j</sub> g<sub>j</sub> with (GGᵀα)<sub>j</sub> = 1/α<sub>j</sub>. This update is Pareto-optimal and invariant to rescaling any loss. That matters because visual fakes are about 95 % of FakeAVCeleb fakes, and without it the visual objective would starve the audio branch.

---

## Shortcut-controlled protocol

<p align="center"><img src="assets/shortcut_check.png" width="80%" alt="Shortcut check"></p>

Classifiers that see **no forgery content at all** can solve both benchmarks:
- On FakeAVCeleb, clip length alone gives 74.8 % four-class balanced accuracy, and the stored audio-file properties give 90.8 %.
- On PolyGlotFake, the audio/video length mismatch separates real from fake perfectly.

We therefore cut every clip to **one fixed 3-s window** inside the span where both streams exist. The window's position is random in training and centred in evaluation. Splits are **identity-disjoint**: FakeAVCeleb has 15,534 / 1,714 / 4,276 clips. PolyGlotFake is split by source video, with faces merged across videos: 10,640 / 1,154 / 2,558 clips. **All results below use this protocol.**

<details>
<summary><b>Table I: Content-free classifiers (train → test, same splits as the models)</b></summary>

| Data | Features | Whole clip | 3-s window |
|---|---|---:|---:|
| FAV | length metadata (4-class bal. acc., chance 25) | 74.8 | 34.5 |
| FAV | audio as the model sees it (16 kHz mono) | 73.3 | 55.7 |
| FAV | RVFA vs. FVFA (chance 50) | 88.2 | 71.3 |
| PGF | length metadata (AUC) | 100.0 | 52.6 |

</details>

---

## Results

Metrics are **4c Bal.Acc** (four-class balanced accuracy), **4c F1** (macro-F1), binary **AUC** and **EER**, as mean ± std over *n* seeds.

### Comparison with fusion strategies on identical features (FakeAVCeleb)

<p align="center"><img src="assets/fusion_comparison.png" width="80%" alt="Fusion comparison"></p>

| Fusion | n | 4c Bal.Acc | 4c F1 | AUC | EER ↓ | Bin.Bal.Acc | Method acc. |
|---|:-:|---:|---:|---:|---:|---:|---:|
| Concatenation | 3 | 87.97 ± 2.83 | 87.91 ± 1.16 | 97.38 ± 2.44 | 5.95 ± 0.85 | 85.41 ± 3.45 | 83.19 |
| Cross-attention | 3 | 90.15 ± 2.38 | 89.56 ± 2.28 | 95.36 ± 1.58 | 7.18 ± 2.05 | 88.43 ± 1.58 | 85.18 |
| Transformer | 3 | 89.85 ± 3.50 | 90.13 ± 4.29 | 98.20 ± 2.32 | 4.65 ± 2.89 | 86.70 ± 4.87 | 85.88 |
| Sync-gated MoE | 3 | 90.77 ± 1.44 | 88.25 ± 1.59 | 96.99 ± 0.87 | 6.66 ± 1.20 | 88.51 ± 3.46 | 85.33 |
| **Coalition game (ours)** | 5 | **96.65 ± 1.13** | **95.86 ± 0.88** | 98.56 ± 0.38 | **2.57 ± 0.88** | **91.92 ± 1.93** | **95.03** |

### Ablations

<p align="center"><img src="assets/level_ablation.png" width="80%" alt="Level ablation"></p>

<table>
<tr><td valign="top">

**Levels and modalities** (n = 5)

| Variant | 4c Bal.Acc | 4c F1 | AUC | EER |
|---|---:|---:|---:|---:|
| Visual branch only | 65.14 | 64.32 | 97.90 | 4.56 |
| Audio branch only | 64.79 | 67.25 | 87.29 | 19.65 |
| Syllable level only | 82.11 | 84.22 | 96.53 | 10.38 |
| Word level only | 93.47 | 91.28 | 96.43 | 4.64 |
| Phrase level only | 34.84 | 33.37 | 77.30 | 29.58 |
| Syllable + word | 96.14 | 94.05 | 99.01 | 3.07 |
| **All three (ours)** | **96.65** | **95.86** | 98.56 | **2.57** |

</td><td valign="top">

**Game-theoretic components**

| Variant | n | 4c Bal.Acc | AUC |
|---|:-:|---:|---:|
| **Proposed** | 5 | **96.65 ± 1.13** | 98.56 |
| four-class entropy value | 5 | 96.65 ± 1.13 | 98.56 |
| uniform weights | 5 | 94.69 ± 2.07 | 98.64 |
| no Nash bargaining | 5 | 95.29 ± 0.91 | 98.83 |
| all 64, full label (= dropout) | 5 | 94.59 ± 1.20 | 98.71 |
| visual-only + audio-only coalitions | 3 | 88.80 ± 2.82 | 96.99 |
| no coalition training | 3 | 90.41 ± 1.81 | 98.46 |

</td></tr>
</table>

What the ablations show:
- **Word and syllable evidence are complementary:** 82.1 % and 93.5 % alone, 96.1 % together.
- **The phrase level alone is near chance** inside a 3-s window, because identity does not transfer to unseen people.
- **The gain comes from training the value network on every coalition.** Without L<sub>coal</sub>, accuracy drops to the level of the baselines (90.4 %).

### Missing modality

<p align="center"><img src="assets/missing_audio.png" width="80%" alt="Missing audio"></p>

With one modality removed at test time, the four-class ceiling is 50 %:
- **Without audio,** the proposed model lands at the ceiling (50.8 %), as Proposition 1(b) predicts. The baselines fall below it, and the sync-gated MoE's binary decision inverts (AUC 31.8 ± 10.7).
- **On PolyGlotFake,** where the video alone identifies every fake, the model keeps 93.3 % AUC without audio, against 75.1 % for the MoE.

<details>
<summary><b>Table V: Modality removed at test time (FakeAVCeleb)</b></summary>

*Task* = AUC on the question the remaining modality can answer.

| Model | n | Audio removed: 4c | AUC | Task | Video removed: 4c | AUC | Task |
|---|:-:|---:|---:|---:|---:|---:|---:|
| **Proposed** | 5 | 50.80 ± 1.57 | 84.39 ± 6.76 | 91.13 ± 3.09 | 63.39 ± 2.83 | 87.25 ± 0.10 | 100.0 |
| uniform weights | 5 | 54.00 ± 2.74 | 81.90 ± 9.83 | 97.94 ± 0.89 | 67.31 ± 1.36 | 83.28 ± 2.81 | 100.0 |
| no coalition training | 3 | 48.64 ± 1.94 | 95.13 ± 0.90 | 96.64 ± 1.37 | 57.27 ± 5.29 | 85.52 ± 0.99 | 100.0 |
| Sync-gated MoE | 3 | 46.50 ± 1.65 | 31.84 ± 10.7 | 86.91 ± 2.29 | 75.86 ± 1.55 | 85.78 ± 0.43 | 100.0 |
| Concatenation | 3 | 43.34 ± 1.80 | 73.19 ± 15.6 | 89.74 ± 4.49 | 66.71 ± 5.49 | 86.40 ± 0.79 | 99.98 |
| Cross-attention | 3 | 47.13 ± 1.85 | 50.88 ± 30.0 | 91.72 ± 2.92 | 57.75 ± 7.86 | 86.62 ± 0.25 | 99.97 |

With the video removed, every model exceeds the nominal ceiling. FakeAVCeleb audio still carries traces of the video label: content-free audio statistics separate RVFA from FVFA at 71.3 % inside the window.

</details>

### Cross-dataset, PolyGlotFake and languages

<p align="center"><img src="assets/zero_shot.png" width="80%" alt="Zero-shot transfer"></p>

| Model | PGF → PGF (AUC / EER) | FAV → PGF | PGF → FAV |
|---|---:|---:|---:|
| Concatenation | 99.38 ± 0.37 / 5.27 | 72.18 ± 0.21 / 32.4 | 76.33 ± 0.68 / 29.8 |
| Cross-attention | 99.23 ± 0.29 / 5.32 | 70.03 ± 2.06 / 34.1 | 75.44 ± 1.09 / 31.2 |
| Sync-gated MoE | 98.57 ± 0.62 / 5.69 | 69.98 ± 1.87 / 34.7 | 76.01 ± 0.42 / 30.5 |
| **Proposed** | **99.61 ± 0.16 / 4.40** | **88.79 ± 1.60 / 25.3** | **88.85 ± 2.28 / 26.1** |

In-distribution PolyGlotFake is saturated: every fusion strategy reaches 98.6–99.7 % AUC. Zero-shot transfer is where the coalition game stands out, in **both directions**.

<table>
<tr><td valign="top">

**Language-wise PolyGlotFake** (trained on all 7, n = 3)

| Language | Real / Fake | Bal.Acc | AUC | EER |
|---|---:|---:|---:|---:|
| English | 10 / 519 | 100.0 | 100.0 | 0.00 |
| French | 25 / 344 | 96.0 | 99.50 | 4.12 |
| Spanish | 11 / 455 | 68.2 | 99.74 | 0.37 |
| Russian | 25 / 316 | 98.0 | 99.87 | 2.00 |
| Chinese | 51 / 312 | 97.4 | 99.73 | 2.64 |
| Arabic | 5 / 251 | 100.0 | 100.0 | 0.00 |
| Japanese | 9 / 213 | 94.4 | 98.61 | 1.80 |

</td><td valign="top">

<img src="assets/cross_lingual.png" width="430" alt="Cross-lingual matrix">

Trained on a *single* language, the model transfers unevenly (74.1 % mean AUC across the other languages).

</td></tr>
</table>

### Unseen generators and robustness

| Held-out generator | Dataset | Proposed AUC | Sync-gated MoE AUC |
|---|---|---:|---:|
| FSGAN | FakeAVCeleb | **99.1** | 95.1 |
| FaceSwap | FakeAVCeleb | **93.9** | 91.3 |
| Wav2Lip | FakeAVCeleb | **94.8** | 94.1 |
| XTTS | PolyGlotFake | **98.7** | 95.2 |
| Vall-E-X | PolyGlotFake | **99.6** | 96.9 |

| Perturbation | Effect on the proposed model |
|---|---|
| Alignment errors: 40–80 ms boundary jitter, 10–30 % of words dropped | ≤ 1.7 points |
| 160-ms audio-video offset | no change |
| H.264 CRF 35 / half resolution | 73.4 / 81.8 % (MoE: 72.0 / 81.7 %) |
| Audio noise at 10 / 5 dB SNR | **96.6 / 96.3 %** binary AUC (MoE: 88.4 / 86.4 %) |

### What the game learns: Shapley credit

<p align="center"><img src="assets/shapley_credit.png" width="75%" alt="Shapley credit"></p>

Because the coalition values are learned, these credits are an **exact decomposition** of what the model's own evidence contributes (Proposition 1(a)). They adapt to the forgery:
- **Audio credit is highest where only the audio is fake** (RVFA: A<sub>syl</sub> 0.41, A<sub>word</sub> 0.36 nats).
- **Visual word-level credit is highest for fake video** (FVRA 0.40, FVFA 0.39).
- **Phrase-level audio gets small negative credit in every class.** Its layers (17–24) encode *what* is said more than *how* it was produced, so the positive-Shapley weights exclude it.

### Published results on FakeAVCeleb

<details>
<summary><b>Table IX: Published binary results (different protocols)</b></summary>

| Model | Reported | Protocol |
|---|---|---|
| Geerthik et al., 2024 | Acc 94.00 | own split |
| Lee et al., 2024 | Acc 93.36 | own split |
| Oorloff et al. (AVFF), 2024 | Acc 98.60, F1 98.33 | own split |
| Alsaeedi et al., 2025 | Acc 95.24 | own split |
| Sheeranali et al., 2025 | Acc 98.70, F1 98.60 | own split |
| Şenavcu et al., 2025 | Acc 98.54, F1 98.65 | own split |
| Zhang et al., 2025 | Acc 96.10, F1 96.44 | own split |
| LipForensics (video only) | AUC 99.81 | identity split of Klemt et al. |
| RealForensics (video only) | AUC 99.96 | identity split of Klemt et al. |
| AVFF | AUC 99.10 | identity split of Klemt et al. |
| SIMBA | AUC 99.91 | identity split of Klemt et al. |
| **Proposed, whole clips** | AUC 96.42 ± 1.39 | identity-disjoint |
| **Proposed, 3-s window** | AUC 98.56 ± 0.38, Bal.Acc 91.92 ± 1.93 | identity-disjoint, controlled |

Under the identity-disjoint split of Klemt et al., published detectors reach 99.1–99.96 % AUC on whole clips, above our 98.6 % under the window protocol. **We make no state-of-the-art claim for binary detection.** Our contribution is the four-class task and the fusion itself.

</details>

### Limitations

- **Speech dependence.** The approach relies on speech recognition and temporal alignment.
- **Residual dataset traces.** Some traces remain inside the FakeAVCeleb window.
- **Four-class scope.** Four-class results rest on FakeAVCeleb alone.
- **Scaling.** Exact Shapley values scale as 2<sup>|𝒩|</sup>.
- **Information is not correctness.** A coalition's value measures information, so a confidently wrong coalition could receive credit.
- **Subgroup results.** These rely on coarse dataset annotations and are not fairness guarantees.

The detector is meant to support human judgment, not replace it.

---

## Repository structure

```
MultiLevelDeepFake/
├── README.md
├── paper/
│   └── FG2027_GameTheoretic_MultiLevel_AV_Deepfake.pdf   accepted paper
├── assets/                    figures used in this README (+ make_figures.py)
├── havdnet_gt/                ★ code of the FG 2027 paper (HAVDNet-GT)
│   ├── preprocess.py          raw video → per-frame feature store
│   ├── data.py                dataset, identity-disjoint splits, 3-s window
│   ├── havdnet_v2.py          encoders, sync scores, all fusion variants
│   ├── game_theory.py         coalition game + exact Shapley + Nash bargaining
│   ├── train.py / evaluate.py
│   ├── aggregate.py / tables.py / latency.py / engine.py / common.py / progress.py
│   ├── scripts/               experiment drivers for every paper table
│   ├── tools/                 manifests, shortcut checks, table builders
│   └── splits/                identity-disjoint FakeAVCeleb split
├── legacy/neurips/            earlier version (HAVDNet-W); not used for the FG results
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Getting started

```bash
git clone https://github.com/sajjad006/MultiLevelDeepFake.git
cd MultiLevelDeepFake
pip install -r requirements.txt          # plus ffmpeg on PATH
cd havdnet_gt

# 1) manifests
python tools/make_manifest_fakeavceleb.py --root /data/FakeAVCeleb_v1.2 --out fav_manifest.csv
# 2) features (WhisperX, MediaPipe, CLIP, ArcFace, XLSR-53; all GPUs and cores, resumable)
python preprocess.py all --manifest fav_manifest.csv --store /data/store_fav
# 3) train the proposed model under the 3-s protocol
python train.py --store /data/store_fav --out runs/fav/gt_c3_s0 \
    --split_file splits/fakeavceleb_identity_split.json \
    --fusion shapley --nash --crop_sec 3 --samples_per_epoch 6000 --select macro_f1 --seed 0
# 4) evaluate, e.g. with the audio removed
python evaluate.py --run runs/fav/gt_c3_s0 --drop_modality a --tag drop_a
```

The full guide is in [`havdnet_gt/README.md`](havdnet_gt/README.md): PolyGlotFake grouping, corrupted test stores, all flags, and which driver script produces which paper table.

**Datasets.** [FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb) and PolyGlotFake (Hou et al., ICPR 2024) must be requested from their authors. This repository contains no data.

<!-- ## Citation

```bibtex
@inproceedings{shaaz2027gametheoretic,
  title     = {Game-Theoretic Fusion of Multi-Level Audio-Visual Evidence for Deepfake Detection},
  author    = {Shaaz, Sajjad Ahmed and Pani, Saptarshi and Pal, Rajdeep and Romanov, Sergei and Kaplun, Dmitrii and Sarkar, Ram},
  booktitle = {IEEE International Conference on Automatic Face and Gesture Recognition (FG)},
  year      = {2027}
}
``` 
-->

## Acknowledgment

The study was supported by grant No. 24-75-10028 from the Russian Science Foundation.

## License

Code is released under the [MIT License](LICENSE). The paper PDF is the authors' accepted manuscript, and its copyright belongs to IEEE after publication.
