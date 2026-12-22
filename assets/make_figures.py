"""Regenerate the result charts in assets/ from the numbers reported in the FG 2027 paper.

    python assets/make_figures.py

Every value below is copied from a table of the paper (table number in each block).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "figure.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def clean(ax, grid_axis="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def dot_plot(ax, labels, means, stds, highlight, xlabel, xlim, ref=None, ref_top=False):
    y = np.arange(len(labels))[::-1]
    for yi, m, s, lab in zip(y, means, stds, labels):
        c = BLUE if lab == highlight else GRAY
        ax.errorbar(m, yi, xerr=s, fmt="o", ms=8, color=c, ecolor=c, elinewidth=2, capsize=0,
                    mec="white", mew=2, zorder=3)
        ax.text(m + s + (xlim[1] - xlim[0]) * 0.015, yi, f"{m:.2f}", va="center", fontsize=9,
                color=INK, fontweight="bold" if lab == highlight else "normal")
    ax.set_yticks(y, labels)
    for t in ax.get_yticklabels():
        if t.get_text() == highlight:
            t.set_fontweight("bold"); t.set_color(INK)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    if ref is not None:
        ax.axvline(ref[0], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(ref[0] + (xlim[1] - xlim[0]) * 0.01, len(labels) - 1.35 if ref_top else -0.45, ref[1],
                fontsize=8, color=INK2, ha="left", va="bottom")
    clean(ax)


# ---------------------------------------------------------------- Table II: fusion strategies
fig, ax = plt.subplots(figsize=(7.2, 2.9))
dot_plot(ax, ["Concatenation", "Cross-attention", "Transformer", "Sync-gated MoE", "Coalition game (ours)"],
         [87.97, 90.15, 89.85, 90.77, 96.65], [2.83, 2.38, 3.50, 1.44, 1.13], "Coalition game (ours)",
         "Four-class balanced accuracy (%), mean ± std over seeds", (80, 100))
ax.set_title("Fusion strategies on identical features (FakeAVCeleb, 3-s protocol)")
fig.savefig(OUT / "fusion_comparison.png"); plt.close(fig)

# ---------------------------------------------------------------- Table III: levels / modalities
fig, ax = plt.subplots(figsize=(7.2, 3.4))
dot_plot(ax, ["Phrase level only", "Audio branch only", "Visual branch only", "Syllable level only",
              "Word level only", "Syllable + word", "All three levels (ours)"],
         [34.84, 64.79, 65.14, 82.11, 93.47, 96.14, 96.65], [1.88, 3.00, 1.34, 2.62, 1.28, 0.08, 1.13],
         "All three levels (ours)", "Four-class balanced accuracy (%), n = 5 seeds", (20, 104),
         ref=(50, "single-modality ceiling"))
ax.set_title("Which levels and modalities carry the evidence (FakeAVCeleb)")
fig.savefig(OUT / "level_ablation.png"); plt.close(fig)

# ---------------------------------------------------------------- Table VIII: Shapley credit
players = ["V syl", "V word", "V phr", "A syl", "A word", "A phr"]
classes = ["RVRA", "RVFA", "FVRA", "FVFA"]
phi = np.array([[.179, .324, .283, .270, .271, -.067],
                [.147, .260, .235, .412, .362, -.049],
                [.196, .397, .299, .302, .247, -.065],
                [.223, .387, .316, .259, .255, -.059]])
div = LinearSegmentedColormap.from_list(
    "div", [(0, "#ec4647"), (0.5, "#efefef"), (0.75, "#338ced"), (1, "#0e3d7e")], N=256)
fig, ax = plt.subplots(figsize=(6.6, 2.9))
im = ax.imshow(phi, cmap=div, norm=TwoSlopeNorm(vcenter=0, vmin=-0.45, vmax=0.45), aspect="auto")
for i in range(4):
    for j in range(6):
        v = phi[i, j]
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9,
                color="white" if v > 0.24 else INK)
ax.set_xticks(range(6), players); ax.set_yticks(range(4), classes)
ax.set_xticks(np.arange(-.5, 6), minor=True); ax.set_yticks(np.arange(-.5, 4), minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.axvline(2.5, color="white", lw=5)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("mean Shapley credit (nats)", color=INK2); cb.outline.set_visible(False)
cb.ax.tick_params(length=0)
ax.set_title("Mean Shapley credit per player and true class (validation, 5 seeds)")
fig.savefig(OUT / "shapley_credit.png"); plt.close(fig)

# ---------------------------------------------------------------- Table VI: zero-shot transfer
models = ["Concatenation", "Cross-attention", "Sync-gated MoE", "Ours"]
f2p = [72.18, 70.03, 69.98, 88.79]; p2f = [76.33, 75.44, 76.01, 88.85]
fig, ax = plt.subplots(figsize=(7.2, 3.0))
y = np.arange(len(models))[::-1]
ax.scatter(f2p, y + 0.13, s=70, color=BLUE, edgecolor="white", lw=2, zorder=3, label="FakeAVCeleb → PolyGlotFake")
ax.scatter(p2f, y - 0.13, s=70, color=ORANGE, edgecolor="white", lw=2, zorder=3, marker="D", label="PolyGlotFake → FakeAVCeleb")
for yi, a, b in zip(y, f2p, p2f):
    ax.text(a + 0.7, yi + 0.13, f"{a:.1f}", ha="left", va="center", fontsize=8.5, color=INK2)
    ax.text(b + 0.7, yi - 0.13, f"{b:.1f}", ha="left", va="center", fontsize=8.5, color=INK2)
ax.set_yticks(y, models)
ax.get_yticklabels()[-1].set_fontweight("bold")
ax.set_xlim(64, 94); ax.set_xlabel("Zero-shot AUC (%) on the whole target dataset, n = 3 seeds")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=8.5)
clean(ax)
ax.set_title("Cross-dataset zero-shot transfer")
fig.savefig(OUT / "zero_shot.png"); plt.close(fig)

# ---------------------------------------------------------------- Table V: audio removed at test time
models = ["Concatenation", "Sync-gated MoE", "Cross-attention", "No coalition training", "Ours"]
m = [43.34, 46.50, 47.13, 48.64, 50.80]; s = [1.80, 1.65, 1.85, 1.94, 1.57]
fig, ax = plt.subplots(figsize=(7.2, 2.8))
dot_plot(ax, models, m, s, "Ours", "Four-class balanced accuracy (%) with the audio stream removed", (38, 56),
         ref=(50, "information-theoretic\nceiling (50%)"), ref_top=True)
ax.set_title("Missing modality: audio removed at test time (FakeAVCeleb)")
fig.savefig(OUT / "missing_audio.png"); plt.close(fig)

# ---------------------------------------------------------------- Table A1: cross-lingual AUC
langs = ["English", "French", "Spanish", "Russian", "Chinese", "Arabic", "Japanese"]
auc = np.array([[99.4, 92.1, 87.7, 93.8, 89.8, 81.9, 89.1],
                [86.7, 98.8, 82.7, 87.4, 48.8, 71.0, 75.8],
                [97.3, 74.0, 99.7, 99.7, 97.5, 86.1, 96.5],
                [80.9, 84.0, 83.9, 99.8, 60.1, 77.6, 52.7],
                [86.4, 82.9, 55.6, 55.4, 100.0, 44.3, 83.4],
                [94.0, 77.5, 99.7, 97.3, 80.3, 92.3, 96.7],
                [83.7, 62.4, 86.3, 57.8, 81.2, 54.7, 97.9]])
seq = LinearSegmentedColormap.from_list("seq", BLUE_RAMP)
fig, ax = plt.subplots(figsize=(6.8, 4.6))
im = ax.imshow(auc, cmap=seq, vmin=40, vmax=100)
for i in range(7):
    for j in range(7):
        v = auc[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                color="white" if v > 68 else INK, fontweight="bold" if i == j else "normal")
ax.set_xticks(range(7), langs, rotation=30, ha="right"); ax.set_yticks(range(7), langs)
ax.set_xticks(np.arange(-.5, 7), minor=True); ax.set_yticks(np.arange(-.5, 7), minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel("test language"); ax.set_ylabel("training language")
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("AUC (%)", color=INK2); cb.outline.set_visible(False); cb.ax.tick_params(length=0)
ax.set_title("Cross-lingual transfer on PolyGlotFake (single-language training)")
fig.savefig(OUT / "cross_lingual.png"); plt.close(fig)

# ---------------------------------------------------------------- Table I: shortcut check
rows = ["Length metadata (FAV, 4-class)", "Audio as the model sees it (FAV, 4-class)",
        "RVFA vs FVFA from audio (FAV, chance 50)", "Length metadata (PGF, AUC)"]
whole = [74.8, 73.3, 88.2, 100.0]; win = [34.5, 55.7, 71.3, 52.6]
fig, ax = plt.subplots(figsize=(7.2, 2.8))
y = np.arange(len(rows))[::-1]
for yi, a, b in zip(y, whole, win):
    ax.annotate("", xy=(b + 1.2, yi), xytext=(a - 1.2, yi),
                arrowprops=dict(arrowstyle="-|>", color="#c8c8c8", lw=2), zorder=1)
ax.scatter(whole, y, s=70, color=ORANGE, edgecolor="white", lw=2, zorder=3, marker="D", label="whole clip")
ax.scatter(win, y, s=70, color=BLUE, edgecolor="white", lw=2, zorder=3, label="fixed 3-s window")
for yi, a, b in zip(y, whole, win):
    ax.text(a + 2, yi + 0.22, f"{a:.1f}", fontsize=8.5, color=INK2, ha="center")
    ax.text(b - 2, yi + 0.22, f"{b:.1f}", fontsize=8.5, color=INK2, ha="center")
ax.set_yticks(y, rows); ax.set_xlim(20, 105)
ax.set_xlabel("Score of a content-free classifier (%)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=8.5)
clean(ax)
ax.set_title("Shortcuts in the benchmarks, before and after the 3-s window", pad=14)
fig.savefig(OUT / "shortcut_check.png"); plt.close(fig)
print("figures written to", OUT)
