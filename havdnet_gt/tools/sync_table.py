"""
sync_table.py -- mean learned synchronization score per level and forgery type (test set, 3-s protocol).
Empirical replacement for the old threshold "sync state -> forgery technique" table: it reports what the
trained model's s_k actually are for each manipulation, instead of assumed Low/High patterns.

  python tools/sync_table.py --store /root/store_fav "runs/fav/gt_c3_s[0-9]*"

Prints a markdown table and LaTeX rows. s index order in test_preds.npz is (syllable, word, sentence/phrase);
the paper numbers levels k = 1 phrase, 2 word, 3 syllable, so the output is reordered to s1 (phr), s2 (word), s3 (syl).
Only clips whose level is valid (nu_k = 1) enter that level's mean. L/H: below/above the mean of real (RVRA) clips.
"""
import argparse
import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import scan_store  # noqa: E402

CLS = ["RVRA", "RVFA", "FVRA", "FVFA"]


def group_name(info, label):
    m = (info.get("method") or "").lower().replace("wavtolip", "wav2lip")
    if label == 0:
        return "real (RVRA)"
    vis = [t for t in ("faceswap", "fsgan", "wav2lip") if t in m]
    aud = "fake audio" if label in (1, 3) else "real audio"
    if label == 1:
        return "real video + fake audio (RVFA)"
    return f"{'+'.join(vis) or 'unknown'} / {aud}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("runs", nargs="+", help="run dirs or globs containing test_preds.npz")
    a = ap.parse_args()
    by_key = {i["key"]: i for i in scan_store(a.store, allow_smoke=True)}
    runs = sorted({r for g in a.runs for r in glob.glob(g) if (Path(r) / "test_preds.npz").exists()})
    if not runs:
        sys.exit("no runs with test_preds.npz")
    per_run = []                                       # [{group: (3,) mean s in paper order}]
    counts = defaultdict(int)
    for r in runs:
        d = np.load(Path(r) / "test_preds.npz", allow_pickle=True)
        keys, y, s, v = d["keys"].astype(str), d["labels"].astype(int), d["s"], d["sync_valid"]
        s, v = s[:, ::-1], v[:, ::-1]                  # (syl, word, phr) -> (phr, word, syl)
        acc = defaultdict(lambda: [[], [], []])
        for i, k in enumerate(keys):
            g = group_name(by_key.get(k, {}), y[i])
            for lvl in range(3):
                if v[i, lvl] > 0.5:
                    acc[g][lvl].append(s[i, lvl])
            if r == runs[0]:
                counts[g] += 1
        per_run.append({g: np.array([np.mean(x) if x else np.nan for x in lv]) for g, lv in acc.items()})
    groups = sorted(counts, key=lambda g: (g != "real (RVRA)", g))
    mean = {g: np.nanmean([pr[g] for pr in per_run if g in pr], 0) for g in groups}
    std = {g: np.nanstd([pr[g] for pr in per_run if g in pr], 0, ddof=1) if len(per_run) > 1 else np.zeros(3)
           for g in groups}
    ref = mean["real (RVRA)"]
    print(f"\n{len(runs)} runs: {', '.join(Path(r).name for r in runs)}\n")
    print("| forgery type | n clips | s1 (phrase) | s2 (word) | s3 (syllable) | pattern vs real |\n|---|---|---|---|---|---|")
    rows = []
    for g in groups:
        pat = "".join("-" if g == "real (RVRA)" else ("L" if mean[g][k] < ref[k] else "H") for k in range(3))
        cells = " | ".join(f"{mean[g][k]:.3f} ± {std[g][k]:.3f}" for k in range(3))
        print(f"| {g} | {counts[g]} | {cells} | {pat} |")
        rows.append(f"{g} & {counts[g]} & " + " & ".join(f"\\pmm{{{mean[g][k]:.3f}}}{{{std[g][k]:.3f}}}" for k in range(3))
                    + f" & {pat} \\\\")
    print("\nLaTeX rows (columns: type & n & s1 & s2 & s3 & pattern):")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
