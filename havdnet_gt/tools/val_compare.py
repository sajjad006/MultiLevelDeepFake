"""
val_compare.py -- compare variants on VALIDATION (the honest basis for picking a configuration), over the seeds
that every variant has, with test shown alongside. Also prints the audio-credit diagnostic for Shapley runs.

  python tools/val_compare.py runs/fav gt gt_uniform gt_softmax gt_conf gt_nonash moe fuse_concat
"""
import json
import re
import sys
from pathlib import Path

import numpy as np


def seeds(root, name):
    out = {}
    for d in Path(root).glob(f"{name}_s*"):
        m = re.fullmatch(rf"{re.escape(name)}_s(\d+)", d.name)
        if m and (d / "test_metrics.json").exists() and (d / "history.json").exists():
            out[int(m.group(1))] = d
    return out


def row(d):
    tm = json.load(open(d / "test_metrics.json"))
    hist = {h["epoch"]: h for h in json.load(open(d / "history.json"))}
    v = hist[tm["best_epoch"]]["val"]
    t4, tb = tm["metrics"]["four_class"], tm["metrics"]["binary"]
    return {"val_bal": v["bal_acc"], "val_f1": v["macro_f1"], "val_auc": v.get("bin_auc") or np.nan,
            "test_bal": t4["bal_acc"], "test_f1": t4["macro_f1"], "test_auc": tb.get("auc", np.nan)}


def audio_credit(d):
    """Mean fusion weight on the 3 audio players per true class, and how real videos are misread."""
    p = np.load(d / "test_preds.npz")
    if p["alpha"].ndim != 2 or p["alpha"].shape[1] != 6:
        return None
    y, w, pred = p["labels"], p["alpha"], p["probs"].argmax(1)
    wa = [float(w[y == c, 3:].sum(1).mean()) for c in range(4)]
    real = y == 0
    return wa, float((pred[real] == 0).mean()), float((pred[real] == 1).mean())


def main():
    root, names = sys.argv[1], sys.argv[2:]
    S = {n: seeds(root, n) for n in names}
    common = sorted(set.intersection(*[set(s) for s in S.values() if s])) if any(S.values()) else []
    print(f"seeds common to all variants: {common}\n")
    keys = ["val_bal", "val_f1", "val_auc", "test_bal", "test_f1", "test_auc"]
    print(f"{'variant':<16}" + "".join(f"{k:>16}" for k in keys))
    for n in names:
        rs = [row(S[n][s]) for s in common if s in S[n]]
        if not rs:
            print(f"{n:<16}  (no finished runs)"); continue
        cells = []
        for k in keys:
            x = np.array([r[k] for r in rs], float) * 100
            cells.append(f"{np.nanmean(x):7.2f} ± {(np.nanstd(x, ddof=1) if len(x) > 1 else 0.0):5.2f}")
        print(f"{n:<16}" + "".join(f"{c:>16}" for c in cells))
    print("\naudio credit (sum of fusion weight on A_syl,A_word,A_sent) per TRUE class, test set:")
    print(f"{'run':<20}{'RVRA':>8}{'RVFA':>8}{'FVRA':>8}{'FVFA':>8}{'real recall':>13}{'real->RVFA':>12}")
    for n in names:
        for s in common:
            if s in S[n] and (r := audio_credit(S[n][s])):
                wa, rec, conf = r
                print(f"{S[n][s].name:<20}" + "".join(f"{x:8.3f}" for x in wa) + f"{rec:13.3f}{conf:12.3f}")


if __name__ == "__main__":
    main()
