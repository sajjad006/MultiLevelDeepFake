"""
shortcut_check.py -- can trivial metadata (no faces, no voices, no sync) predict the labels? If yes, the model can
cheat through them, and the paper must say so and control for it.

Features per video: video duration, audio duration, audio-video length mismatch, fps, #frames, #words, speech rate,
face-detection rate. A gradient-boosted classifier is fit on the TRAIN split and scored on the TEST split
(same identity-grouped split as the models). Also prints per-class medians.

  python tools/shortcut_check.py --store /root/store_fav --split runs/fav/gt_s0/split.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

CLASSES = ["RVRA", "RVFA", "FVRA", "FVFA"]


def features(store, key):
    d = Path(store) / key
    m, al = json.load(open(d / "meta.json")), json.load(open(d / "align.json"))
    dur, asec = float(m["duration_sec"]), float(m.get("audio_sec", m["duration_sec"]))
    nw = len(al.get("words", []))
    return int(m["label"]), {
        "video_sec": dur, "audio_sec": asec, "av_len_diff": asec - dur, "fps": float(m["fps"]),
        "n_frames": float(m["n_frames"]), "n_words": float(nw), "words_per_sec": nw / max(asec, 1e-3),
        "face_ok_frac": float(m.get("face_ok_frac", 1.0))}


def window_features(store, key, crop):
    """what is left for the model to see under --crop_sec: counts inside the centred window (eval placement)"""
    d = Path(store) / key
    m, al = json.load(open(d / "meta.json")), json.load(open(d / "align.json"))
    span = min(float(m["duration_sec"]), float(m.get("audio_sec", m["duration_sec"])))
    if span < crop:
        return int(m["label"]), None
    lo = (span - crop) / 2; hi = lo + crop
    nw = sum(w["start"] >= lo and w["end"] <= hi for w in al.get("words", []))
    ns = sum(w["start"] >= lo and w["end"] <= hi for w in al.get("syllables", []))
    return int(m["label"]), {"words_in_window": float(nw), "syllables_in_window": float(ns)}


def fit_eval(Xtr, ytr, Xte, yte):
    clf = HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=0).fit(Xtr, ytr)
    p = clf.predict_proba(Xte)
    full = np.zeros((len(Xte), 4)); full[:, clf.classes_] = p
    bal = balanced_accuracy_score(yte, full.argmax(1))
    yb = (yte != 0).astype(int)
    auc = roc_auc_score(yb, 1 - full[:, 0]) if 0 < yb.sum() < len(yb) else float("nan")
    return bal, auc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--split", required=True, help="split.json written by train.py")
    ap.add_argument("--crop_sec", default=None,
                    help="comma list, e.g. 3,4,5: report clips kept per class and what still leaks under that crop")
    a = ap.parse_args()
    sp = json.load(open(a.split))["splits"]
    if a.crop_sec:
        for crop in (float(x) for x in a.crop_sec.split(",")):
            data = {}
            for part in ("train", "test"):
                rows = [window_features(a.store, k, crop) for k in sp[part]]
                tot = Counter(r[0] for r in rows)
                rows_k = [r for r in rows if r[1] is not None]
                kept = Counter(r[0] for r in rows_k)
                if part == "test":
                    print(f"\ncrop {crop:g}s  test clips kept per class: " +
                          "  ".join(f"{CLASSES[c]} {kept[c]}/{tot[c]}" for c in range(4)))
                names = list(rows_k[0][1])
                data[part] = (np.array([[r[1][n] for n in names] for r in rows_k]), np.array([r[0] for r in rows_k]))
            (Xtr, ytr), (Xte, yte) = data["train"], data["test"]
            bal, auc = fit_eval(Xtr, ytr, Xte, yte)
            print(f"  residual leak (counts inside the window): 4-class bal.acc {bal * 100:.2f}   binary AUC {auc * 100:.2f}")
        return
    data = {}
    for part in ("train", "test"):
        rows = [features(a.store, k) for k in sp[part]]
        names = list(rows[0][1])
        data[part] = (np.array([[r[1][n] for n in names] for r in rows]), np.array([r[0] for r in rows]))
    (Xtr, ytr), (Xte, yte) = data["train"], data["test"]

    print("per-class median (test split):")
    print(f"{'feature':<15}" + "".join(f"{c:>10}" for c in CLASSES))
    for j, n in enumerate(names):
        print(f"{n:<15}" + "".join(f"{np.median(Xte[yte == c, j]) if (yte == c).any() else float('nan'):10.3f}"
                                    for c in range(4)))
    print("\nmetadata-only classifier, train -> test   (4-class chance = 25% bal. acc; binary chance AUC = 50)")
    bal, auc = fit_eval(Xtr, ytr, Xte, yte)
    print(f"{'ALL features':<15} 4-class bal.acc {bal * 100:6.2f}   binary AUC {auc * 100:6.2f}")
    for j, n in enumerate(names):
        bal, auc = fit_eval(Xtr[:, [j]], ytr, Xte[:, [j]], yte)
        print(f"{n:<15} 4-class bal.acc {bal * 100:6.2f}   binary AUC {auc * 100:6.2f}")


if __name__ == "__main__":
    main()
