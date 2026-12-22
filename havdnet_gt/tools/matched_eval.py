"""
matched_eval.py -- re-score EXISTING test predictions on a test population in which the metadata shortcut carries no
information (inverse-propensity weighting). No retraining, CPU only, ~1 min.

  p(y | metadata) is fit on the TRAIN split (duration, audio length, A/V length mismatch, #frames, #words, speech
  rate, face rate). Each test video gets weight 1 / p(y_true | metadata), clipped at --clip. In the weighted test
  set the metadata are (approximately) independent of the class, so a model that relied on them falls toward chance
  while a model that relies on the faces / voices / sync keeps its score. The script prints a sanity row: the
  metadata classifiers themselves, scored with the same weights (should be near 25% / 50 AUC).

  python tools/matched_eval.py --store /root/store_fav --split runs/fav/gt_s0/split.json \
         --runs "runs/fav/gt_s[0-9]*" "runs/fav/moe_s[0-9]*" "runs/fav/fuse_concat_s[0-9]*" ...
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shortcut_check import features  # noqa: E402

import json  # noqa: E402


def wbal(y, pred, w):
    rec = [(w[y == c] * (pred[y == c] == c)).sum() / w[y == c].sum() for c in range(4) if (y == c).any()]
    return float(np.mean(rec))


def wauc(y, score, w):
    yb = (y != 0).astype(int)
    return float(roc_auc_score(yb, score, sample_weight=w)) if 0 < yb.sum() < len(yb) else float("nan")


def ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum())


def proba4(clf, X):
    p = clf.predict_proba(X)
    out = np.zeros((len(X), 4)); out[:, clf.classes_] = p
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="globs, one table row per glob")
    ap.add_argument("--clip", type=float, default=50.0, help="max weight (variance control)")
    a = ap.parse_args()
    sp = json.load(open(a.split))["splits"]
    F = {}
    for part in ("train", "test"):
        for k in sp[part]:
            F[k] = features(a.store, k)
    names = list(next(iter(F.values()))[1])
    X = lambda ks: np.array([[F[k][1][n] for n in names] for k in ks])
    Y = lambda ks: np.array([F[k][0] for k in ks])
    Xtr, ytr = X(sp["train"]), Y(sp["train"])
    prop = HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=0).fit(Xtr, ytr)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(Xtr, ytr)

    te = sp["test"]
    Xte, yte = X(te), Y(te)
    p = proba4(prop, Xte)
    w = 1.0 / np.clip(p[np.arange(len(yte)), yte], 1.0 / a.clip, 1.0)
    W = dict(zip(te, w))
    print("effective sample size per class (unweighted n -> weighted ESS):  " +
          "  ".join(f"{c}: {(yte == c).sum()}->{ess(w[yte == c]):.0f}" for c in range(4)))
    print("\n| row | n_seeds | 4-class bal. acc (orig) | 4-class bal. acc (matched) | binary AUC (orig) | binary AUC (matched) |")
    print("|---|---|---|---|---|---|")
    for name, clf in (("metadata-only GBDT (sanity)", prop), ("metadata-only logistic (sanity)", lr)):
        q = proba4(clf, Xte)
        ones = np.ones(len(yte))
        print(f"| {name} | - | {wbal(yte, q.argmax(1), ones) * 100:.2f} | {wbal(yte, q.argmax(1), w) * 100:.2f} | "
              f"{wauc(yte, 1 - q[:, 0], ones) * 100:.2f} | {wauc(yte, 1 - q[:, 0], w) * 100:.2f} |")
    for g in a.runs:
        runs = sorted(r for r in glob.glob(g) if (Path(r) / "test_preds.npz").exists())
        if not runs:
            continue
        cells = {k: [] for k in ("bo", "bm", "ao", "am")}
        for r in runs:
            pr = np.load(Path(r) / "test_preds.npz")
            keep = np.array([k in W for k in pr["keys"]])
            y, pb = pr["labels"][keep], pr["probs"][keep]
            ww = np.array([W[k] for k in pr["keys"][keep]]); ones = np.ones(len(y))
            cells["bo"].append(wbal(y, pb.argmax(1), ones)); cells["bm"].append(wbal(y, pb.argmax(1), ww))
            cells["ao"].append(wauc(y, 1 - pb[:, 0], ones)); cells["am"].append(wauc(y, 1 - pb[:, 0], ww))
        f = lambda v: f"{np.mean(v) * 100:.2f} ± {(np.std(v, ddof=1) if len(v) > 1 else 0.0) * 100:.2f}"
        label = Path(g).name.replace("_s[0-9]*", "").replace("_s*", "")
        print(f"| {label} | {len(runs)} | {f(cells['bo'])} | {f(cells['bm'])} | {f(cells['ao'])} | {f(cells['am'])} |")


if __name__ == "__main__":
    main()
