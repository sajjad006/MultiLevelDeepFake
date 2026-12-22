"""
missing_rescore.py -- re-score the saved missing-modality predictions (eval_drop_a / eval_drop_v / preds.npz) on the
question the remaining modality can actually answer. CPU only, no re-inference.

  audio removed -> "is the VIDEO fake?"  (positives FVRA+FVFA, score p(FVRA)+p(FVFA))
  video removed -> "is the AUDIO fake?"  (positives RVFA+FVFA, score p(RVFA)+p(FVFA))

Also prints the usual binary AUC (real = RVRA, score 1 - p(RVRA)), whose ceiling is below 100 with a modality missing
(e.g. RVFA cannot be told from RVRA without audio). Bal. acc thresholds the marginal at 0.5.

  python tools/missing_rescore.py runs/fav "gt_c3" "gt_uniform_c3" "gtu_coalfull_c3" "gtu_plain_c3" "moe_c3" ...
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

TASK = {"drop_a": ("video fake?", [2, 3]), "drop_v": ("audio fake?", [1, 3])}


def score(f, pos):
    d = np.load(f)
    y, p = d["labels"], d["probs"]
    t = np.isin(y, pos).astype(int)
    m = p[:, pos].sum(1)
    out = {"task_auc": roc_auc_score(t, m), "task_bal": balanced_accuracy_score(t, (m > 0.5).astype(int))}
    yb = (y != 0).astype(int)
    out["bin_auc"] = roc_auc_score(yb, 1 - p[:, 0])
    return out


def main():
    root, names = Path(sys.argv[1]), sys.argv[2:]
    fmt = lambda v: f"{np.mean(v) * 100:.2f} ± {(np.std(v, ddof=1) if len(v) > 1 else 0.0) * 100:.2f}"
    for tag, (q, pos) in TASK.items():
        print(f"\n## {tag}: identifiable task = {q}\n")
        print("| model | n | task AUC | task bal. acc | binary AUC (real=RVRA) |\n|---|---|---|---|---|")
        for n in names:
            fs = sorted(root.glob(f"{n}_s[0-9]*/eval_{tag}/preds.npz"))
            if not fs:
                continue
            r = [score(f, pos) for f in fs]
            print(f"| {n} | {len(r)} | {fmt([x['task_auc'] for x in r])} | {fmt([x['task_bal'] for x in r])} | "
                  f"{fmt([x['bin_auc'] for x in r])} |")


if __name__ == "__main__":
    main()
