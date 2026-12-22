"""
ext_compare.py -- our models vs the external LipForensics baseline on the SAME test clips (key intersection):
  bin AUC   : real (RVRA) vs any fake            -- our headline binary metric
  video AUC : "is the video fake?" (FVRA+FVFA)   -- the task a video-only detector is built for
Our models score the video question with p(FVRA)+p(FVFA) of the full audio-visual model; LipForensics with its logit.
On PolyGlotFake every fake has fake video, so both columns coincide.

  python tools/ext_compare.py runs/fav --ours gt_c3 moe_c3 fuse_concat_c3 fuse_xattn_c3 fuse_transformer_c3 \
         --ext ext_lipforensics_c3 ext_lipforensics_ff_zeroshot
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    i = np.nanargmin(np.abs(1 - tpr - fpr))
    return (fpr[i] + 1 - tpr[i]) / 2


def load(run, ours):
    d = np.load(Path(run) / "test_preds.npz", allow_pickle=True)
    keys, y = d["keys"].astype(str), d["labels"].astype(int)
    if ours:
        p = d["probs"]
        return keys, y, 1 - p[:, 0], p[:, 2] + p[:, 3]
    return keys, y, d["score"], d["score"]


def scores(keys, y, s_bin, s_vid, keep):
    m = np.isin(keys, list(keep))
    y, s_bin, s_vid = y[m], s_bin[m], s_vid[m]
    yb, yv = (y != 0).astype(int), np.isin(y, [2, 3]).astype(int)
    out = {"n": int(m.sum())}
    if 0 < yb.sum() < len(yb):
        out["bin"], out["eer"] = roc_auc_score(yb, s_bin), eer(yb, s_bin)
    if 0 < yv.sum() < len(yv):
        out["vid"] = roc_auc_score(yv, s_vid)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--ours", nargs="+", default=[])
    ap.add_argument("--ext", nargs="+", default=[])
    a = ap.parse_args()
    R = Path(a.root)
    groups = {}
    for n in a.ours:
        groups[(n, True)] = sorted(r for r in R.glob(f"{n}_s[0-9]*") if (r / "test_preds.npz").exists())
    for n in a.ext:
        rs = sorted(r for r in R.glob(f"{n}_s[0-9]*") if (r / "test_preds.npz").exists())
        groups[(n, False)] = rs or ([R / n] if (R / n / "test_preds.npz").exists() else [])
    loaded = {k: [load(r, k[1]) for r in v] for k, v in groups.items() if v}
    if not loaded:
        print("no runs found"); return
    common = set.intersection(*[set(x[0]) for v in loaded.values() for x in v])
    f = lambda v: f"{np.mean(v) * 100:.2f} ± {(np.std(v, ddof=1) if len(v) > 1 else 0.0) * 100:.2f}" if v else "-"
    print(f"\n## external baseline vs ours ({R.name}, 3-s protocol, {len(common)} common test clips)\n")
    print("| model | n_seeds | binary AUC (real=RVRA) | binary EER | video-fake AUC |\n|---|---|---|---|---|")
    for (n, ours), xs in loaded.items():
        r = [scores(*x, common) for x in xs]
        print(f"| {n}{'' if ours else ' (external)'} | {len(r)} | {f([z['bin'] for z in r if 'bin' in z])} | "
              f"{f([z['eer'] for z in r if 'eer' in z])} | {f([z['vid'] for z in r if 'vid' in z])} |")


if __name__ == "__main__":
    main()
