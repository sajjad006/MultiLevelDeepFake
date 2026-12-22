"""
holdout_table.py -- the unseen-generator table that belongs in the paper: for each held-out generator, detection of
the UNSEEN generator's test videos vs real test videos (AUC, EER, % flagged fake), mean ± std over seeds.

  python tools/holdout_table.py runs/fav            # markdown to stdout
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    root = Path(sys.argv[1])
    G = defaultdict(list)
    for d in sorted(root.glob("lomo_*_s*")):
        m = re.fullmatch(r"lomo_([^_]+)_(.+)_s(\d+)", d.name)    # generator names contain no "_"
        f = d / "test_metrics.json"
        if not (m and f.exists()):
            continue
        h = json.load(open(f)).get("holdout")
        if h:
            G[(m.group(1), m.group(2))].append(h)
    if not G:
        print("no LOMO runs with holdout{}"); return
    fmt = lambda xs: f"{np.nanmean(xs) * 100:.2f} ± {(np.nanstd(xs, ddof=1) if len(xs) > 1 else 0.0) * 100:.2f}" if xs else "-"
    print(f"\n## unseen generator vs real ({root.name}): only the held-out generator's videos and the real videos are scored\n")
    print("| held-out | model | n_seeds | n_unseen | AUC | EER | flagged fake (%) |\n|---|---|---|---|---|---|---|")
    for (gen, model), hs in sorted(G.items()):
        print(f"| {gen} | {model} | {len(hs)} | {hs[0]['n_unseen']} | "
              f"{fmt([h.get('auc_unseen_vs_real', np.nan) for h in hs])} | "
              f"{fmt([h.get('eer_unseen_vs_real', np.nan) for h in hs])} | "
              f"{fmt([h['unseen_detected_as_fake'] for h in hs])} |")


if __name__ == "__main__":
    main()
