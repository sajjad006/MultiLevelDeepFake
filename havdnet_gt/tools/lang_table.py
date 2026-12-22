"""
lang_table.py -- per-language results of models trained on ALL languages (paper's language-wise PolyGlotFake table):
binary balanced accuracy, AUC and EER per test language, mean +- sample std over seeds, with test counts.

  python tools/lang_table.py "runs/pgf/gt_c3_s[0-9]*" "runs/pgf/moe_c3_s[0-9]*"
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    print("\n## per-language test results, trained on all languages (binary bal.acc / AUC / EER, %)\n")
    print("| model | n_seeds | language | n real / fake | bal. acc | AUC | EER |\n|---|---|---|---|---|---|---|")
    for g in sys.argv[1:]:
        runs = sorted(r for r in glob.glob(g) if (Path(r) / "test_metrics.json").exists())
        if not runs:
            continue
        cells, counts = defaultdict(list), {}
        for r in runs:
            for L, d in json.load(open(Path(r) / "test_metrics.json"))["breakdowns"]["language"].items():
                cells[L].append((d.get("bin_bal_acc", np.nan), d.get("bin_auc", np.nan), d.get("bin_eer", np.nan)))
                counts[L] = (d["n_per_class"][0], sum(d["n_per_class"][1:]))
        f = lambda xs: f"{np.nanmean(xs) * 100:.2f} ± {(np.nanstd(xs, ddof=1) if len(xs) > 1 else 0.0) * 100:.2f}"
        name = Path(g).name.replace("_s[0-9]*", "")
        for L in sorted(cells):
            v = np.array(cells[L])
            print(f"| {name} | {len(runs)} | {L} | {counts[L][0]} / {counts[L][1]} | {f(v[:, 0])} | {f(v[:, 1])} | {f(v[:, 2])} |")


if __name__ == "__main__":
    main()
