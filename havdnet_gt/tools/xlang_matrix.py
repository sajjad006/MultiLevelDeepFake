"""
xlang_matrix.py -- cross-lingual matrix: rows = language the model was TRAINED on (runs <prefix>_<Lang>_*),
columns = language of the TEST videos (per-language breakdown in test_metrics.json). Cell = binary AUC (EER).

  python tools/xlang_matrix.py runs/pgf xlang_ c3
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    root, prefix = Path(sys.argv[1]), sys.argv[2]
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    cells, langs = defaultdict(list), set()
    for d in sorted(root.glob(f"{prefix}*_s*")):
        m = re.fullmatch(rf"{re.escape(prefix)}([A-Za-z]+)(?:_{re.escape(tag)})?_s(\d+)", d.name) if tag else \
            re.fullmatch(rf"{re.escape(prefix)}([A-Za-z]+)_s(\d+)", d.name)
        f = d / "test_metrics.json"
        if not (m and f.exists()):
            continue
        for L, r in json.load(open(f))["breakdowns"]["language"].items():
            cells[(m.group(1), L)].append((r.get("bin_auc", np.nan), r.get("bin_eer", np.nan), r["n_per_class"]))
            langs.add(L)
    trained = sorted({k[0] for k in cells})
    if not trained:
        print("no cross-lingual runs found"); return
    cols = sorted(langs)
    print(f"\n## cross-lingual matrix (binary AUC, EER in brackets; rows = training language)\n")
    print("| train \\ test | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    for t in trained:
        row = []
        for L in cols:
            v = cells.get((t, L))
            row.append(f"{np.nanmean([x[0] for x in v]) * 100:.1f} ({np.nanmean([x[1] for x in v]) * 100:.1f})" if v else "-")
        print(f"| {t} | " + " | ".join(row) + " |")
    n = {L: next(x[2] for (t, l), v in cells.items() if l == L for x in v) for L in cols}
    print("\ntest videos per language [real, -, -, fake]: " + ", ".join(f"{L} {n[L]}" for L in cols))


if __name__ == "__main__":
    main()
