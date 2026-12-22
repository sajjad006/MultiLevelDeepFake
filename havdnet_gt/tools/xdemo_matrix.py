"""
xdemo_matrix.py -- the paper's ethnicity x gender table: rows = training subgroup (runs xdemo_<Eth>_<gender>_<tag>_s0,
trained on one ethnicity x gender), columns = test subgroup (per-demographic breakdown of test_metrics.json).
Cell = 4-class balanced accuracy / macro-F1 (%). Test counts per class are printed because they are small.

  python tools/xdemo_matrix.py runs/fav c3
"""
import json
import sys
from pathlib import Path

ETH = ["African", "Asian (East)", "Asian (South)", "Caucasian (American)", "Caucasian (European)"]
SHORT = {"African": "African", "Asian (East)": "East Asian", "Asian (South)": "South Asian",
         "Caucasian (American)": "American", "Caucasian (European)": "European"}


def main():
    root, tag = Path(sys.argv[1]), sys.argv[2]
    res, counts = {}, {}
    for e in ETH:
        for g in ("men", "women"):
            f = root / f"xdemo_{''.join(c for c in e if c.isalpha())}_{g}_{tag}_s0" / "test_metrics.json"
            if f.exists():
                demo = json.load(open(f))["breakdowns"]["demographic"]
                res[(e, g)] = demo
                for k, r in demo.items():
                    counts[k] = r["n_per_class"]
    if not res:
        print("no xdemo runs found"); return
    print(f"\n## cross-demographic: train on one ethnicity x gender, test on each (4c bal.acc / macro-F1, {tag})\n")
    for gtr in ("men", "women"):
        for gte in ("men", "women"):
            print(f"\n**{gtr.title()} -> {gte.title()}**\n")
            print("| train \\ test | " + " | ".join(SHORT[e] for e in ETH) + " |\n|---|" + "---|" * len(ETH))
            for etr in ETH:
                d = res.get((etr, gtr))
                cells = []
                for ete in ETH:
                    r = (d or {}).get(f"{ete}|{gte}")
                    cells.append(f"{r['bal_acc'] * 100:.1f} / {r['macro_f1'] * 100:.1f}" if r else "-")
                print(f"| {SHORT[etr]} | " + " | ".join(cells) + " |")
    print("\ntest clips per subgroup [RVRA, RVFA, FVRA, FVFA]: " +
          "; ".join(f"{k} {v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
