"""
make_split_file.py -- write a split.json (same format train.py writes) BEFORE any training, so the shortcut checks
and every run of a dataset share one leakage-safe split.

  python tools/make_split_file.py --store /root/store_pgf --group_by group --out runs/pgf/split.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import CLASS_NAMES  # noqa: E402
from data import make_split, scan_store  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group_by", default="group", choices=["identity", "component", "group"])
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow_smoke", action="store_true")
    a = ap.parse_args()
    infos = scan_store(a.store, a.allow_smoke)
    by = {i["key"]: i for i in infos}
    sp = make_split(infos, a.test_size, a.val_frac, a.seed, a.group_by)
    for part, keys in sp.items():
        c = Counter(by[k]["label"] for k in keys)
        g = len({by[k].get(a.group_by if a.group_by != "component" else "identity") for k in keys})
        print(f"  {part:5s} n={len(keys):6d} groups={g:4d}  " + "  ".join(f"{CLASS_NAMES[i][:12]}={c.get(i, 0)}" for i in range(4)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"base_splits": sp, "splits": sp, "args": vars(a), "method_vocab": None}, open(a.out, "w"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
