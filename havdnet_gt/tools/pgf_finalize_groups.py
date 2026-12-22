"""
pgf_finalize_groups.py -- final leakage-safe split groups for PolyGlotFake, written into the feature store.

1. copies the manifest's label / method / group / demographic fields into every <store>/<key>/meta.json
   (so a store preprocessed from an older manifest needs no re-extraction);
2. merges source-video groups whose REAL clips show the same face: mean ArcFace embedding per real clip,
   cosine > --thr links two groups (union-find). The source-video grouping from the JSON catches clips cut from
   one YouTube video; this also catches one presenter appearing in several videos / channels.
   Fakes follow their source clip's group. The pre-merge group is kept as meta["group_src"].

  python tools/pgf_finalize_groups.py --manifest pgf_manifest.csv --store /root/store_pgf --dry_run   # report
  python tools/pgf_finalize_groups.py --manifest pgf_manifest.csv --store /root/store_pgf             # write
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import video_key  # noqa: E402

FIELDS = ("label", "label_str", "identity", "group", "src_clip", "n_characters", "language", "source_language",
          "method", "audio_method", "video_method", "gender", "age", "lang_code", "unknown_method", "method_from_csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--thr", type=float, default=0.5, help="ArcFace cosine to call two real clips the same person")
    ap.add_argument("--split_named", action="store_true",
                    help="named-source groups (e.g. 'CGTN news') hold many presenters: split them into per-clip groups and "
                         "let the face merge re-join clips of the same person (finer, still leakage-safe)")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    store = Path(a.store)
    rows = list(csv.DictReader(open(a.manifest)))
    by_key = {video_key(r["path"]): r for r in rows}
    present = {k: r for k, r in by_key.items() if (store / k / "meta.json").exists()}
    print(f"manifest {len(rows)} rows, {len(present)} preprocessed in {store}")

    # ---- face embedding per real clip
    emb, grp_of = {}, {}
    src_of = {}                                     # real clip -> its group; fakes follow their source clip
    for k, r in present.items():
        g = r["group"]
        if a.split_named and not g.startswith("pgf_yt_"):
            g = f"pgf_clip_{r.get('src_clip') or k}"
        grp_of[k] = g
        if int(r["label"]) != 0:
            continue
        d = store / k
        try:
            arc, ok = np.load(d / "arc.npy").astype(np.float32), np.load(d / "face_ok.npy")
        except FileNotFoundError:
            continue
        x = arc[ok.astype(bool)]
        if len(x) == 0:
            continue
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
        m = x.mean(0)
        emb[k] = m / (np.linalg.norm(m) + 1e-8)
    keys = sorted(emb)
    E = np.stack([emb[k] for k in keys]) if keys else np.zeros((0, 512))
    S = E @ E.T
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    links, near = 0, []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            gi, gj = grp_of[keys[i]], grp_of[keys[j]]
            if gi == gj:
                continue
            if S[i, j] > a.thr:
                if find(gi) != find(gj):
                    parent[find(gi)] = find(gj); links += 1
            elif S[i, j] > a.thr - 0.1:
                near.append((float(S[i, j]), keys[i], keys[j]))
    same = [S[i, j] for i in range(len(keys)) for j in range(i + 1, len(keys)) if grp_of[keys[i]] == grp_of[keys[j]]]
    # ---- diagnostics: is ArcFace sane, and which groups are "one person" vs "one channel with many people"?
    by_g = {}
    for i, k in enumerate(keys):
        by_g.setdefault(grp_of[k], []).append(i)
    rep = []
    for g, ix in by_g.items():
        if len(ix) < 2:
            continue
        sub = S[np.ix_(ix, ix)][np.triu_indices(len(ix), 1)]
        rep.append((g, len(ix), float(np.median(sub))))
    yt = [r for r in rep if r[0].startswith("pgf_yt_")]
    named = [r for r in rep if not r[0].startswith("pgf_yt_")]
    med = lambda rs: float(np.median([r[2] for r in rs])) if rs else float("nan")
    print(f"per-group median cos (groups with >= 2 real clips): YouTube-id groups n={len(yt)} median {med(yt):.3f}; "
          f"named-source groups n={len(named)} median {med(named):.3f}")
    for g, n, m in sorted(rep, key=lambda r: -r[1])[:8]:
        print(f"  group {g:<40} real clips {n:4d}   median within-group cos {m:+.3f}")
    rng = np.random.default_rng(0)
    if len(keys) > 10:
        ia, ib = rng.integers(0, len(keys), 4000), rng.integers(0, len(keys), 4000)
        rnd = S[ia[ia != ib], ib[ia != ib]]
        print(f"random pairs: median cos {np.median(rnd):.3f}, 99th pct {np.percentile(rnd, 99):.3f}  "
              f"(ArcFace: different people ~0-0.2, same person typically > 0.5)")
    diff_hi = np.sort([S[i, j] for i in range(len(keys)) for j in range(i + 1, len(keys))
                       if grp_of[keys[i]] != grp_of[keys[j]]])[-5:] if len(keys) > 1 else []
    print(f"real clips with faces: {len(keys)}   same-source-video pairs: median cos "
          f"{np.median(same) if same else float('nan'):.3f}   top cross-group cos: {np.round(diff_hi, 3).tolist()}")
    before = len(set(grp_of.values()))
    final = {k: find(g) for k, g in grp_of.items()}
    after = len(set(final.values()))
    sizes = Counter(final.values())
    print(f"face merges: {links}   groups {before} -> {after}   largest group {max(sizes.values())} videos "
          f"({max(sizes.values()) / len(final):.1%})")
    for c, k1, k2 in sorted(near, reverse=True)[:5]:
        print(f"  near-threshold (not merged) cos {c:.3f}: {k1} / {k2}")
    if a.dry_run:
        print("dry run: nothing written"); return
    for k, r in present.items():
        f = store / k / "meta.json"
        m = json.load(open(f))
        m.update({x: r[x] for x in FIELDS if x in r})
        m["label"] = int(r["label"])
        m["group_src"], m["group"] = r["group"], final[k]
        tmp = f.with_suffix(".tmp")
        json.dump(m, open(tmp, "w")); os.replace(tmp, f)
    print(f"updated {len(present)} meta.json files")


if __name__ == "__main__":
    main()
