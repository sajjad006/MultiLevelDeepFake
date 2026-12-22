"""
game_diag.py -- diagnostics of the learned coalition game for reviewer questions (no retraining, CPU is fine).

  python tools/game_diag.py "runs/fav/gt_c3_s[0-9]*"            # current model (value='info')
  python tools/game_diag.py "runs/fav/gtobs_c3_s[0-9]*"         # observable-value model (v(empty) = 0 by construction)

Reports, per run and pooled over seeds:
  * v(empty): the value of the empty coalition. Its input (all placeholders, neutral sync, zero mask) is the same for
    every clip, so it is one constant per model; it is computed here directly from the checkpoint.
  * sum_i phi_i = v(N) - v(empty) (efficiency) on the test set: mean / std / min / max.
  * fraction of negative Shapley credits per player, overall and per true class (fusion weights clip them to 0).
"""
import glob
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from game_theory import ShapleyFusion  # noqa: E402

PLAYERS = ["V_syl", "V_word", "V_phr", "A_syl", "A_word", "A_phr"]
CLS = ["RVRA", "RVFA", "FVRA", "FVFA"]


def empty_value(run):
    ck = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    f = ShapleyFusion(cfg["d"], 4, cfg.get("alloc", "proportional"), cfg.get("value", "info"))
    sd = {k[len("fusion."):]: v for k, v in ck["state"].items() if k.startswith("fusion.")}
    f.load_state_dict(sd, strict=False)
    f.eval()
    with torch.no_grad():
        T = torch.zeros(1, 6, cfg["d"])
        out = f(T, torch.full((1, 3), 0.5), torch.zeros(1, 3), torch.zeros(1, 6, dtype=torch.bool))
    return float(out["v"][0, f.empty]), cfg.get("value", "info")


def main():
    runs = sorted({r for g in sys.argv[1:] for r in glob.glob(g) if (Path(r) / "test_preds.npz").exists()})
    if not runs:
        sys.exit("no runs with test_preds.npz")
    allphi, ally, v0s = [], [], []
    print("| run | value | v(empty) | sum phi mean ± std [min, max] |\n|---|---|---|---|")
    for r in runs:
        d = np.load(Path(r) / "test_preds.npz", allow_pickle=True)
        phi, y = d["phi"], d["labels"].astype(int)
        v0, val = empty_value(r)
        v0s.append(v0)
        sp = phi.sum(1)
        print(f"| {Path(r).name} | {val} | {v0:.4f} | {sp.mean():.3f} ± {sp.std():.3f} [{sp.min():.3f}, {sp.max():.3f}] |")
        allphi.append(phi); ally.append(y)
    phi, y = np.concatenate(allphi), np.concatenate(ally)
    print(f"\nv(empty) over seeds: {np.mean(v0s):.4f} ± {np.std(v0s):.4f} nats (max possible log 4 = {math.log(4):.3f})")
    print("\n## fraction of negative Shapley credits (%)\n")
    print("| class | n | " + " | ".join(PLAYERS) + " | any player |\n|---|---|" + "---|" * 7)
    rows = [("all", np.ones(len(y), bool))] + [(c, y == i) for i, c in enumerate(CLS)]
    for name, m in rows:
        neg = (phi[m] < 0)
        print(f"| {name} | {m.sum()} | " + " | ".join(f"{100 * neg[:, j].mean():.1f}" for j in range(6))
              + f" | {100 * neg.any(1).mean():.1f} |")
    print(f"\nshare of total |phi| that is negative: {100 * np.abs(phi[phi < 0]).sum() / np.abs(phi).sum():.1f}%")


if __name__ == "__main__":
    main()
