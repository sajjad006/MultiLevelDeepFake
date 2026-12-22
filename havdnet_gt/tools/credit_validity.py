"""
credit_validity.py -- does the coalition value measure information about the label, or only confidence?
Inference only on trained checkpoints (no training). One full pass + one pass per removed player (7 passes).

  python tools/credit_validity.py --runs "runs_obs/fav/gt_c3_s[0-9]*" --split test --md credit_validity.md

For every coalition S (from the value network's own predictions p_theta(.|S)):
  v(S) = log C - H(p_bar_S)               observable value of the paper (label-free; used for fusion)
  g(S) = log C + log p_bar_S(y)           label-based log-likelihood gain (uses the true label; evaluation only)
         = log 4 + log p(y|S) for mixed coalitions, log 2 + log P(observed event | S) for unimodal ones; g(empty) = 0
  E_y~p*[g(S)] = v(S) exactly when p_bar_S is the true posterior; v - E[g] = sum_c (p_bar - p*) log p_bar is the
  miscalibration term, and since Shapley values are linear, phi(v) = phi(g) + phi(v - g).
Reports (mean ± std over seeds):
  R1 coalition accuracy (balanced, on the event the coalition can observe), ECE, mean v and mean g; rank correlation
     of v with accuracy and with g over the 63 coalitions; mean v(N) of correct vs misclassified clips
  R2 removal: drop of the classifier's true-class log-likelihood / 4c bal. acc. when one player is removed (the
     paper's missing-player rule), and rank correlation of these drops with the Shapley credit over class x player
  R3 calibration: ECE of the classifier (4-class top label, binary) and of the full / visual / audio coalitions
  R4 label-based credits phi^g = g W: per-class table, correlation with phi per player, sign agreement, and the
     share of |phi| that is the miscalibration term phi(v - g)
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import StoreDataset, collate, scan_store, to_device  # noqa: E402
from game_theory import A_FAKE, V_FAKE  # noqa: E402
from havdnet_v2 import HAVDNetV2  # noqa: E402

CLS = ["RVRA", "RVFA", "FVRA", "FVFA"]
CODE = ["V_syl", "V_word", "V_sent", "A_syl", "A_word", "A_sent"]
PAPER = {"V_syl": "V_syl", "V_word": "V_word", "V_sent": "V_phr", "A_syl": "A_syl", "A_word": "A_word", "A_sent": "A_phr"}
EPS = 1e-7


def load(run, split, dev, store=None, workers=6, bs=32):
    run = Path(run)
    ck = torch.load(run / "best.pt", map_location=dev, weights_only=False)
    targs, sp = ck["args"], json.load(open(run / "split.json"))
    store = store or targs["store"]
    infos = scan_store(store, targs.get("allow_smoke", False))
    by_key = {i["key"]: i for i in infos}
    keys = [k for k in sp["splits"][split] if k in by_key]
    model = HAVDNetV2(ck["cfg"], None).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    ds = StoreDataset(store, infos, keys, augment=False, mvocab=ck.get("method_vocab"),
                      crop_sec=targs.get("crop_sec", 0.0), xlsr_name=targs.get("xlsr_name", "xlsr"))
    return model, DataLoader(ds, bs, shuffle=False, collate_fn=collate, num_workers=workers)


@torch.no_grad()
def infer(model, dl, dev, drop=None):
    cap = {}
    h = model.fusion.register_forward_hook(lambda mod, i, o: cap.__setitem__("g", o))
    old = list(model.cfg.get("drop_players", ()))
    model.cfg["drop_players"] = old + ([drop] if drop else [])
    rec = {"y": [], "p": [], "coal": [], "phi": []}
    try:
        for b in dl:
            b = to_device(b, dev)
            o = model(b)
            rec["y"].append(b["label"].cpu())
            rec["p"].append(torch.softmax(o["logits"].float(), -1).cpu())
            if drop is None:
                rec["coal"].append(cap["g"]["coal_logp"].float().exp().cpu())
                rec["phi"].append(cap["g"]["phi"].float().cpu())
    finally:
        h.remove()
        model.cfg["drop_players"] = old
    return {k: torch.cat(v).numpy() for k, v in rec.items() if v}


def ece(conf, correct, bins=15):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def coalition_quantities(P, y, hasV, hasA):
    """P (N,64,4) coalition probabilities, y (N,) -> v, g (N,64), per-coalition acc / ece (64,)."""
    N, K, _ = P.shape
    yv, ya = np.isin(y, V_FAKE), np.isin(y, A_FAKE)
    v, g = np.zeros((N, K)), np.zeros((N, K))
    acc, ec = np.full(K, np.nan), np.full(K, np.nan)
    for k in range(K):
        p = np.clip(P[:, k], EPS, 1)
        if hasV[k] and hasA[k]:
            v[:, k] = math.log(4) + (p * np.log(p)).sum(1)
            g[:, k] = math.log(4) + np.log(p[np.arange(N), y])
            pred = p.argmax(1)
            acc[k] = balanced_accuracy_score(y, pred)
            ec[k] = ece(p.max(1), (pred == y).astype(float))
        elif hasV[k] or hasA[k]:
            q = np.clip(p[:, list(V_FAKE if hasV[k] else A_FAKE)].sum(1), EPS, 1 - EPS)
            t = yv if hasV[k] else ya
            v[:, k] = math.log(2) + q * np.log(q) + (1 - q) * np.log(1 - q)
            g[:, k] = math.log(2) + np.log(np.where(t, q, 1 - q))
            acc[k] = balanced_accuracy_score(t, q > 0.5)
            ec[k] = ece(np.maximum(q, 1 - q), ((q > 0.5) == t).astype(float))
    return v, g, acc, ec


def analyse(run, a, dev):
    model, dl = load(run, a.split, dev, a.store, a.workers, a.bs)
    fus = model.fusion
    masks = fus.masks.cpu().numpy()                                   # (64,6), same order as v and W
    W = fus.W.cpu().double().numpy()
    hasV, hasA = masks[:, :3].any(1), masks[:, 3:].any(1)
    full, vonly, aonly = fus.full, fus.v_only, fus.a_only
    base = infer(model, dl, dev)
    y, P = base["y"], base["coal"]
    v, g, acc, ec = coalition_quantities(P, y, hasV, hasA)
    phi_v, phi_g = v @ W, g @ W
    out = {"run": str(run), "split": a.split, "n": int(len(y)), "value_cfg": model.cfg.get("value", "info")}
    if out["value_cfg"] == "obs":
        out["check_phi_max_abs_diff"] = float(np.abs(phi_v - base["phi"]).max())
    # ---- R1 coalitions
    ne = masks.any(1)
    vbar, gbar = v.mean(0), g.mean(0)
    out["coalitions"] = [{"players": [PAPER[CODE[j]] for j in range(6) if masks[k, j]], "target":
                          "four classes" if hasV[k] and hasA[k] else ("video fake?" if hasV[k] else "audio fake?"),
                          "bal_acc": float(acc[k]), "ece": float(ec[k]), "v": float(vbar[k]), "g": float(gbar[k])}
                         for k in range(64) if ne[k]]
    out["rho_v_acc"] = float(spearmanr(vbar[ne], acc[ne]).statistic)
    out["rho_v_g"] = float(spearmanr(vbar[ne], gbar[ne]).statistic)
    pred = base["p"].argmax(1)
    ok = pred == y
    pN = P[:, full]
    okN = pN.argmax(1) == y                                           # the value network's own prediction from N
    out["confident_wrong_N"] = float(((pN.max(1) > 0.9) & ~okN).mean())
    ok_cls = ok
    ok = okN
    out["vN_correct"], out["vN_wrong"] = float(v[ok, full].mean()), float(v[~ok, full].mean()) if (~ok).any() else float("nan")
    out["gN_correct"], out["gN_wrong"] = float(g[ok, full].mean()), float(g[~ok, full].mean()) if (~ok).any() else float("nan")
    out["frac_wrong"] = float((~ok).mean())
    # ---- R3 calibration
    pb = 1 - base["p"][:, 0]
    out["ece_clf_4c"] = ece(base["p"].max(1), ok_cls.astype(float))
    out["ece_clf_bin"] = ece(np.maximum(pb, 1 - pb), ((pb > 0.5) == (y != 0)).astype(float))
    out["ece_N"], out["ece_NV"], out["ece_NA"] = float(ec[full]), float(ec[vonly]), float(ec[aonly])
    out["acc_N"], out["acc_NV"], out["acc_NA"] = float(acc[full]), float(acc[vonly]), float(acc[aonly])
    single = {CODE[j]: int(np.where((masks.sum(1) == 1) & masks[:, j])[0][0]) for j in range(6)}
    out["singletons"] = {PAPER[c]: {"bal_acc": float(acc[k]), "ece": float(ec[k]), "v": float(vbar[k]), "g": float(gbar[k])}
                         for c, k in single.items()}
    # ---- R4 label-based credits
    out["phi_v_class"] = {c: dict(zip([PAPER[x] for x in CODE], phi_v[y == i].mean(0).tolist())) for i, c in enumerate(CLS)}
    out["phi_g_class"] = {c: dict(zip([PAPER[x] for x in CODE], phi_g[y == i].mean(0).tolist())) for i, c in enumerate(CLS)}
    out["r_phi_player"] = {PAPER[CODE[j]]: float(pearsonr(phi_v[:, j], phi_g[:, j]).statistic) for j in range(6)}
    out["r_phi_mean"] = float(np.mean(list(out["r_phi_player"].values())))
    out["sign_agree"] = float((np.sign(phi_v) == np.sign(phi_g)).mean())
    out["miscal_share"] = float(np.abs(phi_v - phi_g).sum() / np.abs(phi_v).sum())
    # ---- R2 removal of one player (classifier level, the paper's missing-player rule)
    ll_full = np.log(np.clip(base["p"][np.arange(len(y)), y], EPS, 1))
    bal_full = balanced_accuracy_score(y, pred)
    drops, cells_phi, cells_drop, cells_vdrop = {}, [], [], []
    for j, c in enumerate(CODE):
        r = infer(model, dl, dev, drop=c)
        ll = np.log(np.clip(r["p"][np.arange(len(y)), y], EPS, 1))
        k_wo = int(np.where((masks.sum(1) == 5) & ~masks[:, j])[0][0])     # coalition N \ {i}
        vdrop = g[:, full] - g[:, k_wo]
        drops[PAPER[c]] = {"d_bal_acc": float((bal_full - balanced_accuracy_score(y, r["p"].argmax(1))) * 100),
                           "d_loglik": float((ll_full - ll).mean()), "d_g_valuenet": float(vdrop.mean())}
        for i in range(4):
            m = y == i
            cells_phi.append(phi_v[m, j].mean()); cells_drop.append((ll_full[m] - ll[m]).mean()); cells_vdrop.append(vdrop[m].mean())
    out["removal"] = drops
    out["rho_phi_drop"] = float(spearmanr(cells_phi, cells_drop).statistic)        # over 24 class x player cells
    out["rho_phi_vdrop"] = float(spearmanr(cells_phi, cells_vdrop).statistic)
    od = Path(run) / f"credit_validity_{a.split}"
    od.mkdir(exist_ok=True)
    json.dump(out, open(od / "summary.json", "w"), indent=1)
    return out


def msd(xs, k=1.0, d=2):
    xs = np.array([x for x in xs if x is not None and not np.isnan(x)], float) * k
    return "--" if not len(xs) else (f"{xs.mean():.{d}f} ± {xs.std(ddof=1):.{d}f}" if len(xs) > 1 else f"{xs.mean():.{d}f}")


def report(res, md):
    L = [f"# credit validity ({len(res)} runs, split {res[0]['split']}, value {res[0]['value_cfg']})", ""]
    L += ["## R1 / R3: coalitions (balanced acc. on the observable event, ECE, mean value v, mean label-based gain g)", "",
          "| coalition | target | bal. acc (%) | ECE (%) | v (nats) | g (nats) |", "|---|---|---|---|---|---|"]
    def row(name, tgt, get):
        L.append(f"| {name} | {tgt} | {msd([get(r)['bal_acc'] for r in res], 100, 1)} | {msd([get(r)['ece'] for r in res], 100, 1)} | "
                 f"{msd([get(r)['v'] for r in res], 1, 3)} | {msd([get(r)['g'] for r in res], 1, 3)} |")
    for nm, key, tgt in (("all six (N)", "N", "four classes"), ("visual (N_V)", "NV", "video fake?"), ("audio (N_A)", "NA", "audio fake?")):
        row(nm, tgt, lambda r, key=key: {"bal_acc": r[f"acc_{key}"], "ece": r[f"ece_{key}"],
                                         "v": next(c["v"] for c in r["coalitions"] if _match(c, key)),
                                         "g": next(c["g"] for c in r["coalitions"] if _match(c, key))})
    for p in PAPER.values():
        row(f"{{{p}}}", "video fake?" if p[0] == "V" else "audio fake?", lambda r, p=p: r["singletons"][p])
    L += ["", f"- Spearman(v, bal. acc) over 63 coalitions: {msd([r['rho_v_acc'] for r in res])}",
          f"- Spearman(v, g) over 63 coalitions: {msd([r['rho_v_g'] for r in res])}",
          f"- v(N) of clips the value network gets right / wrong from N: {msd([r['vN_correct'] for r in res], 1, 3)} / {msd([r['vN_wrong'] for r in res], 1, 3)} nats"
          f" (g: {msd([r['gN_correct'] for r in res], 1, 3)} / {msd([r['gN_wrong'] for r in res], 1, 3)}); misclassified {msd([r['frac_wrong'] for r in res], 100, 1)}%; wrong with confidence > 0.9: {msd([r['confident_wrong_N'] for r in res], 100, 2)}%",
          f"- classifier ECE: 4-class {msd([r['ece_clf_4c'] for r in res], 100, 1)}%, binary {msd([r['ece_clf_bin'] for r in res], 100, 1)}%", ""]
    L += ["## R2: removing one player (classifier, missing-player rule)", "",
          "| player | Δ 4c bal. acc (points) | Δ true-class log-lik (nats) | Δ g value net (nats) | mean φ (nats) |", "|---|---|---|---|---|"]
    for p in PAPER.values():
        L.append(f"| {p} | {msd([r['removal'][p]['d_bal_acc'] for r in res])} | {msd([r['removal'][p]['d_loglik'] for r in res], 1, 3)} | "
                 f"{msd([r['removal'][p]['d_g_valuenet'] for r in res], 1, 3)} | "
                 f"{msd([np.mean([r['phi_v_class'][c][p] for c in CLS]) for r in res], 1, 3)} |")
    L += ["", f"- Spearman(φ, Δ log-lik) over 24 class x player cells: {msd([r['rho_phi_drop'] for r in res])}",
          f"- Spearman(φ, Δ g of the value network) over 24 cells: {msd([r['rho_phi_vdrop'] for r in res])}", ""]
    L += ["## R4: label-based credits φ^g = g W", "",
          "| class | " + " | ".join(PAPER.values()) + " |", "|---|" + "---|" * 6]
    for c in CLS:
        L.append(f"| {c} | " + " | ".join(msd([r["phi_g_class"][c][p] for r in res], 1, 3) for p in PAPER.values()) + " |")
    L += ["", f"- Pearson(φ, φ^g) per clip, mean over players: {msd([r['r_phi_mean'] for r in res])}",
          f"- sign agreement φ vs φ^g: {msd([r['sign_agree'] for r in res], 100, 1)}%",
          f"- miscalibration share Σ|φ - φ^g| / Σ|φ|: {msd([r['miscal_share'] for r in res], 100, 1)}%"]
    if "check_phi_max_abs_diff" in res[0]:
        L.append(f"- check: max |φ recomputed - φ of the model| = {max(r['check_phi_max_abs_diff'] for r in res):.2e}")
    Path(md).write_text("\n".join(L) + "\n")
    print("\n".join(L))


def _match(c, key):
    s = set(c["players"])
    return {"N": len(s) == 6, "NV": s == {"V_syl", "V_word", "V_phr"}, "NA": s == {"A_syl", "A_word", "A_phr"}}[key]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--store", default=None)
    ap.add_argument("--md", default="credit_validity.md")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    runs = sorted({r for g in a.runs for r in glob.glob(g) if (Path(r) / "best.pt").exists()})
    if not runs:
        sys.exit("no runs with best.pt")
    res = []
    for r in runs:
        f = Path(r) / f"credit_validity_{a.split}" / "summary.json"
        res.append(json.load(open(f)) if f.exists() else analyse(r, a, a.device))
        print(f"[done] {r}")
    report(res, a.md)


if __name__ == "__main__":
    main()
