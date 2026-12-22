"""
progress.py -- live dashboard for run_all.sh (runs in a second terminal; read-only).

  watch -n 20 python progress.py                          # defaults: DATASETS="fav pgf" SEEDS=5 ABL_SEEDS=3 TIER=1
  watch -n 20 "DATASETS=fav python progress.py"           # match whatever you passed to run_all.sh
Shows: overall training progress with an ETA, every running job with its epoch/step and ETA,
recent failures, and evaluation counts.
"""
import glob
import os
import re
import time
from pathlib import Path

RUNS, LOGS = os.environ.get("RUNS", "runs"), "logs"
DATASETS = os.environ.get("DATASETS", "fav pgf").split()
SEEDS, ABL, TIER, PAR = (int(os.environ.get(k, d)) for k, d in (("SEEDS", 5), ("ABL_SEEDS", 3), ("TIER", 1), ("PAR", 2)))


def planned():
    n = 0
    for ds in DATASETS:
        n += 2 * SEEDS + ABL * (3 + 4 + 1)                     # gt, moe | fuse x3, gt ablations x4, moe_gfeat
        n += (4 if ds == "fav" else 2) * 2 * ABL               # unseen generators, gt + moe
        if TIER >= 2:
            n += ABL * (2 + 3 + 3 + 2)                         # nosync/noentropy, metrics, scales, modalities
            n += 10 if ds == "fav" else 7 + 5 * ABL            # cross-demographic | cross-lingual + unseen TTS
    return n


def parse_log(path):
    txt = Path(path).read_text(errors="ignore").splitlines()[-400:]
    step = epoch = None
    epoch_secs = []
    for line in txt:
        m = re.search(r"step (\d+)/(\d+) epoch (\d+)/(\d+).*elapsed (\d+)s", line)
        if m:
            step = tuple(int(x) for x in m.groups())
        m = re.match(r"E(\d+) .*\((\d+(?:\.\d+)?)s\)", line)
        if m:
            epoch = int(m.group(1)); epoch_secs.append(float(m.group(2)))
    last_val = next((l for l in reversed(txt) if l.startswith("E")), "")
    val = re.search(r"val (bal_acc=[\d.]+ F1=[\d.]+)", last_val)
    return step, epoch, epoch_secs, val.group(1) if val else "", txt[-1] if txt else ""


def fmt(sec):
    sec = max(0, int(sec))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def main():
    done = sorted(glob.glob(f"{RUNS}/*/*/test_metrics.json"))
    started = [d for d in glob.glob(f"{RUNS}/*/*") if Path(d).is_dir()]
    now = time.time()
    logs = sorted(glob.glob(f"{LOGS}/*_s[0-9]*.log"), key=os.path.getmtime)
    finished_names = {f"{Path(p).parent.parent.name}_{Path(p).parent.name}" for p in done}
    running, failed, durations = [], [], []
    for lg in logs:
        name = Path(lg).stem
        if name.startswith(("eval_", "cstore_", "preprocess", "latency")):
            continue
        tail = Path(lg).read_text(errors="ignore")[-3000:]
        last_line = tail.strip().splitlines()[-1] if tail.strip() else ""
        if name in finished_names:
            continue
        if "Traceback" in tail or "empty train/val" in tail or "Error" in last_line:
            failed.append(name)
        elif now - os.path.getmtime(lg) < 900:
            running.append(lg)
    for p in done:                                          # run duration = split.json (start) -> test_metrics.json (end)
        sp = Path(p).parent / "split.json"
        if sp.exists():
            durations.append(os.path.getmtime(p) - os.path.getmtime(sp))
    total = planned()
    avg = sorted(durations)[len(durations) // 2] if durations else None
    print(f"=== run_all progress  {time.strftime('%H:%M:%S')}   datasets={' '.join(DATASETS)} tier={TIER} "
          f"seeds={SEEDS}/{ABL} par={PAR}")
    pct = len(done) / max(total, 1)
    barw = 40
    print(f"training runs  [{'#' * int(barw * pct)}{'.' * (barw - int(barw * pct))}] {len(done)}/{total} "
          f"({pct:.0%})   running {len(running)}   failed {len(failed)}")
    if avg:
        left = max(total - len(done) - len(running), 0)
        print(f"median run {fmt(avg)}  ->  ETA for remaining training ≈ {fmt(left * avg / max(PAR, 1) + (avg / 2 if running else 0))}"
              f"  (evaluations/robustness run after training; add ~10-20%)")
    print("\nrunning:")
    for lg in running:
        step, epoch, secs, val, last = parse_log(lg)
        name = Path(lg).stem
        if step:
            s, ns, ep, nep, el = step
            per_ep = (sum(secs) / len(secs)) if secs else el / max(s / ns, 1e-3)
            rem = (nep - ep) * per_ep + (ns - s) / ns * per_ep
            print(f"  {name:38s} epoch {ep:2d}/{nep}  step {s:5d}/{ns}  ~{fmt(per_ep)}/epoch  "
                  f"≤{fmt(rem)} left (early stop may finish sooner)  {val}")
        else:
            print(f"  {name:38s} starting... {last[:90]}")
    if failed:
        print("\nfailed (see logs/<name>.log; re-running run_all.sh retries them):")
        for f in failed[-8:]:
            print("  ", f)
    ev = glob.glob(f"{RUNS}/*/*/eval_*/metrics.json")
    print(f"\nevaluations finished: {len(ev)}   tables: "
          + ", ".join(p for p in ("results_fav.md", "results_pgf.md", "results_extra.md", "latency.md") if Path(p).exists()))


if __name__ == "__main__":
    main()
