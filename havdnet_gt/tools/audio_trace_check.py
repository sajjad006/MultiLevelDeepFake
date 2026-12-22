"""
audio_trace_check.py -- does the AUDIO TRACK of a fake-VIDEO file carry traces of the video pipeline?

Motivation: with video removed, models still tell real-video from fake-video clips far above the 50% ceiling, even
under the 3-s crop. This checks whether low-level properties of the audio stream (container/codec, native sample
rate, bitrate, loudness, bandwidth/low-pass cutoff, DC offset, leading/trailing silence) separate the classes.

Key test: RVRA vs FVRA. Both have REAL audio, so any separation is a processing trace, not a deepfake cue.
Classifier fit on the TRAIN split, scored on TEST (same identity-grouped split as the models). CPU, raw videos needed.

  python tools/audio_trace_check.py --store /root/store_fav --split runs/fav/gt_s0/split.json --per_class 600 --view model
"""
import argparse
import json
import random
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score

CLASSES = ["RVRA", "RVFA", "FVRA", "FVFA"]


def probe(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                              "stream=codec_name,sample_rate,channels,bit_rate", "-of", "json", path],
                             capture_output=True, text=True, timeout=60).stdout
        s = json.loads(out)["streams"][0]
        return s.get("codec_name", "?"), int(s.get("sample_rate", 0)), int(s.get("channels", 0)), \
            int(s.get("bit_rate", 0) or 0)
    except Exception:
        return "?", 0, 0, 0


CANON_AF = "highpass=f=60,lowpass=f=4000,loudnorm=I=-23:TP=-2:LRA=7"


def decode(path, view):
    """raw: native rate, as stored | model: 16 kHz mono, exactly what preprocess.py feeds XLSR |
    canon: 16 kHz mono after the canonical chain (band-limit 60-4000 Hz, EBU R128 loudness, one common AAC re-encode)"""
    if view == "raw":
        cmd = ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-f", "f32le", "-"]
        return np.frombuffer(subprocess.run(cmd, capture_output=True, timeout=120).stdout, np.float32)
    return load_16k(path, canon=(view == "canon"))


def align_to(ref, x, max_lag=8000, win=48000):
    """shift x so it lines up with ref (cross-correlation on the first 3 s), then cut / zero-pad to len(ref).
    Removes the AAC encoder priming delay (1024 samples) and any filter latency, so timestamps stay valid."""
    n = min(win, len(ref), len(x))
    if n < 1000:
        out = np.zeros(len(ref), np.float32); out[:min(len(ref), len(x))] = x[:len(ref)]; return out
    a, b = ref[:n] - ref[:n].mean(), x[:n + max_lag] - x[:n + max_lag].mean()
    L = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    cc = np.fft.irfft(np.fft.rfft(b, L) * np.conj(np.fft.rfft(a, L)), L)
    lags = np.r_[0:max_lag + 1, -max_lag:0]
    lag = int(lags[np.argmax(np.r_[cc[:max_lag + 1], cc[-max_lag:]])])
    x = x[lag:] if lag >= 0 else np.r_[np.zeros(-lag, np.float32), x]
    out = np.zeros(len(ref), np.float32); m = min(len(ref), len(x)); out[:m] = x[:m]
    return out


def load_16k(path, canon=False):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    plain = np.frombuffer(subprocess.run(cmd, capture_output=True, timeout=120).stdout, np.float32).copy()
    if not canon:
        return plain
    enc = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                          "-af", CANON_AF, "-ar", "16000", "-c:a", "aac", "-b:a", "48k", "-f", "adts", "-"],
                         capture_output=True, timeout=180).stdout
    dec = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "aac", "-i", "-", "-ac", "1", "-ar", "16000",
                          "-f", "f32le", "-"], input=enc, capture_output=True, timeout=180).stdout
    return align_to(plain, np.frombuffer(dec, np.float32).copy())


def audio_stats(job):
    key, path, label, view, crop, span = job
    if crop and span < crop:
        return None
    codec, sr, ch, br = probe(path) if view == "raw" else ("pcm16k", 16000, 1, 0)
    if sr == 0:
        return None
    try:
        x = decode(path, view)
    except Exception:
        return None
    if crop:                                    # the centred window the model sees at test time (data.py --crop_sec)
        lo = (span - crop) / 2
        x = x[int(lo * sr): int((lo + crop) * sr)]
    if x.size < sr // 2:
        return None
    x = x / (np.abs(x).max() + 1e-9) if view != "raw" else x      # model view: XLSR input is per-clip normalised anyway
    rms = float(np.sqrt((x ** 2).mean()) + 1e-12)
    n = 4096
    frames = x[: (len(x) // n) * n].reshape(-1, n) * np.hanning(n)
    P = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(0)
    f = np.fft.rfftfreq(n, 1 / sr)
    c = np.cumsum(P) / P.sum()
    roll = lambda q: float(f[np.searchsorted(c, q)])
    hf = lambda hz: float(P[f >= hz].sum() / P.sum()) if f[-1] > hz else 0.0
    env = np.abs(x)
    thr = max(1e-4, 0.02 * env.max())
    loud = np.nonzero(env > thr)[0]
    lead = float(loud[0] / sr) if loud.size else 0.0
    trail = float((len(x) - loud[-1]) / sr) if loud.size else 0.0
    bands = [(0, 500), (500, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 8000)]
    tot = P.sum() + 1e-20
    band = {f"band_{lo}_{hi}": float(np.log10(P[(f >= lo) & (f < hi)].sum() / tot + 1e-12)) for lo, hi in bands}
    flat = float(np.exp(np.mean(np.log(P + 1e-20))) / (P.mean() + 1e-20))
    file_level = {"native_sr": float(sr), "channels": float(ch), "bitrate_kbps": br / 1000.0} if view == "raw" else {}
    return key, label, codec, {**file_level, **band, "spectral_flatness": flat,
        "crest_db": float(20 * np.log10((np.abs(x).max() + 1e-12) / rms)),
        "rms_dbfs": 20 * np.log10(rms), "peak_dbfs": float(20 * np.log10(np.abs(x).max() + 1e-12)),
        "dc_offset": float(x.mean()), "rolloff95_hz": roll(0.95), "rolloff99_hz": roll(0.99),
        "hf_above_4k": hf(4000), "hf_above_7k": hf(7000), "lead_silence_s": lead, "trail_silence_s": trail}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--per_class", type=int, default=600, help="max clips per class per split part (speed)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--view", default="raw", choices=["raw", "model", "canon"],
                    help="raw: the files as stored (incl. codec / sample rate) | model: the 16 kHz mono waveform the "
                         "model actually sees | canon: after the canonical audio chain (reextract_xlsr.py --canon)")
    ap.add_argument("--crop_sec", type=float, default=0.0,
                    help="measure only the centred window the model sees under train.py --crop_sec (0 = whole clip)")
    a = ap.parse_args()
    sp = json.load(open(a.split))["splits"]
    rng = random.Random(0)
    res = {}
    for part in ("train", "test"):
        by = {c: [] for c in range(4)}
        for k in sp[part]:
            m = json.load(open(Path(a.store) / k / "meta.json"))
            span = min(float(m["duration_sec"]), float(m.get("audio_sec", m["duration_sec"])))
            by[int(m["label"])].append((k, m["rel"], int(m["label"]), a.view, a.crop_sec, span))
        jobs = sum((rng.sample(v, min(len(v), a.per_class)) for v in by.values()), [])
        with ProcessPoolExecutor(a.workers) as ex:
            res[part] = [r for r in ex.map(audio_stats, jobs, chunksize=8) if r]
        print(f"[{part}] analysed {len(res[part])} clips  (view={a.view}, crop={a.crop_sec or 'whole clip'})")
    names = list(res["test"][0][3])
    print("\ncodec per class (test):")
    for c in range(4):
        cs = [r[2] for r in res["test"] if r[1] == c]
        if not cs:
            continue
        print(f"  {CLASSES[c]}: " + ", ".join(f"{x} x{cs.count(x)}" for x in sorted(set(cs))))
    print(f"\nper-class median (test):\n{'feature':<16}" + "".join(f"{c:>10}" for c in CLASSES))
    for n in names:
        print(f"{n:<16}" + "".join(f"{np.median([r[3][n] for r in res['test'] if r[1] == c]) if any(r[1] == c for r in res['test']) else float('nan'):10.3f}" for c in range(4)))

    def run(classes, title):
        D = {p: [(r[3], r[1]) for r in res[p] if r[1] in classes] for p in res}
        if any(len({l for _, l in D[p]}) < len(classes) for p in D):
            print(f"{title:<46} (skipped: a class is absent from this dataset)"); return
        X = {p: np.array([[f[n] for n in names] for f, _ in D[p]]) for p in D}
        y = {p: np.array([l for _, l in D[p]]) for p in D}
        clf = HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=0).fit(X["train"], y["train"])
        bal = balanced_accuracy_score(y["test"], clf.predict(X["test"]))
        extra = ""
        if len(classes) == 2:
            from sklearn.metrics import roc_auc_score
            extra = f"   AUC {roc_auc_score(y['test'] == classes[1], clf.predict_proba(X['test'])[:, 1]) * 100:6.2f}"
        print(f"{title:<46} bal.acc {bal * 100:6.2f}{extra}   (chance {100 / len(classes):.0f})")
    print("\naudio-stream properties only, train -> test:")
    run((0, 2), "RVRA vs FVRA (both REAL audio): video trace?")
    run((1, 3), "RVFA vs FVFA (both fake audio): video trace?")
    run((0, 1, 2, 3), "4-class")
    run((0, 3), "RVRA vs FVFA (real vs fully fake)")


if __name__ == "__main__":
    main()
