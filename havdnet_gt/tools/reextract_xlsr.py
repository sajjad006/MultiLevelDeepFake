"""
reextract_xlsr.py -- recompute ONLY the XLSR-53 audio features of an existing store from the raw videos, with the
canonical audio chain, into <store>/<key>/<name>.npy (default xlsr_canon.npy). Faces, lips, CLIP, ArcFace and the
alignment are untouched, so this takes minutes per thousand clips instead of a full re-preprocess.

Canonical chain (tools/audio_trace_check.py CANON_AF): 16 kHz mono -> band-limit 60-4000 Hz -> EBU R128 loudness
-> one common AAC re-encode -> decode. Every clip then carries the same bandwidth, loudness and codec history,
whatever container/codec/sample rate its file came in.

  python tools/reextract_xlsr.py --store /root/store_fav --canon            # resumable
  python train.py ... --xlsr_name xlsr_canon                                 # use it
"""
import argparse
import json
import queue
import sys
import threading
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as P  # noqa: E402
from audio_trace_check import load_16k  # noqa: E402


class XLSROnly:
    """just the XLSR part of preprocess.GPUModels (same weights, layer groups, pooling)"""
    def __init__(self):
        import torch
        from transformers import Wav2Vec2Model
        self.torch, self.smoke = torch, False
        self.dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.xlsr = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-large-xlsr-53").to(self.dev)
        self.xlsr = (self.xlsr.half() if self.dev.startswith("cuda") else self.xlsr.float()).eval()

    feats = P.GPUModels.xlsr_feats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--name", default="xlsr_canon")
    ap.add_argument("--canon", action="store_true", help="apply the canonical audio chain (else: plain 16 kHz decode)")
    ap.add_argument("--keys", default=None, help="split.json:part to restrict (default: every video in the store)")
    ap.add_argument("--threads", type=int, default=16, help="ffmpeg decode threads")
    a = ap.parse_args()
    store = Path(a.store)
    if a.keys:
        f, part = a.keys.rsplit(":", 1)
        keys = json.load(open(f))["splits"][part]
    else:
        keys = sorted(p.parent.name for p in store.glob("*/meta.json"))
    todo = [k for k in keys if not (store / k / f"{a.name}.npy").exists()]
    print(f"{len(keys)} videos, {len(keys) - len(todo)} already done, {len(todo)} to do  (canon={a.canon})")
    if not todo:
        return
    m = XLSROnly()
    q, done = queue.Queue(maxsize=4 * a.threads), object()

    def producer(chunk):
        for k in chunk:
            try:
                meta = json.load(open(store / k / "meta.json"))
                q.put((k, meta, load_16k(meta["rel"], canon=a.canon)))
            except Exception as e:                                   # noqa: BLE001
                q.put((k, None, e))
        q.put(done)

    chunks = [todo[i::a.threads] for i in range(a.threads)]
    for c in chunks:
        threading.Thread(target=producer, args=(c,), daemon=True).start()
    fails, finished = 0, 0
    with tqdm(total=len(todo), unit="vid", dynamic_ncols=True) as pb:
        while finished < len(chunks):
            item = q.get()
            if item is done:
                finished += 1; continue
            k, meta, wav = item
            if meta is None or not isinstance(wav, np.ndarray) or wav.size < 400:
                fails += 1; pb.update(); continue
            xl = m.feats(wav)
            old = np.load(store / k / "xlsr.npy", mmap_mode="r").shape[0]
            if abs(xl.shape[0] - old) > 3:                              # the canon chain must not change the length
                tqdm.write(f"[warn] {k}: {xl.shape[0]} rows vs {old} in xlsr.npy")
            tmp = store / k / f".{a.name}.tmp.npy"
            np.save(tmp, xl); tmp.rename(store / k / f"{a.name}.npy")
            pb.update()
    print(f"done ({fails} failed)")


if __name__ == "__main__":
    main()
