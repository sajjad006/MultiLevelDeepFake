"""
ext_lipforensics.py -- LipForensics (Haliassos et al., CVPR 2021) as an EXTERNAL baseline under our protocol:
same split files, same clips (store scan + span >= crop), same fixed 3-s window inside the span where audio and video
both exist (random position for training, centred for evaluation). Video-only.

  prep  : CPU. MediaPipe landmarks -> LipForensics mouth crops (similarity warp of 5 stable points to the LRW mean face,
          landmarks smoothed over 12 frames, 96x96 grayscale crop around the mean mouth point), sampled at 25 Hz in
          time. Written next to our features: <store>/<key>/lf_mouth.bin + lf_off.npy + lf_ok.npy. Resumable.
  train : fine-tune the released LipForensics checkpoint (ResNet-18 + MS-TCN; feature extractor frozen, temporal
          network trained, as in the paper) on the training split. One random 25-frame clip inside the random 3-s
          window per sample; balanced sampling; Adam 2e-4; <= 20 epochs, early stopping on validation AUC.
  eval  : centred 3-s window -> three 25-frame clips -> mean logit per video. Also usable zero-shot (FF++ weights).

Labels: --task video (default) trains on "is the VIDEO fake?" (FVRA/FVFA vs RVRA/RVFA), the only question a video-only
detector can answer; PolyGlotFake has fake video in every fake, so video == binary there. Every evaluation reports
  auc_video : video-fake AUC (the task LipForensics is built for)
  auc_bin   : real (RVRA) vs any fake -- the number our binary AUC is compared with (RVFA has real video).

Setup on the pod (once):
  git clone --depth 1 https://github.com/ahaliassos/LipForensics.git ~/LipForensics
  pip install gdown && gdown 1wfZnxZpyNd5ouJs0LjVls7zU0N_W73L7 -O ~/LipForensics/models/weights/lipforensics_ff.pth

  python tools/ext_lipforensics.py prep  --store /root/store_fav --split runs/fav/gt_s0/split.json --workers 24
  python tools/ext_lipforensics.py train --store /root/store_fav --split runs/fav/gt_s0/split.json \
         --out runs/fav/ext_lipforensics_c3_s0 --seed 0
  python tools/ext_lipforensics.py eval  --store /root/store_fav --split runs/fav/gt_s0/split.json \
         --out runs/fav/ext_lipforensics_ff_zeroshot          # no --ckpt: released FF++ weights, zero-shot
"""
import argparse
import json
import random
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MP_STABLE = [2, 33, 133, 362, 263]                     # MediaPipe equivalents of dlib 33 (nose base), 36, 39, 42, 45
DLIB_STABLE = [33, 36, 39, 42, 45]
MP_MOUTH = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 78, 82, 13, 312, 308, 317, 14, 87]   # dlib 48..67
HZ, CLIP, CROP_PX, IN_PX = 25.0, 25, 96, 88
MEAN, STD = 0.421, 0.165


# ============================================================================ prep (CPU)
def _prep_one(job):
    key, src, out, mean_stable, max_side = job
    out = Path(out)
    if (out / "lf_ok.npy").exists():
        return key, "skip"
    import cv2
    import mediapipe as mp_
    from preprocess import new_landmarker, similarity
    cv2.setNumThreads(1)
    try:
        # pass 1: landmarks on a downscaled copy (as preprocess.py); pass 2: re-decode and crop (keeps memory small)
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        fps = fps if 1 < fps < 121 else 25.0
        lm = new_landmarker()
        lms, t = [], 0
        while True:
            got, bgr = cap.read()
            if not got:
                break
            h, w = bgr.shape[:2]
            sc = min(1.0, max_side / max(h, w))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            small = rgb if sc == 1.0 else cv2.resize(rgb, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
            res = lm.detect_for_video(mp_.Image(image_format=mp_.ImageFormat.SRGB, data=np.ascontiguousarray(small)),
                                      int(round(t * 1000 / fps)))
            lms.append(np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0][:468]], dtype=np.float32)
                       if res.face_landmarks else None)
            t += 1
        cap.release(); lm.close()
        T = len(lms)
        if T == 0:
            raise RuntimeError("no frames")
        # 25-Hz time grid (LipForensics / LRW rate), independent of the native frame rate
        idx = np.unique(np.clip(np.round(np.arange(0, T / fps, 1.0 / HZ) * fps).astype(int), 0, T - 1))
        valid = np.array([i for i in range(T) if lms[i] is not None])
        enc = [int(cv2.IMWRITE_JPEG_QUALITY), 92]
        if len(valid):
            near = valid[np.clip(np.searchsorted(valid, np.arange(T)), 0, len(valid) - 1)]
            prev = valid[np.clip(np.searchsorted(valid, np.arange(T)) - 1, 0, len(valid) - 1)]
            near = np.where(np.abs(prev - np.arange(T)) < np.abs(near - np.arange(T)), prev, near)
            L = np.stack([lms[n] for n in near])
            stab = L[:, MP_STABLE]
            want = {int(i): k for k, i in enumerate(idx)}
            blobs, ok = [None] * len(idx), [False] * len(idx)
            cap = cv2.VideoCapture(str(src)); f = 0
            while f <= idx[-1]:
                got, bgr = cap.read()
                if not got:
                    break
                if f in want:
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    M = similarity(stab[f:min(T, f + 12)].mean(0), mean_stable)   # landmarks smoothed over 12 frames
                    g = cv2.warpAffine(gray, M, (256, 256), flags=cv2.INTER_LINEAR, borderValue=0)
                    m = (L[f, MP_MOUTH] @ M[:, :2].T + M[:, 2]).mean(0)
                    cx = int(round(np.clip(m[0], CROP_PX / 2, 256 - CROP_PX / 2)))
                    cy = int(round(np.clip(m[1], CROP_PX / 2, 256 - CROP_PX / 2)))
                    patch = g[cy - CROP_PX // 2: cy + CROP_PX // 2, cx - CROP_PX // 2: cx + CROP_PX // 2]
                    blobs[want[f]] = cv2.imencode(".jpg", patch, enc)[1].tobytes()
                    ok[want[f]] = lms[f] is not None
                f += 1
            cap.release()
            last = next((b for b in reversed(blobs) if b is not None), None)
            blank = cv2.imencode(".jpg", np.zeros((CROP_PX, CROP_PX), np.uint8), enc)[1].tobytes()
            blobs = [b if b is not None else (last or blank) for b in blobs]
        else:
            blank = cv2.imencode(".jpg", np.zeros((CROP_PX, CROP_PX), np.uint8), enc)[1].tobytes()
            blobs, ok = [blank] * len(idx), [False] * len(idx)
        offs = np.zeros(len(blobs) + 1, np.int64)
        np.cumsum([len(b) for b in blobs], out=offs[1:])
        with open(out / "lf_mouth.bin", "wb") as fh:
            for b in blobs:
                fh.write(b)
        np.save(out / "lf_off.npy", offs)
        np.save(out / "lf_ok.npy", np.array(ok, bool))       # written last = completion marker
        return key, f"ok {len(blobs)} @25Hz, face {np.mean(ok) * 100:.0f}%"
    except Exception as e:
        return key, f"FAIL {e}"


def load_items(store, split_file, crop, allow_smoke=False):
    from data import StoreDataset, scan_store
    d = json.load(open(split_file))
    sp = d.get("splits") or d["base_splits"]
    by = {i["key"]: i for i in scan_store(store, allow_smoke)}
    items = {}
    for part in ("train", "val", "test"):
        ks = [k for k in sp[part] if k in by]
        items[part] = [by[k] for k in ks if not crop or StoreDataset.span(by[k]) >= crop]
    return items


def cmd_prep(a):
    items = load_items(a.store, a.split, 0, a.allow_smoke)
    mean = np.load(Path(a.lf_repo) / "preprocessing" / "20words_mean_face.npy")[DLIB_STABLE].astype(np.float32)
    jobs = [(i["key"], i["rel"], str(Path(a.store) / i["key"]), mean, a.mesh_max_side)
            for p in ("train", "val", "test") for i in items[p]]
    t0, n_fail = time.time(), 0
    with ProcessPoolExecutor(a.workers) as ex:
        for n, (k, msg) in enumerate(ex.map(_prep_one, jobs, chunksize=4), 1):
            n_fail += msg.startswith("FAIL")
            if msg.startswith("FAIL") or n % 500 == 0:
                print(f"[{n}/{len(jobs)} {time.time() - t0:.0f}s] {k}: {msg}", flush=True)
    print(f"done: {len(jobs)} clips, {n_fail} failed")


# ============================================================================ model / data
def build_model(lf_repo, weights):
    import torch
    sys.path.insert(0, str(lf_repo))
    from models.spatiotemporal_net import Lipreading
    cfg = json.load(open(Path(lf_repo) / "models" / "configs" / "lrw_resnet18_mstcn.json"))
    tcn = {"num_layers": cfg["tcn_num_layers"], "kernel_size": cfg["tcn_kernel_size"], "dropout": cfg["tcn_dropout"],
           "dwpw": cfg["tcn_dwpw"], "width_mult": cfg["tcn_width_mult"]}
    m = Lipreading(num_classes=1, tcn_options=tcn, relu_type=cfg["relu_type"])
    if weights:
        sd = torch.load(weights, map_location="cpu", weights_only=False)
        m.load_state_dict(sd.get("model", sd))
    return m


def make_dataset(store, items, label_fn, crop, train):
    import cv2
    import torch
    from torch.utils.data import Dataset

    class DS(Dataset):
        def __len__(self):
            return len(items)

        def __getitem__(self, i):
            inf = items[i]
            d = Path(store) / inf["key"]
            offs = np.load(d / "lf_off.npy")
            n = len(offs) - 1
            span = min(float(inf.get("duration_sec", n / HZ)), float(inf.get("audio_sec", 1e9)))
            room = max(0.0, span - crop)
            t0 = random.uniform(0.0, room) if train else room / 2
            f0 = int(round(t0 * HZ))
            nwin = int(round(crop * HZ))
            if train:                                       # one random 25-frame clip inside the window
                f0 += random.randint(0, max(0, nwin - CLIP))
                nwin = CLIP
            sel = np.clip(np.arange(f0, f0 + nwin), 0, n - 1)
            with open(d / "lf_mouth.bin", "rb") as f:
                buf = f.read()
            x = np.stack([cv2.imdecode(np.frombuffer(buf[offs[j]:offs[j + 1]], np.uint8), cv2.IMREAD_GRAYSCALE)
                          for j in sel]).astype(np.float32) / 255.0
            if train:
                oy, ox = random.randint(0, CROP_PX - IN_PX), random.randint(0, CROP_PX - IN_PX)
                x = x[:, oy:oy + IN_PX, ox:ox + IN_PX]
                if random.random() < 0.5:
                    x = x[:, :, ::-1]
            else:
                o = (CROP_PX - IN_PX) // 2
                x = x[:, o:o + IN_PX, o:o + IN_PX]
            x = (np.ascontiguousarray(x) - MEAN) / STD
            return torch.from_numpy(x)[None], int(label_fn(inf)), inf["key"], int(inf["label"])
    return DS()


def video_label(inf):
    return int(int(inf["label"]) in (2, 3))


def run_eval(model, ds, dev, bs=8, workers=6):
    import torch
    from torch.utils.data import DataLoader
    model.eval()
    keys, y4, logit = [], [], []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
        for x, _, k, lab in DataLoader(ds, bs, shuffle=False, num_workers=workers):
            B, _, Tw, H, W = x.shape
            nc = max(1, Tw // CLIP)
            xc = x[:, :, :nc * CLIP].reshape(B, 1, nc, CLIP, H, W).permute(0, 2, 1, 3, 4, 5).reshape(B * nc, 1, CLIP, H, W)
            out = model(xc.to(dev), lengths=[CLIP] * (B * nc)).float().view(B, nc).mean(1)
            logit.append(out.cpu()); keys += list(k); y4.append(lab)
    return np.array(keys), torch.cat(y4).numpy(), torch.cat(logit).numpy()


def metrics(y4, score):
    from sklearn.metrics import roc_auc_score, roc_curve

    def eer(y, s):
        fpr, tpr, _ = roc_curve(y, s)
        i = np.nanargmin(np.abs(1 - tpr - fpr))
        return float((fpr[i] + 1 - tpr[i]) / 2)
    out = {"n": int(len(y4)), "n_per_class": [int((y4 == c).sum()) for c in range(4)]}
    for name, yb in (("video", np.isin(y4, [2, 3]).astype(int)), ("bin", (y4 != 0).astype(int))):
        if 0 < yb.sum() < len(yb):
            out[f"auc_{name}"] = float(roc_auc_score(yb, score)); out[f"eer_{name}"] = eer(yb, score)
    return out


def ready(store, items):
    out = {p: [i for i in v if (Path(store) / i["key"] / "lf_ok.npy").exists()] for p, v in items.items()}
    for p in items:
        if len(out[p]) < len(items[p]):
            print(f"[WARN] {p}: {len(items[p]) - len(out[p])} clips have no mouth crops (run prep)")
    return out


def cmd_train(a):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = a.device
    items = ready(a.store, load_items(a.store, a.split, a.crop_sec, a.allow_smoke))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = build_model(a.lf_repo, a.weights).to(dev)
    if not a.full_ft:                                   # paper: freeze the spatio-temporal feature extractor
        for mod in (model.frontend3D, model.trunk):
            for p in mod.parameters():
                p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    tr = make_dataset(a.store, items["train"], video_label, a.crop_sec, True)
    va = make_dataset(a.store, items["val"], video_label, a.crop_sec, False)
    te = make_dataset(a.store, items["test"], video_label, a.crop_sec, False)
    ytr = np.array([video_label(i) for i in items["train"]])
    w = np.where(ytr == 1, 0.5 / max(1, ytr.sum()), 0.5 / max(1, (1 - ytr).sum()))
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), a.samples_per_epoch, replacement=True)
    print(f"train {len(items['train'])} (video-fake {ytr.sum()})  val {len(items['val'])}  test {len(items['test'])}  "
          f"trainable params {sum(p.numel() for p in params) / 1e6:.2f}M", flush=True)
    best, bad, hist = -1.0, 0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        if not a.full_ft:
            model.frontend3D.eval(); model.trunk.eval()
        t0, tot = time.time(), 0.0
        for x, yv, _, _ in DataLoader(tr, a.bs, sampler=sampler, num_workers=a.workers, drop_last=True):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
                logit = model(x.to(dev), lengths=[CLIP] * x.shape[0]).float().squeeze(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, yv.float().to(dev))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * x.shape[0]
        _, y4, s = run_eval(model, va, dev, workers=a.workers)
        m = metrics(y4, s)
        sel = m.get("auc_video", m.get("auc_bin"))
        hist.append({"epoch": ep, "loss": tot / a.samples_per_epoch, **m})
        print(f"ep {ep:2d} loss {tot / a.samples_per_epoch:.4f}  val AUC video {m.get('auc_video', float('nan')):.4f} "
              f"bin {m.get('auc_bin', float('nan')):.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if sel > best:
            best, bad = sel, 0
            torch.save({"model": model.state_dict(), "epoch": ep, "args": vars(a)}, out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev, weights_only=False)["model"])
    k, y4, s = run_eval(model, te, dev, workers=a.workers)
    res = {"model": "LipForensics (fine-tuned, our protocol)", "crop_sec": a.crop_sec, "test": metrics(y4, s),
           "best_val": best, "history": hist}
    json.dump(res, open(out / "test_metrics.json", "w"), indent=1)
    np.savez_compressed(out / "test_preds.npz", keys=k, labels=y4, score=s)
    print("TEST", json.dumps(res["test"]))


def cmd_eval(a):
    import torch
    items = ready(a.store, load_items(a.store, a.split, a.crop_sec, a.allow_smoke))
    model = build_model(a.lf_repo, None if a.ckpt else a.weights)
    if a.ckpt:
        model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"])
    model.to(a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    k, y4, s = run_eval(model, make_dataset(a.store, items[a.part], video_label, a.crop_sec, False), a.device,
                        workers=a.workers)
    res = {"model": "LipForensics " + ("(checkpoint " + a.ckpt + ")" if a.ckpt else "(released FF++ weights, zero-shot)"),
           "crop_sec": a.crop_sec, "part": a.part, "test": metrics(y4, s)}
    json.dump(res, open(out / "test_metrics.json", "w"), indent=1)
    np.savez_compressed(out / "test_preds.npz", keys=k, labels=y4, score=s)
    print("TEST", json.dumps(res["test"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "train", "eval"])
    ap.add_argument("--store", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--lf_repo", default=str(Path.home() / "LipForensics"))
    ap.add_argument("--weights", default=None, help="default: <lf_repo>/models/weights/lipforensics_ff.pth")
    ap.add_argument("--ckpt", default=None, help="eval: our fine-tuned best.pt (omit = released weights, zero-shot)")
    ap.add_argument("--part", default="test", choices=["train", "val", "test"])
    ap.add_argument("--crop_sec", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--samples_per_epoch", type=int, default=6000)
    ap.add_argument("--full_ft", action="store_true", help="also fine-tune the feature extractor")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--mesh_max_side", type=int, default=640)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--allow_smoke", action="store_true", help="plumbing tests on a smoke-test store")
    a = ap.parse_args()
    a.weights = a.weights or str(Path(a.lf_repo) / "models" / "weights" / "lipforensics_ff.pth")
    if a.cmd != "prep" and not a.out:
        ap.error("--out is required for train / eval")
    {"prep": cmd_prep, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
