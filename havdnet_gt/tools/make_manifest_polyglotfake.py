"""
make_manifest_polyglotfake.py -- build a manifest CSV for PolyGlotFake (or any dataset laid out by folders).

PolyGlotFake's archive layout / metadata format is not documented publicly, so labels are inferred from
path tokens and (optionally) merged from a metadata file. ALWAYS run --inspect first and check the
printed examples, label counts and grouping before preprocessing.

  python tools/make_manifest_polyglotfake.py --root /ws/PolyGlotFake --inspect
  python tools/make_manifest_polyglotfake.py --root /ws/PolyGlotFake --out pgf_manifest.csv \
         [--meta /ws/PolyGlotFake/<metadata>.csv] [--group_regex '^([^_]+)']

GROUPING (leakage-critical): every fake is a translation of a real source clip. Train/test must be split
by SOURCE clip, otherwise the same face/background appears on both sides. --group_regex extracts the
source-clip id from the file stem (first capture group); if a --meta file has a source/original column
it is used instead. The report prints how many fakes share a group id with a real video: if that number
is ~0 your regex is not capturing the link between a fake and its source -- fix it before training.
"""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

LANGS = {"english": "English", "en": "English", "french": "French", "fr": "French", "spanish": "Spanish",
         "es": "Spanish", "russian": "Russian", "ru": "Russian", "chinese": "Chinese", "zh": "Chinese",
         "cn": "Chinese", "mandarin": "Chinese", "arabic": "Arabic", "ar": "Arabic", "japanese": "Japanese",
         "ja": "Japanese", "jp": "Japanese"}
LANG_CODE = {"English": "en", "French": "fr", "Spanish": "es", "Russian": "ru", "Chinese": "zh",
             "Arabic": "ar", "Japanese": "ja"}
AUDIO_M = {"vallex": "vallex", "valle": "vallex", "vall": "vallex", "xtts": "xtts", "microtts": "microtts",
           "tacotron": "tacotron", "bark": "bark", "freevc": "freevc"}
VIDEO_M = {"videoretalking": "videoretalking", "retalking": "videoretalking", "wav2lip": "wav2lip"}
REAL_T = {"real", "original", "originals", "raw", "source", "genuine", "pristine"}
FAKE_T = {"fake", "fakes", "manipulated", "deepfake", "synthetic", "forged"}
CATS = ["RealVideo-RealAudio", "RealVideo-FakeAudio", "FakeVideo-RealAudio", "FakeVideo-FakeAudio"]
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def tokens(path):
    return [t for t in re.split(r"[\\/_\-\.\s]+", str(path).lower()) if t]


def flat(path):
    return re.sub(r"[^a-z0-9]", "", str(path).lower())


def load_meta(path):
    """Generic metadata reader: csv/tsv/json/xlsx -> {stem: row}. Column names are lower-cased."""
    p = Path(path)
    rows = []
    if p.suffix in (".csv", ".tsv", ".txt"):
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t" if p.suffix == ".tsv" else ","))
    elif p.suffix == ".json":
        import json
        d = json.load(open(p))
        rows = d if isinstance(d, list) else [dict(v, file=k) for k, v in d.items()]
    elif p.suffix in (".xlsx", ".xls"):
        import pandas as pd
        rows = pd.read_excel(p).astype(str).to_dict("records")
    out = {}
    for r in rows:
        r = {str(k).strip().lower(): str(v).strip() for k, v in r.items()}
        key = next((r[c] for c in ("path", "file", "filename", "video", "name", "video_name", "id") if r.get(c)), None)
        if key:
            out[Path(key).stem] = r
    print(f"[meta] {len(out)} rows, columns: {sorted(next(iter(out.values())).keys()) if out else []}")
    return out


def norm_source(src):
    """YouTube URL -> video id; anything else -> lower-cased name. Clips cut from the same source video show the
    same person, so they must share a split group (es_3 / es_4 come from one URL in the released metadata)."""
    src = (src or "").strip()
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{6,})", src)
    return ("yt_" + m.group(1)) if m else re.sub(r"[^a-z0-9]+", "_", src.lower()).strip("_")


def load_pgf_json(root):
    """PolyGlotFake's own metadata: json_file/fake_Json_file/all_fake_video.json and json_file/real_json_file/
    all_real_video.json -> {stem: row} for fakes and reals."""
    jf, jr = root / "json_file/fake_Json_file/all_fake_video.json", root / "json_file/real_json_file/all_real_video.json"
    if not (jf.exists() and jr.exists()):
        return None
    import json
    fk = {Path(r["filename"]).stem: r for r in json.load(open(jf)).get("video", [])}
    rl = {Path(r["filename"]).stem: r for r in json.load(open(jr)).get("videos", [])}
    print(f"[pgf json] {len(fk)} fake rows, {len(rl)} real rows")
    return fk, rl


SYNC_M = {"videoretalking": "videoretalking", "wav2lip": "wav2lip"}


def infer_pgf(path, root, pgf, group_re):
    """labels / methods / groups / demographics from PolyGlotFake's released JSON (preferred over path tokens)."""
    fk, rl = pgf
    rel, stem = path.relative_to(root), path.stem
    tk = set(tokens(rel))
    is_fake = bool(stem in fk or (tk & FAKE_T and stem not in rl))
    if is_fake:
        r = fk.get(stem, {})
        raw = Path(r.get("raw_video_name", "")).stem or (re.search(group_re, stem).group(1) if re.search(group_re, stem) else stem)
        am = AUDIO_M.get(flat(r.get("tts_technique", "")), "") or next((v for k, v in AUDIO_M.items() if k in flat(stem)), "")
        vm = SYNC_M.get(flat(r.get("sync_tech", "")), "")
        lang = LANGS.get(r.get("target_lang", "").lower(), "")
        src_lang = LANGS.get(r.get("raw_lang", "").lower(), "")
    else:
        raw, am, vm = stem, "", ""
        lang = LANGS.get(rl.get(stem, {}).get("lang", "").lower(), "")
        src_lang = lang
    if not src_lang:
        sl = re.match(r"^([a-z]{2})_", stem.lower())
        src_lang = LANGS.get(sl.group(1), "") if sl else ""
    if not lang:
        langs = [LANGS[t] for t in tokens(rel) if t in LANGS]
        lang = langs[-1] if langs else "unknown"
    src_row = rl.get(raw, {})
    chars = src_row.get("characters") or [{}]
    src = norm_source(src_row.get("source", "")) or f"clip_{raw}"
    label = 3 if is_fake else 0                        # every PolyGlotFake fake = TTS audio + lip-synced video
    method = "+".join(x for x in (am, vm) if x) if is_fake else "real"
    return {"path": str(path), "label": label, "label_str": CATS[label], "identity": f"pgf_{src}",
            "group": f"pgf_{src}", "src_clip": raw, "n_characters": len(chars), "language": lang,
            "source_language": src_lang, "method": method, "audio_method": am, "video_method": vm,
            "gender": {"female": "women", "male": "men"}.get(str(chars[0].get("sex", "")).lower(), "unknown"),
            "age": chars[0].get("age", ""), "lang_code": LANG_CODE.get(lang, ""), "dataset": "polyglotfake",
            "unknown_method": int(is_fake and not (am and vm)), "method_from_csv": int(bool(am or vm)),
            "in_json": int(stem in fk or stem in rl), "src_in_json": int(raw in rl)}


def infer(path, root, meta_row, group_re):
    rel = path.relative_to(root)
    tk, fl = set(tokens(rel)), flat(rel)
    m = meta_row or {}
    mflat = flat(" ".join(m.values()))
    am = sorted({v for k, v in AUDIO_M.items() if k in fl or k in mflat})
    vm = sorted({v for k, v in VIDEO_M.items() if k in fl or k in mflat})
    lab_str = (m.get("label") or m.get("type") or m.get("class") or "").lower()
    is_real = (lab_str in ("real", "0", "original") or (tk & REAL_T and not tk & FAKE_T)) and not (am or vm)
    if lab_str in ("fake", "1"):
        is_real = False
    # PolyGlotFake (Hou et al., 2024): EVERY fake = translated speech (TTS / voice cloning) + lip-sync (Wav2Lip or
    # VideoRetalking), i.e. both modalities are manipulated. File names only carry the audio method, so labels are
    # NOT inferred from tokens; a metadata label (if given) still wins.
    lab_meta = {"realvideo-fakeaudio": 1, "fakevideo-realaudio": 2, "fakevideo-fakeaudio": 3}.get(lab_str)
    label = 0 if is_real else (lab_meta or 3)
    langs = [LANGS[t] for t in tokens(rel) if t in LANGS]
    lang_m = m.get("language") or m.get("lang") or m.get("target_language") or ""
    lang = LANGS.get(lang_m.lower(), lang_m) if lang_m else (langs[-1] if langs else "unknown")
    stem_lang = re.match(r"^([a-z]{2})_", path.stem.lower())         # <srclang>_<id>[_to_<tgt>_<Method>]
    src_lang = m.get("source_language") or m.get("src_lang") or (stem_lang.group(1) if stem_lang else "")
    src_lang = LANGS.get(src_lang.lower(), src_lang)
    grp = m.get("source") or m.get("original") or m.get("source_video") or m.get("src") or ""
    if not grp:
        mm = re.search(group_re, path.stem)
        grp = mm.group(1) if mm else path.stem
    return {"path": str(path), "label": label, "label_str": CATS[label], "identity": f"pgf_{grp}",
            "group": f"pgf_{grp}", "language": lang, "source_language": src_lang if label else lang,
            "method": "+".join(am + vm) if label else "real", "audio_method": "+".join(am),
            "video_method": "+".join(vm), "gender": m.get("gender", "unknown"), "age": m.get("age", ""),
            "lang_code": LANG_CODE.get(lang, ""), "dataset": "polyglotfake",
            "unknown_method": int(label != 0 and not (am or vm)), "method_from_csv": int(bool(am or vm))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="pgf_manifest.csv")
    ap.add_argument("--meta", default=None)
    ap.add_argument("--group_regex", default=r"^([A-Za-z]+_\d+)",
                    help="source-clip id from the file stem: ja_10_to_en_Vall -> ja_10 (= real/ja/ja_10.mp4)")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--no_json", action="store_true", help="ignore PolyGlotFake's json_file/ metadata")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    vids = sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if not vids:
        raise SystemExit(f"no videos under {root}")
    pgf = None if (a.meta or a.no_json) else load_pgf_json(root)
    meta = load_meta(a.meta) if a.meta else {}
    rows = [infer_pgf(p, root, pgf, a.group_regex) if pgf else infer(p, root, meta.get(p.stem), a.group_regex)
            for p in vids]
    c = Counter(r["label_str"] for r in rows)
    real_groups = {r["group"] for r in rows if r["label"] == 0}
    linked = sum(1 for r in rows if r["label"] and r["group"] in real_groups)
    print(f"videos: {len(rows)}  labels: {dict(c)}")
    print(f"languages: {dict(Counter(r['language'] for r in rows))}")
    print(f"methods: {dict(Counter(r['method'] for r in rows).most_common(15))}")
    print(f"fakes with unrecognised method: {sum(r['unknown_method'] for r in rows)}")
    print(f"groups: {len({r['group'] for r in rows})}  real groups: {len(real_groups)}  "
          f"fakes linked to a real group: {linked}/{sum(1 for r in rows if r['label'])}")
    if pgf:
        nclip = len({r["src_clip"] for r in rows if r["label"] == 0})
        print(f"[pgf json] grouping by SOURCE VIDEO: {nclip} real clips -> {len(real_groups)} source groups; "
              f"lip-sync methods: {dict(Counter(r['video_method'] for r in rows if r['label']))}; "
              f"gender: {dict(Counter(r['gender'] for r in rows if r['label'] == 0))}; "
              f"multi-person clips: {sum(1 for r in rows if r['label'] == 0 and int(r['n_characters']) > 1)}; "
              f"videos not in json: {sum(1 for r in rows if not r['in_json'])}; "
              f"fakes whose source clip is not in the real json: {sum(1 for r in rows if r['label'] and not r['src_in_json'])}")
        big = Counter(r["group"] for r in rows).most_common(3)
        print(f"[pgf json] largest groups: {big}")
    if linked == 0:
        print("!! no fake shares a group id with a real clip -- check --group_regex / --meta before splitting")
    print(f"source languages of fakes: {dict(Counter(r['source_language'] for r in rows if r['label']))}")
    nv = sum(1 for r in rows if r["label"] and not r.get("video_method"))
    if nv:
        print(f"!! {nv} fakes have no lip-sync method (wav2lip / videoretalking) -- the unseen lip-sync experiment "
              f"needs it: pass --meta <file with the technique labels>")
    if a.inspect:
        cand = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".csv", ".tsv", ".json", ".xlsx", ".xls", ".txt"))
        print(f"\nmetadata candidates under root ({len(cand)}): " + ", ".join(str(p.relative_to(root)) for p in cand[:20]))
        sizes = Counter(r["group"] for r in rows)
        print(f"group sizes: min {min(sizes.values())}  median {sorted(sizes.values())[len(sizes) // 2]}  max {max(sizes.values())}")
        orphans = [r for r in rows if r["label"] and r["group"] not in real_groups]
        if orphans:
            print(f"fakes whose source clip is missing: {len(orphans)}  e.g. {Path(orphans[0]['path']).name}")
        for lab in sorted(c):
            ex = [r for r in rows if r["label_str"] == lab][:8]
            print(f"\n--- {lab} examples (path -> group, language, method)")
            for r in ex:
                print(f"  {Path(r['path']).relative_to(root)} -> {r['group']}, {r['language']}, {r['method']}")
        return
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
