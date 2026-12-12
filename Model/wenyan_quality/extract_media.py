#!/usr/bin/env python3
"""
extract_media.py — Goal 2 (Model A): pull the *language content* out of non-text media
so Model A can render it into 文言.

Design note (2026-07-23): audio is NOT a Model B modality (its residual — tone — has no
home in the 文言+math substrate). But the *words* spoken in a clip are still content, so
ASR remains available here as a CONTENT path only — it produces text, never a modality
feed. Vision (image / video-frame text) is the priority path.

Pipeline position:   media  ──►  extract_media.py  ──►  {id,text}  ──►  Model A  ──►  文言
This script is ONLY the first arrow (media → text). It never emits 文言 itself; that is
Model A's job (run_translation.py / translate_corpus.py on the {id,text} output).

Backends are pluggable and degrade gracefully — a missing engine prints an install hint
and that path is skipped, rather than crashing the run.

  OCR   :  easyocr  (preferred, handles 中文)   |  pytesseract + tesseract binary (fallback)
  frames:  opencv-python (cv2)                  |  ffmpeg CLI (fallback)
  ASR   :  faster-whisper  (validated, CPU int8)   [--asr to enable; off by default]

Usage:
  # images in a folder -> text
  python3 extract_media.py --images ./pics/*.png --out media_text.jsonl
  # a video: OCR sampled frames (e.g. burned-in subtitles / on-screen text)
  python3 extract_media.py --video lecture.mp4 --fps 0.5 --out media_text.jsonl
  # a video, also transcribe speech as a content path
  python3 extract_media.py --video lecture.mp4 --asr --out media_text.jsonl

Output JSONL: {"id","source","modality","text"[,"lang","meta"]}   (resumable; skips done ids)
"""
import argparse, glob, json, os, sys, hashlib


def _hint(pkg, extra=""):
    print(f"[skip] backend '{pkg}' not available. install: {pkg}{(' ' + extra) if extra else ''}",
          file=sys.stderr)


# ---------- OCR ----------
_ocr_reader = None

def ocr_image(path, langs=("ch_sim", "en")):
    """Return recognized text from an image, or None if no OCR backend is available."""
    global _ocr_reader
    # preferred: easyocr (bundles a decent 中文 model, no system binary)
    try:
        import easyocr  # noqa
        if _ocr_reader is None:
            _ocr_reader = easyocr.Reader(list(langs), gpu=False)
        lines = _ocr_reader.readtext(path, detail=0, paragraph=True)
        return "\n".join(x for x in lines if x and x.strip()).strip()
    except ImportError:
        pass
    # fallback: pytesseract (needs the tesseract binary + chi_sim traineddata)
    try:
        import pytesseract
        from PIL import Image
        txt = pytesseract.image_to_string(Image.open(path), lang="chi_sim+eng")
        return txt.strip()
    except ImportError:
        _hint("easyocr", "(or: pip install pytesseract && brew install tesseract tesseract-lang)")
        return None
    except Exception as e:  # tesseract binary/traineddata missing, unreadable image, etc.
        print(f"[warn] OCR failed on {path}: {e}", file=sys.stderr)
        return None


# ---------- video frames ----------
def sample_frames(video, fps, outdir):
    """Sample frames at `fps` frames/sec into outdir; return list of frame paths."""
    os.makedirs(outdir, exist_ok=True)
    try:
        import cv2
        cap = cv2.VideoCapture(video)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(src_fps / max(fps, 1e-6))))
        paths, i, k = [], 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                p = os.path.join(outdir, f"frame_{k:06d}.png")
                cv2.imwrite(p, frame)
                paths.append(p)
                k += 1
            i += 1
        cap.release()
        return paths
    except ImportError:
        # fallback: ffmpeg CLI
        import subprocess, shutil
        if not shutil.which("ffmpeg"):
            _hint("opencv-python", "(or install ffmpeg CLI)")
            return []
        pat = os.path.join(outdir, "frame_%06d.png")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", video,
                        "-vf", f"fps={fps}", pat], check=False)
        return sorted(glob.glob(os.path.join(outdir, "frame_*.png")))


# ---------- ASR (content path only; NOT a Model B modality) ----------
def transcribe(audio_or_video, model_size="base"):
    """Speech -> text via faster-whisper. Returns (text, lang) or (None, None)."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        _hint("faster-whisper")
        return None, None
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(audio_or_video, vad_filter=True)
    text = "".join(s.text for s in segments).strip()
    return text, getattr(info, "language", None)


# ---------- driver ----------
def _id(*parts):
    return hashlib.md5("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:16]

def _dedup_frames_text(frame_paths):
    """OCR each frame; collapse consecutive identical text (subtitles persist across frames)."""
    out, last = [], None
    for p in frame_paths:
        t = ocr_image(p)
        if t and t != last:
            out.append(t)
            last = t
    return "\n".join(out).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="*", default=[], help="image path(s)/globs to OCR")
    ap.add_argument("--video", help="video file: OCR sampled frames (on-screen text/subtitles)")
    ap.add_argument("--fps", type=float, default=0.5, help="frames/sec to sample from --video")
    ap.add_argument("--asr", action="store_true", help="also transcribe speech (content path)")
    ap.add_argument("--asr-model", default="base", help="faster-whisper size (tiny/base/small/...)")
    ap.add_argument("--out", default="media_text.jsonl")
    ap.add_argument("--framedir", default=None, help="where to dump sampled frames")
    args = ap.parse_args()

    done = set()
    if os.path.exists(args.out):
        for l in open(args.out, encoding="utf-8"):
            try:
                done.add(json.loads(l)["id"])
            except Exception:
                pass

    imgs = []
    for g in args.images:
        imgs.extend(sorted(glob.glob(g)) or [g])

    n = 0
    with open(args.out, "a", encoding="utf-8") as f:
        # images -> OCR
        for p in imgs:
            rid = _id("img", os.path.abspath(p))
            if rid in done:
                continue
            t = ocr_image(p)
            if t:
                f.write(json.dumps({"id": rid, "source": p, "modality": "image_ocr",
                                    "text": t}, ensure_ascii=False) + "\n")
                f.flush(); n += 1
                print(f"[ocr] {p}: {len(t)} chars", flush=True)

        # video -> frame OCR (+ optional ASR)
        if args.video:
            fdir = args.framedir or (args.video + ".frames")
            frames = sample_frames(args.video, args.fps, fdir)
            print(f"[video] sampled {len(frames)} frames @ {args.fps} fps", flush=True)
            vt = _dedup_frames_text(frames)
            if vt:
                rid = _id("vframes", os.path.abspath(args.video))
                if rid not in done:
                    f.write(json.dumps({"id": rid, "source": args.video, "modality": "video_ocr",
                                        "text": vt, "meta": {"frames": len(frames), "fps": args.fps}},
                                       ensure_ascii=False) + "\n")
                    f.flush(); n += 1
                    print(f"[video_ocr] {len(vt)} chars", flush=True)
            if args.asr:
                at, lang = transcribe(args.video, args.asr_model)
                if at:
                    rid = _id("asr", os.path.abspath(args.video))
                    if rid not in done:
                        f.write(json.dumps({"id": rid, "source": args.video, "modality": "speech_asr",
                                            "text": at, "lang": lang}, ensure_ascii=False) + "\n")
                        f.flush(); n += 1
                        print(f"[asr] {lang}: {len(at)} chars", flush=True)

    print(f"[done] wrote {n} new record(s) to {args.out}. "
          f"Next: Model A translates each 'text' -> 文言.", flush=True)


if __name__ == "__main__":
    main()
