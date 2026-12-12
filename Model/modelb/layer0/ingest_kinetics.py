#!/usr/bin/env python3
"""
ingest_kinetics.py — pull REAL-WORLD motion clips from Kinetics-700 into the 文言 curriculum.

Why this dataset: the measured Model B bottleneck is WITHIN-concept diversity. Kinetics has
ELEVEN distinct "eating …" classes (burger/cake/carrots/chips/doughnuts/hotdog/ice-cream/
nachos/spaghetti/watermelon) — i.e. 食 grounded in eleven genuinely different scenes, filmed
by different people in different places. Stock footage cannot supply that.

Access: CVDF mirrors Kinetics-700 on public S3 — NO form, NO account (verified). Val parts are
~50MB each (train ~1.64GB), so we stream: download one part → extract ONLY the clips whose
YouTube-id is in our target classes → sample frames → DELETE the video + part. Peak disk stays
tiny regardless of how many parts we walk.

  python3 ingest_kinetics.py --split val --parts 40 --frames 8 --per-concept 400
Writes <out>/kinetics_index.json in the SAME schema as video_index.json, so
train_modelb.py consumes it with no changes.
"""
import argparse, csv, io, json, os, shutil, subprocess, sys, tarfile, urllib.request

UA = "ModelB-research/0.1"
BASE = "https://s3.amazonaws.com/kinetics/700_2020"

# Kinetics label substrings -> (文言, kind). Multiple classes per concept is the POINT:
# each one is a different real-world instantiation of the same 文言 word.
CONCEPT_RULES = [
    ("食",   "motion", ["eating "]),
    ("饮",   "motion", ["drinking", "sipping cup", "tasting beer"]),
    ("走",   "motion", ["jogging", "running on treadmill"]),
    ("行",   "motion", ["jaywalking", "marching", "walking the dog", "walking through snow",
                        "tightrope walking", "walking on stilts"]),
    ("笑",   "motion", ["laughing"]),
    ("寝",   "motion", ["sleeping", "yawning"]),
    ("言",   "motion", ["answering questions", "news anchoring", "singing", "talking on cell phone"]),
    ("鱼游", "motion", ["swimming ", "snorkeling", "scuba diving", "ice swimming"]),
    ("鸟飞", "motion", ["feeding birds", "flying kite", "falconry"]),
]


def label_to_concept(label):
    for wy, kind, pats in CONCEPT_RULES:
        for p in pats:
            if p in label:
                return wy, kind, label
    return None


def fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    return os.path.getsize(dest)


def frames_from(video, outdir, n, res=128):
    os.makedirs(outdir, exist_ok=True)
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "default=noprint_wrappers=1:nokey=1", video],
                           capture_output=True, text=True, timeout=30)
        dur = float(r.stdout.strip())
    except Exception:
        dur = None
    fps = f"{n / (dur * 0.9):.4f}" if dur and dur > 1.5 else "1"
    ss = f"{dur * 0.05:.2f}" if dur and dur > 1.5 else "0"
    vf = f"scale={res}:{res}:force_original_aspect_ratio=increase,crop={res}:{res},fps={fps}"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", ss, "-i", video,
                    "-vf", vf, "-frames:v", str(n), os.path.join(outdir, "frame_%03d.png")],
                   check=False)
    return sorted(f for f in os.listdir(outdir) if f.endswith(".png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--parts", type=int, default=40, help="tarball parts to walk")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--per-concept", type=int, default=400, help="cap clips per 文言 concept")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "..", "data"))
    ap.add_argument("--res", type=int, default=128)
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    # Kinetics tarballs are ORGANIZED BY CLASS FOLDER ("abseiling/xxx.mp4") and the parts are
    # alphabetical, so the first two parts held only "a" classes — that is why the first run
    # extracted 0 clips. Two consequences we exploit:
    #   (a) the FOLDER NAME is the label — no annotation CSV lookup needed;
    #   (b) we can PROBE a part with a ~1MB ranged request to learn its class, and only
    #       download in full the ~45 parts we actually want (2GB instead of 35GB).
    paths = urllib.request.urlopen(urllib.request.Request(
        f"{BASE}/{args.split}/k700_2020_{args.split}_path.txt",
        headers={"User-Agent": UA}), timeout=120).read().decode().split()
    print(f"[parts] {len(paths)} parts in split '{args.split}'", flush=True)

    def probe(url):
        """Read the first tar member's folder name using a small ranged GET."""
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-1500000"})
            data = urllib.request.urlopen(req, timeout=90).read()
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
                for m in tf:
                    if "/" in m.name:
                        return m.name.split("/")[0]
        except Exception:
            pass
        return None

    index, per = [], {}
    tmp = os.path.join(out, "_k_tmp")
    os.makedirs(tmp, exist_ok=True)
    checked = 0
    for i, url in enumerate(paths):
        if len(per) and all(v >= args.per_concept for v in per.values()) and len(per) >= 8:
            break
        if checked >= args.parts:
            break
        cls = probe(url.strip())
        if not cls:
            continue
        hit = label_to_concept(cls.replace("_", " "))
        if not hit:
            continue
        wy, kind, _ = hit
        if per.get(wy, 0) >= args.per_concept:
            continue
        checked += 1
        tarp = os.path.join(tmp, "part.tar.gz")
        try:
            sz = fetch(url.strip(), tarp)
        except Exception as e:
            print(f"  [part {i}] fetch failed: {e}", file=sys.stderr); continue
        got = 0
        try:
            with tarfile.open(tarp, "r:gz") as tf:
                for mem in tf:
                    if not mem.isfile() or not mem.name.endswith((".mp4", ".mkv", ".webm")):
                        continue
                    if per.get(wy, 0) >= args.per_concept:
                        break
                    vid = os.path.basename(mem.name)
                    vpath = os.path.join(tmp, vid)
                    with open(vpath, "wb") as f:
                        shutil.copyfileobj(tf.extractfile(mem), f)
                    fdir = os.path.join(out, "kinetics_frames", os.path.splitext(vid)[0])
                    fr = frames_from(vpath, fdir, args.frames, args.res)
                    os.remove(vpath)
                    if len(fr) >= 2:
                        index.append({"concept": f"k_{cls}", "wenyan": wy, "kind": kind,
                                      "clip": vid, "frames_dir": fdir, "n_frames": len(fr),
                                      "src": "kinetics700", "label": cls})
                        per[wy] = per.get(wy, 0) + 1; got += 1
                    else:
                        shutil.rmtree(fdir, ignore_errors=True)
        except Exception as e:
            print(f"  [part {i}] extract error: {e}", file=sys.stderr)
        finally:
            if os.path.exists(tarp):
                os.remove(tarp)
        print(f"[{checked}/{args.parts}] part{i} '{cls}' -> {wy} +{got} (total {len(index)}) {per}", flush=True)
        json.dump(index, open(os.path.join(out, "kinetics_index.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[done] {len(index)} clips -> kinetics_index.json | per concept: {per}", flush=True)


if __name__ == "__main__":
    main()
