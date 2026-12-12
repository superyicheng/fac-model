#!/usr/bin/env python3
"""
ingest_ssv2.py — Something-Something v2 → 文言 physics/causality curriculum.

Why SSv2 is the most valuable material we have: every other source shows us WHAT things look
like; SSv2 shows what HAPPENS when you act on them. 168,913 annotated clips of physical
interaction map onto exactly the 文言 verbs a world model needs:

    置 20,043 · 移 16,592 · 推 13,098 · 投 6,100 · 取 5,006 · 落 4,680 · 裂 3,021 · 注 1,700 …

Our measured lesson is that ONLY data has moved Model B (objectives, depth, augmentation and the
unified architecture all produced no change; concept count and real-world clips produced gains).
SSv2 is the biggest remaining lever, and unlike stock footage its within-concept diversity is
enormous — 推 appears with hundreds of different objects, hands, surfaces and camera angles.

Disk: the archive is ~18GB split across parts and the laptop has far less free, so we STREAM —
decompress the concatenated parts as one tar stream, extract frames for wanted clips, and never
write a video to disk. Peak usage is a few MB.

  python3 ingest_ssv2.py --parts ~/Downloads/20bn-something-something-v2-0{0,1} \\
                         --labels modelb/data/ssv2 --per-concept 600 --frames 8
"""
import argparse, glob, json, os, subprocess, sys, tarfile, tempfile

# SSv2 template prefix -> (文言, kind). Templates are like "Pushing [something] from left to right".
TEMPLATE_RULES = [
    ("置", "motion", ["Putting", "Placing"]),
    ("移", "motion", ["Moving"]),
    ("推", "motion", ["Pushing"]),
    ("投", "motion", ["Throwing"]),
    ("取", "motion", ["Taking", "Picking"]),
    ("落", "motion", ["Dropping", "Letting"]),
    ("裂", "motion", ["Tearing"]),
    ("注", "motion", ["Pouring"]),
    ("折", "motion", ["Folding"]),
    ("开", "motion", ["Opening"]),
    ("闭", "motion", ["Closing", "Covering"]),
    ("举", "motion", ["Lifting"]),
    ("转", "motion", ["Turning", "Rotating"]),
    ("压", "motion", ["Pressing", "Squeezing"]),
    ("持", "motion", ["Holding"]),
]


def template_to_concept(t):
    for wy, kind, prefixes in TEMPLATE_RULES:
        for p in prefixes:
            if t.startswith(p):
                return wy, kind
    return None


def frames_from(video, outdir, n, res=128):
    os.makedirs(outdir, exist_ok=True)
    vf = (f"scale={res}:{res}:force_original_aspect_ratio=increase,crop={res}:{res}")
    # SSv2 clips are 2-6s; sample n frames evenly with the fps filter
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video,
                    "-vf", f"{vf},fps=3", "-frames:v", str(n),
                    os.path.join(outdir, "frame_%03d.png")], check=False)
    return sorted(f for f in os.listdir(outdir) if f.endswith(".png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", required=True,
                    help="split archive parts, IN ORDER (they concatenate into one tar.gz)")
    ap.add_argument("--labels", default="modelb/data/ssv2", help="dir holding train.json/validation.json")
    ap.add_argument("--out", default="modelb/data")
    ap.add_argument("--per-concept", type=int, default=600)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--max-clips", type=int, default=20000)
    args = ap.parse_args()

    # 1) id -> (文言, kind) from the annotations
    want = {}
    for name in ("train.json", "validation.json"):
        p = os.path.join(args.labels, name)
        if not os.path.exists(p):
            continue
        for r in json.load(open(p, encoding="utf-8")):
            m = template_to_concept(r["template"].replace("[", "").replace("]", ""))
            if m:
                want[str(r["id"])] = m
    print(f"[ann] {len(want)} target clips across {len({v[0] for v in want.values()})} 文言 verbs",
          flush=True)
    if not want:
        sys.exit("[fatal] no annotations found — expected train.json/validation.json in --labels")

    # 2) stream the concatenated parts as ONE tar.gz; never store a video
    parts = []
    for p in args.parts:
        parts.extend(sorted(glob.glob(os.path.expanduser(p))))
    print(f"[stream] {len(parts)} parts: {[os.path.basename(x) for x in parts]}", flush=True)
    cat = subprocess.Popen(["cat", *parts], stdout=subprocess.PIPE)

    index, per = [], {}
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    seen = 0
    try:
        with tarfile.open(fileobj=cat.stdout, mode="r|gz") as tf:   # r|gz = pure stream
            for mem in tf:
                if not mem.isfile() or not mem.name.endswith(".webm"):
                    continue
                seen += 1
                vid = os.path.splitext(os.path.basename(mem.name))[0]
                hit = want.get(vid)
                if not hit:
                    continue
                wy, kind = hit
                if per.get(wy, 0) >= args.per_concept:
                    continue
                with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmpf:
                    tmpf.write(tf.extractfile(mem).read())
                    tmp = tmpf.name
                fdir = os.path.join(out, "ssv2_frames", vid)
                fr = frames_from(tmp, fdir, args.frames, args.res)
                os.unlink(tmp)
                if len(fr) >= 2:
                    index.append({"concept": f"s_{wy}", "wenyan": wy, "kind": kind,
                                  "clip": vid, "frames_dir": fdir, "n_frames": len(fr),
                                  "src": "ssv2"})
                    per[wy] = per.get(wy, 0) + 1
                else:
                    import shutil; shutil.rmtree(fdir, ignore_errors=True)
                if len(index) % 100 == 0 and index:
                    json.dump(index, open(os.path.join(out, "ssv2_index.json"), "w",
                                          encoding="utf-8"), ensure_ascii=False, indent=1)
                    print(f"  scanned {seen} · kept {len(index)} · {per}", flush=True)
                if len(index) >= args.max_clips:
                    break
    except Exception as e:
        print(f"[stream ended] {type(e).__name__}: {e}", file=sys.stderr)
    finally:
        try:
            cat.kill()
        except Exception:
            pass
    json.dump(index, open(os.path.join(out, "ssv2_index.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[done] scanned {seen} clips · kept {len(index)} · per concept {per}", flush=True)


if __name__ == "__main__":
    main()
