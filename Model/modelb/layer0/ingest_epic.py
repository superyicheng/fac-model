#!/usr/bin/env python3
"""
ingest_epic.py — EPIC-KITCHENS-100 → 文言 ACTION-SUPERVISED transitions.

WHY THIS SOURCE IS DIFFERENT FROM EVERY OTHER ONE WE HAVE.

Our latent-action model measures `action_gain = 0.0000`. The audit against V-JEPA 2 explains why:
they get agency from an action-CONDITIONED model trained on real interaction data, while we were
trying to *infer* latent actions from passive video with no labels. That is a much harder problem
and the signal is probably not recoverable unsupervised at our scale.

EPIC-KITCHENS-100 supplies exactly what is missing: **67,217 segments annotated with a verb, a
noun, and precise start/stop frames**. That gives a ground-truth (state_before, ACTION, state_after)
triple — the inverse-dynamics setup, supervised. This is the only dataset we have where the action
is known rather than guessed.

ENGLISH NEVER REACHES THE MODEL. EPIC's labels are English verb/noun strings. They are used here
purely as a lookup key and are mapped to 文言 before anything is written to the index — the same
discipline as SSv2 templates and Kinetics class names. Nothing but 文言 (and numbers) enters
Model B.

VOCABULARY IS SHARED WITH SSv2/KINETICS ON PURPOSE. 取/置/开/闭/注/持/举/转/压/移/投/落/折/食/饮
already exist in the other ingesters. The same 文言 word must denote the same thing in every source,
or the grounding contradicts itself. New verbs here are ones the kitchen domain genuinely adds.

STREAM, NEVER STORE. The videos are 5-7 GB EACH (~700 GB total) — downloading them is impossible on
this machine. The server sets `Accept-Ranges: bytes`, so ffmpeg seeks directly into the remote file
and pulls only the bytes around the segment. Verified: 2 frames out of a 6.2 GB file, whole file
never fetched. Work is network-bound, so it parallelizes.

  python3 ingest_epic.py --per-verb 150 --workers 12
"""
import argparse, csv, glob, hashlib, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FRAMES = os.path.join(DATA, "frames_epic")

E55 = "https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d"
E100 = "https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m"

# EPIC verb -> 文言. Keys are EPIC's own `verb` column (the normalised form, not the raw narration).
# Verbs kept are those with a clear PHYSICAL state change — the thing a world model must predict.
# Deliberately omitted: look/check/search/feel/smell/wait/use/prepare/transition/finish — no
# reliable visual state change, so they would teach noise.
VERB_MAP = {
    # shared with SSv2 — same 文言 word, same meaning
    "take": "取", "pick-up": "取", "grab": "取", "get": "取",
    "put": "置", "put-down": "置", "place": "置", "put-on": "置",
    "open": "开", "close": "闭",
    "pour": "注", "pour-into": "注",
    "hold": "持", "lift": "举",
    "turn": "转", "flip": "转", "rotate": "转",
    "press": "压", "squeeze": "压",
    "move": "移", "throw": "投", "drop": "落",
    "fold": "折", "insert": "入", "put-in": "入", "put-into": "入",
    # shared with Kinetics
    "eat": "食", "drink": "饮",
    # new, and genuinely added by the kitchen domain
    "wash": "洗", "rinse": "洗", "clean": "洗",
    "cut": "切", "chop": "切", "slice": "切",
    "mix": "搅", "stir": "搅",
    "dry": "拭", "wipe": "拭", "scrub": "拭",
    "peel": "剥", "remove": "去", "fill": "实",
    "shake": "摇", "break": "破", "pull": "引",
    "scoop": "舀", "wrap": "裹", "hang": "悬",
    "roll": "卷", "sprinkle": "撒", "turn-on": "启",
}

MIN_BRIGHT = 26.0     # same gate as acquire_video.py
MIN_MOTION = 2.0      # a segment whose two frames are identical teaches nothing


def video_url(vid):
    """P01_01 -> EPIC-55 tree (videos 01-99); P01_101 -> EPIC-100 extension tree."""
    part, idx = vid.split("_")
    return (f"{E100}/{part}/videos/{vid}.MP4" if int(idx) >= 100
            else f"{E55}/videos/train/{part}/{vid}.MP4")


def ts_to_sec(t):
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def grab(url, t0, t1, outdir, stem, n_frames=8):
    """Pull N frames evenly spaced across the action, via ranged HTTP seek.

    WHY N AND NOT 2. The first version took only first-and-last, which made every EPIC clip a PAIR.
    Measured consequence: with a pair there is no temporal sequence to predict — the model sees one
    transition and the "world model" reduces to a single step. video/kinetics/ssv2 already hold 8
    frames per clip and we were discarding six of them; EPIC never had them at all. 8 frames turns a
    single transition into a trajectory, which is what makes next-frame prediction a real task
    rather than one decision.
    """
    # N SEPARATE RANGED SEEKS, deliberately.
    # A "one ffmpeg call with -t + fps filter" version looked obviously better — one connection
    # instead of eight. Measured: it TIMED OUT past 120 s on a single 4 s segment, because -t makes
    # ffmpeg decode the span continuously over HTTP, while a seek jumps straight to the frame and
    # decodes one. The setup cost per seek is real but still cheaper than streaming the span.
    got = []
    span = max(t1 - t0, 0.2)
    times = [t0 + span * i / (n_frames - 1) for i in range(n_frames)]
    times[-1] = max(t1 - 0.05, t0 + 0.10)
    for idx, t in enumerate(times):
        dst = os.path.join(outdir, f"{stem}_{idx:02d}.jpg")
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", url,
             "-frames:v", "1", "-vf", "scale=256:-1", dst],
            capture_output=True, timeout=300)
        if r.returncode != 0 or not os.path.exists(dst) or os.path.getsize(dst) < 512:
            for g in got:
                os.path.exists(g) and os.remove(g)
            return None
        got.append(dst)
    return got


def check(paths):
    """Brightness + motion gate. Returns (ok, sha of first frame). Motion is measured
    first-vs-last, which is the widest span the clip offers."""
    from PIL import Image, ImageChops, ImageStat
    ims = [Image.open(p).convert("RGB") for p in paths]
    if min(ImageStat.Stat(im.convert("L")).mean[0] for im in ims) < MIN_BRIGHT:
        return False, None
    a, b = ims[0].resize((64, 64)), ims[-1].resize((64, 64))
    if ImageStat.Stat(ImageChops.difference(a, b).convert("L")).mean[0] < MIN_MOTION:
        return False, None
    return True, hashlib.sha1(open(paths[0], "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default=os.path.join(
        HERE, "..", "..", "..", "epic100", "EPIC_100_train.csv"),
        help="EPIC_100_train.csv")
    ap.add_argument("--frames", type=int, default=8,
                    help="frames per segment; 8 matches video/kinetics/ssv2 so every source has "
                         "the same temporal depth")
    ap.add_argument("--per-verb", type=int, default=150)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-per-video", type=int, default=6,
                    help="diversity: don't take everything from one kitchen")
    ap.add_argument("--out", default=os.path.join(DATA, "epic_index.json"))
    args = ap.parse_args()

    if not os.path.exists(args.ann):
        sys.exit(f"[fatal] annotations not found: {args.ann}\n"
                 f"  git clone --depth 1 "
                 f"https://github.com/epic-kitchens/epic-kitchens-100-annotations.git")
    os.makedirs(FRAMES, exist_ok=True)

    rows = list(csv.DictReader(open(args.ann)))
    print(f"[ann] {len(rows)} annotated segments", flush=True)

    # select a balanced, video-diverse subset BEFORE touching the network
    want, per_verb, per_video = [], {}, {}
    for r in rows:
        wy = VERB_MAP.get(r["verb"])
        if not wy:
            continue
        if per_verb.get(wy, 0) >= args.per_verb:
            continue
        if per_video.get((r["video_id"], wy), 0) >= args.max_per_video:
            continue
        t0, t1 = ts_to_sec(r["start_timestamp"]), ts_to_sec(r["stop_timestamp"])
        if t1 - t0 < 0.4 or t1 - t0 > 12.0:      # too short to see, or not a single act
            continue
        want.append({"nid": r["narration_id"], "vid": r["video_id"], "wy": wy,
                     "t0": t0, "t1": t1})
        per_verb[wy] = per_verb.get(wy, 0) + 1
        per_video[(r["video_id"], wy)] = per_video.get((r["video_id"], wy), 0) + 1

    print(f"[plan] {len(want)} segments across {len(per_verb)} 文言 verbs", flush=True)
    print("  " + "  ".join(f"{k}:{v}" for k, v in sorted(per_verb.items())), flush=True)
    if not want:
        sys.exit("[fatal] nothing selected — check VERB_MAP against the annotation file")

    index, seen, done, fails = [], set(), 0, 0

    def work(w):
        # RESUMABLE. Frames already on disk are skipped, so the job can be stopped and restarted
        # (to change worker count, or after a machine reboot) without refetching. Without this,
        # lowering --workers meant discarding every frame already pulled.
        have = sorted(glob.glob(os.path.join(FRAMES, f"{w['nid']}_*.jpg")))
        if len(have) >= args.frames:
            return w, have, None
        for h in have:                      # partial segment: start it over cleanly
            os.path.exists(h) and os.remove(h)
        paths = grab(video_url(w["vid"]), w["t0"], w["t1"], FRAMES, w["nid"], args.frames)
        if not paths:
            return None
        ok, sha = check(paths)
        if not ok:
            for p in paths:
                os.path.exists(p) and os.remove(p)
            return None
        return w, paths, sha

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, w): w for w in want}
        for f in as_completed(futs):
            done += 1
            try:
                res = f.result()
            except Exception:
                res = None
            if not res:
                fails += 1
            else:
                w, paths, sha = res
                if sha is None:              # resumed from disk; re-hash for the dedup check
                    ok, sha = check(paths)
                    if not ok:
                        continue
                if sha in seen:                     # content-hash dedup, as everywhere else
                    for p in paths:
                        os.path.exists(p) and os.remove(p)
                else:
                    seen.add(sha)
                    index.append({
                        "concept": f"e_{w['wy']}", "wenyan": w["wy"], "kind": "motion",
                        # the reason this dataset exists for us: a SUPERVISED action label
                        # attached to a known before/after pair.
                        "action_wy": w["wy"], "supervised_action": True,
                        "frames": [os.path.relpath(p, DATA) for p in paths],
                        "src": "epic100", "seg": w["nid"],
                    })
            if done % 25 == 0:
                print(f"  [{done}/{len(want)}] kept {len(index)} fail {fails}", flush=True)

    json.dump(index, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    got = {}
    for e in index:
        got[e["wenyan"]] = got.get(e["wenyan"], 0) + 1
    print(f"\n[epic] {len(index)} action-supervised transitions -> {args.out}")
    print("  " + "  ".join(f"{k}:{v}" for k, v in sorted(got.items())))


if __name__ == "__main__":
    main()
