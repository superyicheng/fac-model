#!/usr/bin/env python3
"""
acquire_video.py — Model B VIDEO acquisition (the modality Objaverse can't give):
  • SCENE-VIDEO for the FIELD concepts (sun/water/fire/rain/… → grounds the field)
  • creature/action VIDEO (dog running, bird flying, … → grounds dynamics)

Sources (keyless first, so no account needed):
  • Wikimedia Commons  — keyless API, CC / public-domain video          [default]
  • Pixabay            — free stock video, richer coverage              [if PIXABAY_KEY set]
Frames are extracted with ffmpeg (validated present). This is the video analog of
render_all.py: each clip → N frames → material for the hybrid field/dynamics training.

  python3 acquire_video.py --per 2 --frames 8 --out /workspace/modelb/data
Writes <out>/video_index.json : [{concept, wenyan, kind, clip, frames_dir, n_frames, src}]
"""
import argparse, concurrent.futures as cf, hashlib, json, os, random, shutil, subprocess, sys, threading, time, urllib.error, urllib.parse, urllib.request

UA = "ModelB-research-crawler/0.1 (educational; contact via runpod)"

# concept -> (文言, kind, [search queries])
# Queries are DISAMBIGUATED so distinct concepts don't collide on the same stock clip
# (first pass: cloud/sun and water/river each returned the SAME file — a data poison that
# would teach one percept → two different 文言 words). Dark-clip failures (rain/thunder)
# are handled by the brightness gate in extract_frames().
CONCEPTS = {
    # MULTI-ANGLE queries per concept. The measured failure was WITHIN-concept diversity:
    # 40 clips of 火 that are all campfires teach "campfire", not 火. Each concept now spans
    # genuinely different instances / scales / contexts, which is what from-scratch vision needs.
    # ---- FIELD ----
    "fire":  ("火", "field", ["campfire flames", "candle flame closeup", "wildfire forest",
                              "gas stove burner flame", "torch fire night", "fireplace burning logs"]),
    "water": ("水", "field", ["water pouring glass", "water surface ripples", "water splash slow motion",
                              "tap water running", "underwater bubbles", "raindrops water puddle"]),
    "rain":  ("雨", "field", ["rain on window daylight", "heavy rain street day", "rain falling leaves",
                              "rain umbrella walking", "rain puddle drops"]),
    "sea":   ("海", "field", ["ocean waves", "sea waves beach", "aerial ocean surface",
                              "stormy sea waves", "calm sea horizon"]),
    "river": ("河", "field", ["river rapids rocks", "mountain river flowing", "wide river aerial",
                              "forest stream water", "waterfall river"]),
    "cloud": ("云", "field", ["cumulus clouds blue sky", "clouds timelapse blue", "storm clouds dark",
                              "clouds from airplane", "sunset clouds sky"]),
    "snow":  ("雪", "field", ["snow falling", "snowfall forest", "snow covered field",
                              "blizzard snow wind", "snow on branches"]),
    "wind":  ("风", "field", ["wind blowing trees", "windy grass field", "wind wheat field",
                              "flag waving wind", "leaves blowing wind"]),
    "sun":   ("日", "field", ["sun shining sky", "sunset sun sky horizon", "sunrise over sea",
                              "sun through leaves", "sun lens flare sky"]),
    "moon":  ("月", "field", ["full moon night sky", "moon clouds night", "moon timelapse",
                              "crescent moon night"]),
    "star":  ("星", "field", ["stars night sky timelapse", "starry sky milky way", "night stars desert"]),
    "mountain": ("山", "field", ["mountain range aerial", "mountain peak clouds", "snow mountain",
                                 "green mountain valley", "rocky mountain cliff"]),
    "grass": ("草", "field", ["grass field wind", "green grass meadow", "grass closeup dew",
                              "lawn grass sunny", "tall grass field"]),
    "smoke": ("烟", "field", ["smoke rising", "smoke swirling black", "incense smoke",
                              "chimney smoke", "smoke fog light"]),
    "sand":  ("沙", "field", ["desert sand dunes", "sand blowing wind", "beach sand closeup",
                              "sand falling hand", "sand ripples desert"]),
    "ice":   ("冰", "field", ["ice melting", "ice crystals frozen", "iceberg glacier",
                              "ice cubes glass", "frozen lake ice"]),
    "tree":  ("木", "field", ["tree branches wind", "tree forest tall", "single tree field",
                              "tree trunk closeup", "autumn tree leaves"]),
    "flower": ("花", "field", ["flower blooming", "flowers garden wind", "rose flower closeup",
                               "sunflower field", "cherry blossom tree"]),
    "stone": ("石", "field", ["stones rocks closeup", "rocky ground", "pebbles stream",
                              "boulder rock nature", "stone wall closeup"]),
    # ---- OBJECT ----
    "dog":   ("犬", "object", ["dog closeup", "dog sitting grass", "puppy playing",
                               "dog portrait face", "dog walking park"]),
    "cat":   ("猫", "object", ["cat closeup", "cat sitting window", "kitten playing",
                               "cat face portrait", "cat walking"]),
    "horse": ("马", "object", ["horse standing field", "horse closeup head", "horses herd",
                               "horse galloping", "horse grazing"]),
    "cow":   ("牛", "object", ["cow grazing", "cattle field herd", "cow closeup face", "cows barn"]),
    "sheep": ("羊", "object", ["sheep grazing", "flock of sheep", "sheep closeup", "lamb field"]),
    "chicken": ("鸡", "object", ["chicken walking", "hen closeup", "rooster crowing", "chicks farm"]),
    "bird":  ("鸟", "object", ["bird perched branch", "bird closeup", "birds tree",
                               "parrot colorful", "eagle bird"]),
    "fish":  ("鱼", "object", ["fish aquarium", "fish underwater reef", "goldfish tank",
                               "fish school ocean"]),
    "butterfly": ("蝶", "object", ["butterfly flower", "butterfly wings closeup", "monarch butterfly"]),
    "boat":  ("舟", "object", ["boat on water", "small boat sailing", "fishing boat sea",
                               "wooden boat lake"]),
    "cart":  ("车", "object", ["car driving road", "car closeup", "vintage car", "truck driving"]),
    "door":  ("门", "object", ["wooden door opening", "door closeup", "old door house", "gate opening"]),
    "book":  ("书", "object", ["book pages turning", "open book closeup", "books shelf", "reading book"]),
    "bell":  ("钟", "object", ["bell ringing", "church bell tower", "small bell closeup"]),
    "tea":   ("茶", "object", ["tea pouring cup", "green tea cup", "tea leaves brewing", "teapot pouring"]),
    "rice":  ("饭", "object", ["cooked rice bowl", "rice grains closeup", "rice cooking pot"]),
    "fruit": ("果", "object", ["fruit basket", "apples fruit closeup", "oranges fruit", "berries fruit"]),
    # ---- MOTION ----
    "dog_run": ("犬走", "motion", ["dog running", "running dog grass", "dog running beach"]),
    "bird_fly": ("鸟飞", "motion", ["bird flying", "bird flight sky", "birds flying flock"]),
    "fish_swim": ("鱼游", "motion", ["fish swimming", "swimming fish underwater", "fish school swimming"]),
    "walk":  ("行", "motion", ["person walking street", "man walking full body", "woman walking park",
                               "people walking city"]),
    "run":   ("走", "motion", ["person running", "runner jogging park", "man running track"]),
    "eat":   ("食", "motion", ["person eating food", "eating meal table", "woman eating fruit"]),
    "drink": ("饮", "motion", ["person drinking water", "drinking glass water", "man drinking coffee"]),
    "laugh": ("笑", "motion", ["person laughing", "woman smiling laughing", "friends laughing"]),
    "sit":   ("坐", "motion", ["person sitting chair", "man sitting bench", "woman sitting reading"]),
    "stand": ("立", "motion", ["person standing still", "man standing portrait", "woman standing"]),
    "sleep": ("寝", "motion", ["person sleeping bed", "sleeping man", "woman sleeping"]),
    "speak": ("言", "motion", ["person talking camera", "man speaking", "woman talking phone"]),
}


def commons_videos(query, k):
    """Keyless Wikimedia Commons search for VIDEO files → list of (url, title)."""
    params = {"action": "query", "generator": "search",
              "gsrsearch": f"{query} filetype:video", "gsrnamespace": "6", "gsrlimit": str(k * 3),
              "prop": "imageinfo", "iiprop": "url|mediatype|size", "format": "json"}
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        data = json.load(urllib.request.urlopen(req, timeout=30))
    except Exception as e:
        print(f"  [commons] query '{query}' failed: {e}", file=sys.stderr)
        return []
    out = []
    for p in (data.get("query", {}).get("pages", {}) or {}).values():
        ii = (p.get("imageinfo") or [{}])[0]
        if ii.get("mediatype") == "VIDEO" and ii.get("url") and (ii.get("size", 0) < 80_000_000):
            out.append((ii["url"], p.get("title", "")))
    return out[:k]


def pixabay_videos(query, k, key, max_pages=3):
    """Paginated fetch — Pixabay serves 200/page and ~500 totalHits per query, so we can
    pull FAR more than a handful per concept. LLM-scale training needs depth per concept."""
    out, seen = [], set()
    for page in range(1, max_pages + 1):
        if len(out) >= k:
            break
        params = {"key": key, "q": query, "per_page": "200", "page": str(page),
                  "video_type": "film"}
        url = "https://pixabay.com/api/videos/?" + urllib.parse.urlencode(params)
        try:
            data = json.load(urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": UA}), timeout=45))
        except Exception as e:
            print(f"  [pixabay] '{query}' p{page} failed: {e}", file=sys.stderr)
            break
        hits = data.get("hits", [])
        if not hits:
            break
        for h in hits:
            v = (h.get("videos", {}).get("small") or h.get("videos", {}).get("medium")
                 or h.get("videos", {}).get("tiny") or {})
            u = v.get("url")
            if u and u not in seen:
                seen.add(u)
                out.append((u, f"pixabay_{h.get('id')}"))
    return out[:k]


def download(url, dest, retries=5):
    """Download with exponential backoff on HTTP 429. Pixabay rate-limits aggressive
    parallel pulls; a 12-worker sweep got 18 concepts then hit 429 on everything after.
    Backoff + fewer workers makes large acquisitions reliable."""
    delay = 2.0
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=90) as r, open(dest, "wb") as f:
                f.write(r.read())
            return os.path.getsize(dest) > 1000
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < retries - 1:
                time.sleep(delay + random.random())
                delay = min(delay * 2, 30)
                continue
            print(f"  [dl] {url[:50]} failed: {e}", file=sys.stderr)
            return False
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(delay)
                delay = min(delay * 2, 20)
                continue
            print(f"  [dl] {url[:50]} failed: {e}", file=sys.stderr)
            return False
    return False


MIN_BRIGHTNESS = 26.0     # mean 0-255; below this the clip is too dark to learn from
MIN_MOTION = 2.0          # mean |frame_t - frame_t+1|; below this the clip is frozen


def clip_duration(clip):
    """Seconds via ffprobe; None if unknown."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "default=noprint_wrappers=1:nokey=1", clip],
                           capture_output=True, text=True, timeout=30)
        return float(r.stdout.strip())
    except Exception:
        return None


def extract_frames(clip, outdir, n, min_brightness=MIN_BRIGHTNESS, min_motion=MIN_MOTION):
    """Sample n square frames SPREAD ACROSS THE WHOLE CLIP, then gate on brightness and
    motion. Fixed-fps sampling took all frames from the first seconds, which yielded
    'frozen' clips (dog_run had no visible running) — useless for the dynamics term."""
    os.makedirs(outdir, exist_ok=True)
    dur = clip_duration(clip)
    # spread n frames over the clip (skip the first/last 5% to avoid fades)
    fps = f"{n / (dur * 0.9):.4f}" if dur and dur > 1.5 else "2"
    ss = f"{dur * 0.05:.2f}" if dur and dur > 1.5 else "0.5"
    vf = f"scale=128:128:force_original_aspect_ratio=increase,crop=128:128,fps={fps}"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", ss, "-i", clip, "-vf", vf,
                    "-frames:v", str(n), os.path.join(outdir, "frame_%03d.png")], check=False)
    frames = sorted([f for f in os.listdir(outdir) if f.endswith(".png")])
    if len(frames) < 2:
        return []

    def drop(reason):
        for f in frames:
            os.remove(os.path.join(outdir, f))
        print(f"  [reject] {os.path.basename(clip)}: {reason}", file=sys.stderr)
        return []

    try:
        import numpy as np
        from PIL import Image
        g = [np.asarray(Image.open(os.path.join(outdir, f)).convert("L"), dtype=np.float32)
             for f in frames]
        lum = float(np.mean([x.mean() for x in g]))
        if lum < min_brightness:
            return drop(f"too dark (mean {lum:.1f} < {min_brightness})")
        motion = float(np.mean([np.abs(g[i + 1] - g[i]).mean() for i in range(len(g) - 1)]))
        if motion < min_motion:
            return drop(f"frozen (inter-frame change {motion:.2f} < {min_motion})")
    except ImportError:
        pass
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=2, help="clips per concept")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--out", default="/workspace/modelb/data")
    ap.add_argument("--only", nargs="*", help="restrict to these concepts")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
    ap.add_argument("--keep-clips", action="store_true",
                    help="keep source videos (default: delete after frame extraction)")
    args = ap.parse_args()
    key = os.environ.get("PIXABAY_KEY")
    clips_dir = os.path.join(args.out, "video_clips")
    os.makedirs(clips_dir, exist_ok=True)

    index = []
    seen_hashes = {}   # content-hash -> concept that claimed it (cross-concept dedupe)
    concepts = {k: v for k, v in CONCEPTS.items() if not args.only or k in args.only}
    if args.only and not concepts:
        # Guard: a shell that doesn't word-split (zsh) passes "a b c" as ONE arg, silently
        # matching nothing and "succeeding" with 0 concepts. Fail loudly instead.
        sys.exit(f"[fatal] --only matched NO concepts. Got {args.only!r}. "
                 f"In zsh use ${{=VAR}} to word-split. Valid: {sorted(CONCEPTS)[:6]}…")
    lock = threading.Lock()

    def fetch_one(c, wy, kind, j, url, title):
        """download → dedupe → frames; returns an index record or None."""
        ext = os.path.splitext(url.split("?")[0])[1] or ".mp4"
        clip = os.path.join(clips_dir, f"{c}_{j}{ext}")
        if not download(url, clip):
            return None
        h = hashlib.md5(open(clip, "rb").read()).hexdigest()
        with lock:
            if h in seen_hashes:
                os.remove(clip)
                return None
            seen_hashes[h] = c
        fdir = os.path.join(args.out, "video_frames", f"{c}_{j}")
        frames = extract_frames(clip, fdir, args.frames)
        if not frames:
            return None
        # Source clips are DISPOSABLE once frames exist: at scale they dwarf the frames
        # (~9MB/clip vs ~0.25MB of frames) and would fill the disk. Training reads frames only.
        if not args.keep_clips:
            try:
                os.remove(clip)
            except OSError:
                pass
        return {"concept": c, "wenyan": wy, "kind": kind, "clip": clip,
                "frames_dir": fdir, "n_frames": len(frames),
                "src": "pixabay" if key else "commons"}

    for c, (wy, kind, queries) in concepts.items():
        got, seen_urls = [], set()
        need = int(args.per * 2.0)          # over-fetch; gates prune
        for q in queries:
            hits = (pixabay_videos(q, need, key) if key else commons_videos(q, need))
            for u, t in hits:
                if u not in seen_urls:
                    seen_urls.add(u); got.append((u, t))
            if len(got) >= need:
                break
        kept = []
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(fetch_one, c, wy, kind, j, u, t): j
                    for j, (u, t) in enumerate(got)}
            for fut in cf.as_completed(futs):
                r = fut.result()
                if r:
                    kept.append(r)
                    if len(kept) >= args.per:
                        break
        for r in kept[:args.per]:
            index.append(r)
        # clean up any surplus beyond --per
        for r in kept[args.per:]:
            shutil.rmtree(r["frames_dir"], ignore_errors=True)
            if os.path.exists(r["clip"]):
                os.remove(r["clip"])
        print(f"[{c}({wy})] {len(kept[:args.per])}/{args.per} clips", flush=True)

    # MERGE (don't clobber): with --only, keep other concepts' entries already on disk
    out_path = os.path.join(args.out, "video_index.json")
    if args.only and os.path.exists(out_path):
        prev = json.load(open(out_path, encoding="utf-8"))
        index = [x for x in prev if x["concept"] not in concepts] + index
    json.dump(index, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[done] {len(index)} clips across {len(concepts)} concepts -> video_index.json "
          f"(source: {'pixabay' if key else 'commons'})", flush=True)


if __name__ == "__main__":
    main()
