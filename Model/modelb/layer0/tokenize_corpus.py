#!/usr/bin/env python3
"""
tokenize_corpus.py — re-express the whole Model B corpus as DISCRETE TOKENS (Emu3 formulation).

WHY. Our architecture predicted image latents in continuous space (JEPA-style MSE against an EMA
target) and text in discrete space, balanced by `lat_w`. Four measurements said that split was not
paying for itself: `lat_w=0` beat `lat_w=1`; `action_gain` read 0.0000; the latent collapsed and
needed VICReg to prop up; and the scaling slope was flat at N^(0.002).

Emu3 (Wang et al., Nature, Jan 2026) makes EVERYTHING one discrete next-token problem, and reports
that this converges faster than diffusion for equal samples — data efficiency, which is our binding
constraint. Their vision tokenizer is Apache-2.0 and works standalone, verified on our own EPIC
frames.

The property that matters: once frames are token sequences, predicting frame t+1's tokens given
frame t plus the action IS forward dynamics. The world model and the language model stop being two
objectives to balance and become one cross-entropy.

TOKEN BUDGET — measured, not assumed. The tokenizer is fully convolutional, so cost scales with
input size (bypass its processor, which otherwise upscales everything to 512x512):

    512x512 -> 4096 tokens     256x256 -> 1024 tokens
    128x128 ->  256 tokens     64x64   ->   64 tokens

We use 128x128 = 256 tokens/frame. Reconstruction at that size preserves scene structure (objects,
layout, body position) while costing 4x less than 256x256; texture detail is not what a world model
needs.

VOCABULARY. Visual codes are OFFSET above the existing 文言 vocabulary so one embedding table and
one softmax cover both:

    [0, 8877)                文言 characters + math + existing control tokens
    [8877, 8877+16384)       Emu3 visual codes (16384 REACHABLE, not the declared 32768)
    [25261, ...)             new control tokens (<bov>, <eov>, <act>, <say>, <nextobs>)

The 文言-only constraint is preserved: a visual codebook contains no English or Chinese.

  python3 tokenize_corpus.py --res 128 --out ../data/tokens
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
VOCAB = os.path.join(HERE, "..", "tokenizer", "vocab.json")
MODEL = "BAAI/Emu3-VisionTokenizer"

INDICES = ["video_index.json", "kinetics_index.json", "ssv2_index.json", "epic_index.json"]
NEW_CONTROL = ["<bov>", "<eov>", "<act>", "<say>", "<nextobs>"]


def _resolve(p, roots):
    """Our two index shapes use DIFFERENT relative-path conventions, which is a trap worth naming:
    `frames_dir` (video/kinetics/ssv2) is relative to the PROJECT ROOT, while EPIC's `frames` are
    relative to the INDEX DIRECTORY. Code that assumes either one alone silently finds nothing —
    which is precisely how 3,475 EPIC clips got skipped without a word earlier. Try every root."""
    if os.path.isabs(p):
        return p if os.path.exists(p) else None
    for r in roots:
        c = os.path.join(r, p)
        if os.path.exists(c):
            return c
    return None


def frames_of(item, roots):
    """Both index shapes: an explicit `frames` list (EPIC) or a frames_dir of frame_*.png."""
    import glob
    if item.get("frames"):
        fs = [_resolve(f, roots) for f in item["frames"]]
        return [f for f in fs if f]
    d = item.get("frames_dir") or item.get("render_dir")
    if not d:
        return []
    d = _resolve(d, roots)
    if not d:
        return []
    return sorted(glob.glob(os.path.join(d, "frame_*.png")) or
                  glob.glob(os.path.join(d, "view_*.png")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=128, help="128 -> 256 tokens/frame")
    ap.add_argument("--out", default=os.path.join(DATA, "tokens"))
    ap.add_argument("--limit", type=int, default=0, help="debug: cap clips per index")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--sources", nargs="+", default=None,
                    help="subset of indices to tokenize; per-source outputs are independent, so a "
                         "source still being ingested can be folded in later without redoing others")
    ap.add_argument("--max-frames", type=int, default=8,
                    help="frames per clip to encode; 8 is what every source now holds")
    args = ap.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoModel

    os.makedirs(args.out, exist_ok=True)
    base = json.load(open(VOCAB, encoding="utf-8"))
    n_text = len(base)
    print(f"[vocab] 文言/math tokens: {n_text}", flush=True)

    print(f"[load] {MODEL} ...", flush=True)
    tok = AutoModel.from_pretrained(MODEL, trust_remote_code=True).eval()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = tok.to(dev)

    VIS_OFFSET = n_text
    # MEASURED, NOT TRUSTED. config.codebook_size and the Nature paper both say 32768, but
    # quantize.embedding.weight rows 16384+ have norm exactly 0.0 — dead, never initialised — and
    # no synthetic probe (uniform/gaussian noise, pure white/black/grey) nor any of our 7,016,448
    # real tokens ever emitted a code above 16381. The reachable codebook is 16384. Allocating
    # 32768 would add 16384 embedding rows that can never be observed or predicted.
    CODEBOOK = 16384
    CTRL_OFFSET = VIS_OFFSET + CODEBOOK
    ctrl = {c: CTRL_OFFSET + i for i, c in enumerate(NEW_CONTROL)}
    total_vocab = CTRL_OFFSET + len(NEW_CONTROL)
    print(f"[vocab] visual codes at [{VIS_OFFSET}, {CTRL_OFFSET})  "
          f"control at [{CTRL_OFFSET}, {total_vocab})  TOTAL {total_vocab}", flush=True)

    def encode(paths):
        """-> (n, T) int32 array of OFFSET visual codes."""
        xs = []
        for p in paths:
            im = Image.open(p).convert("RGB").resize((args.res, args.res))
            xs.append(torch.tensor(np.asarray(im), dtype=torch.float32).permute(2, 0, 1) / 127.5 - 1.0)
        x = torch.stack(xs).to(dev)
        with torch.no_grad():
            c = tok.encode(x)
        return (c.reshape(len(paths), -1).cpu().numpy().astype(np.int32) + VIS_OFFSET)

    todo = ([f"{x}_index.json" for x in args.sources] if args.sources else INDICES)
    manifest, n_tok = [], 0
    for name in todo:
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            print(f"[skip] {name} missing", flush=True)
            continue
        items = json.load(open(path, encoding="utf-8"))
        if args.limit:
            items = items[:args.limit]
        idx_dir = os.path.dirname(os.path.abspath(path))
        roots = [idx_dir,                                  # EPIC: relative to the index dir
                 os.path.abspath(os.path.join(idx_dir, "..", "..")),  # project root
                 os.path.abspath(os.path.join(idx_dir, "..")), os.getcwd()]
        recs, buf, meta = [], [], []

        def flush():
            nonlocal n_tok
            if not buf:
                return
            arr = encode(buf)
            for row, m in zip(arr, meta):
                recs.append({**m, "codes": row})
                n_tok += len(row)
            buf.clear(); meta.clear()

        for it in items:
            fs = frames_of(it, roots)
            if len(fs) < 2:
                continue
            # ALL frames, not first-and-last.
            # The earlier version kept only (first, last), which turns every clip into a single
            # TRANSITION. A pair cannot express a trajectory, so next-frame prediction collapses to
            # one decision and there is no sequence for a world model to roll forward. video,
            # kinetics and ssv2 have held 8 frames each all along; EPIC is being re-fetched at 8.
            # Taking all of them multiplies the visual corpus 4x (7.0M -> ~28M tokens), which also
            # moves the Chinchilla-justified model size up by the same factor.
            fs = fs[:args.max_frames]
            for tag, f in enumerate(fs):
                buf.append(f)
                meta.append({"wy": it["wenyan"], "tag": tag, "n_frames": len(fs),
                             "clip": it.get("clip") or it.get("seg") or f,
                             "src": it.get("src", name),
                             "action": it.get("action_wy") or
                                       (it["wenyan"] if it.get("kind") == "motion" else None)})
                if len(buf) >= args.batch:
                    flush()
        flush()

        if not recs:
            sys.exit(f"[fatal] {name} produced 0 tokenized frames — refusing to write an empty "
                     f"source (this is the silent-skip failure the loader already hit once)")
        codes = np.stack([r["codes"] for r in recs])
        np.save(os.path.join(args.out, name.replace("_index.json", "") + "_codes.npy"), codes)
        side = [{k: v for k, v in r.items() if k != "codes"} for r in recs]
        json.dump(side, open(os.path.join(args.out, name.replace("_index.json", "") + "_meta.json"),
                             "w", encoding="utf-8"), ensure_ascii=False)
        n_act = sum(1 for r in side if r["action"])
        print(f"[{name}] {len(recs)} frames -> {codes.shape}  "
              f"({n_act} carry an action label)", flush=True)
        manifest.append({"index": name, "frames": len(recs), "shape": list(codes.shape)})

    mpath = os.path.join(args.out, "manifest.json")
    prev = json.load(open(mpath, encoding="utf-8")) if os.path.exists(mpath) else {}
    known = {m["index"]: m for m in prev.get("sources", [])}
    known.update({m["index"]: m for m in manifest})
    manifest = list(known.values())
    n_tok = sum(m["shape"][0] * m["shape"][1] for m in manifest)
    json.dump({"res": args.res, "tokens_per_frame": (args.res // 8) ** 2,
               "n_text_vocab": n_text, "vis_offset": VIS_OFFSET, "codebook": CODEBOOK,
               "control": ctrl, "total_vocab": total_vocab, "sources": manifest,
               "total_visual_tokens": n_tok},
              open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n[done] {n_tok:,} visual tokens across {sum(m['frames'] for m in manifest)} frames")
    print(f"  -> {args.out}/manifest.json")


if __name__ == "__main__":
    main()
