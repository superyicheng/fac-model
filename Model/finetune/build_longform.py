#!/usr/bin/env python3
"""
Build REAL long-form parallel passages (文言 ↔ modern) from the NiuTrans Classical-Modern corpus.

Why: consecutive lines inside a chapter are CONTIGUOUS text, so concatenating aligned line-pairs yields
genuine paragraph / multi-paragraph / chapter-level parallel data. `niutrans.jsonl` lost the work+chapter
grouping (it kept only flat sentence pairs), so we re-parse the original tree. This is the highest-quality
material available for teaching Model A document- and book-level translation — real classical prose, not synthetic.

  python3 build_longform.py --repo Classical-Modern --out data_longform/longform.jsonl
"""
from __future__ import annotations
import argparse, collections, json, os


def read_lines(p):
    with open(p, encoding="utf-8") as f:
        return [l.strip() for l in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Classical-Modern")
    ap.add_argument("--out", default="data_longform/longform.jsonl")
    ap.add_argument("--windows", default="2,4,8,16,32", help="lines per passage")
    ap.add_argument("--max-chars", type=int, default=2400, help="cap per side so passages fit the seq budget")
    ap.add_argument("--min-chars", type=int, default=40)
    args = ap.parse_args()

    windows = [int(w) for w in args.windows.split(",")]
    root = os.path.join(args.repo, "双语数据")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    stats = collections.Counter()
    per_window = collections.Counter()
    chars = collections.Counter()
    n_chapters = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for work in sorted(os.listdir(root)):
            wdir = os.path.join(root, work)
            if not os.path.isdir(wdir):
                continue
            for chap in sorted(os.listdir(wdir)):
                cdir = os.path.join(wdir, chap)
                sp, tp = os.path.join(cdir, "source.txt"), os.path.join(cdir, "target.txt")
                if not (os.path.isfile(sp) and os.path.isfile(tp)):
                    continue
                cls_lines, mod_lines = read_lines(sp), read_lines(tp)
                if len(cls_lines) != len(mod_lines):
                    stats["chapters_misaligned"] += 1
                    continue
                pairs = [(c, m) for c, m in zip(cls_lines, mod_lines) if c and m]
                if len(pairs) < 2:
                    continue
                n_chapters += 1
                for w in windows:
                    if len(pairs) < w:
                        continue
                    for i in range(0, len(pairs) - w + 1, w):      # non-overlapping windows
                        chunk = pairs[i:i + w]
                        cls = "".join(c for c, _ in chunk)
                        mod = "".join(m for _, m in chunk)
                        if len(cls) < args.min_chars or len(mod) < args.min_chars:
                            continue
                        if len(cls) > args.max_chars or len(mod) > args.max_chars:
                            stats["too_long"] += 1
                            continue
                        out.write(json.dumps({"classical": cls, "modern": mod, "work": work,
                                              "chapter": chap, "n_lines": w}, ensure_ascii=False) + "\n")
                        stats["passages"] += 1
                        per_window[w] += 1
                        chars[w] += len(cls)

    print(f"chapters used: {n_chapters}  (misaligned skipped: {stats['chapters_misaligned']})")
    print(f"passages written: {stats['passages']:,}   (dropped too-long: {stats['too_long']:,})")
    print("\nby window size (lines/passage):")
    for w in windows:
        n = per_window[w]
        avg = chars[w] // n if n else 0
        print(f"  {w:3d} lines: {n:7,} passages   avg {avg:5,} 文言 chars")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    raise SystemExit(main())
