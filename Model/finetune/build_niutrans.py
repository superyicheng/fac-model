#!/usr/bin/env python3
"""
Parse the cloned NiuTrans/Classical-Modern repo into niutrans.jsonl for prepare_data.py.

The repo's layout varies by folder, so this is defensive: it walks every text file,
handles both tab-separated (classical<TAB>modern) lines and directory pairs of two
files, and — crucially — decides WHICH side is the classical one automatically by
sampling structural_authenticity (the classical column scores higher). Register is
inferred from the source path via prepare_data.REGISTER_MAP.

Output rows: {"modern": ..., "classical": ..., "register": ...}

If your clone's structure differs and counts look wrong, inspect a few source files
and adjust detect_pairs(); the orientation logic is robust, the file-discovery is the
part most likely to need tweaking.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "wenyan_quality"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scorer import structural_authenticity   # noqa: E402
from prepare_data import infer_register       # noqa: E402


def sscore(t: str) -> float:
    return structural_authenticity(t)["score"] if t and t.strip() else 0.0


def a_is_classical(a_lines, b_lines, sample=40) -> bool:
    n = min(len(a_lines), len(b_lines), sample)
    if n == 0:
        return True
    sa = sum(sscore(a_lines[i]) for i in range(n)) / n
    sb = sum(sscore(b_lines[i]) for i in range(n)) / n
    return sa >= sb


def _read_lines(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        return [l.rstrip("\n") for l in f]


def from_tab_file(path):
    """classical<TAB>modern (either order) → (classical[], modern[])."""
    A, B = [], []
    for line in _read_lines(path):
        if "\t" in line:
            a, b = line.split("\t", 1)
            if a.strip() and b.strip():
                A.append(a.strip()); B.append(b.strip())
    if not A:
        return None
    if a_is_classical(A, B):
        return A, B
    return B, A


def from_source_target(src_path, tgt_path):
    """NiuTrans layout: source.txt is classical, target.txt is the modern translation,
    aligned line-for-line. Auto-orients via the scorer as a safety net."""
    cls = [l.strip() for l in _read_lines(src_path)]
    mod = [l.strip() for l in _read_lines(tgt_path)]
    n = min(len(cls), len(mod))
    pairs = [(cls[i], mod[i]) for i in range(n) if cls[i] and mod[i]]
    if not pairs:
        return None
    A, B = [p[0] for p in pairs], [p[1] for p in pairs]
    return (A, B) if a_is_classical(A, B) else (B, A)


def from_dir_pair(files):
    """A directory with exactly two text files (one classical, one modern)."""
    a, b = _read_lines(files[0]), _read_lines(files[1])
    n = min(len(a), len(b))
    a, b = [x.strip() for x in a[:n]], [x.strip() for x in b[:n]]
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
    if not pairs:
        return None
    A, B = [p[0] for p in pairs], [p[1] for p in pairs]
    if a_is_classical(A, B):
        return A, B
    return B, A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="path to cloned Classical-Modern")
    ap.add_argument("--out", default="niutrans.jsonl")
    ap.add_argument("--max", type=int, default=0, help="cap total pairs (0 = all)")
    args = ap.parse_args()

    written = 0
    seen_files = set()
    with open(args.out, "w", encoding="utf-8") as out:
        # pass 0: NiuTrans layout — leaf dirs with source.txt (classical) + target.txt (modern)
        for root, _, files in os.walk(args.repo):
            if "source.txt" in files and "target.txt" in files:
                sp, tp = os.path.join(root, "source.txt"), os.path.join(root, "target.txt")
                res = from_source_target(sp, tp)
                if not res:
                    continue
                seen_files.update({sp, tp, os.path.join(root, "bitext.txt")})
                reg = infer_register(root)
                cls, mod = res
                for c, m in zip(cls, mod):
                    out.write(json.dumps({"modern": m, "classical": c,
                                          "register": reg}, ensure_ascii=False) + "\n")
                    written += 1
                    if args.max and written >= args.max:
                        print(f"hit --max {args.max}"); print(f"wrote {written} → {args.out}"); return
        # pass 1: tab-separated files
        for root, _, files in os.walk(args.repo):
            for fn in files:
                if not fn.lower().endswith((".txt", ".tsv")):
                    continue
                path = os.path.join(root, fn)
                res = from_tab_file(path)
                if res:
                    seen_files.add(path)
                    reg = infer_register(path)
                    cls, mod = res
                    for c, m in zip(cls, mod):
                        out.write(json.dumps({"modern": m, "classical": c,
                                              "register": reg}, ensure_ascii=False) + "\n")
                        written += 1
                        if args.max and written >= args.max:
                            print(f"hit --max {args.max}"); print(f"wrote {written} → {args.out}"); return
        # pass 2: directory pairs (dirs with exactly two txt files, none tab-separated)
        for root, _, files in os.walk(args.repo):
            txts = [os.path.join(root, f) for f in files if f.lower().endswith(".txt")]
            txts = [p for p in txts if p not in seen_files]
            if len(txts) == 2:
                res = from_dir_pair(sorted(txts))
                if res:
                    reg = infer_register(root)
                    cls, mod = res
                    for c, m in zip(cls, mod):
                        out.write(json.dumps({"modern": m, "classical": c,
                                              "register": reg}, ensure_ascii=False) + "\n")
                        written += 1
                        if args.max and written >= args.max:
                            print(f"hit --max {args.max}"); break

    print(f"wrote {written} pairs → {args.out}")
    if written == 0:
        print("WARNING: found 0 pairs — inspect the repo layout and adjust file discovery.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
