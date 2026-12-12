#!/usr/bin/env python3
"""
Build the SFT dataset for the 文言文 translator (Model A).

Register-tagged, mixed-era: each example carries a register tag in the instruction
(先秦 / 秦汉 / 魏晋 / 唐宋古文 / 明清 …) so Model A can be steered to a register at
inference. NiuTrans pairs are tagged by source work (best-effort era map);
seed/JSONL pairs may carry their own "register" field or fall back to --default-register.

Sources it can ingest (mix freely):
  • NiuTrans/Classical-Modern parallel pairs — the spine (~972k, MIT), reversed to
    modern→classical.  https://github.com/NiuTrans/Classical-Modern
  • Gated seed pairs from the generation pipeline (out_*/corpus.jsonl): frontier-teacher
    output that passed scorer.py — the distillation signal (English, math, modern terms).
  • Any {"modern","classical"[, "register"]} JSONL you supply.

Quality gate: every CLASSICAL target is scored with scorer.structural_authenticity;
targets below --min-s are dropped, so the student never learns weak classical.

Output: Alpaca-format train.jsonl / val.jsonl + a LLaMA-Factory dataset_info.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "wenyan_quality"))
from scorer import structural_authenticity  # noqa: E402

BACK_INSTR = "将下列文言文翻译成现代汉语。"

# best-effort era map: substring of the NiuTrans source path/book → register tag
REGISTER_MAP = {
    "论语": "先秦", "孟子": "先秦", "老子": "先秦", "庄子": "先秦", "左传": "先秦",
    "战国策": "先秦", "诗经": "先秦", "尚书": "先秦", "礼记": "先秦", "周易": "先秦",
    "史记": "秦汉", "汉书": "秦汉", "后汉书": "秦汉",
    "世说新语": "魏晋", "三国志": "魏晋",
    "唐": "唐宋古文", "宋": "唐宋古文", "八大家": "唐宋古文", "资治通鉴": "唐宋古文",
    "聊斋": "明清", "红楼": "明清", "明": "明清", "清": "明清", "儒林": "明清",
}


# Unambiguous modern-vernacular markers — these never occur in genuine 文言文, so their
# presence on the CLASSICAL side signals misalignment/contamination. Deliberately EXCLUDES
# classical-valid tokens (可以/过/着/被/而/以) that the rules-based S-scorer false-positives on.
# This is the correct filter for REAL parallel corpora; the full S gate is for SYNTHETIC text.
UNAMBIGUOUS_VERNACULAR = re.compile("|".join(re.escape(t) for t in [
    "的", "了", "吗", "呢", "吧", "什么", "怎么", "这个", "那个", "这样", "那样",
    "们", "已经", "因为", "所以", "但是", "东西", "时候", "觉得", "现在",
    "我们", "他们", "你们",
]))


def infer_register(path: str) -> str | None:
    for k, v in REGISTER_MAP.items():
        if k in path:
            return v
    return None


def is_english(s: str) -> bool:
    return s.isascii()


def instr_forward(modern: str, register: str | None) -> str:
    if is_english(modern):
        style = f" in the {register} register" if register else ""
        return f"Translate the following text into Classical Chinese (文言文){style}, with authentic classical grammar and diction."
    style = f"（{register}风格）" if register else ""
    return f"将下列现代汉语翻译成文言文{style}，须合乎古文语法，用词典雅、简练。"


def instr_back(modern: str) -> str:
    # bidirectional: 文言文 → the SAME modern language the pair uses (ZH or EN), so an
    # English-paired row is not mislabeled with the Chinese "翻译成现代汉语" instruction.
    if is_english(modern):
        return "Translate the following Classical Chinese (文言文) into natural English."
    return BACK_INSTR


def alpaca(modern: str, classical: str, register: str | None, back: bool = False) -> dict:
    if back:
        return {"instruction": instr_back(modern), "input": classical, "output": modern}
    return {"instruction": instr_forward(modern, register), "input": modern, "output": classical}


# ------------------------------------------------------------------- loaders
def load_jsonl_pairs(path: str):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            m = r.get("modern") or r.get("source")
            c = r.get("classical") or r.get("wenyan")
            if m and c:
                out.append((m.strip(), c.strip(), r.get("register")))
    return out


def load_aligned(classical_path: str, modern_path: str):
    reg = infer_register(classical_path) or infer_register(modern_path)
    with open(classical_path, encoding="utf-8") as f:
        cls = [l.strip() for l in f]
    with open(modern_path, encoding="utf-8") as f:
        mod = [l.strip() for l in f]
    n = min(len(cls), len(mod))
    return [(mod[i], cls[i], reg) for i in range(n) if mod[i] and cls[i]]


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jsonl", action="append", default=[])
    ap.add_argument("--aligned", nargs=2, action="append", default=[],
                    metavar=("CLASSICAL_FILE", "MODERN_FILE"))
    ap.add_argument("--default-register", default=None,
                    help="register tag for pairs with no per-record/era tag (e.g. 唐宋古文)")
    ap.add_argument("--min-s", type=float, default=0.55)
    ap.add_argument("--gate", choices=["veto", "full"], default="veto",
                    help="veto = drop only unambiguous-vernacular lines (correct for REAL "
                         "parallel corpora; keeps ~99%%); full = scorer S>=min-s (for "
                         "SYNTHETIC/generated classical). Default veto.")
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    triples = []
    for p in args.jsonl:
        triples += load_jsonl_pairs(p)
    for cls_f, mod_f in args.aligned:
        triples += load_aligned(cls_f, mod_f)
    if not triples:
        print("No input. Pass --jsonl and/or --aligned.", file=sys.stderr)
        return 2

    seen, uniq = set(), []
    for m, c, reg in triples:
        if (m, c) not in seen:
            seen.add((m, c)); uniq.append((m, c, reg or args.default_register))

    kept, dropped = [], 0
    for m, c, reg in uniq:
        if args.gate == "veto":
            ok = not UNAMBIGUOUS_VERNACULAR.search(c)          # real-corpus filter
        else:
            ok = structural_authenticity(c)["score"] >= args.min_s   # generation-quality gate
        if ok:
            kept.append((m, c, reg))
        else:
            dropped += 1

    random.seed(42)
    random.shuffle(kept)
    if args.max:
        kept = kept[:args.max]

    records = []
    for m, c, reg in kept:
        records.append(alpaca(m, c, reg))
        if args.bidirectional:
            records.append(alpaca(m, c, reg, back=True))
    random.shuffle(records)

    n_val = max(1, int(len(records) * args.val_frac)) if args.val_frac > 0 else 0
    val, train = records[:n_val], records[n_val:]

    os.makedirs(args.out, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with open(os.path.join(args.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    info = {n: {"file_name": f"{n.split('_')[1]}.jsonl",
                "columns": {"prompt": "instruction", "query": "input", "response": "output"}}
            for n in ("wenyan_train", "wenyan_val")}
    with open(os.path.join(args.out, "dataset_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    tags = {}
    for _, _, reg in kept:
        tags[reg or "(untagged)"] = tags.get(reg or "(untagged)", 0) + 1
    print(f"input: {len(triples)} | gate={args.gate} dropped: {dropped} | kept: {len(kept)} "
          f"| records: {len(records)} | registers: {tags}")
    print(f"wrote {args.out}/train.jsonl ({len(train)}), val.jsonl ({len(val)}), dataset_info.json")


if __name__ == "__main__":
    raise SystemExit(main())
