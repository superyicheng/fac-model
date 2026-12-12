#!/usr/bin/env python3
"""
Coverage-matrix SOURCE generator for the Stage-2 seed.

Model B is a GENERAL model, so Model A must translate ANY modern content into 文言. Rather than
hope a hand-written list is representative, we generate sources to fill EVERY cell of a matrix, so
breadth is guaranteed by construction:

    domain (16) × text-type (8) × language (zh|en) × size (sentence|paragraph)

The PARAGRAPH size is essential and easy to under-provide: a general model learns from documents,
and 文言 ellipsis (承前省) is licensed by the preceding context — training only on isolated
sentences is why the canon eval saw ambiguous subjects. Half the cells are paragraphs.

Output: sources.jsonl, one {id, domain, text_type, lang, size, source} per line. These are the
INPUTS to the gated seed generation (teacher + adequacy + recoverability + arbiter + density).

Uses a CHEAP model (qwen-flash / etc.) — this is just source material, quality is gated downstream.
    python3 gen_matrix_sources.py --provider qwen --model qwen-flash --per-cell 8 --out sources.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys

DOMAINS = ["人工智能与计算机", "数学", "物理", "化学", "生物", "医学", "工程技术", "经济学",
           "金融", "法律", "政治与社会", "哲学", "历史", "文学与艺术", "地理与环境", "日常生活"]
DOMAINS_EN = {"人工智能与计算机": "AI and computer science", "数学": "mathematics", "物理": "physics",
              "化学": "chemistry", "生物": "biology", "医学": "medicine", "工程技术": "engineering",
              "经济学": "economics", "金融": "finance", "法律": "law", "政治与社会": "politics and society",
              "哲学": "philosophy", "历史": "history", "文学与艺术": "literature and the arts",
              "地理与环境": "geography and the environment", "日常生活": "everyday life"}
TEXT_TYPES = {"陈述说明": "an explanatory statement", "定义": "a definition", "论证": "an argument",
              "叙事": "a short narrative", "步骤说明": "a procedure/instructions", "提问": "a question",
              "假设条件": "a conditional/hypothetical statement", "对话": "a line of dialogue"}


def prompt(domain, ttype, lang, size):
    n = "one" if size == "sentence" else "a coherent 3-5 sentence paragraph forming"
    if lang == "en":
        return (f"Write {n} {TEXT_TYPES[ttype]} in ENGLISH about {DOMAINS_EN[domain]}. "
                "Use natural, contemporary, specific content (real concepts, numbers, entities where apt). "
                "Output ONLY the text, no preface.")
    return (f"用现代汉语写{'一句' if size=='sentence' else '一段（三到五句、连贯的）'}关于「{domain}」的"
            f"{ttype}文字。内容要当代、具体、自然（可含真实概念、数字、专名）。只输出正文，不要前言。")


def chat(provider, model, p, max_tokens=512, temperature=1.0):
    if provider == "anthropic":
        import anthropic
        c = anthropic.Anthropic()
        r = c.messages.create(model=model or "claude-opus-4-8", max_tokens=max_tokens,
                              messages=[{"role": "user", "content": p}])
        return next((b.text for b in r.content if b.type == "text"), "").strip()
    import openai
    from clients import PROVIDER_PRESETS
    base, key_env, dflt = PROVIDER_PRESETS.get(provider, (None, "OPENAI_API_KEY", "gpt-4o"))
    base = os.environ.get(key_env.replace("_API_KEY", "_BASE_URL")) or base
    m = model or os.environ.get(key_env.replace("_API_KEY", "_MODEL")) or dflt
    cli = openai.OpenAI(base_url=base, api_key=os.environ.get(key_env) or "EMPTY")
    r = cli.chat.completions.create(model=m, max_tokens=max_tokens, temperature=temperature,
                                    messages=[{"role": "user", "content": p}])
    return (r.choices[0].message.content or "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="qwen")
    ap.add_argument("--model", default=None)         # e.g. qwen-flash (cheap)
    ap.add_argument("--per-cell", type=int, default=8)
    ap.add_argument("--langs", nargs="+", default=["zh", "en"])
    ap.add_argument("--sizes", nargs="+", default=["sentence", "paragraph"])
    ap.add_argument("--out", default="sources.jsonl")
    args = ap.parse_args()

    from run_translation import load_dotenv
    load_dotenv()

    cells = [(d, t, l, s) for d in DOMAINS for t in TEXT_TYPES
             for l in args.langs for s in args.sizes]
    total = len(cells) * args.per_cell
    print(f"matrix: {len(DOMAINS)}×{len(TEXT_TYPES)}×{len(args.langs)}×{len(args.sizes)} "
          f"= {len(cells)} cells × {args.per_cell} = {total} sources", flush=True)

    done = 0
    with open(args.out, "a", encoding="utf-8") as out:
        for (d, t, l, s) in cells:
            for k in range(args.per_cell):
                # per-k variation + high temperature to break the near-duplicate problem
                var = (f"（务必与常见例子不同，选第{k+1}个独特而具体的角度或实例，勿雷同）" if l == "zh"
                       else f" (Distinct, specific — angle {k+1}; avoid the obvious example, no repetition.)")
                try:
                    txt = chat(args.provider, args.model, prompt(d, t, l, s) + var, temperature=1.2)
                except Exception as e:
                    print(f"  err {d}/{t}/{l}/{s}: {str(e)[:60]}", file=sys.stderr); continue
                txt = txt.split("\n\n")[0].strip() if s == "sentence" else txt.strip()
                if not txt:
                    continue
                out.write(json.dumps({"id": f"{d}_{t}_{l}_{s}_{k}", "domain": d, "text_type": t,
                                      "lang": l, "size": s, "source": txt}, ensure_ascii=False) + "\n")
                out.flush()
                done += 1
                if done % 50 == 0:
                    print(f"  {done}/{total}", flush=True)
    print(f"wrote {done} sources -> {args.out}")


if __name__ == "__main__":
    raise SystemExit(main())
