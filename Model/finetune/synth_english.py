#!/usr/bin/env python3
"""
Create English→文言文 training pairs by PIVOT: translate the modern-Chinese side of a
NiuTrans subset into English, then pair that English with the existing classical target.
Output rows {"modern": <english>, "classical": <classical>, "register": ...} are read by
prepare_data.py, which detects English input and emits EN→文言文 examples.

Provider: reuses the frontier API (Claude by default — the working key). Cheap: these
are short ZH→EN translations. Run on a SUBSET (Chinese stays the data majority):
    python3 synth_english.py --niutrans niutrans.jsonl --max 60000 --provider anthropic

Keys are read from ../wenyan_quality/.env (ANTHROPIC_API_KEY / DASHSCOPE_API_KEY / ...).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# load keys from the wenyan_quality/.env
_WQ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "wenyan_quality")
sys.path.insert(0, _WQ)
try:
    from run_translation import load_dotenv  # reuse the stdlib .env loader
    load_dotenv(os.path.join(_WQ, ".env"))
except Exception:
    pass

PROMPT = ("Translate this modern Chinese sentence into natural English. Output ONLY the "
          "English translation, no notes.\n\n{zh}")


def make_translator(provider: str, model: str | None):
    if provider == "anthropic":
        import anthropic
        c = anthropic.Anthropic()
        m = model or "claude-opus-4-8"
        def tr(zh):
            r = c.messages.create(model=m, max_tokens=512,
                                  messages=[{"role": "user", "content": PROMPT.format(zh=zh)}])
            return next((b.text for b in r.content if b.type == "text"), "").strip()
        return tr
    # openai-compatible (qwen / deepseek / openai / local vLLM)
    import openai
    from clients import PROVIDER_PRESETS
    base, key_env, default_model = PROVIDER_PRESETS.get(provider, (None, "OPENAI_API_KEY", "gpt-4o"))
    base = os.environ.get(key_env.replace("_API_KEY", "_BASE_URL")) or base
    cli = openai.OpenAI(base_url=base, api_key=os.environ.get(key_env) or "EMPTY")
    m = model or default_model
    def tr(zh):
        r = cli.chat.completions.create(model=m, max_tokens=512,
                                        messages=[{"role": "user", "content": PROMPT.format(zh=zh)}])
        return (r.choices[0].message.content or "").strip()
    return tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--niutrans", required=True)
    ap.add_argument("--out", default="english.jsonl")
    ap.add_argument("--provider", default="anthropic",
                    choices=["anthropic", "qwen", "deepseek", "glm", "openai"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--max", type=int, default=60000)
    args = ap.parse_args()

    rows = []
    with open(args.niutrans, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if len(rows) >= args.max:
                break

    tr = make_translator(args.provider, args.model)
    done, failed = 0, 0
    # resume-safe: append; skip already-written count
    start = 0
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            start = sum(1 for _ in f)
    with open(args.out, "a", encoding="utf-8") as out:
        for r in rows[start:]:
            zh, cls = r.get("modern"), r.get("classical")
            if not zh or not cls:
                continue
            try:
                en = tr(zh)
            except Exception as e:      # keep going; don't lose the whole run on one error
                failed += 1
                if failed <= 5:
                    print(f"  translate error ({failed}): {str(e)[:80]}", file=sys.stderr)
                continue
            if en:
                out.write(json.dumps({"modern": en, "classical": cls,
                                      "register": r.get("register")}, ensure_ascii=False) + "\n")
                done += 1
                if done % 500 == 0:
                    print(f"  {done} English pairs written")
    print(f"done: {done} English pairs → {args.out} (failed {failed})")


if __name__ == "__main__":
    main()
