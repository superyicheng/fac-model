#!/usr/bin/env python3
"""
Translate a modern-language source into a vetted 文言文 corpus.

Examples
--------
Offline smoke test (no API key needed):
    python3 run_translation.py --provider mock

Real run with Claude:
    export ANTHROPIC_API_KEY=sk-ant-...        # or: ant auth login  (real key lives in .env, gitignored)
    python3 run_translation.py --provider anthropic --input book.txt --out out/

Real run with Qwen (research-recommended for this direction):
    export DASHSCOPE_API_KEY=sk-...            # real key lives in .env, gitignored
    python3 run_translation.py --provider qwen --input book.txt --out out/

Outputs (in --out):
    corpus.jsonl      one accepted unit per line: {source, wenyan, tag, attempts}
    quarantine.jsonl  units that never cleared the gates (for human review)
    corpus.wenyan.txt  accepted 文言文 concatenated (the training text)
"""

import argparse
import json
import os
import sys

from pipeline import process_source


def load_dotenv(path=None):
    """Load KEY=VALUE lines from a .env next to this script into os.environ.
    Stdlib only. Existing env vars win, so an exported key overrides the file."""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v


def load_glossary(path):
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", default="mock",
                    choices=["mock", "anthropic", "qwen", "deepseek", "glm", "openai"])
    ap.add_argument("--model", help="override the provider's default model")
    ap.add_argument("--judge-model", help="Anthropic naturalness-judge model")
    ap.add_argument("--effort", default="high", help="Anthropic effort: low..max")
    ap.add_argument("--glossary", help="JSON file: {source_term: preserved_rendering}")
    ap.add_argument("--source-lang", default="modern Chinese")
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--recover", metavar="PROVIDER", default=None,
                    help="run the RECOVERABILITY gate inside the loop, audited by this provider. "
                         "MUST be a different model family than --provider (self-preference bias): "
                         "e.g. --provider anthropic --recover qwen. This closes the density↔meaning "
                         "frontier: compress hard, and regenerate whenever meaning stops being recoverable.")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--input", help="path to a modern-language text file")
    src.add_argument("--text", help="inline source text")
    ap.add_argument("--out", default="out", help="output directory")
    args = ap.parse_args()

    load_dotenv()   # pick up keys from wenyan_quality/.env
    glossary = load_glossary(args.glossary)

    if args.provider == "mock":
        from pipeline import MockLLMClient
        # tiny built-in script so the offline demo runs end-to-end
        s = args.text or "人工智能正在迅速改变世界，它能从海量数据中学习。"
        good = "人工智能方倏忽易世，能括浩繁之数以自学。"
        bad = "智械之兴，倏忽易世，能括浩繁之数以自学。"
        client = MockLLMClient({s: [bad, good]},
                               {bad: (0.6, 0.88), good: (0.92, 0.90)},
                               {bad: "某智能机器改变世界", good: s})  # good back-translation ≈ source
        glossary = glossary or {"人工智能": "人工智能"}
        text = s
    else:
        from clients import make_client
        client = make_client(args.provider, model=args.model,
                              gen_model=args.model or "claude-opus-4-8",
                              judge_model=args.judge_model or args.model or "claude-opus-4-8",
                              effort=args.effort)
        if args.input:
            with open(args.input, encoding="utf-8") as f:
                text = f.read()
        elif args.text:
            text = args.text
        else:
            print("Provide --input or --text for a real provider.", file=sys.stderr)
            return 2

    recover = None
    if args.recover:
        if args.recover == args.provider:
            print("!! --recover must be a DIFFERENT model family than --provider "
                  "(a model cannot audit its own output).", file=sys.stderr)
            return 2
        from recoverability import make_checker
        recover = make_checker(args.recover)
        print(f"recoverability gate ON (audited by {args.recover})")

    result = process_source(text, client, glossary,
                            src_lang=args.source_lang, max_attempts=args.max_attempts,
                            recover=recover)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for r in result["corpus"]:
            f.write(json.dumps({"source": r.source, "wenyan": r.accepted,
                                "tag": r.tag, "attempts": r.attempts},
                               ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "quarantine.jsonl"), "w", encoding="utf-8") as f:
        for r in result["quarantine"]:
            f.write(json.dumps({"source": r.source,
                                "last_attempt": r.verdict.translation,
                                "feedback": r.verdict.feedback},
                               ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "corpus.wenyan.txt"), "w", encoding="utf-8") as f:
        f.write(result["text"])

    print(f"provider={args.provider}  units={len(result['corpus']) + len(result['quarantine'])}  "
          f"accepted={len(result['corpus'])}  quarantined={len(result['quarantine'])}  "
          f"accept_rate={result['accept_rate']}")
    print(f"wrote {args.out}/corpus.jsonl, quarantine.jsonl, corpus.wenyan.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
