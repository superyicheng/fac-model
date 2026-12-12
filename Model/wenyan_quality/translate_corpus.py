#!/usr/bin/env python3
"""
Model B corpus generator — translate arbitrary source materials into 文言 with Model A (v2), reliably.

Runs on the pod (Model A = QLoRA adapter on Qwen3-32B). Handles two granularities:
  • sentence / paragraph  -> translate whole (Model A's 100%-reliable zone)
  • document (multi-block markdown) -> DECOMPOSE into blocks, translate each block on its own, reassemble.
    This sidesteps the one-shot-document continuation/hallucination while preserving structure by construction.

Input  (--in): jsonl, one record per line, at minimum {"id", "text"}. Optional per-record "lang" (zh|en)
               and "type" (sentence|paragraph|document); both auto-detected if absent.
Output (--out): jsonl {"id","source","wenyan","type","lang","n_blocks"}. RESUMABLE — re-run skips done ids.

  python3 translate_corpus.py --adapter /workspace/out_stage2_v2 --in source.jsonl --out corpus.jsonl

Then gate the output:  python3 gate_seed_doc.py --in corpus.jsonl --out corpus_gated   (structure/authenticity/density)
and QA faithfulness on a sample with the blind-reconstruction workflow.
"""
from __future__ import annotations
import argparse, json, os, re

INSTR_ZH = "将下列现代汉语翻译成文言文（唐宋古文风格），须合乎古文语法，用词典雅、简练。"
INSTR_EN = "Translate the following text into Classical Chinese (文言文) in the 唐宋古文 register, with authentic classical grammar and diction."


def has_cjk(s: str) -> bool:
    return any("一" <= c <= "鿿" for c in s)


def detect_lang(t: str) -> str:
    return "zh" if has_cjk(t) else "en"


def detect_type(t: str) -> str:
    # document = markdown structure or multi-paragraph; else a single sentence/short paragraph
    if re.search(r"(^|\n)\s*(#{1,6}\s|[-*+]\s|\d+\.\s|\|.*\||```|\$\$)", t) or t.count("\n\n") >= 1 or len(t) > 400:
        return "document"
    return "sentence"


def split_blocks(md: str):
    """Split markdown into blocks by blank lines, keeping fenced code blocks intact."""
    parts, buf, in_fence = [], [], False
    for line in md.split("\n"):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            buf.append(line); continue
        if line.strip() == "" and not in_fence:
            if buf:
                parts.append("\n".join(buf)); buf = []
        else:
            buf.append(line)
    if buf:
        parts.append("\n".join(buf))
    return parts or [md]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="/workspace/out_stage2_v2")
    ap.add_argument("--base", default="Qwen/Qwen3-32B")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default="corpus.jsonl")
    ap.add_argument("--max-new", type=int, default=512)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["id"] for l in open(args.out, encoding="utf-8") if l.strip()}
    todo = [r for r in rows if r["id"] not in done]
    print(f"[data] {len(rows)} records, {len(done)} already done, {len(todo)} to translate", flush=True)
    if not todo:
        print("[done] nothing to do"); return

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print("loading base + Model A adapter ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=bnb, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="flash_attention_2")
    base.config.use_cache = True
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    def translate(text: str, lang: str) -> str:
        instr = INSTR_EN if lang == "en" else INSTR_ZH
        ids = tok(f"{instr}\n\n{text}\n", return_tensors="pt").to(0)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=args.max_new, do_sample=False,
                                 repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

    n = len(todo)
    with open(args.out, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo):
            text = r["text"]
            lang = r.get("lang") or detect_lang(text)
            typ = r.get("type") or detect_type(text)
            if typ == "document":
                blocks = split_blocks(text)
                wy = "\n\n".join(translate(b, lang) for b in blocks)
                nb = len(blocks)
            else:
                wy = translate(text, lang)
                nb = 1
            f.write(json.dumps({"id": r["id"], "source": text, "wenyan": wy,
                                "type": typ, "lang": lang, "n_blocks": nb}, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 10 == 0 or i + 1 == n:
                print(f"[{i+1}/{n}] {typ}/{lang}", flush=True)
    print(f"[done] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
