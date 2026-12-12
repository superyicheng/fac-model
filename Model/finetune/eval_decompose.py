#!/usr/bin/env python3
"""
Validate the DECOMPOSITION approach for reliable document-level 文言: split each document into markdown
blocks (separated by blank lines), translate each block on its own (short input = Model A's reliable zone,
so no continuation/hallucination), and reassemble. Structure is preserved by construction.
Runs on the DOCUMENT sources and writes the reassembled 文言 documents.
"""
import argparse, json, re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen3-32B"
INSTR_ZH = "将下列现代汉语翻译成文言文（唐宋古文风格），须合乎古文语法，用词典雅、简练。"
INSTR_EN = "Translate the following text into Classical Chinese (文言文) in the 唐宋古文 register, with authentic classical grammar and diction."


def has_cjk(s):
    return any("一" <= c <= "鿿" for c in s)


def split_blocks(md):
    # split on blank lines, but keep fenced code blocks intact
    parts, buf, in_fence = [], [], False
    for line in md.split("\n"):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            buf.append(line); continue
        if line.strip() == "" and not in_fence:
            if buf: parts.append("\n".join(buf)); buf = []
        else:
            buf.append(line)
    if buf: parts.append("\n".join(buf))
    return parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="/workspace/out_stage2_v2")
    ap.add_argument("--in", dest="inp", default="eval_sources.jsonl")
    ap.add_argument("--out", default="eval_decompose.jsonl")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip() and json.loads(l).get("type") == "document"]
    print(f"[data] {len(rows)} documents", flush=True)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print("loading base + adapter ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="flash_attention_2")
    base.config.use_cache = True
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    def translate(block, lang):
        instr = INSTR_EN if lang == "en" else INSTR_ZH
        ids = tok(f"{instr}\n\n{block}\n", return_tensors="pt").to(0)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=384, do_sample=False,
                                 repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

    with open(args.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            blocks = split_blocks(r["source"])
            tb = [translate(b, r.get("lang", "zh")) for b in blocks]
            wy = "\n\n".join(tb)
            f.write(json.dumps({**r, "wenyan": wy, "n_blocks": len(blocks)}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i+1}/{len(rows)}] {r.get('domain','')}/{r.get('lang','')} ({len(blocks)} blocks) done", flush=True)
    print(f"[done] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
