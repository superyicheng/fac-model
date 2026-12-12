#!/usr/bin/env python3
"""
Prompt-fix probe: re-run Model A v2 on the DOCUMENT sources with an explicit constraint that forbids
continuing/adding content, to test whether the hallucination-continuation on long inputs is a prompting
issue (cheaply fixable) rather than a model deficiency.
"""
import argparse, json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen3-32B"
CONS_ZH = "将下列现代汉语翻译成文言文（唐宋古文风格），须合乎古文语法，用词典雅、简练。只将给定内容逐段翻译，务必不得续写、不得补充或添加原文没有的任何内容，只输出译文本身。"
CONS_EN = "Translate the following text into Classical Chinese (文言文) in the 唐宋古文 register, with authentic classical grammar. Translate ONLY the given text section by section; do NOT continue it, and do NOT add any content not present in the original. Output only the translation."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="/workspace/out_stage2_v2")
    ap.add_argument("--in", dest="inp", default="eval_sources.jsonl")
    ap.add_argument("--out", default="eval_forward_v2.jsonl")
    ap.add_argument("--only-documents", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    if args.only_documents:
        rows = [r for r in rows if r.get("type") == "document"]
    print(f"[data] {len(rows)} sources", flush=True)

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

    def translate(lang, src):
        instr = CONS_EN if lang == "en" else CONS_ZH
        ids = tok(f"{instr}\n\n{src}\n", return_tensors="pt").to(0)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=512, do_sample=False,
                                 repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

    with open(args.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            wy = translate(r.get("lang", "zh"), r["source"])
            f.write(json.dumps({**r, "wenyan": wy}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i+1}/{len(rows)}] {r.get('domain','')}/{r.get('lang','')} done", flush=True)
    print(f"[done] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
