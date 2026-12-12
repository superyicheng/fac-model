#!/usr/bin/env python3
"""
eval_ab.py — A/B the quality re-train vs v3 on held-out sources.
Loads the base ONCE + both adapters, generates 文言 with each (【译文】 boundary).
Writes eval_ab.jsonl {source, quality_wy, v3_wy} for the canon judge to compare.

  python3 eval_ab.py --quality /workspace/out_stage2_quality --v3 /workspace/out_stage2_v3
"""
import argparse, json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen3-32B"
INSTR_ZH = "将下列现代汉语翻译成文言文（唐宋古文风格），须合乎古文语法，用词典雅、简练。"
INSTR_EN = "Translate the following text into Classical Chinese (文言文) in the 唐宋古文 register, with authentic classical grammar and diction."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", default="/workspace/out_stage2_quality")
    ap.add_argument("--v3", default="/workspace/out_stage2_v3")
    ap.add_argument("--in", dest="inp", default="eval_ab_sources.jsonl")
    ap.add_argument("--out", default="eval_ab.jsonl")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    print(f"[data] {len(rows)} held-out sources", flush=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print("loading base + both adapters ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="flash_attention_2")
    base.config.use_cache = True
    model = PeftModel.from_pretrained(base, args.quality, adapter_name="quality")
    model.load_adapter(args.v3, adapter_name="v3")
    model.eval()

    def gen(adapter, lang, src):
        model.set_adapter(adapter)
        instr = INSTR_EN if lang == "en" else INSTR_ZH
        prompt = f"{instr}\n\n{src}\n【译文】\n"
        ids = tok(prompt, return_tensors="pt").to(0)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=512, do_sample=False,
                                 repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

    with open(args.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            lang = r.get("lang", "zh")
            q = gen("quality", lang, r["source"])
            v = gen("v3", lang, r["source"])
            f.write(json.dumps({**r, "quality_wy": q, "v3_wy": v}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i+1}/{len(rows)}] {r.get('domain','')}/{lang} done", flush=True)
    print(f"[done] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
