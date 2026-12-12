#!/usr/bin/env python3
"""
Held-out modern-content eval: Stage-1 (canon only) vs Stage-2 (canon+seed), SAME base, SAME prompts.
The prompts are NEW modern/technical/English content NOT in the seed — so this tests GENERALIZATION,
not memorization. If Stage-2 renders novel modern content as dense 文言 (keeping GPT/o3/Bitcoin/numbers
verbatim) while Stage-1 confabulates or copies, the seed taught a general skill.
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen3-32B"
S1 = "/workspace/out_stage1_canon"
S2 = "/workspace/out_stage2"

INSTR_ZH = "将下列现代汉语翻译成文言文（唐宋古文风格），须合乎古文语法，用词典雅、简练。"
INSTR_EN = "Translate the following text into Classical Chinese (文言文) in the 唐宋古文 register, with authentic classical grammar and diction."

PROMPTS = [
    (INSTR_ZH, "2025年，OpenAI发布了o3模型，在数学推理测试上超越了人类专家的平均水平。"),
    (INSTR_ZH, "量子纠缠是指两个粒子无论相距多远，其状态始终保持关联的现象。"),
    (INSTR_ZH, "昨天下午，我在星巴克用笔记本电脑赶论文，喝了一杯拿铁咖啡。"),
    (INSTR_ZH, "根据IPCC报告，若全球气温较工业化前上升超过1.5摄氏度，将引发不可逆的生态灾难。"),
    (INSTR_ZH, "特斯拉的自动驾驶系统依赖8个摄像头和神经网络，实时处理路况以规划行车路线。"),
    (INSTR_EN, "The James Webb Space Telescope detected water vapor in the atmosphere of a distant exoplanet named K2-18b."),
    (INSTR_EN, "Bitcoin surged past 100,000 dollars in December 2024 amid growing institutional adoption."),
]


def build(instr, inp):
    return f"{instr}\n\n{inp}\n"


def main():
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print("loading base 4-bit ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="flash_attention_2")
    base.config.use_cache = True
    print("loading adapters (stage1, stage2) ...", flush=True)
    model = PeftModel.from_pretrained(base, S1, adapter_name="stage1")
    model.load_adapter(S2, adapter_name="stage2")
    model.eval()

    def gen(adapter, instr, inp):
        model.set_adapter(adapter)
        ids = tok(build(instr, inp), return_tensors="pt").to(0)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=160, do_sample=False,
                                 repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

    for instr, inp in PROMPTS:
        print("\n" + "=" * 90, flush=True)
        print("SRC :", inp, flush=True)
        print("S1  :", gen("stage1", instr, inp), flush=True)
        print("S2  :", gen("stage2", instr, inp), flush=True)


if __name__ == "__main__":
    main()
