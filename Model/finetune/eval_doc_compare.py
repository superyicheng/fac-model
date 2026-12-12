#!/usr/bin/env python3
"""
Held-out DOCUMENT eval: Stage-2 v1 (sentence-seed only) vs v2 (sentence+document seed), same base.
Feeds NOVEL modern markdown documents (headings, lists, tables, code, equations) and checks whether the
model produces a proper 文言 markdown document — scaffold preserved, content in 文言, notation verbatim.
v1 (no document training) should mangle the structure; v2 should keep it.
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen3-32B"
V1 = "/workspace/out_stage2"       # sentence-seed only
V2 = "/workspace/out_stage2_v2"    # + document seed

INSTR_ZH = "将下列现代汉语翻译成文言文（唐宋古文风格），须合乎古文语法，用词典雅、简练。"
INSTR_EN = "Translate the following text into Classical Chinese (文言文) in the 唐宋古文 register, with authentic classical grammar and diction."

DOCS = [
    (INSTR_ZH, """# 钙钛矿太阳能电池效率研究

## 摘要
2025年，某团队将钙钛矿电池的光电转换效率提升至 26.8%，逼近单晶硅极限。

## 关键数据
- 开路电压：1.18 V
- 填充因子：0.83
- 稳定性：1000 小时后保持 92%

## 效率公式
$$\\eta = \\frac{V_{oc} \\times J_{sc} \\times FF}{P_{in}}$$

结论：钙钛矿**有望**成为下一代光伏主流。"""),
    (INSTR_ZH, """# 缓存优化说明

## 问题
高并发下数据库负载过高，响应延迟达 800 毫秒。

## 方案
```python
# 引入 Redis 缓存热点数据
cache.set(key, value, ttl=3600)  # 缓存一小时
```

将命中率提升至 95%，延迟降至 40 毫秒。"""),
    (INSTR_EN, """# Quarterly Revenue Report

## Summary
In Q3 2025, revenue reached **$4.2 billion**, up 18% year-over-year.

## By Region
| Region | Revenue | Growth |
| --- | --- | --- |
| Asia | $1.9B | 24% |
| Europe | $1.3B | 12% |

Net margin held at 22%."""),
]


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
    print("loading adapters v1, v2 ...", flush=True)
    model = PeftModel.from_pretrained(base, V1, adapter_name="v1")
    model.load_adapter(V2, adapter_name="v2")
    model.eval()

    def gen(adapter, instr, inp):
        model.set_adapter(adapter)
        ids = tok(f"{instr}\n\n{inp}\n", return_tensors="pt").to(0)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=420, do_sample=False,
                                 repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

    for instr, inp in DOCS:
        print("\n" + "=" * 100, flush=True)
        print("SOURCE:\n" + inp, flush=True)
        print("\n--- v1 (sentence-seed only) ---\n" + gen("v1", instr, inp), flush=True)
        print("\n--- v2 (+ document seed) ---\n" + gen("v2", instr, inp), flush=True)


if __name__ == "__main__":
    main()
