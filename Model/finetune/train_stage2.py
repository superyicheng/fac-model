#!/usr/bin/env python3
"""
MODEL A — STAGE 2: canon + gated synthetic.  RESUMES from the Stage-1 adapter.

Stage 1 taught Model A to SPEAK 文言 (from the canon). Stage 2 teaches it to translate the content
the canon never contained — contemporary/technical/abstract material, in Chinese AND English, at
the DOCUMENT level (a general model learns from documents; 文言 ellipsis is licensed by context).

It CONTINUES the Stage-1 LoRA adapter (does not start fresh), on a mix of:
  • the canon           (keeps 文言 fluency — prevents forgetting)
  • gated ZH seed       (modern/technical → 文言, cleared the 4-gate pipeline)
  • English pivot + seed (EN ↔ 文言)
assembled by assemble_stage2.py with the synthetic as a controlled, up-weighted minority.

  python3 train_stage2.py --smoke
  python3 train_stage2.py --data data_stage2/train.jsonl --stage1-adapter out_stage1_canon
"""
from __future__ import annotations

import argparse
import json


MARKER = "【译文】"


def build_text(rec: dict, boundary: bool = False) -> str:
    instr, inp, out = rec["instruction"], rec.get("input", ""), rec["output"]
    head = f"{instr}\n\n{inp}\n" if inp else f"{instr}\n"
    if boundary:                       # hard output boundary — kills the doc-continuation reflex
        head += MARKER + "\n"
    return head + out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-32B")
    ap.add_argument("--stage1-adapter", default="out_stage1_canon",
                    help="the Stage-1 canon adapter to CONTINUE from (not start fresh)")
    ap.add_argument("--data", default="data_stage2/train.jsonl")
    ap.add_argument("--out", default="/workspace/out_stage2")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)     # lower than Stage 1: we're refining, not learning cold
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--boundary", action="store_true", help="insert 【译文】 output boundary (v3 anti-continuation)")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    from trl import SFTTrainer, SFTConfig

    n_read = 20000 if args.smoke else None
    rows = []
    with open(args.data, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if n_read and i >= n_read:
                break
            line = line.strip()
            if line:
                rows.append({"text": build_text(json.loads(line), boundary=args.boundary)})
    print(f"[data] {len(rows):,} records from {args.data}", flush=True)
    ds = Dataset.from_list(rows)

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    print(f"[model] {args.base} 4-bit + CONTINUING Stage-1 adapter '{args.stage1_adapter}' …", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=bnb, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation=args.attn)
    model.config.use_cache = False
    # KEY DIFFERENCE from Stage 1: load the existing adapter as TRAINABLE and keep training it.
    model = PeftModel.from_pretrained(model, args.stage1_adapter, is_trainable=True)
    model.print_trainable_parameters()

    cfg_kw = dict(
        output_dir=args.out, per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=5,
        save_strategy="steps", save_steps=150, save_total_limit=3,
        bf16=True, gradient_checkpointing=True, optim="paged_adamw_8bit",
        report_to="none", packing=True, dataset_text_field="text")
    cfg_kw["max_steps" if args.smoke else "num_train_epochs"] = 50 if args.smoke else args.epochs
    try:
        sft = SFTConfig(max_length=args.seq, **cfg_kw)
    except TypeError:
        sft = SFTConfig(max_seq_length=args.seq, **cfg_kw)

    # NB: model already carries the (trainable) adapter, so NO peft_config here.
    trainer = SFTTrainer(model=model, train_dataset=ds, args=sft, processing_class=tok)
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"\n[done] Stage-2 adapter saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
