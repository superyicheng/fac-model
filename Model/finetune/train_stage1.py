#!/usr/bin/env python3
"""
MODEL A — STAGE 1: THE CANON ONLY.  QLoRA on a single H100 80GB.

Goal of this stage, and the ONLY goal: teach Model A to SPEAK 文言文.
Data = 957,864 pairs of GENUINE 文言 (论语/孟子/庄子/左传/史记/汉书/…). Zero synthetic tokens.
No quality gate on this data — real 文言 IS the standard.

This checkpoint has two jobs:
  1. Model A's foundation — it learns the language from the real thing.
  2. FROZEN, it becomes the ARBITER (wenyan_quality/arbiter.py): having seen only genuine 文言 and
     not one generated token, it can judge what neither the teacher nor the final Model A can judge
     about themselves.

Plain transformers + peft + trl + bitsandbytes — deliberately NO axolotl (its flash-attn build
fights this pod's PEP-668 environment, and we don't need FSDP on one GPU).

  python3 train_stage1.py --smoke          # 50 steps — proves the config runs
  python3 train_stage1.py                  # full run, 3 epochs
"""
from __future__ import annotations

import argparse
import json
import os


def build_text(rec: dict) -> str:
    """Qwen3-32B-BASE has no chat template — use one flat, consistent SFT format."""
    instr, inp, out = rec["instruction"], rec.get("input", ""), rec["output"]
    head = f"{instr}\n\n{inp}\n" if inp else f"{instr}\n"
    return head + out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-32B")
    ap.add_argument("--data", default="data_full/train.jsonl")
    ap.add_argument("--out", default="/workspace/out_stage1_canon")
    ap.add_argument("--smoke", action="store_true", help="50 steps, tiny slice — config proof only")
    ap.add_argument("--epochs", type=float, default=1.0)   # 1 epoch over 1.88M records = 4,181 steps: ample for LoRA SFT
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--attn", default="flash_attention_2",
                    help="prebuilt flash-attn kernels: correct packing (no cross-contamination) + speed")
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false",
                    help="MEASURED: disabling it OOMs (activations blow past 80GB). Keep it ON.")
    ap.set_defaults(grad_ckpt=True)
    ap.add_argument("--bench", type=int, default=0, help="run N steps and report throughput")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig
    from trl import SFTTrainer, SFTConfig

    n_read = 20000 if args.smoke else None
    rows = []
    with open(args.data, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if n_read and i >= n_read:
                break
            line = line.strip()
            if line:
                rows.append({"text": build_text(json.loads(line))})
    print(f"[data] {len(rows):,} records from {args.data}  (smoke={args.smoke})", flush=True)
    print(f"[data] sample: {rows[0]['text'][:90]!r}", flush=True)
    ds = Dataset.from_list(rows)

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # QLoRA: 4-bit weights (~16GB) — 16-bit would be ~64GB and OOM on one 80GB card.
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print(f"[model] loading {args.base} in 4-bit …", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=bnb, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation=args.attn,
    )
    model.config.use_cache = False

    peft_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    cfg_kw = dict(
        output_dir=args.out,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=5,
        save_strategy="steps", save_steps=500, save_total_limit=3,
        bf16=True,
        gradient_checkpointing=args.grad_ckpt,
        optim="paged_adamw_8bit",
        report_to="none",
        packing=True,                       # pack short pairs -> big throughput win
        dataset_text_field="text",
    )
    if args.bench:
        cfg_kw["max_steps"] = args.bench
    elif args.smoke:
        cfg_kw["max_steps"] = 50
    else:
        cfg_kw["num_train_epochs"] = args.epochs
    try:
        sft = SFTConfig(max_length=args.seq, **cfg_kw)
    except TypeError:                        # older TRL
        sft = SFTConfig(max_seq_length=args.seq, **cfg_kw)

    trainer = SFTTrainer(model=model, train_dataset=ds, args=sft,
                         peft_config=peft_cfg, processing_class=tok)
    res = trainer.train()
    if args.bench:
        m = res.metrics
        tok_step = args.micro_batch * args.grad_accum * args.seq
        sps = m.get("train_steps_per_second", 0) or 1e-9
        tps = tok_step * sps
        TOTAL_TOK = 137_000_000            # canon, one epoch
        print(f"\n[BENCH] {args.base}  attn={args.attn}  grad_ckpt={args.grad_ckpt}")
        print(f"[BENCH] {1/sps:.1f} s/step | {tps:,.0f} tok/s | 1 epoch = {TOTAL_TOK/tps/3600:.1f} h"
              f" = ${TOTAL_TOK/tps/3600*3.05:.0f}", flush=True)
        return
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"\n[done] adapter saved to {args.out}", flush=True)
    if args.smoke:
        print("[smoke] If the loss fell and you saw it/s above, the config is good -> run the full job.")


if __name__ == "__main__":
    main()
