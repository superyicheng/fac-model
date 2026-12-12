#!/usr/bin/env python3
"""
MODEL A — QUALITY RE-TRAIN #2 via DPO (anchored to v3).

Re-train #1 (best-of-N SFT) made 文言 more beautiful (9/10) but regressed fidelity
(8/10 vs v3 10/10) — floridity took liberties. Fix: DPO, which nudges toward the
preferred (beautiful) rendering while a KL term anchors the policy to a REFERENCE.

Key: the reference IS v3 (not the base). We load v3 as TWO adapters on one 4-bit base —
'train' (trainable policy, starts at v3) and 'reference' (frozen v3) — so DPO can't drift
far from v3's fidelity. Pairs are FIDELITY-GATED upstream (chosen is beautiful AND faithful).

  python3 dpo_train.py --smoke
  python3 dpo_train.py --data dpo_train.jsonl --v3 /workspace/out_stage2_v3 --out /workspace/out_stage2_dpo
"""
import argparse, json

MARKER = "【译文】"
INSTR_ZH = "将下列现代汉语翻译成文言文（唐宋古文风格），须合乎古文语法，用词典雅、简练。"
INSTR_EN = "Translate the following text into Classical Chinese (文言文) in the 唐宋古文 register, with authentic classical grammar and diction."


def to_dpo(rec):
    """rec: {source, lang, chosen, rejected} -> trl DPO row with the 【译文】 boundary prompt."""
    instr = INSTR_EN if rec.get("lang") == "en" else INSTR_ZH
    prompt = f"{instr}\n\n{rec['source']}\n{MARKER}\n"
    return {"prompt": prompt, "chosen": rec["chosen"], "rejected": rec["rejected"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-32B")
    ap.add_argument("--v3", default="/workspace/out_stage2_v3", help="start policy + frozen ref (both v3)")
    ap.add_argument("--data", default="dpo_train.jsonl")
    ap.add_argument("--out", default="/workspace/out_stage2_dpo")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", default=None,
                    help="path to a checkpoint-N dir. A pod eviction on 2026-08-12 killed a run at "
                         "step 200/294; the checkpoints were there but nothing could use them.")
    ap.add_argument("--beta", type=float, default=0.1)          # KL anchor strength (higher = closer to v3)
    ap.add_argument("--lr", type=float, default=5e-6)           # DPO lr is small
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-prompt", type=int, default=1024)
    ap.add_argument("--attn", default="flash_attention_2")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    from trl import DPOTrainer, DPOConfig

    rows = []
    n_read = 200 if args.smoke else None
    with open(args.data, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if n_read and i >= n_read:
                break
            line = line.strip()
            if line:
                rows.append(to_dpo(json.loads(line)))
    print(f"[data] {len(rows):,} DPO pairs from {args.data}", flush=True)
    ds = Dataset.from_list(rows)

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    print(f"[model] {args.base} 4-bit; policy=base+v3 (trainable), ref=base+v3 (frozen, separate) …", flush=True)

    def load_base():
        m = AutoModelForCausalLM.from_pretrained(
            args.base, quantization_config=bnb, dtype=torch.bfloat16,
            device_map={"": 0}, attn_implementation=args.attn)
        m.config.use_cache = False
        return m

    # policy: base + v3 adapter, TRAINABLE (the "default" adapter)
    model = PeftModel.from_pretrained(load_base(), args.v3, is_trainable=True)
    model.print_trainable_parameters()
    # reference: a SEPARATE frozen base + v3 — this anchors the DPO KL to v3 (preserves fidelity),
    # not to the raw base (trl 1.9.0 DPOConfig has no ref_adapter_name, so we use a real ref_model).
    ref = PeftModel.from_pretrained(load_base(), args.v3)
    ref.eval()

    cfg = DPOConfig(
        output_dir=args.out, beta=args.beta,
        per_device_train_batch_size=args.micro_batch, gradient_accumulation_steps=args.grad_accum,
        # warmup_steps, not warmup_ratio: transformers 5.15.0 dropped `warmup_ratio` from
        # TrainingArguments, which DPOConfig inherits. 5% of ~146 steps was ~7, so 10 is equivalent.
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=10, logging_steps=5,
        save_strategy="steps", save_steps=100, save_total_limit=2,
        bf16=True, gradient_checkpointing=True, optim="paged_adamw_8bit", report_to="none",
        max_length=args.max_len,
        **({"max_steps": 20} if args.smoke else {"num_train_epochs": args.epochs}),
    )
    trainer = DPOTrainer(model=model, ref_model=ref, args=cfg,
                         train_dataset=ds, processing_class=tok)
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"\n[done] DPO adapter saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
