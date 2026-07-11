#!/usr/bin/env python3
"""
QLoRA SFT for the 文言文 translator (Model A) — single GPU, via Unsloth + TRL.

Runs on one RunPod GPU (A100 80GB / H100 comfortably fits 7B–14B QLoRA; a 4090/
A6000 fits 7B). The base model is a CLI arg so we can swap in whatever the model
research recommends — default is a placeholder pending that.

Flow:
  1. prepare_data.py  →  data/train.jsonl (+ val.jsonl)   [Alpaca format]
  2. train_unsloth.py --base <model> --data data          [this file → LoRA adapter]
  3. merge + serve, then plug the merged model into wenyan_quality as a local
     generator (an OpenAI-compatible vLLM server, or transformers).

NOTE: this trains on a GPU host; it is not meant to run on the laptop. Install with
requirements.txt on the pod first.
"""

import argparse
import json


def load_alpaca(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    # Base model (research pick). PRIMARY: Qwen3-14B (Apache-2.0) — strongest open
    # classical-Chinese model, bilingual so EN→文言文 is in-distribution.
    #   budget : Qwen/Qwen3-8B        (QLoRA ~12-16GB, fits RTX 4090 24GB)
    #   default: Qwen/Qwen3-14B       (QLoRA ~24GB, comfortable on L40S/A6000 48GB)
    #   max-q  : Qwen/Qwen3-32B       (QLoRA ~40-48GB, A6000/A100)
    #   fallback (no thinking-mode quirks): Qwen/Qwen2.5-14B
    #   experimental warm-start (classical CPT): XunziALLM/Xunzi-Qwen3-8B-base
    ap.add_argument("--base", default="Qwen/Qwen3-14B")
    ap.add_argument("--data", default="data")
    ap.add_argument("--output", default="out_lora")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--merge", action="store_true", help="also save a merged fp16 model")
    args = ap.parse_args()

    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTTrainer, SFTConfig

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base,
        max_seq_length=args.max_seq_len,
        load_in_4bit=True,          # QLoRA
        dtype=None,                 # auto (bf16 on Ampere+)
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    def to_text(rec):
        user = rec["instruction"] + ("\n\n" + rec["input"] if rec.get("input") else "")
        msgs = [{"role": "user", "content": user},
                {"role": "assistant", "content": rec["output"]}]
        try:  # Qwen3: train the non-thinking translator (no <think> scaffolding)
            return tokenizer.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False)

    train_rows = load_alpaca(f"{args.data}/train.jsonl")
    ds = Dataset.from_list([{"text": to_text(r)} for r in train_rows])

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=args.max_seq_len,
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            warmup_ratio=0.03,
            lr_scheduler_type="cosine",
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            bf16=True,
            output_dir=args.output,
            save_strategy="epoch",
            report_to="none",
        ),
    )
    trainer.train()

    model.save_pretrained(args.output)          # LoRA adapter
    tokenizer.save_pretrained(args.output)
    if args.merge:
        model.save_pretrained_merged(args.output + "_merged", tokenizer,
                                     save_method="merged_16bit")
    print(f"done. adapter in {args.output}" + (f", merged in {args.output}_merged" if args.merge else ""))


if __name__ == "__main__":
    main()
