#!/usr/bin/env python3
"""
train_style_classifier.py — an AUTOMATIC 文言/白话 (classical vs vernacular) discriminator.

This is the learned, data-driven CROSS-CHECK for the style-strength axis of the eval harness
(the primary style/authenticity gate is the rule engine grounded in documented 文言 grammar;
this classifier is a second, holistic signal — both are automatic, neither is an LLM/human judge).

Training data is FREE and already on disk: every NiuTrans pair gives one classical example
(label 1) and one modern example (label 0). ~1.9M balanced sentences.

Runs on a GPU (the pod). Fine-tunes a BERT-family encoder as a binary classifier.

    python3 train_style_classifier.py --niutrans niutrans.jsonl --base bert-base-chinese \
        --max-per-class 200000 --epochs 2 --out style_clf

Then the harness loads it:  from train_style_classifier import StyleClassifier
    clf = StyleClassifier("style_clf"); clf.p_classical(["治大国，若烹小鲜。"])  # -> [0.99]
"""
from __future__ import annotations

import argparse
import json
import random


def load_examples(niutrans: str, max_per_class: int):
    cls, mod = [], []
    seen_c, seen_m = set(), set()
    with open(niutrans, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            c, m = (r.get("classical") or "").strip(), (r.get("modern") or "").strip()
            if c and c not in seen_c and len(cls) < max_per_class:
                seen_c.add(c); cls.append(c)
            if m and m not in seen_m and len(mod) < max_per_class:
                seen_m.add(m); mod.append(m)
            if len(cls) >= max_per_class and len(mod) >= max_per_class:
                break
    n = min(len(cls), len(mod))                       # balance the classes
    data = [(t, 1) for t in cls[:n]] + [(t, 0) for t in mod[:n]]
    random.seed(42); random.shuffle(data)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--niutrans", default="niutrans.jsonl")
    ap.add_argument("--base", default="bert-base-chinese",
                    help="encoder to fine-tune; try SIKU-BERT/sikubert for a classical-pretrained base")
    ap.add_argument("--out", default="style_clf")
    ap.add_argument("--max-per-class", type=int, default=200000)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--val-frac", type=float, default=0.02)
    args = ap.parse_args()

    import numpy as np
    from datasets import Dataset
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              Trainer, TrainingArguments)

    data = load_examples(args.niutrans, args.max_per_class)
    n_val = int(len(data) * args.val_frac)
    val, train = data[:n_val], data[n_val:]
    print(f"train={len(train)}  val={len(val)}  (balanced 文言/白话)")

    tok = AutoTokenizer.from_pretrained(args.base)

    def to_ds(rows):
        ds = Dataset.from_dict({"text": [t for t, _ in rows], "label": [y for _, y in rows]})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_len),
                      batched=True)

    train_ds, val_ds = to_ds(train), to_ds(val)
    model = AutoModelForSequenceClassification.from_pretrained(args.base, num_labels=2)

    def metrics(p):
        preds = np.argmax(p.predictions, axis=1)
        return {"accuracy": float((preds == p.label_ids).mean())}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.out, num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
            eval_strategy="epoch", save_strategy="epoch", learning_rate=2e-5,
            warmup_ratio=0.05, weight_decay=0.01, bf16=True, logging_steps=50,
            report_to="none", load_best_model_at_end=True, metric_for_best_model="accuracy",
        ),
        train_dataset=train_ds, eval_dataset=val_ds,
        tokenizer=tok, compute_metrics=metrics,
    )
    trainer.train()
    trainer.save_model(args.out); tok.save_pretrained(args.out)
    print(f"done. saved 文言/白话 classifier to {args.out}")
    print("eval:", trainer.evaluate())


# --------------------------------------------------------------- inference helper (used by eval harness)
class StyleClassifier:
    """Loads a trained checkpoint; p_classical(texts) -> probability each text is 文言文."""

    def __init__(self, path: str):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def p_classical(self, texts: list[str], max_len: int = 128) -> list[float]:
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        with self.torch.no_grad():
            probs = self.model(**enc).logits.softmax(-1)[:, 1]
        return [float(p) for p in probs]


if __name__ == "__main__":
    main()
