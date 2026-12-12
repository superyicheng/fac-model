# Model A — final training design (two-stage)

**Model A learns the LANGUAGE. Model B uses the language to learn the WORLD.** Different jobs,
different criteria. Model A's criterion is one thing: **is its 文言 the real thing?**

## The governing principle

> **The canon is the target AND the test set. A metric that rejects 论语 is a broken metric — not broken 论语.**

Earned the hard way. Every rule we hand-wrote, the canon rejected:

| hand-written rule | the canon's verdict |
|---|---|
| 虚词 ≤ 0.25 | rejected **68% of 论语**, 72% of 孟子 |
| "minimize 之" | drove our output **below** the canon (0.033 vs its own 0.068) |
| repetition penalty | punished **对仗/parallelism** |
| 则/于 cannot end a clause | the canon does it **61× / 70×** |
| 东西/因为 = vernacular | the canon writes 东+西, 因+为 |

**If 文言 could be captured by hand-written rules, we would not need to train a model.** It can't.
So the language is learned **from the canon**, and the gate is learned **from the canon** — not authored.

---

## STAGE 1 — the canon only  ← *ready to run today*

`axolotl_stage1_canon.yaml` · Qwen3-32B-**Base** · 16-bit LoRA r=64 · 2×H100 FSDP · 3 epochs

**Data:** `data_full/` — **1,877,414 records** from **957,864 genuine 文言 pairs** (论语/孟子/庄子/
左传/史记/汉书/资治通鉴/…), bidirectional (50/50), register-tagged. **Zero synthetic tokens.**

Gate: **none.** Real 文言 needs no gate — it *is* the standard. (Only 1.1% dropped: lines whose
"classical" side carried unambiguous modern vernacular = misalignment. An earlier S<0.55 scorer gate
silently discarded **50%**, including all of 山海经 — the mistake this whole design exists to prevent.)

**This checkpoint has two jobs:**
1. It is Model A's foundation — it learns 文言 from the real thing. *This is the point of Model A.*
2. **Frozen, it becomes the ARBITER** (`wenyan_quality/arbiter.py`).

### Why the arbiter must be this checkpoint — and not Model A, and not Claude
- **Not the final Model A:** it is trained *on* the synthetic data, so it has absorbed the teacher's
  biases. A model cannot detect its own systematic errors — it assigns them high probability by
  construction. Asking it "is this real 文言?" is circular.
- **Not Claude (the teacher):** self-preference bias (Panickssery, NeurIPS 2024). Worse — an
  imitator's *taste* is corrupted exactly where its *output* is. In this project Claude padded with
  者…也 and **could not notice**; only measurement against the canon caught it.
- **The Stage-1 checkpoint has seen only genuine 文言 and not one generated token.** That purity is
  the whole value. It stays a clean judge forever — including when it later gates Model A's *own*
  output for Model B's corpus.

**Calibration:** score the canon itself → its NLL band *is* the gate (ceiling = canon p90). Never
gate on a threshold we didn't measure.
**The one licensed exception:** protected/modern loanwords (人工智能, 算法, oxide) are **masked out
of the score** — the canon never saw them and would punish exactly what we want. A 文言 writer meeting
a new thing borrows the word (佛, 菩薩, 葡萄 all entered classical as loanwords). We grade the
classical **structure**, never the modern **vocabulary**.

---

## STAGE 2 — canon + gated synthetic (needs Stage 1 first)

`axolotl_stage2_full.yaml` · resumes from the Stage-1 adapter.

The canon covers ancient content only. No Han or Tang writer wrote about 量子计算机, and no large
EN↔文言 parallel corpus exists. That gap — and *only* that gap — is what synthetic data fills.

| source | purpose | size |
|---|---|---|
| the canon (Stage 1 data) | the language | 1.88M records |
| ZH seed (modern/technical) | contemporary vocabulary | ~30k pairs |
| EN pivot (`qwen-mt-flash`) | EN↔文言 spine | ~200k pairs |
| EN seed (modern/technical) | EN, any field | ~15k pairs |

**Every synthetic unit passes four gates:**
1. **Meaning** — term fidelity + adequacy (numbers/negation/content) + **recoverability**: a *blind*,
   opposite-family reader must recover the meaning from the 文言 alone. Compression is licensed only
   up to the point where meaning stops being recoverable.
2. **Density** — compression only (CR ≤ 0.88, target 0.55 = the 先秦 classics). *Everything else we
   tried to gate on rejected the canon.*
3. **Realness** — the **arbiter** (frozen Stage-1), loanword-masked, inside the canon's own NLL band.
4. **Rules** — canon-purged, and demoted to what rules are actually good for: **actionable feedback**
   in the regeneration loop ("you wrote 的"). A learned gate says *bad*; a rule says *why*.

---

## Evaluation: canon back-translation (the only test that matters)

```
canon pair:  (classical_original , modern_gloss)
Model A:      modern_gloss  ──►  our_文言
compare:      our_文言   vs   classical_original      ← GOLD REFERENCE
```
Topic-matched by construction; the original is the gold reference; it measures the ceiling.
**Teacher baseline (`eval_canon.py`, 16 canon pairs):** chrF **0.522** vs what the author actually
wrote · compression ours/real **0.558 / 0.567 (ratio 0.99 — matched)**.

## Scope limit (kept explicit)
None of this shows a denser language makes a better LLM. Evidence says density pays on
**input/context/memory** and is **neutral-to-harmful for reasoning** (Lee/Che/Peng's universal
accuracy-per-token curve was beaten by none of 31 strategies, *including "reason in Chinese"*; tokens
are serial compute — Pfau, Jin). Measured on our data with Qwen's tokenizer, 文言 = **0.777× the
tokens** of modern Chinese for identical content (~1.29×, not 3×). These gates are **quality control
for Model A**; Model B's premise needs a matched-content ablation.

---

## RUNBOOK — Stage 1

```bash
# on the pod, from finetune/
pip install -q "axolotl[flash-attn,deepspeed]" vllm sentence-transformers anthropic openai

# data is already built and verified (1,877,414 records). To rebuild from scratch:
#   git clone --depth 1 https://github.com/NiuTrans/Classical-Modern
#   python3 build_niutrans.py --repo Classical-Modern --out niutrans.jsonl        # 972,467 pairs
#   python3 prepare_data.py --jsonl niutrans.jsonl --default-register 唐宋古文 \
#           --gate veto --bidirectional --val-frac 0.02 --out data_full

# 1) SMOKE CHECK first — the FSDP keys drift across axolotl versions. ~50 steps, ~30 min.
accelerate launch --num_processes 2 -m axolotl.cli.train axolotl_stage1_canon.yaml \
    --max_steps 50 --output_dir ./smoke

# 2) full run
accelerate launch --num_processes 2 -m axolotl.cli.train axolotl_stage1_canon.yaml

# 3) merge -> this checkpoint is BOTH Model A's foundation AND the frozen arbiter
python3 -m axolotl.cli.merge_lora axolotl_stage1_canon.yaml --lora_model_dir=./out_stage1_canon

# 4) calibrate the arbiter on the canon (its NLL band = the gate)
python3 ../wenyan_quality/arbiter.py --model ./out_stage1_canon/merged

# 5) evaluate against the canon — the only test that counts
python3 ../wenyan_quality/eval_canon.py --provider openai --model wenyan-A   # after serve.sh
```
