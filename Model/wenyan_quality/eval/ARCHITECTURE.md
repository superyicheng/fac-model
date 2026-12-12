# Model A — architecture for generating REAL 文言文

**Model A learns the LANGUAGE. Model B uses the language to learn the WORLD.** Different criteria.
Model A's criterion is one thing only: **is its 文言 the real thing?**

## The governing principle

> **The canon is the target AND the test set. Not any score we invent.**
> A metric that rejects 论语 is a broken metric — not broken 论语.

This is not philosophy; it is the hard-won result of this project. Every score we invented, once it
became an objective, drifted away from the thing it proxied for:

| we optimized | what happened |
|---|---|
| compression ratio | teacher hit CR 0.65 and padded with 虚词 |
| 虚词 ceiling | **the gate rejected 68% of 论语, 72% of 孟子** |
| "minimize 之/虚词" | our output fell to 虚词 0.205 / 之 0.033 vs the canon's **0.267 / 0.068** — *below* the real thing |

Hence: **MATCH the canon's distribution; never MAXIMIZE any statistic.** Matching cannot be
Goodharted — being *more extreme* than 论语 is a deviation, not an improvement.

## Two sources of truth, per style

Neither alone is sufficient. 文言 cannot be fully described by rules (we tried), and examples alone
cannot tell you *why* something is wrong (no actionable feedback).

1. **RULES — what the ancients themselves wrote down.** Explicit, interpretable, gives feedback.
2. **EXAMPLES — the canon itself.** ML learns what the rules cannot name.

### Style registry — every style carries BOTH

| style | rules (documented) | examples (corpus) |
|---|---|---|
| **先秦散文** 论语/孟子/庄子/左传 | universal grammar (below) | 先秦 pairs (36k) |
| **史传** 史记/汉书 | + narrative convention | 秦汉 pairs (97k) |
| **唐宋古文** | + expository convention | 唐宋 pairs (265k) |
| **骈文** | + 四六, 对仗, 马蹄律 平仄 | 骈文 corpus |
| **近体诗** | + 平仄 (平水韵), 押韵, 对仗, 粘对, 拗救; forbidden 孤平/三平尾/三仄尾 | 诗 corpus |
| **词** | + 词谱 table match, 词林正韵 | 词 corpus |
| **赋 / 铭 / 骚** | + form-specific | corpus |

**Universal grammar (ALL of it — required for every style):**
虚词 system (代词/介词/连词/助词/语气词/副词, with positional rules) · sentence patterns
(判断句 …者…也 · 被动 為…所/見…於 · 宾语前置 · 定语后置 · 状语后置 · 使动/意动 · 省略 ·
疑问/反问) · the negation system (不/弗/未/毋/勿/无/非/否/莫, each with distinct constraints) ·
clause-final legality · 句读.

## The gates on Model A's output

Every gate is **validated against the canon first**. If it rejects the classics, it is deleted.

| gate | asks | mechanism |
|---|---|---|
| **A — Meaning** | does it say the same thing? | term fidelity + adequacy (numbers/negation/content) + **recoverability** (a blind, opposite-family reader must recover it) |
| **G — Grammar** | is it legal 文言? | documented rules, conditioned on the target style |
| **D — Density** | does it *act* like 文言? | compression only (CR ≤ 0.88, target = the style's own rate) |
| **P — Profile** | does it sit in the canon's distribution? | **match** 虚词/之/particles/clause-length to the style's empirical profile — never maximize |
| **R — Realness** | is it indistinguishable from the real thing? | ML discriminator: canon vs generated, **modern loanwords masked** |

### The one licensed deviation: modern loanwords
Model A's 文言 will contain 人工智能, 算法, oxide — words no ancient text has. This is **correct**:
佛, 菩薩, 葡萄 all entered classical Chinese as loanwords. A 文言 writer meeting a new thing borrows
the word and keeps writing 文言. So the discriminator **must not see them** — mask protected terms
in both real and generated text, or it will trivially cheat on vocabulary instead of learning style.

## THE decisive evaluation: canon back-translation

```
    canon pair:  (classical_original , modern_gloss)
    Model A:      modern_gloss  ──►  our_文言
    compare:      our_文言   vs   classical_original        ← GOLD REFERENCE
```

This is the only evaluation that directly answers *"is our 文言 the real thing?"*, because:
- **topic-matched by construction** — a discriminator trained on "canon vs our output" would just
  learn the subject matter (君臣/战伐 vs 量子计算机) and teach us nothing about style;
- **the original text is the gold reference** — the only authority that counts, and the source of
  reference metrics (chrF) our eval never had;
- it measures the **ceiling**: how close can the teacher get to 论语? Model A cannot exceed it.

**Baseline (Claude teacher, 16 canon pairs — `eval_canon.py`):**
chrF vs original **0.522** · compression ours/real **0.558 / 0.567 (ratio 0.99 — matched)** ·
虚词 0.205 vs 0.267 · 之 0.033 vs 0.068 · rules pass ours 100% / **canon 94%** (our grammar engine
still rejects 6% of the classics — that is a bug in the engine, by the governing principle).

## Scope limit (kept explicit)
None of this shows a denser language makes a better LLM. The evidence says density pays on the
**input/context/memory** side and is **neutral-to-harmful for reasoning** (Lee/Che/Peng's universal
accuracy-per-token curve was not beaten by any of 31 strategies, *including "reason in Chinese"*;
tokens are serial compute — Pfau, Jin). Measured on our own data with Qwen's tokenizer, 文言 is
**0.777× the tokens** of modern Chinese for identical content — real, but ~1.29×, not 3×.
These gates are **quality control for Model A**, not evidence for Model B's premise. That premise
needs a matched-content ablation.
