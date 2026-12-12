# Model B — the road to a first real training run

*Written 2026-08-03, after the readiness audit. Ordered by dependency: each phase is blocked by the
one above it. Every phase ends in a VERIFICATION GATE — a mechanical check that must pass before the
next phase starts, because the recurring failure mode on this project has not been bad design, it
has been confident conclusions drawn from unverified measurements (frame-split leakage,
undertraining, LR/clipping mismatch, a silently-empty data source, a codebook half the declared
size).*

---

## Where we actually are

| | state |
|---|---|
| Emu3 tokenizer, standalone, on our frames | ✅ verified |
| Token budget (128×128 → 256 tok/frame) | ✅ measured at 4 resolutions |
| Reachable codebook = 16,384 (not the declared 32,768) | ✅ measured from weights + probes |
| Corpus tokenized: 27,408 frames → 7,016,448 tokens | ✅ 0 out of range |
| Codebook utilisation 9,157/16,384 = 56% | ✅ healthy |
| Sequences: 13,704, mean len 523, 90% carry `<act>` | ✅ 0 `<unk>`, ids in range |
| Sequence round-trip (parse + decode) | ✅ verified on samples |
| **`<say>` text quality** | ⚠️ fabricated phrases disabled; now bare concept only |
| **The model** | ❌ does not exist |
| **Training loop** | ❌ does not exist |
| **Evaluation** | ❌ does not exist |
| **Head-to-head vs current model** | ❌ not run |

**The single most important number.** 7.0M tokens at the Chinchilla ratio (~20 tokens/param)
justifies a model of roughly **360K parameters**. Our existing presets are 9.7M–60M, i.e. 27–170×
over-parameterised for the data we hold. That is not a side note — it explains the flat `N^(0.002)`
slope directly, and it means **the first real run should be far smaller than anything we have
trained so far.** Adding parameters is not a lever until Phase 5.

---

## Phase 0 — ✅ COMPLETE (2026-08-04)

**0.1 corpus link** — `layer0/corpus_link.py`. Glossary-once-then-compose: 417 terms instead of
13,704 per-clip generations. EPIC 3,475/3,475 and Kinetics 940/940 recoverable; SSv2 0/7,500 and
video 0/1,789 (object identity discarded at ingest). 68% of clips remain concept-only until SSv2
labels are re-fetched. Glossary translation still needs the pod.

**0.2 frame pairs** — labels verified correct (7/7 spot-checks against EPIC narrations; an earlier
"食 but shows a fridge" concern was a misread of a thumbnail, not a data error).
**Finding that changes Phase 3:** token identity carries NO clip-level signal — within-pair
difference 99.8% vs cross-clip 100.0%, Jaccard 0.030 vs 0.025 — while embedding space clearly does
(per-position distance 1.05 vs 1.21; scene cosine 0.944 vs 0.858). Segments as short as 0.77 s show
near-total code churn, so this is VQ hypersensitivity, not unrelated frames.
**Consequence:** discrete cross-entropy gives NO PARTIAL CREDIT — a code adjacent in embedding space
scores exactly as wrong as noise. Phase 3 must report embedding-space distance alongside exact-match,
or "learning but imprecise" and "not learning" will be indistinguishable.

**0.3 reconstruction** — 200 real frames: 128x128 PSNR 24.95 dB (p10 21.25, 3/200 below 20 dB);
256x256 29.94 dB. 4x the tokens buys +5 dB. **128x128 confirmed as the operating point.**

---

## Phase 0 (original spec) — close the data defects  *(blocks everything; no GPU needed)*

**0.1 Clip-specific 文言 descriptions.** The defect found in the audit: concept-level phrases were
attached to arbitrary clips, so a refrigerator scene was captioned 马食草于坡. Currently disabled,
which makes `<say>` merely thin rather than wrong. The fix uses annotations we already hold:

| source | available signal | → 文言 |
|---|---|---|
| EPIC | narration = verb + noun (`open door`), exact segment | verb map exists; **noun map needed** |
| SSv2 | template with object placeholders | template map exists; placeholders unused |
| Kinetics | class name | map exists |
| video | concept only | no better signal — leave bare |

This is **the Model A → Model B corpus link**, unbuilt since the project started. Model A #7c is at
88% on Chinese sentences with a mechanical gate behind it, which is exactly the reliability this
needs.

*Gate:* sample 50 sequences at random, decode both frames and the text, and confirm by eye that the
description matches the images. No fabrication permitted to reach the training set.

**0.2 Frame-pair semantics.** Confirm `(frame_a, frame_b)` actually spans the labelled action, per
source. Open question from the audit: seq 13000 is labelled 食 but shows a fridge.
*Gate:* 30 clips per source decoded and checked; report the mismatch rate rather than assuming zero.

**0.3 Reconstruction quality, systematically.** Two images is not a sample.
*Gate:* PSNR/SSIM over ≥200 frames at 128 vs 256; confirm 128 is not losing task-relevant structure.

---

## Phase 1 — the model  *(depends on 0)*

**1.1** `modelb/model/discrete_world_model.py`: one transformer, vocab 25,266, one cross-entropy.
**1.2** Retire `lat_w`, the EMA target encoder, VICReg, the latent-action model, the `logvar` head.
Uncertainty becomes entropy over the codebook. Keep `add_memory()` adapters.
**1.3** Adopt both Emu3 ablations: dropout 0.1 (they report collapse without it — and we
independently hit collapse), and vision-token loss down-weighting so 256 visual tokens don't drown
~5 text tokens.

*Gate — the standard sanity ladder, in order:*
- forward pass returns correct shapes; loss is finite
- **overfit a single batch to near-zero loss** (if it can't, the architecture is broken)
- loss at init ≈ `ln(25266)` = 10.14 (a model that starts far from uniform is mis-initialised)

---

## Phase 2 — training loop  *(depends on 1)*

**2.1** Loader over `sequences.npy`, **clip-level split** (frame-level leakage already faked a 100%
once).
**2.2** Carry forward everything already paid for in `train_v2.py`: μP width-scaled LR, warmup +
cosine, grad clipping, **8-batch averaged held-out** (1 batch is noise at the scale we're
resolving), compute-matched budgets.

*Gate:* loss decreases on a small run; no NaN; held-out computed on genuinely held-out clips; a
deliberately shuffled-label run must NOT learn (catches leakage).

---

## Phase 3 — evaluation  *(depends on 2)*

**3.1** Perplexity, overall and split by token type — visual / 文言 / action. All the same units,
all positive, so no `log10` clamp bug is possible.
**3.2** Action accuracy: mask `<act>`, measure top-1. This replaces `action_gain = 0.0000`, which
asked whether an unsupervised inference helped — a question with no clean answer. Now it's ordinary
supervised accuracy over 12,338 labelled sequences.
**3.3** GenCeption in its **published** form: image → 文言 → image, measuring drift. The discrete
formulation makes real generation possible, so the latent-cosine substitute can be retired.
**3.4** Scaling ladder with μP — but see Phase 5; expect flat until data grows.

*Gate:* every metric computed on a model that has NOT seen the eval clips, and each reported with
its noise level, not as a point estimate.

---

## Phase 4 — the decision  *(depends on 3)*

Head-to-head against the current continuous model: **same clips, same split, same eval**. Only if
the discrete formulation wins do we retire the old architecture. I have been wrong about Model B
three times from single measurements; this comparison is the check on a fourth.

*Gate:* the comparison must be on 文言 naming (the one task both architectures can do), and the
result reported with the spread across seeds.

---

## Phase 5 — scale, which is the actual constraint

Everything above makes the system *correct*. None of it makes it *good*, because 7.0M tokens is the
binding limit and no architecture change moves it.

The discrete formulation lifts the constraint that has capped every ingestion run so far: the model
no longer needs a hand-mapped 文言 concept per clip, because it can learn from raw video by
predicting the next visual tokens. Unlabeled video becomes usable at whatever scale we can stream.

| target | clips | tokens | justifies |
|---|---|---|---|
| today | 13,704 | 7.0M | ~360K params |
| ×28 | 380,000 | 194M | ~9.7M params (preset `s`) |
| ×170 | 2,300,000 | 1.2B | ~60M params (preset `l`) |

*Gate:* the same 8-check validator, extended to token space — cross-source dedup by content hash,
and no source admitted without a loud non-zero yield check.

---

## Order of work, and what it costs

| phase | GPU? | rough effort |
|---|---|---|
| 0 data defects | no | small; mostly mapping tables + verification |
| 1 model | no (CPU sanity) | medium |
| 2 training loop | local | small — most of it is carried over |
| 3 evaluation | local | medium |
| 4 comparison | local | small |
| 5 scale | network-bound | large, ongoing |

Phases 0–4 are all local and free. **Nothing here needs the pod**, so nothing here burns money —
the pod matters only for Model A.
