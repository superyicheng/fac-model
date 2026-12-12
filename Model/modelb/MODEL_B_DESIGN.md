# Model B — Design Document

*A from-scratch, natively multimodal **world-model** whose symbolic substrate is 文言文 + math.*

Status: living design doc. We build against this. Last revised 2026-07-23.

---

## 0. What Model B is (and is not)

- **From scratch.** Not a fine-tune of anything. It learns *the world*, the way an infant does — not by inheriting another model's weights.
- **Substrate = 文言文 + math ONLY.** No English, no modern-Chinese prose ever enters Model B. Translating the world's text into 文言 is **Model A's** job; Model A is the feeder (§11).
- **Natively multimodal.** It reads **images and video directly** through its own encoders — not as captions bolted on afterward.
- **Not audio.** Audio is dropped as a modality (§1). Its content is recoverable as text; its residual (tone) is not representable in the substrate.
- **Space is the floor, not a capstone.** The world-state is **spatial-geometric from the first training step** — vision *observes* it, 文言 *names* it, math is its *coordinate system*. 3D is **not** a late stage added onto a text model; it is the native format of the world Model B learns. (Text-first-then-ground is how today's LLMs are built, and why they don't truly understand space — we deliberately do the opposite.)
- **The world-state is two-part: entity-slots + a continuous field (hybrid, from step 1).** Reality is *things in space* — discrete nameable entities (犬, 石) AND continuous stuff/space (water, sky, terrain). `Z` carries **both, from the first step**: object-slots for what language names & tracks, a continuous geometric field for the space they inhabit. Each alone *mis-learns* half the world (slots can't hold a river; a field never carves clean nameable things); together they match the world's structure. **Decision (2026-07-23): hybrid from the start** — chosen on the *learning* axis with compute deliberately set aside; simple-first comes from curriculum *content*, not from crippling the substrate.
- **The bet:** a world model whose symbolic layer is a *maximally dense* human language (文言) + math, **co-trained with perception into one shared, spatial world-state** — not a language model with senses stapled on.

---

## 1. The substrate principle — what gets in

> **A modality earns its place only if what it carries can *land* in the 文言 + math substrate.**

Apply the test:

| Modality | Content lands as… | Residual with no home | Verdict |
|---|---|---|---|
| Text / language | semantics → 文言, quantity → math | — | ✅ core |
| **Vision** (image/video) | objects & relations → 文言; layout, motion, physics → math | — | ✅ **this is the channel that feeds the *world* into the language** |
| Audio | words → transcript → 文言 | **tone, prosody, timbre** — no 文言/math representation | ❌ **dropped** |

Audio adds nothing its transcript doesn't, and its only *extra* is un-representable. So it's noise to this model. (Model A may still *transcribe* speech to text as a content path — §11 — but **raw audio is never a Model B input.**)

This test is the **standing rule** for every future modality question.

---

## 2. Core architecture — one world, two windows

The mistake to avoid: a vision encoder sitting *next to* a language model, fused at the output. That is a captioner, not a world-learner. Instead:

> **There is one shared latent *world-state* `Z`. Perception writes into `Z`; 文言+math read from and write into `Z`; a prediction objective operates on `Z`.**

```
        image / video / 3D                        文言 + math
                │                                      │
          [perception                            [language
            encoders]                             encoder]
                │   ─────────────►  Z  ◄─────────────   │
                                    │
                              [world-state]
                                ╱   │   ╲
                    [decode]  ╱  [predict] ╲  (read out)
                     文言+math     Z ─► Z′     文言+math
                   describe/explain  next-state  reason
```

- **`Z` = the state of the world at a moment** — entities, positions, relations, dynamics. Modality-agnostic. It is *not* "text tokens" or "image tokens"; it is the scene itself, latent. **And it is spatial from the start:** `Z` carries geometry (where things are in 3D, their extent, their motion), so a 2D image is a *projection/observation* of `Z`, not its native form. There is **no text-only phase** in which `Z` lacks space.
- **`Z` is hybrid:** a set of **object-slots** (each a nameable entity carrying its own geometry + features) over a **continuous geometric field** (the space and "stuff" they inhabit — 3DGS-style, §7). **Language binds to slots; geometry lives in both; both are present from step 1.** Slots give crisp word↔entity grounding, permanence, counting, relations; the field gives faithful continuous space (water, sky, terrain) that slots cannot. Neither alone learns the world; the pair does.
- **Perception → Z:** image/video/3D encoders write what is seen into `Z`.
- **Z → 文言+math:** the decoder reads `Z` out — semantics in 文言, geometry/dynamics in math.
- **文言+math → Z:** reading `石落于水` must instantiate *the same* `Z` a video of it would. Language writes into the world too.
- **Z → Z′ (prediction):** roll the world forward.

**Why this is weaving, not stacking:** the *same* `Z` must simultaneously satisfy the pixels, the words, and the prediction. Three constraints on one latent → language, perception, and dynamics are forced into agreement. There is never a moment when language and space are separate.

---

## 3. The three cooperation mechanisms

**1. Two windows, one world (bidirectional grounding).**
Perception encodes *into* `Z`; 文言+math decode *out of* it — and language also encodes *back in*. When one latent must satisfy both the pixels and the words, neither can drift: the word is pinned to the percept, the percept to the word.

**2. Math is the shared tongue — the seam where they touch.**
文言 says *what & why* (semantic, causal); math says *where & how-much* (geometry, trajectory, force). They are two registers of **one scene**: a fall is `石坠` **and** `h = ½ g t²`. The 3D encoder emits geometry *as math*; the 文言 reasoner consumes it *as math*. **Math is the interlingua — no translation layer between vision and language.** (This is exactly why the substrate is 文言 *+ math*, not 文言 alone.)

**3. Prediction is the glue that forces agreement.**
Train the model to predict the **next world-state**, and check the prediction three ways: against the future video (perception), against a 文言+math continuation (`石乃沉` / the dynamics), and against physical consistency. To pass all three, `Z` must hold a representation where **the seen, the said, and the physical coincide.** Language that contradicts physics is penalized; physics language can't express is penalized.

---

## 4. The loop that ties it together

Model B runs a **perceive → predict → explain → check → refine** cycle:

1. **perceive** — vision writes the scene into `Z`
2. **predict** — roll `Z` forward
3. **explain** — read `Z` out in 文言+math (`必有物承之` — "something must be holding it up")
4. **check** — compare against what actually happens
5. **refine** — the surprise updates `Z`

Language is how the model *reasons about* the world it sees; vision is what keeps that reasoning *honest*. That loop **is** the cooperation.

---

## 5. Curriculum — concepts born multimodal (the weaving, in practice)

The weaving happens **in the training curriculum**, not just the architecture. Rule: **never language-first-then-grounded.** Every concept enters as *word ∧ percept ∧ dynamic* at once.

| Layer | A concept is… | Example | What binds |
|---|---|---|---|
| **0** | word + form | `犬` = the character **∧** the 3D shape | grounding |
| **1** | word + motion | `犬走` = 文言 **∧** the video's motion | verb ↔ dynamics |
| **2** | word + trajectory + physics | `石落` = 文言 **∧** 3D trajectory **∧** dynamics(math) | prediction ties all three |

- **Layer 0/1 vocabulary** follows the **children's-education path** — simple words and concepts first (per project direction).
- **Positive-values classics** (Aesop / Jataka / Panchatantra, translated to 文言 by Model A) plant value-grounding early.
- **World knowledge** enters later, always through the same one-world latent.
- **Even Layer 0 is 3D.** The "form" of 犬 is its **3D shape** — from multi-view images or short video → 3DGS → geometry in `Z` — *not a flat photo*. Space is present at the very first weave; what increases across layers is *concept / dynamics complexity, not the arrival of new modalities.*

A concept is never "learned in language, then grounded in vision." It is *born* as word-percept-dynamic, tied by prediction.

---

## 6. Training objectives (concrete losses)

- **Perceptual reconstruction / future-frame prediction** — vision ↔ `Z`.
- **文言+math autoregression conditioned on `Z`** — `Z` → language (describe/explain/reason).
- **Language → `Z` instantiation** — reading 文言 must produce a `Z` matching the paired scene's `Z`.
- **Cross-modal consistency (mutual prediction)** — given 文言, reconstruct the spatial layout; given the layout, generate the 文言.
- **Contrastive 文言 ↔ scene alignment** — CLIP-like, but 文言 ↔ 3D-scene.
- **Predictive rollout, checked in all channels** — the future must agree as pixels, as 文言, and as physics.

---

## 7. 3D / spatial — Gaussian splatting is how `Z` acquires geometry *from birth*

- **3D Gaussian Splatting is not a late-stage module.** It is the mechanism by which `Z` gets its geometry *from the first training step*: multi-view images / short video → 3DGS → geometry (as math) → written into `Z`. Geometry *is* math, and math is the substrate's seam (§3.2), so space and language share one representation from day one.
- **The field is `Z`'s continuous layer; slots are entities instantiated on it.** The 3DGS-style field holds the raw geometry of space and "stuff" (what a river or the sky *is*); object-slots are the coherent, persistent, **nameable** entities segmented out of / anchored on that field — the things 文言 attaches to. Both are learned jointly from step 1 (§0, §2).
- A 2D image is treated as a **single observation** (projection) of the 3D `Z`; video is a sequence of observations; 3DGS reconstructs the underlying geometry the observations imply.
- **3D *generation* (producing 3D models) is deferred** — *understanding* space first, *generating* it later. Deferring generation is fine; deferring *understanding* is the mistake we avoid.
- Frontier references: SplatTalk, LEO-VL (3DGS + language); Genie 3, NVIDIA Cosmos, World Labs Marble (world models). **Crucial difference: all of these are world models *without* a language substrate. Our novelty is the 文言+math substrate co-trained into the world-state.**

---

## 8. Staged build — by world complexity, NOT by modality

**The staging trap:** ordering the stages by *modality* (text → image → video → 3D) is stacking, even if you call it "one latent" — because space then arrives **last**, after language has already formed. That is backwards (§0, §2). Space, language, and vision are **all present from training step 1** — as is the **whole hybrid substrate (slots + field)**; what *stages* is not the substrate but the **complexity of the world's content**, following the infant developmental path.

| Stage | What grows (spatial `Z` + 文言 + vision present throughout) | Curriculum |
|---|---|---|
| **1** | a single object — one 3D form, named, observed | Layer 0 (犬, 日) |
| **2** | motion & simple dynamics of it | Layer 1 (犬走) |
| **3** | multi-object scenes, spatial relations, physics / causality | Layer 2 (石落, 前/后) |
| **4** | abstract concepts & world knowledge — grounded *compositionally* on the above | — |

At **every** stage: spatial `Z` + 文言 + vision, co-trained. The 3D-generation head remains deferred (understanding ≠ generation). Never a language phase that space is bolted onto later.

---

## 9. Tokenizer & substrate details

- **文言 + math, character-level.** 文言 is monosyllabic and dense → char-level is the natural unit. Math tokens: digits, operators, symbols, LaTeX-style structure.
- **Vocabulary stays clean** — no English / modern-Chinese prose. Proper nouns and untranslatables are handled upstream by Model A so B's substrate is not polluted.
- **Prototype size:** ~300M for the pilot is a reasonable starting point; not GPU-constrained, so scale up once the architecture is validated. (Open decision.)

---

## 10. Honest framing — frontier, but buildable

- A world model with a **symbolic (文言+math) substrate** is **past the current frontier**.
- Genie / Cosmos / Marble = world models *without* a language substrate. LLMs = language *without* real world-states. **Fusing them is the novel bet — and it is genuinely hard.**
- But it is **buildable** via the developmental staging above, and it is the version worth building: the density thesis (文言) and the world-learning thesis **reinforce** each other instead of sitting side by side.

---

## 11. Model A's role — the feeder (data hygiene)

- **Model A translates the world's text — from any language, and any modality's *extracted* text — into 文言.** That 文言 (+ math) is the **only** text Model B ever sees.
- **Goal-2 extraction pipeline:** image / video → OCR + frame sampling → text → **Model A** → 文言 → paired with the native visual for B. (`extract_media.py`.)
- **Hygiene rule (non-negotiable):** no English / modern-Chinese prose reaches B. Only 文言 + math + native vision.

---

### Appendix — open decisions

- Prototype parameter count (~300M pilot → scale?).
- `Z` structure — **RESOLVED: hybrid** (object-slots over a continuous field, both from step 1). Remaining sub-questions: slot count, field resolution/representation, and how slots are segmented from / anchored on the field.
- Whether Layer-0 vision is real photos, rendered 3D, or both.
- Exact 3DGS integration point (per-frame splat → `Z`, or a persistent scene splat).
- Val protocol for a *from-scratch* model with no shared benchmark (probably: predict-the-future accuracy + held-out 文言 description fidelity).
