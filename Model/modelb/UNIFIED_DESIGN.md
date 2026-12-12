# Model B — unified design (materials · model · evaluation)

*Written 2026-08-13, on adopting the Emu3 formulation. The test this document has to pass is not
"are these good components" but "do they need each other". A design where any piece could be swapped
for an unrelated one without the others noticing is a stack, not a system.*

---

## 0. The one-line shape

**Everything is one token stream, and the training objective, the world model, and the evaluation
metric are the same quantity: does the next token come out right.**

```
<bos> <bov> f0·256 <eov> <act> 置 <bov> f1·256 <eov> <nextobs> … <bov> f7·256 <eov> <say> 置 <eos>
```

13,652 sequences · mean 2,051 tokens · vocab 25,266 · 90% carry `<act>`

---

## 1. Why each piece is here, and what would break without it

### Emu3 discrete formulation — *the load-bearing choice*
Predicting frame t+1's codes given frame t and the action **is** forward dynamics. The world model
and the language model stop being two objectives that need balancing.

**What it removes** (not "what we chose not to use" — what becomes structurally impossible):
`lat_w`, the EMA target encoder, VICReg variance/covariance, the inverse/forward latent-action
model, the `logvar` precision head. Every one of those existed to manage a continuous branch. There
is no continuous branch, so there is nothing to collapse, balance, or anti-collapse.

Measured justification, not preference: `lat_w=0` tied `lat_w=1` (0.9540 vs 0.9590 at correct size
and length); `action_gain` read 0.0000 under every variant; the latent collapsed without VICReg.

### The 8-frame re-ingest — *creates the problem KDA solves*
Two frames give ONE next-frame decision; the "world model" reduces to a single step. Eight frames
give seven, which is a trajectory that can be rolled forward.

But eight frames also make sequences **2,051 tokens** instead of 523. Frame 0's codes sit ~1,800
tokens from frame 7's. That is squarely inside the regime where attention is known to fail.

### KDA (Kimi Delta Attention) — *required by the above, not added to it*
Two independent reasons, and they are the same mechanism:

1. **Long context is a measured, universal failure.** Liu et al.: accuracy drops >30% for material
   in the middle of context, replicated across six model families; every frontier model degrades
   with length. Cause is architectural — RoPE's long-term decay lowers attention between distant
   token pairs, and softmax concentrates what remains on primacy/recency. **Our own Model A data
   reproduces it**: English documents 50% vs sentences 83%, failing sources median 206 tokens vs 92
   for passing. Training does not fix this; pretraining under cross-entropy is what *creates* the
   U-shape. Kimi Linear reports beating full attention at long context AND short, with 75% less KV
   cache.
2. **The delta rule is a world-state update.** KDA keeps a recurrent state and writes the DELTA —
   the difference between the new value and what memory holds — gated **channel-wise**, so each
   feature decays at its own rate. That is predictive coding, and it is the cat-and-leaves problem
   in its structural form: object identity must persist across frames while positions churn, which
   a single scalar gate cannot express.

So KDA is not "a strong design we should also use". Our materials create a 2,051-token sequence;
long-context degradation is documented and universal; KDA is the published fix AND its update rule
is the thing a world model needs. Remove the 8-frame materials and KDA loses half its justification;
remove KDA and the 8-frame materials sit in the regime everyone measures as broken.

Following Kimi Linear, the stack is **hybrid (3 KDA : 1 full attention)**, not pure linear —
full attention layers retain exact recall that linear state cannot.

### `add_memory()` adapters — *unchanged and still orthogonal*
Zero-init LoRA on the residual stream. Survives the rewrite untouched because it never depended on
the continuous branch. This is the "knowledge lives in insertable layers" requirement.

---

## 2. What is deliberately NOT here

**Slots and the spatial field.** They were a real commitment in the old design, and dropping them is
a real loss. But: measured `slot_sim` 0.98–1.00 in every configuration except one; they bind only
under a dedicated per-slot prediction loss (0.983 → 0.334), and even bound they did not move
`action_gain`. In the discrete formulation the 16×16 code grid carries space positionally. Adding
slots on top would be stacking a mechanism whose own precondition we could not reliably satisfy.

**Anything targeting `action_gain`.** Measured: the future frame adds **+0.000** information about
the action (inverse-dynamics accuracy 0.113 from both frames, 0.113 from the current frame alone).
The action is a property of the scene, not of the transition — a fact about the DATA. Three
architectural fixes failed against it. The honest response is to make the action a *prediction
target*, which works (5× chance), and to get control-signal data (Open X-Embodiment) if we want
genuine agency. Not to build a fourth mechanism.

**Slot competition / random slot init / GRU-vs-delta at the slot level.** All ablated, all within the
±0.02 noise floor of the metric that measured them. Keeping any of them would be keeping noise.

---

## 3. Evaluation — the same quantity as the objective

Token prediction is the headline, per the project's stated goal. The rest exists to explain movement
in it, and each carries a CONTROL, because this project's recurring failure has been metrics without
baselines (`pred/true` 0.97 looked excellent until the cross-clip control showed +0.003 above chance).

| metric | control | what it catches |
|---|---|---|
| perplexity, split visual / 文言 / action | — | the headline; same units, all positive |
| next-frame code accuracy | vs **copy previous frame**, vs **a different clip's frame** | a model that has learned identity, or generic prediction |
| embedding-space distance of predicted codes | same two controls | Phase 0.2: two frames 0.77 s apart share ~0% exact codes but sit close in embedding space, so exact-match alone cannot distinguish "learning but imprecise" from "not learning" |
| `<act>` top-1 | chance = 1/44 | action recognition, which works |
| GenCeption cycle drift | text stability across rounds | now runs in its PUBLISHED form — discrete codes make real image generation possible |
| scaling slope | μP width-scaled LR, compute-matched | growability; the previous flat slope was an LR artifact |

Every comparison reports **≥3 seeds**. The `above_chance` metric has a measured ±0.02 noise floor,
which is the size of every slot ablation difference reported earlier in this project — all of which
turned out to be noise.

---

## 4. Sizing — the materials moved the ceiling

27.6M visual tokens (up from 7.0M) supports ~**1.4M** non-embedding parameters at the Chinchilla
ratio, up from ~360K. Note this is NON-EMBEDDING: the 25,266-token vocabulary costs 2.4M parameters
at dim 96 before any layer exists, so the embedding table outweighs the transformer and a scaling
fit on total parameters would measure the vocabulary rather than the model.

---

## 5. The honest gaps

- **Sequence length 2,078 exceeds the current `max_len` (560).** Must be raised, and it is precisely
  why KDA is in the design rather than a nice-to-have.
- **`<say>` is still one character.** The language side has no real next-token task yet; that needs
  staged 文言 narratives from Model A (stage 2), and Model A is not yet good enough at length to
  produce them unaided — which is what `delta_translate.py` is for.
- **No agency.** By measurement, not oversight.
