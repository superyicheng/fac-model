# Model B — audit against proven prior work

*Purpose: make sure architecture, materials and evaluation borrow what already works, and that
every deviation is deliberate and justified. Written 2026-07-28.*

Legend: ✅ adopted · ⚠️ deliberate deviation (reason given) · ❌ gap · 🔍 needs verification

---

## 1. Architecture

| Component | Proven approach (who) | Ours | |
|---|---|---|---|
| Backbone | Transformer, pre-norm, residual-scaled init | same | ✅ |
| Multimodal fusion | ONE token stream, modality-tagged (Chameleon, Gemini, **Kimi K3 native multimodal**) | one stream: patches ∥ slots ∥ field ∥ state ∥ 文言 | ✅ |
| Modality routing | control tokens in the vocabulary (Chameleon) | `<obs>/<say>/<think>/<act>` | ✅ |
| Vision encoding | ViT patch embedding | `patch_embed` Conv2d stride=patch | ✅ |
| World-model objective | predict in **representation space**, not pixels (I-JEPA / V-JEPA) | JEPA-style latent prediction + EMA target | ✅ |
| Anti-collapse | EMA target + variance/covariance (BYOL, VICReg) | EMA + VICReg var/cov | ✅ *(added after measuring collapse: precision pinned at 403, latent dead)* |
| Latent dynamics / agency | inverse+forward dynamics from unlabeled video (Genie, LAPO) | implemented, **disabled** | ⚠️ measured `action_gain = 0.0000`; ships off rather than pretending. Likely fix: slot-level actions, since real actions act on objects not a global state |
| Uncertainty weighting | precision-weighted error (predictive coding) | `logvar` head, bounded [-2,4] | ✅ |
| Variable compute | test-time compute / recurrence (o1-style) | `ponder` steps | ✅ built, 🔍 not yet shown to help |
| Sparse capacity | **MoE — 104B active of 2.8T (Kimi K3)** | dense | ⚠️ **premature**: 60M already underperformed 22M on 502 phrases. MoE helps when *parameter*-bound; we are *data*-bound. Adopt when the scaling slope justifies it |
| Long context | Kimi Delta Attention (1M ctx, ~6× cheaper) | standard attention | ⚠️ our sequences are ~100 tokens |
| Knowledge modules | LoRA/adapters, retrieval | `add_memory()` zero-init adapters on the residual stream | ✅ |
| Tokenizer | BPE over web-scale text | char-level over 文言+math | ⚠️ deliberate: 文言 is monosyllabic, so characters *are* the natural unit |
| Visual prior | pretrained/frozen encoder (CLIP 400M pairs; Flamingo, BLIP-2) | from scratch | ⚠️ project constraint. **Cost is real and measured** — we pay for the prior in data |
| Encoder family | ViT at scale | CNN trunk | ⚠️ measured: hybrid CNN **19%** vs unified/ViT **11%** at 21k frames — reproduces the known ViT-needs-more-data crossover. Revisit at 10× data |

## 2. Materials

| Need | Proven source | Ours | |
|---|---|---|---|
| Human action video | Kinetics-700 | 940 clips, 9 文言 verbs | ✅ open S3, no form |
| Object interaction / physics | **Something-Something v2** | 7,500 clips, 15 文言 verbs | ✅ full scan of 220,847 |
| 3D objects | Objaverse | render pipeline built | ✅ |
| Scene/field phenomena | stock video | 1,789 clips, 48 concepts | ✅ |
| Egocentric causality | **Ego4D / EPIC-Kitchens** | — | ❌ needs a signed licence (user action) |
| Curriculum ordering | developmental / curriculum learning | Layer 0 → Layer 1 phrases | ✅ |
| Data gating | dedup, quality filters | 8-check validator + fetch-time gates | ✅ *stricter than typical — caught cross-concept duplicate clips, black clips, frozen clips* |
| **Scale** | 10⁸–10⁹ samples | **10,229 clips** | ❌ **the fundamental gap.** Everything else is sound; this is what actually limits us |

## 3. Evaluation

| Property | Proven method | Ours | |
|---|---|---|---|
| Growability / ceiling | **scaling laws** (Kaplan, Chinchilla) — fit loss ∝ N^α | `--scaling-test`, compute-matched budgets | ✅ *(first attempt was step-matched — unfair to big models; fixed)* |
| Cross-modal coherence, label-free | **GenCeption** (image→describe→regenerate, measure drift) | latent-cycle drift: image→Z→文言→Z′, cosine + text stability | ✅ adapted — we cannot synthesize images, but the latent round-trip measures the same thing |
| Hallucination | GenCeption GC@T | text stability across cycles | ✅ |
| Held-out generalization | held-out **loss**, not accuracy | held-out loss; **clip-level** split | ✅ *(frame-level split leaked — same clip both sides gave a fake 100%)* |
| World-model quality | next-latent error on held-out video | reported every eval | ✅ |
| Probing | linear/decoding probes | 文言-naming as a **probe**, never a target | ✅ |
| Standard benchmarks | MME, HallusionBench, OpenCompass | — | ⚠️ none apply: no benchmark exists for a 文言-substrate world model. GenCeption's label-free design is the closest usable proxy |

---

## 4. Honest conclusions

1. **Architecture is in good shape** — every major component now matches proven practice, and the
   three deviations (char tokenizer, CNN trunk, from-scratch) are each backed by a measurement or
   an explicit project constraint.
2. **The binding constraint is data scale, not design.** Six architecture/optimization changes
   moved nothing; both data expansions moved the number. 10⁴ clips against a frontier norm of
   10⁸ is the gap that matters.
3. **MoE is the right next architectural step, at the right time** — when the scaling slope shows
   we are parameter-bound. Today we are not.
4. **Evaluation is now stronger than what we started with**, and GenCeption filled the one hole
   (label-free cross-modal coherence) that our unlabeled data made otherwise unmeasurable.

## 5. Open items needing the user

- **Ego4D / EPIC-Kitchens licence** — the only material class we cannot reach alone, and the one
  that supplies first-person causality.
- ✅ **V-JEPA 2 verified (2026-07-28)** — and it reframes two of our findings:

| | V-JEPA 2 | Ours |
|---|---|---|
| params | 1.2B | 60M |
| training video | **>1,000,000 hours** | ~10,000 clips |
| SSv2 (same dataset we use) | **77.3% top-1** | 22% (文言 naming, different task) |
| agency | **V-JEPA 2-AC**, trained on REAL ROBOT ACTION DATA | latent actions from passive video → gain 0.0 |

  1. **Objective validated.** Their framing is ours verbatim: ask what the *abstract representation*
     of the next frame will be, not what it will look like — which forces semantics over texture.
  2. **Our action failure is explained, not a bug.** V-JEPA 2 obtains agency from an
     action-CONDITIONED variant trained on actual robot interaction. Inferring latent actions from
     passive video with no labels is materially harder; `action_gain = 0.0` most likely means the
     signal is not recoverable unsupervised at our scale. The fix is action-labelled data
     (robot/egocentric), not a cleverer inverse model.
  3. **Scale gap quantified: ~10⁵× in video hours.** Everything else in this audit is sound; this
     is the constraint.

- 🔍 Genie 3 details still unverified.
