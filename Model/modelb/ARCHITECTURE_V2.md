# Model B — Architecture v2: one predictive hierarchy

*Design goal restated: not "perform well at Layer 0", but **unlimited capacity to become smart** —
to process complex projects and thoughts correctly and creatively. Build the design carefully
first; debug against real runs afterward.*

---

## 0. What "unlimited" must mean here

Not unlimited token generation. **Unlimited depth of correct, creative thought.** Fluency comes
free with token prediction; the three things it does *not* give us:

| Requirement | What supplies it |
|---|---|
| **Correctness** (true, not merely plausible) | prediction of the **world-state**, checked against what actually happened |
| **Creativity** (recombine into novel configurations) | **entity-structured** latents — you cannot recombine what was never separated |
| **Complex reasoning** (harder problem → more thought) | **variable computation depth** on the latent before emitting |

A model optimized only for next-token gets fluency and stops. These three are architectural
choices that must be present from the start, because retrofitting them means redesign.

---

## 1. Objective: one operation, many scales (predictive coding)

The brain runs **one** mechanism at every cortical level: predict the next input at this level,
send the *error* upward. Higher levels are slower and more abstract. Language is not a separate
module — it is another stream inside the same hierarchy.

We adopt this literally. **Not two losses summed — one operation at different scales:**

```
sequence:   [percept latents] … [world-state latent] … 文 言 之 字 …
            └── fast, concrete ──────────────► slow, abstract ──┘

objective:  predict THE NEXT ELEMENT, whatever kind it is
              · next latent → predicted in REPRESENTATION space (JEPA-style; never pixels)
              · next token  → cross-entropy over the 文言+math vocabulary
            same operation; different output head

learning:   prediction error at EVERY level, propagated up
```

**Why representation-space prediction for latents (JEPA, not pixel reconstruction):** capacity
spent reconstructing leaf textures is capacity not spent on *what the scene is and how it
evolves*. Predicting in latent space forces the model to keep what is predictable and discard
what is noise — which is the definition of understanding a world.

**Why this is genuinely ONE system:** the world-state latents sit in the SAME sequence as the
文言 tokens. "What happens next in the world" and "what character comes next" are the same
autoregressive step over a mixed stream. Language is a *level of the hierarchy*, not a head
bolted onto a vision model. This is what "understand words and the world as a whole" requires.

### Why not "name the concept"
Naming saturates: at 63 concepts there is no more signal, and growth requires *switching
objectives* — a discontinuity exactly where learning should be continuous. Next-token conditioned
on percept is the SAME objective at Layer 0 (single char), Layer 1 (phrase), Layer 3 (sentence)
and Layer 10 (a proof). At Layer 0 the two are nearly equivalent anyway — with a one-character
label, next-token prediction *is* naming. So we take the one that never needs replacing.
**Naming becomes a probe we measure, not a thing we train.**

---

## 2. Structure: hierarchical, entity-factored, one stream

```
   文言/math tokens ─┐
   patch latents ────┼─► ONE transformer over a mixed, modality-tagged sequence
   slot latents  ────┤        (slots = nameable entities; field = continuous space)
   field latents ────┘
                         ▲
                         └── state latents SUMMARIZE spans below them
                             → predicting them = prediction at a LONGER horizon
                             → longer horizon = more abstract thought
```

- **Slots** keep entities separable → composition and recombination are possible at all.
- **Field** carries continuous space/"stuff" that slots cannot represent.
- **Hierarchy** is what turns "predict the next thing" into "think at multiple time-scales".
  Abstraction is not a separate module; it is prediction over longer spans.

---

## 3. Depth: computation that scales with difficulty

Before emitting tokens, the model may **recur on the latent state** for a variable number of
steps. Easy input → few steps. Hard input → many. This is the property that converts *more
compute* into *better thinking* rather than merely more output, and it is the one axis that
grows capability without growing parameters.

Must be present from the start: a fixed-depth forward pass has a hard reasoning ceiling that no
amount of data removes.

---

## 4. The ceiling checklist (what makes growth unlimited)

| Property | Design choice |
|---|---|
| no structural bottleneck | one residual stream; width/depth scale freely (no fixed-K funnel) |
| non-saturating objective | next-element prediction — always more to predict |
| predictable scaling | transformer backbone; verify loss ∝ power law across sizes |
| new modality without redesign | everything is a token type (3D, math, audio later) |
| correctness, not just plausibility | world-state prediction checked against reality |
| creativity | entity-factored slots enable recombination |
| deeper thought on demand | latent recurrence / variable compute |

---

## 5. The metric (this replaces naming accuracy as the north star)

**Primary: does the architecture scale?** Train ≥3 sizes on identical data and fit
`loss ≈ a · N^(-α)`. A clean power law means the design will grow; a bend means a bottleneck to
find *now*, while experiments are cheap. This is measurable at pilot scale and is the only
metric that speaks to "unlimited upper limit".

**Secondary probes** (measured, never trained):
- concept naming (does the substrate bind?)
- next-latent prediction error on held-out video (is the world model real?)
- compositional generalization: unseen combinations of seen entities (creativity)
- does accuracy improve with more latent recurrence steps? (does thinking help?)

**Explicitly NOT the goal:** beating small models on Layer-0 accuracy. A perfect start is a
correct, growable foundation — a different standard from a finished model.

---

## 6. Build order

1. Implement the mixed-sequence next-element objective (tokens + latents, one loss form).
2. Add JEPA-style latent prediction in representation space, with an EMA target encoder.
3. Verify the scaling law across 3 sizes → confirms no bottleneck.
4. Add latent recurrence (variable compute) and measure whether more steps help.
5. Only then: scale data and model, and debug against real runs.
