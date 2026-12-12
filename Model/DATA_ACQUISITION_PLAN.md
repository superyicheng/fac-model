# Data Acquisition System — design

*One system that gathers everything both models need, with a gate at every entry point.
Written after the measured lesson that **only data has ever moved Model B**, and that every
data source we touched contained a poison the eye missed (duplicate clips labelling two
concepts, all-black clips, frozen clips, over-particled 文言, dropped keywords).*

---

## 0. The invariant

**No material enters a training set without passing a gate, and every gate is mechanical.**
Human/LLM taste has been wrong repeatedly in this project (the aesthetic judge preferred
over-particled prose the canon does not support; it called legitimate classical usage
"over-compression"). Gates are rules + canon evidence, never opinion.

---

## 1. What each model needs

| Consumer | Material | Current | Target |
|---|---|---|---|
| **Model A** — training | modern↔文言 pairs, long-form | 127,640 canon windows + 644 gated | + book-length windows |
| **Model A** — eval | held-out modern sources | 48 | 200+, incl. book-length |
| **Model B** — Layer 0 | concept ⇄ percept | 10,229 clips / 63 concepts | 113 concepts |
| **Model B** — Layer 1 | short 文言 phrases ⇄ percept | (generating, ~500) | 2–5k |
| **Model B** — Layer 2+ | scenes, physics, multi-entity | SSv2 7,500 | 50k+ |

---

## 2. Sources, and how each is reached

### Text (文言 + modern)
| Source | Access | Yield | Gate |
|---|---|---|---|
| Classical-Modern parallel corpus | local | 127,640 windows | alignment + length |
| **Ctext / 中國哲學書電子化計劃** | open API/scrape | 30k+ classical works | canon 虚词/bigram profile |
| **Wikisource 古籍** | keyless API | large | same |
| **Gutenberg (EN) + 简体 news** | keyless | unlimited modern side | keyword/number density |
| Generated scope/precision docs | workflow | on demand | term-preservation gate |

### Vision
| Source | Access | Yield | Gate |
|---|---|---|---|
| Pixabay | key ✅ | ~500/query | dedup · brightness · motion |
| Kinetics-700 | open S3 (no form) ✅ | 650k clips | class-folder = label |
| **Something-Something v2** | local ✅ | 220,847 clips | template → 文言 verb |
| Objaverse | pip ✅ | 800k objects | render + validate |
| **Ego4D / EPIC-Kitchens** | signed licence ⚠️ | 1000s hrs | first-person causality |

---

## 3. The pipeline (one shape for every source)

```
 discover ──► fetch (stream) ──► normalize ──► GATE ──► index ──► validate ──► train
    │             │                 │           │         │          │
  probe        never store       frames /     reject    JSONL     8 checks
  cheaply      the raw blob      windows      + log     schema    (validate_materials)
```

**Non-negotiables learned the hard way**
1. **Stream, never store** — SSv2's 18 GB and Kinetics' 35 GB both fit through a laptop with
   ~20 GB free only because raw media is deleted the moment frames are extracted.
2. **Probe before fetching** — a 1 MB ranged request identifies a Kinetics part's class, so we
   pull the ~45 parts we want instead of all 700 (2 GB not 35 GB).
3. **Content-hash dedup across concepts** — the same clip labelling two concepts is a *poison*,
   not a duplicate. Caught cloud≡sun and water≡river.
4. **Reject at fetch time, not after** — brightness and motion gates, with the reason logged.
5. **Fail loudly** — a `--only` filter that matches nothing must exit non-zero, not silently
   "succeed" with 0 items (this cost us two wasted runs).

---

## 4. Gates by material type

**文言 text** — must look like the canon, measured against it:
- 虚词 rate within [0.09, 0.165] (canon ≈ 0.13–0.14). *Rejected 305/423 aesthetic-judge targets
  that sat at 0.186 — 40 % over-particled.*
- character-bigram attestation vs canon
- clause length near canon (≈5 chars) — the current, measured Model A gap
- no vernacular markers (rules.py)

**Modern→文言 pairs** — every required token survives:
- all numbers (normalized for separators/units)
- keywords = acronyms + alphanumeric codes, verbatim
- markdown scaffold preserved

**Vision** — mechanical, all in `validate_materials.py`:
index integrity · ≥2 frames · tokenizer coverage (no `<unk>`) · cross-concept dedup ·
within-concept dedup · brightness · **motion** · appearance collision · balance

---

## 5. Build order

1. **Model B Layer 1 phrases** (running) — unblocks the scaling measurement.
2. **Book-length windows for Model A** — the Classical-Modern tree already has whole works;
   build 8k–32k-token windows and test chunk-and-reassemble (`translate_corpus.py`).
3. **Ctext / Wikisource ingest** — multiplies the 文言 side; feeds Model A and the canon
   reference used by every text gate.
4. **Concept expansion 63 → 113** — Objaverse renders + targeted video for the missing Layer-0/1
   concepts.
5. **Ego4D licence** (needs the user) — first-person causality, the one thing our sources lack.

---

## 6. Honest limits

- We can reach ~10⁴–10⁵ clips with open sources. Frontier multimodal training uses 10⁸–10⁹.
  From-scratch at that scale is not reachable here; the goal is a *correct, growable* foundation.
- Every text gate is measured against our canon corpus, so it inherits that corpus's biases
  (heavily 史书/地理 in the current mix). Broadening the canon set is itself a data task.
