# The 文言文 evaluation system — 3 layers, 2 consumers

One evaluator core gates the **training materials** and powers the **evaluation harness**.

## The three layers (project's A / S / G — each backed by the right mechanism)

| Layer | Question | Mechanism | Can rules do it? |
|---|---|---|---|
| **A — Correctness / Meaning** | Does it mean the same as the source, and keep protected terms? | A1 term fidelity (rules) + **A2 semantic adequacy** = reference chrF/BLEU/BERTScore vs gold, or back-translation + embedding | **A2 NO** — needs source↔output comparison, a metric not the grammar |
| **S — Authenticity / Grammar** | Is it real, grammatical 文言文? | **rules.py** — documented-grammar rule engine (虚词, sentence patterns, negation, clause-final legality, vernacular/anachronism vetoes, register) | **YES** — this is what grammar simplifies |
| **G — Generality / Register** | How specific; which era? | generality tag + inferred register | tag only, never gates |

`accept = A_ok ∧ S.passed` (optional authenticity-score floor for synthetic text). **Grammar alone is not sufficient** — a flawless-but-wrong translation passes S and is caught only by A.

## Files
- `rules.py` — the S engine (grammar). Gate = HIGH-confidence checks (vernacular blacklist + false-friend whitelist, illegal clause-final, register). Score = classical richness (never fails terse classical — the 山海经 lesson).
- `evaluator.py` — composes A (scorer.correctness) + S (rules) + G into the 3-layer `Verdict`; `evaluate()` / `accept_material()`.
- `scorer.py` — A-layer helpers (term fidelity, adequacy floor) + G tag. (Legacy heuristic S retained but false-friends removed.)
- `pipeline.py` — **materials** generation loop: translate → 3-layer gate → regenerate on feedback → quarantine.
- `evaluate_model.py` — **harness**: 3-layer scoring of both directions over `eval/testset.jsonl`, system head-to-head.
- `finetune/train_style_classifier.py` — learned 文言/白话 classifier: automatic cross-check to the rules.

## The hard boundary
Rules score **form** (grammar / authenticity / register / — later — prosody). They **cannot** verify semantic **adequacy** (translation fidelity), factual truth, coherence, or allusion aptness. Adequacy is supplied by A2 (reference metrics where gold exists; back-translation embedding otherwise) and is the system's weakest link (see caveats).

## Grounding
S rules are grounded in 王力《古代汉语》, 马建忠《马氏文通》, 王引之《经传释词》, 刘淇《助字辨略》; prosody in 平水韵; tooling: Jiayan 甲言 (classical POS/断句), GuwenBERT, 殆知阁/Daizhige reference corpus. See the grammar-rules research for the full marker sets and v2 (POS + 格律) plan.

## Caveats (ranked by impact on the final structure) — see the session summary for detail
1. **A2 adequacy is a weak/circular signal for synthetic corpus** (back-translation embedding can miss subtle meaning errors → could poison Model B). HIGH.
2. **S is v1, POS-free** (misses some illegal clause-finals, no 格律, no segmentation; a few false-friend bigrams). HIGH-MEDIUM.
3. **Gates uncalibrated / unvalidated** against expert labels or the teacher's distribution. HIGH.
4. **Register/era enforcement shallow** (~74% 唐宋古文; only 先秦-copula rule). MEDIUM.
5. **English direction under-built/under-tested**; cross-lingual adequacy noisier. MEDIUM.
6. **Style classifier + WYWEB/C3bench refs not integrated yet** (no absolute standing). MEDIUM.
7. **Term fidelity is surface exact-match; NER is a stub.** LOW-MEDIUM.
8. **No factuality/coherence/allusion checking; no formal eval-vs-train decontamination.** LOW.
