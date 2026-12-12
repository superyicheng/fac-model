# Model A evaluation rubric (bidirectional modern ↔ 文言文)

Grounded in the classical-Chinese NLP + text-style-transfer (TST) + neural-MT evaluation
literature (citations at the bottom). Model A is **bidirectional**, so we evaluate two
directions with different metric emphases, and require **all axes** to pass before Model A
is trusted to generate a training corpus for Model B.

`evaluate_model.py` implements the automatic axes today; the items marked **[TODO]** are the
planned additions (independent style classifier, public-benchmark refs, validated LLM judge).

## The framework

Classical↔modern Chinese is a within-language MT / style-transfer task. The accepted TST
evaluation has three axes; we add term-fidelity as a hard correctness leg. They map onto the
project's existing `scorer.py` gates:

| Axis | What it checks | scorer.py | Best-practice metric (from lit.) |
|---|---|---|---|
| **Style strength** | output is authentic 文言 (grammar, 虚词, constructions) | `S` (structural_authenticity) | **trained 文言/白话 classifier acc ~90%** [TODO]; 虚词/XuCi profile; rule-based 格律/parallelism (Fùxì) |
| **Content / adequacy** | meaning preserved | A.adequacy (back-translation) | BERTScore / COMET-QE (reference-free); ref sacreBLEU+chrF++ where gold exists |
| **Fluency / naturalness** | reads like real 文言, not modern-in-costume | `naturalness` leg | 文言-LM perplexity; **LLM judge** (validate vs human, κ≥0.7) |
| **Term fidelity** (hard) | protected modern/technical/English terms preserved verbatim | A.term_fidelity | exact-match check (already implemented) |

Pitfalls the lit. warns about, and how we avoid them:
- **Corpus BLEU is unreliable for style transfer** (legit paraphrase is penalized) → use sentence-level, pair with embedding metrics, never gate on BLEU alone.
- **Single-axis passes are meaningless** — a canonical 文言 template scores high on style+fluency while destroying content → always triangulate all axes.
- **Self-preference bias** — an LLM up-rates its own text (Panickssery, NeurIPS 2024) → grader must be a **different family** than the system under test; the harness warns otherwise.
- **Measuring content on style-laden text leaks style** → we compare the modern source against the model's **文言→modern back-translation** (both sides modern), sidestepping the leak.

## Direction A — modern / English → 文言文 (style-heavy)

Compute per output:
1. **Style strength** — `S` ≥ threshold, no hard veto; [TODO] independent 文言/白话 classifier ≥ ~0.90; 虚词 profile in-distribution.
2. **Content** — adequacy = sem-sim(source, backtranslate(output)) via an **independent** grader (BERTScore/COMET-QE-grade); ref-chrF++ when gold exists.
3. **Fluency/authenticity** — naturalness from the independent LLM judge; rule-based construction/anachronism checks (in `scorer.py`).
4. **Register-era & elegance** — LLM judge (PoetMT Adequacy/Fluency/Elegance rubric or a Fùxì-style fine-tuned evaluator), **validated vs a philologist slice**. [TODO]

**Accept (A∧S gate)** = term-fidelity pass **and** adequacy ≥ floor **and** `S` ≥ threshold, no veto.

## Direction B — 文言文 → modern (adequacy-heavy, higher human agreement)

1. **Adequacy** — ref **sacreBLEU + chrF++** and BERTScore/COMET vs NiuTrans/WYWMT gold. Target: approach WYWMT human ceiling (~45 BLEU), clear the LLM band (~36–40). [gold refs TODO]
2. **Modern fluency** — modern-Chinese LM perplexity / acceptability.
3. **No classical leakage** — the style check in reverse: output must read **modern** (`S_of_output` LOW, no residual 虚词). Implemented as `reads_modern`.

## Corpus-generation gate (Model A → Model B)

Accept a generated pair only if it passes **every axis for its direction**. Guidance from the
distillation-quality literature:
- **Calibrate each threshold τ on a human-labeled dev slice** so the accept-rate matches the
  human "acceptable" rate. Track accept-rate: too high ⇒ lax gate / self-preference; too low ⇒ broken teacher.
- **Never let a model judge its own output.** Use a different-family judge + reference metrics.
- **Passing bar to trust Model A as a generator:** reference metrics at/above published
  single-model bars (BLEU/chrF++ in the WYWMT / C3bench range), **judge–human κ ≥ 0.7** on a
  held-out authenticity slice, and a stable per-axis accept-rate with no axis collapsing.
- **Project target (working):** one-shot scorer accept-rate ≥ 70–80%, ≥ 90% within the
  4-attempt regenerate loop, and ties/beats the frontier teacher on `S` at far lower cost.

## Running it

```bash
# offline, score pre-generated outputs ({"id","system","output"} per line): no keys
python3 evaluate_model.py --pred preds.jsonl --compare modelA teacher

# generate with local Model A (vLLM) and grade with an INDEPENDENT (different-family) judge:
export OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=EMPTY
python3 evaluate_model.py --provider openai --model wenyan-A --system modelA \
    --grader anthropic --report report.json
```

## Citations
TongGu (EMNLP 2024, arXiv 2407.03937) · WYWEB benchmark incl. WYWMT + XuCi (Findings ACL 2023,
arXiv 2305.14150) · WenyanGPT (IJCAI 2025, arXiv 2504.20609) · Xunzi/XunziALLM · SikuBERT/GujiBERT
(EvaHan 2022) · Fùxì hybrid rule+LLM eval, κ=0.764 (arXiv 2503.15837) · PoetMT 信达雅 LLM-judge
(EMNLP 2025, arXiv 2408.09945) · C3bench (arXiv 2405.17732) · AC-EVAL (arXiv 2403.06574) ·
NiuTrans Classical-Modern + Liu et al. TALLIP 2019 (10.1145/3325887) · Mir et al. TST eval
(NAACL 2019) · Ostheimer "Call for Standardization" (Findings ACL 2023, arXiv 2306.00539) ·
"Reliable Metrics?" (NAACL-SRW 2025, arXiv 2502.04718) · COMET (Rei, EMNLP 2020) · BLEURT
(Sellam, ACL 2020) · BERTScore (Zhang, ICLR 2020) · sacreBLEU (Post, WMT 2018) · chrF (Popović,
WMT 2015) · round-trip QE (arXiv 2004.13937) · self-preference bias (Panickssery, NeurIPS 2024,
arXiv 2404.13076) · distillation/synthetic-data quality (arXiv 2410.18588).
