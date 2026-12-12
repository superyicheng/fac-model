# Model A — Capability Ledger

Living record of what document structures / genres / details Model A can translate into 文言,
whether it's been TESTED, and the rule used. Anything marked ✗ or untested is deferred to the
Model B design discussion (per user 2026-07-19).

Status: ✅ tested-can-do · ⚠️ generated-not-yet-tested · ❓ untested · ✗ tested-cannot · ⏳ rule pending

## GOVERNING PRINCIPLE (user 2026-07-19)
**The model must think TOTALLY in 文言 or in math.** Everything becomes 文言 EXCEPT a thin universal
notation layer kept verbatim: numbers, dates, equations (LaTeX), code syntax, machine identifiers, and
proper names/entities/citations. Serialize document structure as **Markdown** (frontier standard), 文言 in
the content slots. Code comments and structured-data string values → 文言 (intentional divergence from
frontier, which keeps them verbatim — chosen so the substrate is purely 文言+math).

## Locked rules (user rulings 2026-07-19)
- **Numbers / dates** → keep original Arabic form, verbatim (loanword notation).
- **Technical terms / entities** → verbatim (GPT-4, K2-18b, 特斯拉, CO₂).
- **Citations / titles / proper names** → used directly, never translated.
- **Emphasis** → translate into classical emphatic expression (诚/实/尤/固), do not drop.
- **Tables** → keep the table scaffold; translate cell *contents* by normal 文言 rules; numbers verbatim.
- **Code** → preserve the block verbatim (must stay runnable); 文言 frames it (其码曰：…). Never rewrite code into 文言.
- **General structural principle** (generalized from the table ruling) → preserve structural scaffolds; translate the textual content within by the standard rules.

## Locked rules — structure (user rulings 2026-07-19, round 2)
- **Lists** → KEEP the list scaffold (bullets/numbers); translate each item's text by normal rules.
- **Code comments** → TRANSLATE to 文言 (code syntax itself stays verbatim & runnable).
- **Structured data (JSON/YAML/CSV)** → case-by-case: natural-language string VALUES translated;
  machine identifiers/enums/keys kept verbatim; numbers verbatim.
- **Emoji / emoticons** → default: render meaning in 文言 if semantic, else drop (following emphasis ruling). [revisit if flagged]

## Resolved boundary rules (2026-07-20, decided from wave-1's 212 flags)
- **Units of measurement** → NOTATION layer: keep the standard unit word/symbol (小时, 摄氏度, 米, kW, nm,
  光年) as a technical term; numbers stay Arabic; NEVER force archaic 时/分/里 (collides with 时辰=2h).
- **Scale words / large numbers** → Arabic digits + Chinese myriad 万/亿: 4.2 million→420万, 12 billion→120亿,
  US$25.5bn→255亿美元. Keep the myriad word; digits Arabic; don't expand to full digits, don't keep English million/billion.
- **Modern terms w/o classical word** → foreign-origin terms VERBATIM (token, API, GPU, cache, CVE…);
  established Chinese term where that's the norm (胰岛素, 疫苗, 智能手机, 缓存, 接口). Both = technical layer;
  do NOT coin archaic renderings.
- **Quotations / blockquotes of actual words** → TRANSLATE to 文言 (content must be recoverable);
  attribution names kept verbatim. NB: a TITLE/NAME is an identifier (verbatim); a QUOTED PASSAGE is content (translate).
- Minor defaults: non-listed markdown structures (blockquote/task-list/frontmatter/links) → keep scaffold + translate content ·
  weekdays 周一/Mon → keep modern (no classical 7-day week; known gap) · `%` → keep symbol verbatim ·
  LaTeX `\text{}` labels → translate label text to 文言, keep math symbols verbatim ·
  titles with an established translation → keep the ORIGINAL verbatim (don't swap to 《巴黎协定》/星夜) ·
  established acronyms (GDP/CPI/MRI) → verbatim · dates → Arabic (2024年3月).

## How frontier data pipelines treat these (research 2026-07-19) → our choices
**The universal convention is MARKDOWN.** FineWeb/RefinedWeb/The Pile preserve document structure by
converting HTML/PDF → Markdown (tables as md tables, lists as md bullets, headings as md headings, code
as fenced blocks); math is normalized to **LaTeX** (Nemotron-CC-Math); PDF→md via layout-aware parsers
(MinerU, Marker, LlamaParse) preserving reading order + cell structure. Raw text extraction "garbles
tables/paragraphs." → **DECISION: serialize all scaffolds as Markdown, 文言 in the content slots, math=LaTeX.**
This VALIDATES the "keep the scaffold" rulings (tables, lists).

**Where OUR rules diverge from frontier practice (intentional, for the 文言-substrate thesis):**
- **Code comments** — The Stack KEEPS comments verbatim in their original language (40+ langs), filters by
  comment/code ratio (1–80%). We chose to TRANSLATE comments to 文言. Divergent; consistent with 文言-everywhere
  but reduces code-understanding fidelity. [user to confirm keep vs align]
- **Structured data** — frontier keeps JSON/config verbatim as code/text. We chose case-by-case translate-values. [confirm]
- **Emphasis** — markdown pipelines preserve `**bold**` markup; we translate to classical (诚/实/尤). Minor, 文言-native.
- **Images** — interleaved datasets (OBELICS, MMC4) keep images IN PLACE as native placeholders/embeddings among
  text (1–6/doc), NOT captioned-to-text. Confirms the multimodal fork: native > caption (see Model B notes).
- Dedup/quality: frontier uses MinHash/LSH (Jaccard 0.85 code) + ratio filters — our gate stack mirrors this.

## Content capability (by domain × register)
- ✅ Modern Chinese → 文言, sentence & short paragraph, 16 domains (AI, physics, biology, medicine, engineering, econ, finance, environment, daily life, …). GENERALIZES to novel content (eval 2026-07-19: o3, quantum entanglement, IPCC, Tesla — all unseen).
- ✅ English → 文言, sentence (eval: JWST/K2-18b, Bitcoin). Kept terms + numbers verbatim.
- ✅ Terms + numbers preserved verbatim inside 文言 output.
- ⚠️ 明清 / 秦汉 / 先秦 / 魏晋 registers — in training data, not separately eval'd.
- ✗ Colloquial modern verbs sometimes left un-classicized (eval: "赶论文" stayed colloquial). Minor; more seed should help.

## Structure capability — ✅ CONFIRMED on retrained Model A v2 (eval 2026-07-20)
Trained on 763 gated document pairs (5 waves, 86–92% gate pass). Model A **v2** (`out_stage2_v2`) VERIFIED
on held-out documents (`finetune/eval_doc_compare.py`): v1 (sentence-seed only) either echoes the instruction
or FLATTENS docs and drops code/tables; **v2 preserves the markdown scaffold and renders content in 文言**.
- ✅ CONFIRMED by eval: headings · lists · **tables** (scaffold + translated cells) · **fenced code** (verbatim +
  comments→文言) · **equations/LaTeX** (verbatim) · emphasis (→classical) · scale words (亿) · units (verbatim).
- ⚠️ trained + gated, high-confidence but not individually eval-spot-checked: JSON · YAML · blockquotes (quote→文言) ·
  task-lists · frontmatter · dialogue/speaker-labels · citations · links.
- Gate = `gate_seed_doc.py` (strips verbatim spans → prose density ceiling 1.0, skip when prose <40; scaffold-preservation;
  rules; term fidelity). Corpus: `wenyan_quality/seed_local/doc_corpus_all.jsonl` (763 pairs).

## Genre capability — ✅ TRAINED (v2), 17 genres × 24 fields (domain-rotated over 5 waves)
研究报告 · 学术论文 · 新闻报道 · 法律合同 · 技术手册 · 产品说明书 · 电子邮件 · 会议纪要 · FAQ · 访谈对话 ·
公告通知 · 书信 · 日记随笔 · 语音转录文本 · 图像描述 · 图表数据说明 · 模拟实验报告. Spread across 24 fields (AI, 医学,
农业, 教育, 材料, 工程, 经济, 语言学, 天文 …). (语音转录/图像描述/图表数据 double as future multimodal front-end outputs — see Model B notes.)

## Model B architecture (decided 2026-07-19, extended 2026-07-20)
- **Images AND video kept IN PLACE the frontier native way** — interleaved embeddings from native encoders, NOT captioned-to-text.
  Video = a temporal sequence of frame embeddings + audio-track embeddings, interleaved in time/reading order (Gemini/GPT-4o style).
- **Audio / voicemail** → native audio-encoder embeddings; **simulation results** → numeric/structured encoder or a 文言 report via Model A.
- Model A stays text→文言; ASR/caption→文言 (via Model A) remains a cheap LOSSY fallback only, not the primary path.
- Requirement (user 2026-07-20): images and video MUST be teachable to Model B this native way, not only via text.
