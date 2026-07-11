# Model A — 文言文 translator: full training pipeline

Model A takes modern Chinese **or** English → authentic, register-tagged 文言文
(and back — bidirectional). It's also the cheap self-hosted **corpus generator** for
Model B. Base **Qwen3-32B**, 16-bit LoRA, 2× H100 (the pod you deployed).

```
NiuTrans 972k ──► build_niutrans.py ──┐
NiuTrans subset ─► synth_english.py ──┤  (EN pivot)
frontier seed (gated) ────────────────┤──► prepare_data.py ──► data/train.jsonl
  (wenyan_quality)                     ┘   (scorer-gated, register-tagged, bidir)
                                                     │
                          axolotl (2×H100 FSDP LoRA) ▼  ──► LoRA ──► merge ──► vLLM serve
                                                                                   │
                                        wenyan_quality --provider openai (local) ◄─┘
```

## One command (on the pod, from `finetune/`)

Upload this repo to the pod (git or Jupyter upload), open a terminal, then:

```bash
bash setup_pod.sh                 # full run: install → data (ZH+EN) → train → merge
```
Variants:
```bash
PILOT=1 bash setup_pod.sh         # cheap validation: 80k pairs (set num_epochs:1 in yaml)
SKIP_EN=1 bash setup_pod.sh       # Chinese-only (no API key needed)
EN_MAX=60000 bash setup_pod.sh    # size the English pivot subset
```

**Do a `PILOT=1` run first** (~$5–10), eyeball the loss and a few sample translations,
then launch the full run. Measure tokens/sec in the first ~200 steps to sanity-check cost.

## What each piece does

| File | Role |
|---|---|
| `build_niutrans.py` | clone → parse NiuTrans/Classical-Modern into `niutrans.jsonl`; **auto-detects which column is classical** (via scorer) and tags register by source work |
| `synth_english.py` | pivot a NiuTrans subset ZH→EN (Claude by default) → `english.jsonl`; gives EN→文言文 pairs. Resume-safe. Keys from `../wenyan_quality/.env` |
| `prepare_data.py` | merge all sources → Alpaca `train.jsonl`; **drops any pair whose classical side scores < 0.55** (scorer gate), adds register tags, emits bidirectional pairs |
| `axolotl_qwen3_32b_lora.yaml` | Qwen3-32B, 16-bit LoRA r=64, FSDP across 2 GPUs |
| `setup_pod.sh` | orchestrates all of the above end-to-end |
| `serve.sh` | vLLM-serve the merged model as a local OpenAI endpoint (tensor-parallel 2) |

## Data recipe (what goes in)

- **Chinese→文言文:** NiuTrans 972k (natural, the majority) — the spine.
- **English→文言文:** `synth_english.py` pivot subset (default 60k) — Model A's differentiator. Keep it a minority (~30–40%) so Chinese quality is unaffected (shared 文言文 output = positive transfer; the curse of multilinguality is a small-model problem, not a 32B one).
- **Gated seed:** frontier-teacher pairs (Claude / optionally TongGu) that passed `scorer.py` — covers modern terms, math passthrough, abstract content NiuTrans lacks.
- **Register:** mixed, tagged in the instruction (先秦/秦汉/魏晋/唐宋古文/明清). Inference-time steerable.
- **Math:** symbolic expressions are protected spans (pass through untouched); 文言文 carries the reasoning. Convention: plain ASCII / light LaTeX (`x^2`, `sqrt`, `sum`).

## After training — serve + generate

```bash
bash serve.sh                                    # serves ./out_qwen3_32b_lora/merged on :8000
# in another shell:
export OPENAI_API_KEY=EMPTY OPENAI_BASE_URL=http://localhost:8000/v1
python3 ../wenyan_quality/run_translation.py --provider openai --model wenyan-A \
    --input book.txt --out corpus/                # cheap, gated bulk generation for Model B
```

## Scaling later

Re-fine-tune a bigger base by changing one line (`base_model`) — your durable asset is
the data + scorer + configs, not the weights. Stay in the **Qwen3 family** (8B/14B/32B/
235B-MoE) to keep the tokenizer identical, which also preserves the shared A/B-tokenizer
plan. Optional **Stage 0**: a light continued-pretrain on Daizhige (殆知阁) before SFT
(what TongGu/Xunzi/WenyanGPT did) — probably marginal given Qwen3's strong classical base;
A/B it if you want.

## Notes / things to verify on first run

- **NiuTrans layout** varies; `build_niutrans.py` is defensive but check its pair count is
  sane (should be ~hundreds of thousands). If it finds 0, inspect the repo and adjust file discovery.
- **Axolotl FSDP keys** drifted across versions; if your version errors, switch to
  `deepspeed: deepspeed_configs/zero3_bf16.json` or set `fsdp_version: 2`.
- **Qwen3-32B** here is the instruct release; swap `base_model` to `Qwen/Qwen3-32B-Base` for pure SFT.
