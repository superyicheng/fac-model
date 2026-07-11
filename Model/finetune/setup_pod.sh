#!/usr/bin/env bash
# One-command Model A training pipeline. Run ON THE RUNPOD POD, from finetune/.
#   bash setup_pod.sh                 # full run (ZH + English)
#   SKIP_EN=1 bash setup_pod.sh       # Chinese-only (skip English pivot / no API key)
#   PILOT=1 bash setup_pod.sh         # cheap validation: 80k pairs, 1 epoch
#   EN_MAX=60000 bash setup_pod.sh    # size the English pivot subset
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1/6 install =="
pip install -q "axolotl[flash-attn,deepspeed]" vllm jieba sentence-transformers anthropic openai

echo "== 2/6 NiuTrans spine (972k pairs) =="
[ -d Classical-Modern ] || git clone --depth 1 https://github.com/NiuTrans/Classical-Modern
NIU_MAX=$([ "${PILOT:-0}" = "1" ] && echo "--max 80000" || echo "")
python3 build_niutrans.py --repo Classical-Modern --out niutrans.jsonl $NIU_MAX

EXTRA=""
echo "== 3/6 English pivot subset =="
if [ "${SKIP_EN:-0}" = "1" ]; then
  echo "  SKIP_EN=1 → Chinese-only"
else
  python3 synth_english.py --niutrans niutrans.jsonl --max "${EN_MAX:-60000}" \
    --provider "${EN_PROVIDER:-anthropic}" --out english.jsonl \
    && EXTRA="$EXTRA --jsonl english.jsonl" \
    || echo "  English synth failed (missing key?) → continuing ZH-only"
fi

echo "== 4/6 gated seed pairs (frontier teacher, if present) =="
[ -f ../wenyan_quality/out_claude/corpus.jsonl ] && EXTRA="$EXTRA --jsonl ../wenyan_quality/out_claude/corpus.jsonl"

echo "== 5/6 build SFT dataset (scorer-gated, register-tagged, bidirectional) =="
PREP_MAX=$([ "${PILOT:-0}" = "1" ] && echo "--max 80000" || echo "")
python3 prepare_data.py --jsonl niutrans.jsonl $EXTRA \
  --default-register 唐宋古文 --min-s 0.55 --bidirectional --val-frac 0 $PREP_MAX --out data

echo "== 6/6 train (2x H100 FSDP, 16-bit LoRA on Qwen3-32B) =="
if [ "${PILOT:-0}" = "1" ]; then
  echo "  PILOT: edit num_epochs→1 in the yaml for the cheap validation run, then:"
fi
accelerate launch --num_processes 2 -m axolotl.cli.train axolotl_qwen3_32b_lora.yaml

echo "== merge LoRA → fp16 =="
python3 -m axolotl.cli.merge_lora axolotl_qwen3_32b_lora.yaml --lora_model_dir=./out_qwen3_32b_lora

echo "DONE. Merged model in ./out_qwen3_32b_lora/merged"
echo "Serve it:  bash serve.sh"
