#!/usr/bin/env bash
# Serve the merged Model A as a local OpenAI-compatible endpoint (2x H100 tensor-parallel).
# Then generate 文言文 for free from wenyan_quality with --provider openai.
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${1:-./out_qwen3_32b_lora/merged}"
python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name wenyan-A \
  --tensor-parallel-size 2 \
  --max-model-len 4096 \
  --port 8000

# In another shell, point wenyan_quality at it:
#   export OPENAI_API_KEY=EMPTY
#   export OPENAI_BASE_URL=http://localhost:8000/v1
#   python3 ../wenyan_quality/run_translation.py --provider openai --model wenyan-A \
#       --input book.txt --out corpus/
