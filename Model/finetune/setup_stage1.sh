#!/usr/bin/env bash
# ============================================================================
# MODEL A — STAGE 1 (canon only): one command, pod-ready.
# Goal of this stage, and the ONLY goal: teach Model A to SPEAK 文言文.
#   Data = 957,864 pairs of GENUINE 文言 (论语/孟子/庄子/左传/史记/汉书/…). Zero synthetic.
#
#   bash setup_stage1.sh smoke     # ~30-40 min total: install + data + 50 steps. DO THIS FIRST.
#   bash setup_stage1.sh full      # the real run (~5-10 h on 2xH100)
#   bash setup_stage1.sh merge     # merge LoRA -> this checkpoint is ALSO the frozen arbiter
#
# Nothing needs uploading but this repo — the data rebuilds here (~10 min, reproducible),
# which is faster than pushing 531MB.
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-smoke}"
# auto-detect GPU count: 1 GPU -> QLoRA (no FSDP);  2+ -> 16-bit LoRA + FSDP
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
if [ "${NGPU:-1}" -ge 2 ]; then CFG=axolotl_stage1_canon.yaml; else CFG=axolotl_stage1_canon_1gpu.yaml; fi
CFG="${CFG_OVERRIDE:-$CFG}"

hr() { printf '\n\033[1m== %s ==\033[0m\n' "$1"; }

hr "0/4  environment"
echo "  config: will pick 1-GPU QLoRA or 2-GPU FSDP automatically"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "!! no GPU visible"; exit 1; }
python3 -c "import torch;print(f'  torch {torch.__version__}  cuda={torch.cuda.is_available()}  gpus={torch.cuda.device_count()}')"

hr "1/4  install"
pip install -q "axolotl[flash-attn,deepspeed]" vllm sentence-transformers anthropic openai pyyaml
python3 -c "import axolotl, importlib.metadata as m; print('  axolotl', m.version('axolotl'))" || true

hr "2/4  build the canon (real 文言 — no gate; it IS the standard)"
if [ ! -f data_full/train.jsonl ]; then
  [ -d Classical-Modern ] || git clone --depth 1 -q https://github.com/NiuTrans/Classical-Modern
  python3 build_niutrans.py --repo Classical-Modern --out niutrans.jsonl      # expect 972,467 pairs
  python3 prepare_data.py --jsonl niutrans.jsonl --default-register 唐宋古文 \
      --gate veto --bidirectional --val-frac 0.02 --out data_full             # expect 1,877,414 records
else
  echo "  data_full/ already present — skipping rebuild"
fi
N=$(wc -l < data_full/train.jsonl)
echo "  train records: $N"
[ "$N" -gt 1500000 ] || { echo "!! canon build looks wrong (expected ~1.88M). Stop."; exit 1; }

TRAIN() {  # $1 = extra args
  accelerate launch --num_processes "${NGPU:-1}" -m axolotl.cli.train "$CFG" $1
}

case "$MODE" in
  smoke)
    hr "3/4  SMOKE: 50 steps — proving the FSDP config actually runs at 32B"
    # The axolotl FSDP keys drift across versions. If they error, fall back to deepspeed zero3
    # rather than burning pod hours debugging.
    if ! TRAIN "--max_steps 50 --output_dir ./smoke --saves_per_epoch 0"; then
      echo
      echo "!! FSDP path failed — retrying with deepspeed zero3 (the documented fallback)"
      TRAIN "--max_steps 50 --output_dir ./smoke --saves_per_epoch 0 \
             --deepspeed deepspeed_configs/zero3_bf16.json"
    fi
    hr "4/4  smoke result"
    echo "  If loss decreased and you saw tokens/sec, the config is good."
    echo "  Measure tokens/sec above -> multiply for a real cost estimate, then:"
    echo "      bash setup_stage1.sh full"
    ;;
  full)
    hr "3/4  FULL RUN — 3 epochs, ~12,568 steps"
    TRAIN ""
    hr "4/4  done"
    echo "  Now:  bash setup_stage1.sh merge"
    ;;
  merge)
    hr "3/4  merge LoRA -> fp16"
    python3 -m axolotl.cli.merge_lora "$CFG" --lora_model_dir=./out_stage1_canon
    hr "4/4  this checkpoint has TWO jobs"
    echo "  1. Model A's foundation — it now speaks 文言, learned from the real thing."
    echo "  2. FROZEN, it is the ARBITER: it has seen only genuine 文言 and not one generated"
    echo "     token, so it can judge what neither Claude nor the final Model A can judge about"
    echo "     themselves. Calibrate it on the canon (its NLL p90 IS the gate):"
    echo "         python3 ../wenyan_quality/arbiter.py --model ./out_stage1_canon/merged"
    echo "  Evaluate against the canon (the only test that counts):"
    echo "         bash serve.sh ./out_stage1_canon/merged"
    echo "         python3 ../wenyan_quality/eval_canon.py --provider openai --model wenyan-A"
    ;;
  *) echo "usage: bash setup_stage1.sh [smoke|full|merge]"; exit 2;;
esac
