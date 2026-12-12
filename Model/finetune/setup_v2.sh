#!/usr/bin/env bash
# Reinstall the Stage-2 training stack on a fresh (post-stop) RunPod container.
set -e
# PIN, don't -U. A fresh pod on 2026-08-12 pulled transformers 5.15.0 while the pod this code was
# tested on had 5.14.1; 5.15 dropped `warmup_ratio` from TrainingArguments and DPOConfig construction
# died instantly. "-U" means every new pod silently gets a different environment from the tested one,
# so the same script works on one machine and fails on the next for no visible reason.
pip install --break-system-packages "transformers==5.15.0" "trl==1.9.2" "peft==0.20.0" \
  datasets accelerate bitsandbytes einops
pip install --break-system-packages --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
python -c "import transformers,peft,trl,bitsandbytes,flash_attn as fa; print('IMPORTS_OK', transformers.__version__, fa.__version__)"
echo SETUP_DONE
