#!/usr/bin/env bash
# Fine-tune SmolVLA on the 25Hz 31D Lebai LM3 dataset (no privileged object position).
#
# Examples:
#   # Default full run (20k steps, batch_size=16, bf16):
#   bash scripts/smolvla/train_smolvla_25hz.sh
#
#   # Quick smoke test:
#   bash scripts/smolvla/train_smolvla_25hz.sh \
#     --steps=50 --save_freq=50 --log_freq=10 \
#     --output_dir=outputs/train/smolvla_smoke50 \
#     --job_name=smolvla_smoke50 --trackio.enable=false
#
#   # Custom steps / output dir (any lerobot-train CLI overrides are forwarded):
#   bash scripts/smolvla/train_smolvla_25hz.sh \
#     --steps=10000 --save_freq=2500 \
#     --output_dir=outputs/train/smolvla_lebai_25hz_31d_10k

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PY="${SMOLVLA_PYTHON:-$ROOT/.conda/smolvla_lebai/bin/python}"
if [[ ! -x "$PY" ]]; then
  echo "[ERROR] SmolVLA Python not found: $PY" >&2
  exit 1
fi

export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
if [[ -d "$HF_HOME/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct" ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

# Verify CUDA is available before starting
"$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' || {
  echo "[ERROR] CUDA is not available in $PY" >&2
  exit 1
}

# Prepare adapted smolvla_base config if not already present
"$PY" scripts/smolvla/prepare_smolvla_base.py

# Determine log path from --output_dir override (if given) or default YAML value
OUT_DIR="outputs/train/smolvla_lebai_25hz_31d"
for arg in "$@"; do
  case "$arg" in
    --output_dir=*) OUT_DIR="${arg#--output_dir=}" ;;
  esac
done
mkdir -p "$(dirname "$OUT_DIR")"
LOG_FILE="${OUT_DIR}.log"

echo "[INFO] Python:   $PY"
echo "[INFO] Output:   $OUT_DIR"
echo "[INFO] Log file: $LOG_FILE"
echo "[INFO] HF_HOME:  $HF_HOME (offline=${HF_HUB_OFFLINE:-0})"

"$PY" -m lerobot.scripts.lerobot_train \
  --config_path=scripts/smolvla/train_smolvla_25hz.yaml \
  "$@" \
  2>&1 | tee "$LOG_FILE"
