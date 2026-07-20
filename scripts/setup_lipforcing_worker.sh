#!/usr/bin/env bash
set -euo pipefail

# 在 Ubuntu 24.04 + CUDA 12.8 + 48GB GPU 上执行。
ROOT="${LIPFORCING_DIR:-/opt/LipForcing}"
APP_ROOT="${HUMEN_DIR:-/opt/humen}"
REVISION="${LIPFORCING_REVISION:-fc864771eb347ca3ccaaef9c0b583ff6ccc9f184}"

if [[ ! -d "$ROOT/.git" ]]; then
  git clone --depth 1 https://github.com/cvlab-kaist/LipForcing.git "$ROOT"
fi
git -C "$ROOT" fetch --depth 1 origin "$REVISION"
git -C "$ROOT" checkout --detach "$REVISION"

python3.12 -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/python" -m pip install --upgrade pip
"$ROOT/.venv/bin/python" -m pip install -e "$ROOT"
"$ROOT/.venv/bin/python" -m pip install \
  -r "$APP_ROOT/scripts/lipforcing_worker_requirements.txt" \
  huggingface_hub
"$ROOT/.venv/bin/python" -m pip uninstall -y onnxruntime
"$ROOT/.venv/bin/python" -m pip install onnxruntime-gpu

HF="$ROOT/.venv/bin/hf"
mkdir -p "$ROOT/weights/Wan2.1-T2V-14B"

"$HF" download JinhyukJang/lipforcing lipforcing_14b.pth \
  --local-dir "$ROOT/weights"
"$HF" download Wan-AI/Wan2.1-T2V-14B \
  Wan2.1_VAE.pth models_t5_umt5-xxl-enc-bf16.pth \
  google/umt5-xxl/special_tokens_map.json \
  google/umt5-xxl/spiece.model \
  google/umt5-xxl/tokenizer.json \
  google/umt5-xxl/tokenizer_config.json \
  --local-dir "$ROOT/weights/Wan2.1-T2V-14B"
"$HF" download facebook/wav2vec2-base-960h \
  --local-dir "$ROOT/weights/wav2vec2-base-960h"

curl -L https://raw.githubusercontent.com/madebyollin/taehv/main/taew2_1.pth \
  -o "$ROOT/weights/taew2_1.pth"
curl -L https://raw.githubusercontent.com/bytedance/LatentSync/main/latentsync/utils/mask.png \
  -o "$ROOT/weights/mask.png"

export LIPFORCING_DIR="$ROOT"
export LIPFORCING_TEXT_ENCODER="$ROOT/weights/Wan2.1-T2V-14B/models_t5_umt5-xxl-enc-bf16.pth"
export LIPFORCING_TEXT_EMBEDS="$ROOT/weights/text_emb.pt"
"$ROOT/.venv/bin/python" "$APP_ROOT/scripts/precompute_lipforcing_text.py"

cat <<EOF
LipForcing Worker is ready.

Start with one process:
  LIPFORCING_DIR=$ROOT \\
  LIPFORCING_REVISION=$REVISION \\
  LIPFORCING_PYTHON=$ROOT/.venv/bin/python \\
  LIPFORCING_TEXT_EMBEDS=$ROOT/weights/text_emb.pt \\
  $ROOT/.venv/bin/uvicorn scripts.lipforcing_worker:app \\
    --app-dir $APP_ROOT --host 0.0.0.0 --port 8400 --workers 1
EOF
