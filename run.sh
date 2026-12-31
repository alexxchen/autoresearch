#!/bin/bash
# Entry point: run prepare.py or train.py in the pretraining image, from the host.
#
#   ./run.sh prepare [ARGS]   python prepare.py [ARGS]: download data and build the tokenizer (once; needs network)
#   ./run.sh check            python check_model.py: parameter budget, causality, document isolation (~1 min)
#   ./run.sh [ARGS]           python train.py [ARGS]: e.g. ./run.sh --smoke-test, ./run.sh --steps 2000
#
# The repo is mounted read-only; data, tokenizer and Triton/Inductor caches persist in ~/.cache/autoresearch.
# Training runs without network. env: GPUS (docker --gpus value, default all; e.g. GPUS=device=1), IMAGE.
set -euo pipefail
cd "$(dirname "$0")"

IMAGE="${IMAGE:-alecchen123/hnn:flame-pretrain-fla-v0.3.1}"
CACHE="$HOME/.cache/autoresearch"
mkdir -p "$CACHE"

if [ "${1:-}" = prepare ]; then
  shift
  cmd=(python -u prepare.py "$@"); net=()
elif [ "${1:-}" = check ]; then
  shift
  cmd=(python -u check_model.py "$@"); net=(--network none)
else
  cmd=(python -u train.py "$@"); net=(--network none)
fi

exec docker run --rm "${net[@]}" --gpus "${GPUS:-all}" --shm-size=2g \
  -u "$(id -u):$(id -g)" -e USER="$USER" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -e TRITON_CACHE_DIR=/tmp/.cache/autoresearch/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/.cache/autoresearch/inductor \
  -v "$CACHE:/tmp/.cache/autoresearch" \
  -v "$PWD:/work:ro" -w /work \
  "$IMAGE" "${cmd[@]}"
