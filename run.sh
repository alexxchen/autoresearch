#!/bin/bash
# Entry point: runs in the pretraining image, from the host. Takes no training arguments.
#
#   ./run.sh           full ODN training run (1,000 updates); all output goes to run.log
#   ./run.sh check     parameter budget, causality, document isolation (~1 min)
#   ./run.sh prepare   download data and build the tokenizer (once; needs network)
#
# The repo is mounted read-only; data, tokenizer and Triton/Inductor caches persist in ~/.cache/autoresearch.
# Training and checks run without network. env: GPUS (docker --gpus value, default all; e.g. GPUS=device=1).
set -euo pipefail
cd "$(dirname "$0")"

IMAGE=alecchen123/hnn:flame-pretrain-fla-v0.3.1
CACHE="$HOME/.cache/autoresearch"
mkdir -p "$CACHE"

docker_run() {
  docker run --rm "$@" --gpus "${GPUS:-all}" --shm-size=2g \
    -u "$(id -u):$(id -g)" -e USER="$USER" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
    -e TRITON_CACHE_DIR=/tmp/.cache/autoresearch/triton \
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/.cache/autoresearch/inductor \
    -v "$CACHE:/tmp/.cache/autoresearch" \
    -v "$PWD:/work:ro" -w /work \
    "$IMAGE" "${cmd[@]}"
}

case "$#:${1:-}" in
  0:)
    cmd=(python -u train.py --model oscillatory_delta_net)
    echo "training ODN; output in run.log" >&2
    status=0
    docker_run --network none > run.log 2>&1 || status=$?
    echo "finished with exit code $status; see run.log" >&2
    exit "$status"
    ;;
  1:check)
    cmd=(python -u check_model.py)
    docker_run --network none
    ;;
  1:prepare)
    cmd=(python -u prepare.py)
    docker_run
    ;;
  *)
    echo "usage: ./run.sh | ./run.sh check | ./run.sh prepare" >&2
    exit 2
    ;;
esac
