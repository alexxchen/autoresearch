#################### BASE BUILD IMAGE ####################
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel AS hnn

RUN chmod 1777 /tmp && \
    apt-get update && \
    apt-get install -y git jq

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install wandb==0.20.1 pandas==2.3.0 matplotlib==3.10.3 transformers[torch]==4.55.0 datasets==3.6.0

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install flash-linear-attention==0.3.1

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.2/causal_conv1d-1.5.2+cu12torch2.7cxx11abiFALSE-cp311-cp311-linux_x86_64.whl

# For extracting the config
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install tyro

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install git+https://github.com/fla-org/flame.git@24b2980

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install git+https://github.com/pytorch/torchtitan.git@0b44d4c

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install git+https://github.com/EleutherAI/lm-evaluation-harness.git@v0.4.9.1

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install lm_eval["ruler, longbench"]
    
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install https://github.com/state-spaces/mamba/releases/download/v2.3.0/mamba_ssm-2.3.0+cu12torch2.7cxx11abiFALSE-cp311-cp311-linux_x86_64.whl --no-deps

ARG MAD_LAB_REF=0f49a452b84ca0d13f8eb9c1ffa649032376fb1b
RUN git clone https://github.com/athms/mad-lab.git /opt/mad-lab && \
    cd /opt/mad-lab && \
    git checkout "${MAD_LAB_REF}"

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install -r /opt/mad-lab/requirements.txt \
        pytorch_lightning==2.5.2 \
        torchmetrics==1.7.4 \
        opt_einsum==3.4.0

ENV MAD_LAB_DIR=/opt/mad-lab

ARG ZOOLOGY_REF=1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb
RUN git clone https://github.com/HazyResearch/zoology.git /opt/zoology && \
    cd /opt/zoology && \
    git checkout "${ZOOLOGY_REF}"

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install -e "/opt/zoology[extra,analysis]"

# The public Selective RoPE package targets Python >=3.12 and a newer FLA
# checkout. Its Gated DeltaNet/rotary implementation is nevertheless compatible
# with the Python 3.11 + FLA 0.3.1 stack used by this image. Install only the
# package itself so pip does not replace the pinned CUDA/FLA stack.
ARG SELECTIVE_ROPE_REF=d12e82503de1b5062870bd52ded9b4f364ce0ad3
RUN git clone https://github.com/timurcarstensen/selective-rope.git /opt/selective-rope && \
    cd /opt/selective-rope && \
    git checkout "${SELECTIVE_ROPE_REF}"

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install \
        --no-deps \
        --ignore-requires-python \
        /opt/selective-rope

# singularity pull --force "$SCRATCH_ROOT/images/hnn-flame-pretrain-fla-v0.3.1.sif" docker://alecchen123/hnn:flame-pretrain-fla-v0.3.1
