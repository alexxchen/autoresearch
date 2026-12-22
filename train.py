"""Single-GPU attention experiments with the local custom_models backbones."""

import argparse
import math
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
from fla.models import GatedDeltaNetConfig, GatedDeltaNetForCausalLM, GLAConfig, GLAForCausalLM
from fla.modules import FusedCrossEntropyLoss

from custom_models import (
    ComplexDeltaNetConfig, ComplexDeltaNetForCausalLM,
    KDAConfig, KDAForCausalLM,
    OscillatoryDeltaNetConfig, OscillatoryDeltaNetForCausalLM,
)
from prepare import MAX_SEQ_LEN, TRAIN_STEPS, Tokenizer, evaluate_bpb, make_dataloader

# Keep the surrounding model and training recipe fixed across attention experiments.
DEPTH = 8
HIDDEN_SIZE = 512
HEAD_DIM = 128
TOTAL_BATCH_SIZE = 2**18  # tokens per optimizer step (original repo: 2**19)
DEVICE_BATCH_SIZE = 2**18 // MAX_SEQ_LEN  # rows per forward/backward: 262,144 tokens at any context length
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 0.1
WARMUP_FRAC = 0.05   # linear warmup over this fraction of the optimizer steps (original repo: 0)
WARMDOWN_FRAC = 0.7  # linear decay to FINAL_LR_FRAC over the last fraction of the optimizer steps (original repo: 0.5)
FINAL_LR_FRAC = 0.0  # LR at the end, as a fraction of LEARNING_RATE

# Same output gate as KDA (low-rank hidden -> head_v_dim -> value_dim with bias, sigmoid), so the
# backbones differ only in the recurrence. The ODN/CDN config defaults are full-rank SiLU.
KDA_OUTPUT_GATE = {"output_gate_type": "low_rank", "output_gate_activation": "sigmoid"}

MODELS = {
    "kda": (KDAConfig, KDAForCausalLM, {"head_dim": HEAD_DIM}),
    "complex_delta_net": (ComplexDeltaNetConfig, ComplexDeltaNetForCausalLM, KDA_OUTPUT_GATE),
    "oscillatory_delta_net": (OscillatoryDeltaNetConfig, OscillatoryDeltaNetForCausalLM, KDA_OUTPUT_GATE),
    # Reference baselines from fla, sized like KDA (4 heads, 128 x 128 state per head) with
    # their own output gates (full-rank SiLU for Gated DeltaNet, swish for GLA).
    "gated_deltanet": (GatedDeltaNetConfig, GatedDeltaNetForCausalLM, {"head_dim": HEAD_DIM, "expand_v": 1}),
    "gla": (GLAConfig, GLAForCausalLM, {"expand_k": 1, "expand_v": 1}),
}


def document_cu_seqlens(idx, bos_token_id):
    """Varlen boundaries for packed rows: every row start and every BOS starts a sequence.

    The loader packs several BOS-prefixed documents into each row (the last one may be
    cropped), so packing the batch as one (1, B*T) stream with these offsets keeps each
    document's recurrent state and short-conv cache from leaking into the next one.
    """
    B, T = idx.shape
    starts = idx == bos_token_id
    starts[:, 0] = True
    offsets = starts.flatten().nonzero().squeeze(1)
    return torch.cat([offsets, offsets.new_tensor([B * T])])


class CustomLM(nn.Module):
    """Adapt the local causal LMs to autoresearch's already shifted targets."""

    def __init__(self, name, vocab_size, bos_token_id):
        super().__init__()
        self.bos_token_id = bos_token_id
        config_cls, model_cls, attention_options = MODELS[name]
        config = config_cls(
            vocab_size=vocab_size,
            hidden_size=HIDDEN_SIZE,
            num_hidden_layers=DEPTH,
            num_heads=HIDDEN_SIZE // HEAD_DIM,
            max_position_embeddings=MAX_SEQ_LEN,
            use_cache=False,
            **attention_options,
        )
        self.lm = model_cls(config)
        self.train_loss = FusedCrossEntropyLoss(inplace_backward=True)
        self.token_loss = FusedCrossEntropyLoss(reduction="none")

    def forward(self, idx, targets, reduction="mean"):
        # Passing labels to ForCausalLM would shift them a second time.
        # Varlen: one packed stream, documents separated by cu_seqlens (training and eval).
        cu_seqlens = document_cu_seqlens(idx, self.bos_token_id)
        logits = self.lm(input_ids=idx.reshape(1, -1), cu_seqlens=cu_seqlens).logits
        criterion = self.token_loss if reduction == "none" else self.train_loss
        return criterion(logits.flatten(0, 1), targets.flatten())


def setup_optimizer(model):
    """AdamW with one LR. Norms, gates (A_log, dt_bias), spectra and other parameters the
    models mark with _no_weight_decay get no weight decay; every other parameter does."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            group = no_decay if p.ndim < 2 or getattr(p, "_no_weight_decay", False) else decay
            group.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=LEARNING_RATE, betas=(0.9, 0.95), fused=True,
    )


def learning_rate(step, num_steps):
    """Original repo schedule, one-based step: (optional linear warmup), constant, then linear decay to FINAL_LR_FRAC."""
    progress = (step - 1) / num_steps
    if progress < WARMUP_FRAC:
        return LEARNING_RATE * (step / max(1, round(WARMUP_FRAC * num_steps)))
    if progress < 1 - WARMDOWN_FRAC:
        return LEARNING_RATE
    cooldown = (1 - progress) / WARMDOWN_FRAC
    return LEARNING_RATE * (cooldown + (1 - cooldown) * FINAL_LR_FRAC)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="kda")
    run = parser.add_mutually_exclusive_group()
    run.add_argument("--steps", type=int, default=TRAIN_STEPS,
                     help="Number of optimizer updates (default: %(default)s).")
    run.add_argument("--smoke-test", action="store_true",
                     help="Run one microbatch, one optimizer update and one validation batch.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be a positive integer")
    num_steps = 1 if args.smoke_test else args.steps
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    start = time.perf_counter()
    tokenizer = Tokenizer.from_directory()
    model = CustomLM(args.model, tokenizer.get_vocab_size(), tokenizer.get_bos_token_id()).cuda()
    optimizer = setup_optimizer(model)
    num_params = sum(p.numel() for p in model.parameters())
    micro_tokens = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
    assert TOTAL_BATCH_SIZE % micro_tokens == 0
    accum_steps = 1 if args.smoke_test else TOTAL_BATCH_SIZE // micro_tokens
    print(f"Model: {args.model}, layers: {DEPTH}, parameters: {num_params:,}, "
          f"vocab: {tokenizer.get_vocab_size():,}, accumulation: {accum_steps}, "
          f"steps: {num_steps}, tokens: {num_steps * accum_steps * micro_tokens:,}", flush=True)

    loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
    x, y, epoch = next(loader)
    elapsed = 0.0
    for step in range(1, num_steps + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lr = learning_rate(step, num_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        train_loss = torch.zeros((), device="cuda")
        for _ in range(accum_steps):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y) / accum_steps
            loss.backward()
            train_loss += loss.detach()
            x, y, epoch = next(loader)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        loss_value = train_loss.item()
        if not math.isfinite(loss_value) or loss_value > 100:
            raise RuntimeError(f"Invalid training loss: {loss_value}")
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        elapsed += dt
        print(f"step {step:05d}/{num_steps} | loss: {loss_value:.6f} | lr: {lr:.2e} | "
              f"tok/sec: {micro_tokens * accum_steps / dt:,.0f} | epoch: {epoch} | "
              f"training: {elapsed:.1f}s", flush=True)

    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        val_bpb = evaluate_bpb(model, tokenizer, DEVICE_BATCH_SIZE,
                               max_batches=1 if args.smoke_test else None)
    if not math.isfinite(val_bpb):
        raise RuntimeError(f"Invalid validation BPB: {val_bpb}")
    if args.smoke_test:
        print(f"Smoke test passed (one validation batch, BPB {val_bpb:.6f})")
        return

    print("---")
    print(f"model:            {args.model}")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {elapsed:.1f}")
    print(f"total_seconds:    {time.perf_counter() - start:.1f}")
    print(f"peak_vram_mb:     {torch.cuda.max_memory_allocated() / 2**20:.1f}")
    print(f"total_tokens_M:   {step * TOTAL_BATCH_SIZE / 1e6:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {num_params / 1e6:.1f}")
    print(f"depth:            {DEPTH}")


if __name__ == "__main__":
    main()
