# autoresearch

This fork compares attention architectures using the local models in `custom_models/`.
Each run starts from fresh weights. The tokenizer, data packing, optimizer, number of
optimizer updates and validation split stay fixed. Lower validation bits per byte (BPB) is better.

## Run in the pretraining image

From the project root on a machine with an NVIDIA GPU, start a container with
a persistent cache. The image already contains the runtime dependencies.

```bash
mkdir -p "$HOME/.cache/autoresearch"
docker run --rm -it --gpus all --shm-size=2g \
  -u "$(id -u):$(id -g)" -e USER="$USER" -e HOME=/tmp \
  -e TRITON_CACHE_DIR=/tmp/.cache/autoresearch/triton \
  -v "$HOME/.cache/autoresearch:/tmp/.cache/autoresearch" \
  -v "$PWD:/work" -w /work \
  alecchen123/hnn:flame-pretrain-fla-v0.3.1 bash
```

Inside the container, prepare the data once and check the training loop.

```bash
python prepare.py
python train.py --model kda --smoke-test
python train.py --model kda
```

`prepare.py` uses the original autoresearch tokenizer: an 8,192-entry BPE saved as
`~/.cache/autoresearch/tokenizer/tokenizer.pkl` and `token_bytes.pt`. If those files
are missing, it trains the tokenizer on the training shards with `rustbpe`, which the
image does not include (`pip install rustbpe`). Alternatively, copy both files from
`results/kda-template/gpt_tokenizer/`.
For a quick check, `python prepare.py --num-shards 1` fetches one training shard
and the pinned validation shard. Run the default preparation before collecting results.

The smoke test runs one microbatch, one optimizer step and one validation batch.
A full run uses **1,000 optimizer updates** by default, with one microbatch of
64 x 4,096 tokens per update and 262,144,000 training tokens total. All updates
count from step 1. AdamW (betas 0.9/0.95, weight decay 0.1, gradient clipping 1.0)
uses one learning rate of 2e-3 for every parameter: a linear warmup over the first
5% of updates, constant, then a linear decay to 0 over the last 70%. Documents are
trained as separate sequences (varlen): the recurrent state and short-conv cache
do not carry over from one packed document to the next. Training time includes any
Triton compilation during updates and can vary by model.

Use `python train.py --model kda --steps 2000` to override the step count.
Use the same number of steps for every model in a comparison. Validation
runs separately after the last update.
Compare results from the same GPU, data cache and tokenizer. Establish a fresh
baseline when switching from the original GPT setup.

## Attention experiments

| `--model` | Attention implementation |
| --- | --- |
| `kda` (default) | [KimiDeltaAttention](custom_models/kda/kda.py) |
| `complex_delta_net` | [ComplexDeltaNet](custom_models/complex_delta_net/complex_delta_net.py) |
| `oscillatory_delta_net` | [OscillatoryDeltaNet](custom_models/oscillatory_delta_net/oscillatory_delta_net.py) |

Use `python train.py --model complex_delta_net` or
`python train.py --model oscillatory_delta_net` to switch baselines.
Edit the selected attention module and its local `ops/` as needed.
Keep the rest of the backbone and [training recipe](train.py) fixed for a comparison.
The defaults use 8 layers, width 512, 4 heads, 4,096 tokens per sequence,
64 sequences per microbatch and 262,144 tokens per AdamW step.

All three models enable output gating and use the same gate: KDA's low-rank
projection with sigmoid (`KDA_OUTPUT_GATE` in `train.py`), so the models differ
only in the recurrence. The ComplexDeltaNet and OscillatoryDeltaNet config
defaults (full-rank projection with SiLU) are overridden there. To reproduce the
ungated runs, set `"use_gate": False` in the selected model's options in `MODELS`.

[prepare.py](prepare.py) packs documents with one BOS each and supplies
next-token targets. The trainer computes cross-entropy directly from logits.
Validation counts the UTF-8 bytes of every target token and excludes special tokens.

See [program.md](program.md) for the automated experiment loop.

## Notable forks

- [miolini/autoresearch-macos](https://github.com/miolini/autoresearch-macos) (MacOS)
- [trevin-creator/autoresearch-mlx](https://github.com/trevin-creator/autoresearch-mlx) (MacOS)
- [jsegov/autoresearch-win-rtx](https://github.com/jsegov/autoresearch-win-rtx) (Windows)
- [andyluo7/autoresearch](https://github.com/andyluo7/autoresearch) (AMD)

## License

MIT
