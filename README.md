# autoresearch

This fork studies the OscillatoryDeltaNet (ODN) attention in `custom_models/`.
Each run starts from fresh weights. The tokenizer, data packing, optimizer, number of
optimizer updates and validation split stay fixed. Lower validation bits per byte (BPB) is better.

## Run in the pretraining image

[run.sh](run.sh) is the entry point. From the project root on a machine with an
NVIDIA GPU, it runs `prepare.py` or `train.py` in the pretraining image, which
already contains the runtime dependencies. The repo is mounted read-only; data,
tokenizer and compile caches persist in `~/.cache/autoresearch`.

```bash
./run.sh prepare          # once: download data, build the tokenizer
./run.sh check            # parameter budget, causality, document isolation
./run.sh --smoke-test     # check the training loop
./run.sh > run.log 2>&1   # full run (ODN, 1,000 updates)
```

Arguments after `./run.sh` go to `train.py`. Set `GPUS=device=1` to pick a GPU.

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

Use `./run.sh --steps 2000` to override the step count.
Use the same number of steps for every run in a comparison. Validation
runs separately after the last update.
Compare results from the same GPU, data cache and tokenizer. Establish a fresh
baseline when switching from the original GPT setup.

## Attention experiments

| `--model` | Attention implementation |
| --- | --- |
| `oscillatory_delta_net` (default) | [OscillatoryDeltaNet](custom_models/oscillatory_delta_net/oscillatory_delta_net.py) |

Only the attention may change: `oscillatory_delta_net.py`, `transport.py`,
`frequency_initialization.py` and `ops/` in `custom_models/oscillatory_delta_net/`.
The rest of the backbone, the [training recipe](train.py), data and evaluation stay
fixed. `./check_scope.sh` checks this against the baseline commit, and `./run.sh check`
checks the parameter budget (at most 5% above the baseline), causality and document
isolation on the real model (see [program.md](program.md)).
The defaults use 8 layers, width 512, 4 heads, 4,096 tokens per sequence,
64 sequences per microbatch and 262,144 tokens per AdamW step.

ODN enables output gating with KDA's low-rank projection and sigmoid
(`KDA_OUTPUT_GATE` in `train.py`). The ODN config default (full-rank projection
with SiLU) is overridden there. To reproduce the ungated runs, set
`"use_gate": False` in ODN's options in `MODELS`.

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
