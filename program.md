# autoresearch

This is an experiment to have the LLM do its own research.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar5`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag> LLM-task`. Branch from `LLM-task`, which holds ODN, `run.sh` and the checks; `master` is the unrelated upstream code.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data prep, tokenizer, dataloader, evaluation. Do not modify.
   - `train.py` — fixed training recipe and model selection. Do not modify.
   - The baseline is `oscillatory_delta_net` (ODN), the only model `./run.sh` trains. Read the attention implementation in `custom_models/oscillatory_delta_net/` and its local operations. Ensure the baseline is tracked in git before comparing changes: `check_scope.sh` only sees tracked history.
4. **Verify data exists**: Check that `~/.cache/autoresearch/` contains data shards and a tokenizer. Run `./run.sh prepare` to populate the cache if needed.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single GPU. Each run uses **1,000 optimizer updates** by default, processing 262,144,000 training tokens. Keep the step count identical across all trials and their baseline. Launch it with `./run.sh` and no arguments: it trains ODN with `train.py` in the pretraining image and writes all output to `run.log`.

**Only the attention may change.** These are the only files you may edit, all in `custom_models/oscillatory_delta_net/`:
- `oscillatory_delta_net.py` — the `OscillatoryDeltaNet` attention layer.
- `transport.py` and `frequency_initialization.py` — its transport and spectrum initialisation.
- `ops/` — its kernels. New files may be added here and nowhere else.

Keep the layer's constructor and `forward` compatible with the existing block: the block builds it from the fixed config by keyword, passes the normalised hidden states in and adds its output to the residual stream. Give a new attention hyperparameter a default value in `OscillatoryDeltaNet.__init__`; do not add it to the config or the block.

**Everything else is read-only**, including:
- `train.py`: the training recipe, `MODELS` and the options passed to ODN (output gate included).
- `prepare.py`: data, tokenizer, dataloader, training constants and `evaluate_bpb`, the ground-truth metric.
- In `custom_models/oscillatory_delta_net/`: `modeling_oscillatory_delta_net.py` (block layout, norms, MLP, embeddings, LM head, weight init), `configuration_oscillatory_delta_net.py` and `__init__.py`; also `custom_models/__init__.py`.
- `run.sh`, `README.md`, `program.md`, `check_scope.sh`, `check_model.py` and every other file in the repository.
- Packages and dependencies: use what the pretraining image already has.

`./check_scope.sh` enforces this: it fails if anything outside the files above changed since the baseline commit (the first data row of `results.tsv`).

**Parameter budget**: the model may have at most 5% more parameters than the ODN baseline (36,814,464, so at most 38,655,187). Fewer is fine.

**No leaks**: the attention must stay causal (the output at position t depends only on tokens <= t) and must not carry information across documents packed into one row (`cu_seqlens` boundaries). A leak makes val_bpb look far better than the model is.

`./run.sh check` (about a minute) checks the parameter budget, causality and document isolation on the real model. Never train a change that fails it.

**Minimize val_bpb** at the fixed step count. Only vary the attention design. Record the change in the results description.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful val_bpb gains, but it should not blow up dramatically.

**Keep threshold**: a change counts as an improvement only if its val_bpb is at least **0.005** below the current best (the lowest val_bpb among kept commits, the baseline at first). Smaller differences are run-to-run noise: the same configuration trained twice differs by about 0.001, because the GPU kernels are not bitwise deterministic. Never keep a change because of a gain under 0.005.

**Simplicity criterion**: All else being equal, simpler is better. An improvement of 0.005 or more that adds a lot of hacky code may still not be worth it. A change that only removes or simplifies code may be kept if its val_bpb is within 0.005 of the current best; the current best stays the lowest kept val_bpb, so simplifications cannot drift the result upward.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## Output format

Once the script finishes it prints a summary like this:

```
---
model:            oscillatory_delta_net
val_bpb:          1.106721
training_seconds: 2658.6
total_seconds:    2795.6
peak_vram_mb:     68971.6
total_tokens_M:   262.1
num_steps:        1000
num_params_M:     38.4
depth:            8
```

Check that `num_steps` matches the baseline before comparing results. Extract the key metric from the log file with this command.

```
grep "^val_bpb:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 5 columns:

```
commit	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_bpb achieved (e.g. 1.234567) — use 0.000000 for crashes
3. peak memory in GB, round to .1f (e.g. 12.3 — divide peak_vram_mb by 1024) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	1.106721	67.4	keep	baseline (ODN)
b2c3d4e	1.099800	67.9	keep	per-head learnable clock scale
c3d4e5f	1.103900	67.4	discard	SiLU instead of sigmoid in the clock gate (-0.0028 < 0.005)
d4e5f6g	0.000000	0.0	crash	full-rank transport per oscillator (OOM)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar5` or `autoresearch/mar5-gpu0`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Implement one attention change in ODN.
3. git commit, then run `./check_scope.sh` and `./run.sh check`. If `check_scope.sh` fails, undo the out-of-scope changes (amend the commit). If `./run.sh check` fails (too many parameters or a leak), fix the change or discard it (`git reset --hard HEAD~1`, log it as `discard`). Do not train until both pass.
4. Run the experiment: `./run.sh` (no arguments; it writes everything to `run.log` itself — do NOT cat the log or let output flood your context)
5. Read out the results: `grep "^val_bpb:\|^peak_vram_mb:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If val_bpb is at least 0.005 below the current best (or the change is a pure simplification within 0.005 of it, see above), you "advance" the branch, keeping the git commit
9. Otherwise you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timing**. Runtime varies with the attention design, Triton compilation and validation. Every optimizer update counts toward the configured total. Check progress before diagnosing a cold start as a hang.

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.
