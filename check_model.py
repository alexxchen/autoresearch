"""Pre-run checks for an attention change, on train.py's model (run in the image: ./run.sh check).

1. Parameter budget: at most 5% more parameters than the ODN baseline.
2. Causality: changing the tokens after position p leaves the logits at positions <= p unchanged.
3. Document isolation: changing an earlier document in a packed row leaves the logits of the next document unchanged.

A leak makes val_bpb look much better than the model is, so a failing check means the change must not be run.
The model runs under bf16 autocast as in training (the ODN kernels take bf16). A causal model gives exactly the same
logits at the earlier positions; a leak changes them by O(0.1-1). The tolerance is max(1e-3, 4x the run-to-run noise of
the same input), so a nondeterministic kernel does not fail the check. Exit status 1 on failure.
"""
import sys
import types

import torch

sys.modules.setdefault("rustbpe", types.ModuleType("rustbpe"))  # prepare.py imports it; only the tokenizer build needs it
src = open("train.py").read()
ns = {"__name__": "check_model"}
exec(src[:src.index("def main")], ns)  # train.py's model, config and MODELS, without running training

MODEL = "oscillatory_delta_net"
BASELINE_PARAMS = 36_814_464  # ODN baseline (commit 6d1b61d) in train.py's configuration
MAX_PARAMS = int(BASELINE_PARAMS * 1.05)
VOCAB, BOS, T = 8192, 8191, 4096

torch.manual_seed(0)
model = ns["CustomLM"](MODEL, VOCAB, BOS).cuda().eval()
failed = False

n = sum(p.numel() for p in model.parameters())
ok = n <= MAX_PARAMS
failed |= not ok
print(f"parameters: {n:,} (baseline {BASELINE_PARAMS:,}, limit +5% = {MAX_PARAMS:,}, {n / BASELINE_PARAMS - 1:+.2%})"
      f"  {'OK' if ok else 'FAIL'}")


def logits(idx):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        cu = ns["document_cu_seqlens"](idx, BOS)
        return model.lm(input_ids=idx.reshape(1, -1), cu_seqlens=cu).logits.float().view(*idx.shape, -1)


def rand(*shape):
    return torch.randint(0, VOCAB - 1, shape, device="cuda")  # never BOS


DOC2 = 1500  # row 0 packs two documents: [0, 1500) and [1500, T); row 1 is one document
idx = rand(2, T)
idx[:, 0] = BOS
idx[0, DOC2] = BOS
base = logits(idx)
noise = (logits(idx) - base).abs().max().item()
TOL = max(1e-3, 4 * noise)
print(f"run-to-run noise of the logits: {noise:.2e} -> tolerance {TOL:.2e}")

for p in (0, 63, 100, DOC2 - 1, DOC2, 2047, 3000, T - 2):  # chunk edges, mid-chunk, document edges
    alt = idx.clone()
    alt[:, p + 1:] = rand(2, T - p - 1)
    if p + 1 <= DOC2:
        alt[0, DOC2] = BOS  # keep the document boundaries
    d = (logits(alt)[:, :p + 1] - base[:, :p + 1]).abs().max().item()
    ok = d <= TOL
    failed |= not ok
    print(f"causality, future of position {p:4d} changed: max |d logit| at <= {p:4d} = {d:.2e}  {'OK' if ok else 'FAIL'}")

alt = idx.clone()
alt[0, 1:DOC2] = rand(DOC2 - 1)
d = (logits(alt)[0, DOC2:] - base[0, DOC2:]).abs().max().item()
ok = d <= TOL
failed |= not ok
print(f"document isolation, document 1 changed: max |d logit| in document 2 = {d:.2e}  {'OK' if ok else 'FAIL'}")

print("check_model: FAIL" if failed else "check_model: OK")
sys.exit(1 if failed else 0)
