"""Fused chunk kernel and recurrent decoding for the transported delta rule.

Chunk mode takes raw gates and transport parameters. Recurrent decoding takes
per-token 2x2 coefficients with retention folded in.
"""

from typing import Optional, Tuple

import torch
from fla.modules.l2norm import l2norm

from .kernel import delta_phase_oscillator_fused_transport, sl2_guard_rate, SL2_RATE_EPS
from .rates import pack_rates
from .fused_recurrent import fused_recurrent_delta_phase_oscillator_dynamic_t
from .naive import naive_recurrent_oscillatory_delta_rule

State = Tuple[torch.Tensor, torch.Tensor]


def _resolve_initial_state(
    initial_state: Optional[State],
    batch_size: int,
    num_heads: int,
    num_oscillators: int,
    head_v_dim: int,
    device: torch.device,
) -> State:
    shape = (batch_size, num_heads, num_oscillators, head_v_dim)
    if initial_state is None:
        y = torch.zeros(shape, device=device, dtype=torch.float32)
        return y, torch.zeros_like(y)
    if not isinstance(initial_state, (tuple, list)) or len(initial_state) != 2:
        raise ValueError("initial_state must be None or a 2-tuple (y, z).")
    y, z = initial_state
    if tuple(y.shape) != shape or tuple(z.shape) != shape:
        raise ValueError(
            f"Expected initial state shapes {shape}, got y={tuple(y.shape)}, z={tuple(z.shape)}."
        )
    return y.to(device=device, dtype=torch.float32), z.to(device=device, dtype=torch.float32)


def _num_sequences(q: torch.Tensor, cu_seqlens: Optional[torch.Tensor]) -> int:
    return cu_seqlens.numel() - 1 if cu_seqlens is not None else q.shape[0]


def chunk_oscillatory_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    clock_gate: Optional[torch.Tensor],
    omega: torch.Tensor,
    clock_scale: torch.Tensor,
    phi: Optional[torch.Tensor] = None,
    psi: Optional[torch.Tensor] = None,
    hyperbolic_guard: bool = False,
    chunk_size: int = 64,
    initial_state: Optional[State] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    transport: Optional[str] = None,
    log_space_rates: bool = False,
):
    """Chunked transported delta rule with the transport built in-kernel.

    Like ``chunk_kda`` with ``use_gate_in_kernel=True``, the kernel takes the
    gates and their parameters instead of precomputed per-token transitions,
    so no per-token ``a/b/c/d/log_retention`` is saved from the forward.
    Backward builds a temporary transition buffer and reuses it for adjoints:

    Retention (as KDA): ``log rho = -exp(A_log) * softplus(g + dt_bias)``
        g:       ``[B, T, H, m]`` (one per oscillator) or ``[B, T, H]``, raw
        A_log:   ``[H]``
        dt_bias: ``[H, m]`` or ``[H]``
    Rotation: clock step ``Delta = clock_gate * clock_scale`` and
        ``T = exp(Delta * omega * [[phi, -1 + psi], [1 + psi, -phi]])``
        clock_gate:  ``[B, T, H, m]`` or ``[B, T, H]``, already activated;
                     None for a constant gate of one
        omega:       ``[H, m]`` effective frequencies
        clock_scale: ``[H]`` effective clock scales
        phi, psi:    ``[H, m]`` ODN-SL(2) orbit geometry; None for ODN-SO(2)
        hyperbolic_guard: add ``omega^+ * Delta`` to the retention (SL(2))
        log_space_rates: omega and clock_scale are their raw logarithms;
            exponentiation is fused with rate packing and its backward
    """
    if not q.is_cuda:
        raise RuntimeError("chunk_oscillatory_delta_rule requires CUDA tensors.")
    if (phi is None) != (psi is None):
        raise ValueError("phi and psi must be given together (ODN-SL(2)) or both omitted.")
    transport = transport or ("so2" if phi is None else "sl2")
    if transport not in ("so2", "sl2", "generic_sl2"):
        raise ValueError(f"Unsupported transport: {transport!r}.")
    if (transport == "so2") != (phi is None):
        raise ValueError("SO(2) omits phi/psi; SL(2) transports require both.")
    num_tokens, num_heads, m = q.shape[0] * q.shape[1], q.shape[2], q.shape[3] // 2

    def flat_gate(x):
        # [B, T, H, m] (or already flat [B*T, H, m]) per oscillator, else per head.
        if x is None:
            return None
        if x.numel() == num_tokens * num_heads * m:
            return x.reshape(num_tokens, num_heads, m)
        return x.reshape(num_tokens, num_heads)

    # The per-oscillator rates that the kernel reads, [6, H, m]; the clock
    # scale is folded into every rate multiplying the clock step.
    rates = pack_rates(
        omega.reshape(num_heads, m), clock_scale, phi, psi, A_log, dt_bias,
        transport, hyperbolic_guard, log_space_rates,
    )

    if use_qk_l2norm_in_kernel:
        q = l2norm(q)
        k = l2norm(k)
    if cu_seqlens is not None:
        torch._assert_async(
            cu_seqlens[-1] == num_tokens,
            "cu_seqlens must describe all packed tokens in q/k/v",
        )
    y0, z0 = _resolve_initial_state(
        initial_state,
        _num_sequences(q, cu_seqlens),
        num_heads,
        m,
        v.shape[-1],
        q.device,
    )
    output, y, z = delta_phase_oscillator_fused_transport(
        q=q,
        k=k,
        v=v,
        beta=beta,
        y0=y0,
        z0=z0,
        g=flat_gate(g),
        clock_gate=flat_gate(clock_gate),
        rates=rates,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        transport="so2" if phi is None else "sl2",
    )
    final_state = (y.contiguous(), z.contiguous()) if output_final_state else None
    return output.to(q.dtype), final_state


def fused_recurrent_oscillatory_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    initial_state: Optional[State] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
):
    """Step-by-step recurrence with the retention folded into ``a/b/c/d``.

    The Triton kernel is forward-only, so this falls back to the PyTorch
    reference when gradients are required or the inputs live on the CPU.
    """
    if use_qk_l2norm_in_kernel:
        q = l2norm(q)
        k = l2norm(k)
    bsz, seqlen = q.shape[:2]
    if cu_seqlens is not None and cu_seqlens[-1].item() != bsz * seqlen:
        raise ValueError(
            "cu_seqlens must describe all packed tokens in q/k/v; "
            f"got cu_seqlens[-1]={cu_seqlens[-1].item()} and q={tuple(q.shape)}"
        )
    y0, z0 = _resolve_initial_state(
        initial_state,
        _num_sequences(q, cu_seqlens),
        q.shape[2],
        q.shape[3] // 2,
        v.shape[-1],
        q.device,
    )
    if torch.is_grad_enabled() or not q.is_cuda:
        output, y, z = naive_recurrent_oscillatory_delta_rule(
            q, k, v, beta, a, b, c, d, y0, z0, cu_seqlens
        )
    else:
        if cu_seqlens is None:
            cu_seqlens = torch.arange(bsz + 1, device=q.device, dtype=torch.int32) * seqlen
        output, y, z = fused_recurrent_delta_phase_oscillator_dynamic_t(
            q=q,
            k=k,
            v=v,
            beta=beta,
            y0=y0,
            z0=z0,
            a=a,
            b=b,
            c=c,
            d=d,
            cu_seqlens=cu_seqlens,
        )
        output = output.to(q.dtype)
    final_state = (y.contiguous(), z.contiguous()) if output_final_state else None
    return output, final_state


__all__ = [
    'chunk_oscillatory_delta_rule',
    'fused_recurrent_oscillatory_delta_rule',
    'naive_recurrent_oscillatory_delta_rule',
]
