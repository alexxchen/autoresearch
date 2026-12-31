"""Fused SL(2) flow coefficients with an analytic backward pass.

For a clock step ``t`` and per-oscillator rotation, squeeze and shear rates
``(omega, mu, nu)`` the determinant-one flow ``exp(t A)`` is, in the
``(a, b, c, d)`` form of the chunk kernels,

    x = t^2 (omega^2 - mu^2 - nu^2)
    a = C(x),  b = omega t S(x),  c = mu t S(x),  d = -nu t S(x)

with the entire functions ``C(x) = cos(sqrt x)`` and ``S(x) = sin(sqrt x) /
sqrt x``.  ``SL2Transport`` uses ``mu = omega phi``, ``nu = omega psi``;
``GenericSL2Transport`` uses ``mu = phi``, ``nu = psi``.

Autograd over the elementwise PyTorch expression stores and revisits a dozen
``[tokens, heads, oscillators]`` temporaries; here the forward and the
backward are one pass each and only the inputs are kept.
"""

import math

import torch
import triton
import triton.language as tl

TOKEN_BLOCK = 32
# Softening for the spectral abscissa, whose sqrt is otherwise vertical where
# the flow crosses from elliptic to hyperbolic.
SL2_RATE_EPS = 1e-6
# |x| below which C and S use their power series.  It covers the parabolic
# point, and the range where the closed forms of S and of dS/dx cancel.
_SERIES_BOUND = 0.1


@triton.jit
def _cos_sinc(x, ARG_MAX: tl.constexpr, SERIES_BOUND: tl.constexpr):
    """``C``, ``S`` and their derivatives in ``x``.

    Hyperbolic arguments are clamped at ``ARG_MAX`` as in the reference, so
    both derivatives vanish beyond it.
    """
    magnitude = tl.abs(x)
    small = magnitude < SERIES_BOUND
    c_series = 1.0 + x * (-1.0 / 2 + x * (1.0 / 24 + x * (-1.0 / 720 + x * (1.0 / 40320))))
    s_series = 1.0 + x * (-1.0 / 6 + x * (1.0 / 120 + x * (-1.0 / 5040 + x * (1.0 / 362880))))
    ds_series = -1.0 / 6 + x * (1.0 / 60 + x * (-1.0 / 1680 + x * (1.0 / 90720 + x * (-1.0 / 7983360))))

    root = tl.sqrt(tl.maximum(magnitude, 1e-12))
    elliptic = x > 0
    hyperbolic_root = tl.minimum(root, ARG_MAX)
    grow = tl.exp(hyperbolic_root)
    shrink = 1.0 / grow
    cos_like = tl.where(small, c_series, tl.where(elliptic, tl.cos(root), 0.5 * (grow + shrink)))
    sinc_like = tl.where(
        small, s_series,
        tl.where(elliptic, tl.sin(root) / root, 0.5 * (grow - shrink) / hyperbolic_root),
    )
    clamped = (x < 0) & (root > ARG_MAX)
    d_cos = tl.where(clamped, 0.0, -0.5 * sinc_like)
    d_sinc = tl.where(
        small, ds_series,
        tl.where(clamped, 0.0, (cos_like - sinc_like) / (2.0 * tl.where(small, 1.0, x))),
    )
    return cos_like, sinc_like, d_cos, d_sinc


@triton.jit
def _sl2_flow_forward_kernel(
    clock_ptr, omega_ptr, mu_ptr, nu_ptr,
    a_ptr, b_ptr, c_ptr, d_ptr,
    num_tokens,
    H: tl.constexpr, M: tl.constexpr, BLOCK_M: tl.constexpr, TOKENS: tl.constexpr,
    PER_OSCILLATOR: tl.constexpr, ARG_MAX: tl.constexpr, SERIES_BOUND: tl.constexpr,
):
    pid = tl.program_id(0)
    head = pid % H
    tokens = (pid // H) * TOKENS + tl.arange(0, TOKENS)
    cols = tl.arange(0, BLOCK_M)
    cmask = cols < M
    tmask = tokens < num_tokens
    mask = tmask[:, None] & cmask[None, :]
    offsets = (tokens[:, None] * H + head) * M + cols[None, :]
    if PER_OSCILLATOR:
        t = tl.load(clock_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    else:
        t = tl.load(clock_ptr + tokens * H + head, mask=tmask, other=0.0).to(tl.float32)[:, None]
    omega = tl.load(omega_ptr + head * M + cols, mask=cmask, other=0.0)[None, :]
    mu = tl.load(mu_ptr + head * M + cols, mask=cmask, other=0.0)[None, :]
    nu = tl.load(nu_ptr + head * M + cols, mask=cmask, other=0.0)[None, :]

    x = t * t * (omega * omega - mu * mu - nu * nu)
    cos_like, sinc_like, _, _ = _cos_sinc(x, ARG_MAX, SERIES_BOUND)
    step = t * sinc_like
    tl.store(a_ptr + offsets, cos_like, mask=mask)
    tl.store(b_ptr + offsets, omega * step, mask=mask)
    tl.store(c_ptr + offsets, mu * step, mask=mask)
    tl.store(d_ptr + offsets, -nu * step, mask=mask)


@triton.jit
def _sl2_flow_backward_kernel(
    clock_ptr, omega_ptr, mu_ptr, nu_ptr,
    ga_ptr, gb_ptr, gc_ptr, gd_ptr,
    grad_clock_ptr, grad_rates_part_ptr,
    num_tokens,
    H: tl.constexpr, M: tl.constexpr, BLOCK_M: tl.constexpr, TOKENS: tl.constexpr,
    PER_OSCILLATOR: tl.constexpr, ARG_MAX: tl.constexpr, SERIES_BOUND: tl.constexpr,
):
    """Clock adjoint per token and, per token block, the four column sums
    from which the rate adjoints follow."""
    pid = tl.program_id(0)
    head = pid % H
    tokens = (pid // H) * TOKENS + tl.arange(0, TOKENS)
    cols = tl.arange(0, BLOCK_M)
    cmask = cols < M
    tmask = tokens < num_tokens
    mask = tmask[:, None] & cmask[None, :]
    offsets = (tokens[:, None] * H + head) * M + cols[None, :]
    if PER_OSCILLATOR:
        t = tl.load(clock_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    else:
        t = tl.load(clock_ptr + tokens * H + head, mask=tmask, other=0.0).to(tl.float32)[:, None]
    omega = tl.load(omega_ptr + head * M + cols, mask=cmask, other=0.0)[None, :]
    mu = tl.load(mu_ptr + head * M + cols, mask=cmask, other=0.0)[None, :]
    nu = tl.load(nu_ptr + head * M + cols, mask=cmask, other=0.0)[None, :]
    ga = tl.load(ga_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gb = tl.load(gb_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gc = tl.load(gc_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gd = tl.load(gd_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    kappa = omega * omega - mu * mu - nu * nu
    _, sinc_like, d_cos, d_sinc = _cos_sinc(t * t * kappa, ARG_MAX, SERIES_BOUND)
    # b, c, d share the factor t S: w is its adjoint, gx that of x.
    w = gb * omega + gc * mu - gd * nu
    gx = ga * d_cos + w * t * d_sinc
    grad_clock = 2.0 * t * kappa * gx + w * sinc_like
    if PER_OSCILLATOR:
        tl.store(grad_clock_ptr + offsets, grad_clock, mask=mask)
    else:
        tl.store(grad_clock_ptr + tokens * H + head, tl.sum(grad_clock, axis=1), mask=tmask)

    step = t * sinc_like
    part = (pid * 4) * M + cols
    tl.store(grad_rates_part_ptr + part, tl.sum(gx * t * t, axis=0), mask=cmask)
    tl.store(grad_rates_part_ptr + part + M, tl.sum(gb * step, axis=0), mask=cmask)
    tl.store(grad_rates_part_ptr + part + 2 * M, tl.sum(gc * step, axis=0), mask=cmask)
    tl.store(grad_rates_part_ptr + part + 3 * M, -tl.sum(gd * step, axis=0), mask=cmask)


class _SL2Flow(torch.autograd.Function):
    @staticmethod
    def forward(ctx, clock, omega, mu, nu, arg_max):
        num_tokens, H = clock.shape[:2]
        M = omega.shape[-1]
        per_oscillator = clock.ndim == 3
        a = torch.empty((num_tokens, H, M), device=clock.device, dtype=torch.float32)
        b, c, d = torch.empty_like(a), torch.empty_like(a), torch.empty_like(a)
        grid = (triton.cdiv(num_tokens, TOKEN_BLOCK) * H,)
        _sl2_flow_forward_kernel[grid](
            clock, omega, mu, nu, a, b, c, d, num_tokens,
            H=H, M=M, BLOCK_M=triton.next_power_of_2(M), TOKENS=TOKEN_BLOCK,
            PER_OSCILLATOR=per_oscillator, ARG_MAX=arg_max, SERIES_BOUND=_SERIES_BOUND,
            num_warps=4,
        )
        ctx.save_for_backward(clock, omega, mu, nu)
        ctx.arg_max = arg_max
        return a, b, c, d

    @staticmethod
    def backward(ctx, ga, gb, gc, gd):
        clock, omega, mu, nu = ctx.saved_tensors
        num_tokens, H = clock.shape[:2]
        M = omega.shape[-1]

        def dense(grad):
            if grad is None:
                return torch.zeros((num_tokens, H, M), device=clock.device, dtype=torch.float32)
            return grad.float().contiguous()

        num_blocks = triton.cdiv(num_tokens, TOKEN_BLOCK)
        grad_clock = torch.empty_like(clock)
        part = torch.empty((num_blocks, H, 4, M), device=clock.device, dtype=torch.float32)
        _sl2_flow_backward_kernel[(num_blocks * H,)](
            clock, omega, mu, nu, dense(ga), dense(gb), dense(gc), dense(gd),
            grad_clock, part, num_tokens,
            H=H, M=M, BLOCK_M=triton.next_power_of_2(M), TOKENS=TOKEN_BLOCK,
            PER_OSCILLATOR=clock.ndim == 3, ARG_MAX=ctx.arg_max, SERIES_BOUND=_SERIES_BOUND,
            num_warps=4,
        )
        g_kappa, g_omega, g_mu, g_nu = part.sum(0).unbind(1)
        return (
            grad_clock,
            g_omega + 2.0 * omega * g_kappa,
            g_mu - 2.0 * mu * g_kappa,
            g_nu - 2.0 * nu * g_kappa,
            None,
        )


def sl2_guard_rate(omega, phi, psi):
    """Spectral abscissa ``omega * sqrt(max(phi^2 + psi^2 - 1, 0))`` of ODN-SL(2).

    The hyperbolic guard adds it, times the clock step, to the log retention so
    a hyperbolic eigenmode never grows; it vanishes on elliptic orbits.
    """
    excess = torch.relu(phi.square() + psi.square() - 1.0)
    return omega * (torch.sqrt(excess + SL2_RATE_EPS) - math.sqrt(SL2_RATE_EPS))


@torch.compiler.disable
def sl2_flow(clock, omega, mu, nu, arg_max):
    """Flow coefficients ``(a, b, c, d)``, each ``[N, H, m]`` in FP32.

    clock:         ``[N, H, m]``, or ``[N, H, 1]`` for one clock per head (CUDA)
    omega, mu, nu: ``[H, m]`` rotation, squeeze and shear rates
    arg_max:       clamp of the hyperbolic argument
    """
    if not clock.is_cuda:
        raise RuntimeError("sl2_flow requires CUDA tensors.")
    if clock.shape[-1] == 1 and omega.shape[-1] != 1:
        clock = clock.squeeze(-1)
    rates = [rate.float().expand(omega.shape).contiguous() for rate in (omega, mu, nu)]
    return _SL2Flow.apply(clock.float().contiguous(), *rates, float(arg_max))
