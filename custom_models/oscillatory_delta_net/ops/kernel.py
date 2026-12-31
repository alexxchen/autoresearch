"""ODN chunk kernel, synchronized from kernel_optimization/kernel.py.

parallel_rnn takes fused transport inputs and explicit y0/z0 states.
"""

import math
from typing import Optional

import torch
import triton
import triton.language as tl

SL2_RATE_EPS = 1e-6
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


def sl2_guard_rate(omega, phi, psi):
    """Spectral abscissa ``omega * sqrt(max(phi^2 + psi^2 - 1, 0))`` of ODN-SL(2).

    The hyperbolic guard adds it, times the clock step, to the log retention so
    a hyperbolic eigenmode never grows; it vanishes on elliptic orbits.
    """
    excess = torch.relu(phi.square() + psi.square() - 1.0)
    return omega * (torch.sqrt(excess + SL2_RATE_EPS) - math.sqrt(SL2_RATE_EPS))

_FUSED_SERIES_BOUND = tl.constexpr(_SERIES_BOUND)

# Each oscillator parametrization constructs token-wise determinant-one 2x2
# rotation coefficients (a, b, c, d) plus a scalar log decay. Damped interval
# products are formed directly so hyperbolic prefixes never need an inverse. The
# recurrence is parallelized with a block-WY factorization: each sequence is
# split into micro-blocks whose local delta updates are batched, then the
# per-block frames are composed to carry state across blocks.  Forward and
# backward share this factorization.  This path supports state dim K == 16 or
# a multiple of 32 up to 256, value dim V == 2K, and a chunk size divisible by
# the 16-token micro-block. Since q/k pack the direct y/z components, their
# head dimension is also 2K and therefore matches V.

# Launch configurations for the costliest WY passes are autotuned per GPU and
# shape: the fixed choices were measured on A100 and scaled poorly on H200.
# Each list keeps the previous fixed configuration, so tuning cannot pick
# anything the old launch would have beaten. Configs are timed once per
# process and (H, K, V); in-place buffers are restored between trials.
def _warp_stage_configs():
    return [triton.Config({}, num_warps=w, num_stages=s)
            for w in (1, 2, 4, 8) for s in (1, 3)]


def _col_warp_configs(cols, warps):
    return [triton.Config({"COLS": c}, num_warps=w, num_stages=3)
            for c in cols for w in warps]


def _prune_value_cols(configs, named_args, **kwargs):
    value_dim = named_args["V"]
    kept = [c for c in configs if value_dim % c.kwargs["COLS"] == 0]
    if not kept:
        raise ValueError(f"No autotune COLS divides value_dim {value_dim}.")
    return kept


@triton.jit
def _phase_linoss_dot(lhs, rhs):
    """Tensor Core BF16 products with FP32 accumulation."""
    return tl.dot(lhs.to(tl.bfloat16), rhs.to(tl.bfloat16), out_dtype=tl.float32)


# ----------------------------------------------------------------------------
# Fused transport builds each token's transition directly from its gates:
#   g_ptr: raw retention gate u (KDA's g), [N, H, K] (A_PER_OSC) or [N, H]
#   clock_ptr: activated clock gate t, [N, H, K] (CLOCK_PER_OSC) or [N, H]; unused
#          without HAS_CLOCK (constant clock of one)
#   rates_ptr: per-oscillator rates [6, H, K] fp32: omega, mu, nu, guard, dt_bias, alpha
# derived by the caller from omega, the clock scale, phi/psi, A_log and dt_bias:
#   log_decay = -alpha * softplus(u + dt_bias) - guard * t,
#   SO(2) (TRANSPORT == 1): a = cos(omega g), b = sin(omega g), c = d = 0,
#   SL(2) (TRANSPORT == 2): a = C(x), (b, c, d) = (omega, mu, -nu) g S(x),
#                           x = g^2 (omega^2 - mu^2 - nu^2).
# The per-head clock scale is folded into omega/mu/nu/guard by the caller.
# Forward builds transitions in registers. Backward materializes them once
# in a temporary buffer reused in place for transition adjoints.
# ----------------------------------------------------------------------------
TRANSPORT_SO2 = 1
TRANSPORT_SL2 = 2
NUM_FUSED_RATES = 6
# Launch shape of the two elementwise gate passes in the backward, swept on
# A100 at H=16, K=64: the chain-rule pass wants a small [2, K] tile on one warp
# (8 tokens x 2 warps spilled and ran 2.2x slower).
_GATE_PASS_CFG = dict(trans_tokens=16, trans_warps=8, bwd_tokens=64, bwd_sub=2, bwd_warps=1)


@triton.jit
def _fused_softplus(u):
    # torch.nn.functional.softplus with beta=1, threshold=20.
    safe = tl.minimum(u, 20.0)
    return tl.where(u > 20.0, u, tl.where(u < -15.0, tl.exp(safe), tl.log(1.0 + tl.exp(safe))))


@triton.jit
def _fused_load_rates(rates_ptr, head, rows, rmask, H: tl.constexpr, K: tl.constexpr):
    base = head * K + rows
    om = tl.load(rates_ptr + base, mask=rmask, other=0.0)
    mu = tl.load(rates_ptr + H * K + base, mask=rmask, other=0.0)
    nu = tl.load(rates_ptr + 2 * H * K + base, mask=rmask, other=0.0)
    gr = tl.load(rates_ptr + 3 * H * K + base, mask=rmask, other=0.0)
    dtb = tl.load(rates_ptr + 4 * H * K + base, mask=rmask, other=0.0)
    alpha = tl.load(rates_ptr + 5 * H * K + base, mask=rmask, other=0.0)
    return om, mu, nu, gr, dtb, alpha


@triton.jit
def _fused_gate_inputs(u_ptr, z_ptr, token, head, rows, mask,
                       H: tl.constexpr, K: tl.constexpr, A_PER_OSC: tl.constexpr,
                       CLOCK_PER_OSC: tl.constexpr, HAS_CLOCK: tl.constexpr):
    """Raw retention gate and activated clock of one token, per state row."""
    if A_PER_OSC:
        u = tl.load(u_ptr + (token * H + head) * K + rows, mask=mask, other=0.0).to(tl.float32)
    else:
        u = tl.load(u_ptr + (token * H + head) + rows * 0, mask=mask, other=0.0).to(tl.float32)
    if HAS_CLOCK:
        if CLOCK_PER_OSC:
            g = tl.load(z_ptr + (token * H + head) * K + rows, mask=mask, other=0.0).to(tl.float32)
        else:
            g = tl.load(z_ptr + (token * H + head) + rows * 0, mask=mask, other=0.0).to(tl.float32)
    else:
        g = tl.full(rows.shape, 1.0, tl.float32)
    return u, g


@triton.jit
def _fused_coefficients(u, g, om, mu, nu, gr, dtb, alpha,
                        TRANSPORT: tl.constexpr, ARG_MAX: tl.constexpr):
    log_decay = -alpha * _fused_softplus(u + dtb) - gr * g
    if TRANSPORT == 2:
        kappa = om * om - mu * mu - nu * nu
        cos_like, sinc_like, _, _ = _cos_sinc(g * g * kappa, ARG_MAX, _FUSED_SERIES_BOUND)
        step = g * sinc_like
        a = cos_like
        b = om * step
        c = mu * step
        d = -nu * step
    else:
        theta = om * g
        a = tl.cos(theta)
        b = tl.sin(theta)
        c = tl.zeros(theta.shape, tl.float32)
        d = c
    return a, b, c, d, log_decay


@triton.jit
def _phase_linoss_transition(
    g_ptr, clock_ptr, token, head, rows, mask,
    om, mu, nu, gr, dtb, alpha,
    H: tl.constexpr, K: tl.constexpr, TRANSPORT: tl.constexpr, A_PER_OSC: tl.constexpr,
    CLOCK_PER_OSC: tl.constexpr, HAS_CLOCK: tl.constexpr, ARG_MAX: tl.constexpr,
):
    """Build one token's damped transition T and decay from gates."""
    u, g = _fused_gate_inputs(g_ptr, clock_ptr, token, head, rows, mask,
                              H, K, A_PER_OSC, CLOCK_PER_OSC, HAS_CLOCK)
    a, b, c, d, log_decay = _fused_coefficients(
        u, g, om, mu, nu, gr, dtb, alpha, TRANSPORT, ARG_MAX)
    rho = tl.exp(tl.where(mask, log_decay, 0.0))
    t00 = tl.where(mask, rho * (a + c), 1.0)
    t01 = tl.where(mask, rho * (b - d), 0.0)
    t10 = tl.where(mask, -rho * (b + d), 0.0)
    t11 = tl.where(mask, rho * (a - c), 1.0)
    return t00, t01, t10, t11, rho


@triton.jit
def _fused_transport_backward(
    u, g, om, mu, nu, gr, dtb, alpha, ga, gb, gc, gd, gl,
    TRANSPORT: tl.constexpr, ARG_MAX: tl.constexpr,
):
    """Chain the a/b/c/d/log_decay adjoints of one token to its two gates
    and to this token's share of the six rate adjoints."""
    v = u + dtb
    sp = _fused_softplus(v)
    grad_u = -alpha * gl * tl.where(v > 20.0, 1.0, tl.sigmoid(v))
    grad_alpha = -sp * gl
    grad_gr = -g * gl
    grad_g = -gr * gl
    if TRANSPORT == 2:
        kappa = om * om - mu * mu - nu * nu
        _, sinc_like, d_cos, d_sinc = _cos_sinc(g * g * kappa, ARG_MAX, _FUSED_SERIES_BOUND)
        w = gb * om + gc * mu - gd * nu
        gx = ga * d_cos + w * g * d_sinc
        grad_g += 2.0 * g * kappa * gx + w * sinc_like
        step = g * sinc_like
        g2x = 2.0 * g * g * gx
        grad_om = gb * step + om * g2x
        grad_mu = gc * step - mu * g2x
        grad_nu = -gd * step - nu * g2x
    else:
        theta = om * g
        g_theta = gb * tl.cos(theta) - ga * tl.sin(theta)
        grad_g += g_theta * om
        grad_om = g_theta * g
        grad_mu = tl.zeros(g.shape, tl.float32)
        grad_nu = grad_mu
    return grad_u, grad_g, grad_om, grad_mu, grad_nu, grad_gr, grad_u, grad_alpha


@triton.jit
def _phase_linoss_load_transition(trans_ptr, plane, token, head, rows, mask,
                                  H: tl.constexpr, K: tl.constexpr):
    """One token's materialized T from the [4, N, H, K] planes; masked rows are I."""
    base = (token * H + head) * K + rows
    t00 = tl.load(trans_ptr + base, mask=mask, other=1.0)
    t01 = tl.load(trans_ptr + plane + base, mask=mask, other=0.0)
    t10 = tl.load(trans_ptr + 2 * plane + base, mask=mask, other=0.0)
    t11 = tl.load(trans_ptr + 3 * plane + base, mask=mask, other=1.0)
    return t00, t01, t10, t11


@triton.jit
def _phase_linoss_replay_loaded_2x2(
    vy, vp, f00, f01, f10, f11, trans_ptr, plane,
    token_base, head, rows, rmask, valid_len, times, start, end,
    H: tl.constexpr, K: tl.constexpr,
):
    """Apply T[start], ..., T[end - 1], read from the materialized planes, to
    the prefix frame F and to every [state, source] interval V that began
    before each step."""
    for step in range(start, end):
        t00, t01, t10, t11 = _phase_linoss_load_transition(
            trans_ptr, plane, token_base + step, head, rows,
            rmask & (step < valid_len), H, K)
        started = (times < step)[None, :]
        next_vy = tl.where(started, t00[:, None] * vy + t01[:, None] * vp, vy)
        vp = tl.where(started, t10[:, None] * vy + t11[:, None] * vp, vp)
        vy = next_vy
        next_f00 = t00 * f00 + t01 * f10
        next_f01 = t00 * f01 + t01 * f11
        f10 = t10 * f00 + t11 * f10
        f11 = t10 * f01 + t11 * f11
        f00 = next_f00
        f01 = next_f01
    return vy, vp, f00, f01, f10, f11


@triton.jit
def _phase_linoss_transitions_kernel(
    g_ptr, clock_ptr, rates_ptr, trans_ptr, num_tokens, plane,
    H: tl.constexpr, K: tl.constexpr, BLOCK_K: tl.constexpr, TOKENS: tl.constexpr,
    TRANSPORT: tl.constexpr, A_PER_OSC: tl.constexpr, CLOCK_PER_OSC: tl.constexpr,
    HAS_CLOCK: tl.constexpr, ARG_MAX: tl.constexpr,
):
    """Materialize every token's damped T once, as four [N, H, K] planes, so
    the backward replays read it instead of rebuilding it from the gates."""
    pid = tl.program_id(0)
    head = pid % H
    tokens = (pid // H) * TOKENS + tl.arange(0, TOKENS)[:, None]
    rows = tl.arange(0, BLOCK_K)
    rmask = rows < K
    mask = (tokens < num_tokens) & rmask[None, :]
    om, mu, nu, gr, dtb, alpha = _fused_load_rates(rates_ptr, head, rows, rmask, H, K)
    t00, t01, t10, t11, _ = _phase_linoss_transition(
        g_ptr, clock_ptr, tokens, head, rows[None, :], mask,
        om[None, :], mu[None, :], nu[None, :], gr[None, :], dtb[None, :], alpha[None, :],
        H, K, TRANSPORT, A_PER_OSC, CLOCK_PER_OSC, HAS_CLOCK, ARG_MAX)
    base = (tokens * H + head) * K + rows[None, :]
    tl.store(trans_ptr + base, t00, mask=mask)
    tl.store(trans_ptr + plane + base, t01, mask=mask)
    tl.store(trans_ptr + 2 * plane + base, t10, mask=mask)
    tl.store(trans_ptr + 3 * plane + base, t11, mask=mask)


@triton.jit
def _phase_linoss_transport_backward_kernel(
    g_ptr, clock_ptr, rates_ptr, adj_ptr, num_tokens, plane,
    grad_g_ptr, grad_clock_ptr, grad_rates_ptr,
    H: tl.constexpr, K: tl.constexpr, BLOCK_K: tl.constexpr,
    TOKENS: tl.constexpr, SUB_TOKENS: tl.constexpr,
    TRANSPORT: tl.constexpr, A_PER_OSC: tl.constexpr, CLOCK_PER_OSC: tl.constexpr,
    HAS_CLOCK: tl.constexpr, ARG_MAX: tl.constexpr,
):
    """Chain each token's transition adjoint E = dL/dT to its gates, and
    write this program's TOKENS-token share of the six rate adjoints to a
    [num_blocks * H, 6, K] partial buffer."""
    pid = tl.program_id(0)
    head = pid % H
    rows = tl.arange(0, BLOCK_K)
    rmask = rows < K
    om, mu, nu, gr, dtb, alpha = _fused_load_rates(rates_ptr, head, rows, rmask, H, K)
    om = om[None, :]
    mu = mu[None, :]
    nu = nu[None, :]
    gr = gr[None, :]
    dtb = dtb[None, :]
    alpha = alpha[None, :]
    acc_om = tl.zeros((BLOCK_K,), tl.float32)
    acc_mu = tl.zeros((BLOCK_K,), tl.float32)
    acc_nu = tl.zeros((BLOCK_K,), tl.float32)
    acc_gr = tl.zeros((BLOCK_K,), tl.float32)
    acc_dtb = tl.zeros((BLOCK_K,), tl.float32)
    acc_alpha = tl.zeros((BLOCK_K,), tl.float32)
    for sub in range(0, TOKENS, SUB_TOKENS):
        tokens = (pid // H) * TOKENS + sub + tl.arange(0, SUB_TOKENS)[:, None]
        token_valid = tokens < num_tokens
        mask = token_valid & rmask[None, :]
        u, g = _fused_gate_inputs(g_ptr, clock_ptr, tokens, head, rows[None, :], mask,
                                  H, K, A_PER_OSC, CLOCK_PER_OSC, HAS_CLOCK)
        a, b, c, d, log_decay = _fused_coefficients(
            u, g, om, mu, nu, gr, dtb, alpha, TRANSPORT, ARG_MAX)
        rho = tl.exp(tl.where(mask, log_decay, 0.0))
        base = (tokens * H + head) * K + rows[None, :]
        e00 = tl.load(adj_ptr + base, mask=mask, other=0.0)
        e01 = tl.load(adj_ptr + plane + base, mask=mask, other=0.0)
        e10 = tl.load(adj_ptr + 2 * plane + base, mask=mask, other=0.0)
        e11 = tl.load(adj_ptr + 3 * plane + base, mask=mask, other=0.0)
        grad_a = rho * (e00 + e11)
        grad_b = rho * (e01 - e10)
        grad_c = rho * (e00 - e11)
        grad_d = -rho * (e01 + e10)
        grad_ld = (e00 * (a + c) + e01 * (b - d) - e10 * (b + d) + e11 * (a - c)) * rho
        (grad_u, grad_z, d_om, d_mu, d_nu, d_gr, d_dtb, d_alpha) = _fused_transport_backward(
            u, g, om, mu, nu, gr, dtb, alpha,
            grad_a, grad_b, grad_c, grad_d, grad_ld, TRANSPORT, ARG_MAX)
        grad_u = tl.where(mask, grad_u, 0.0)
        grad_z = tl.where(mask, grad_z, 0.0)
        head_token = tokens * H + head
        if A_PER_OSC:
            tl.store(grad_g_ptr + base, grad_u, mask=mask)
        else:
            tl.store(grad_g_ptr + head_token, tl.sum(grad_u, axis=1)[:, None], mask=token_valid)
        if HAS_CLOCK:
            if CLOCK_PER_OSC:
                tl.store(grad_clock_ptr + base, grad_z, mask=mask)
            else:
                tl.store(grad_clock_ptr + head_token, tl.sum(grad_z, axis=1)[:, None], mask=token_valid)
        acc_om += tl.sum(tl.where(mask, d_om, 0.0), axis=0)
        acc_mu += tl.sum(tl.where(mask, d_mu, 0.0), axis=0)
        acc_nu += tl.sum(tl.where(mask, d_nu, 0.0), axis=0)
        acc_gr += tl.sum(tl.where(mask, d_gr, 0.0), axis=0)
        acc_dtb += tl.sum(tl.where(mask, d_dtb, 0.0), axis=0)
        acc_alpha += tl.sum(tl.where(mask, d_alpha, 0.0), axis=0)
    part = (pid * 6) * K + rows
    tl.store(grad_rates_ptr + part, acc_om, mask=rmask)
    tl.store(grad_rates_ptr + part + K, acc_mu, mask=rmask)
    tl.store(grad_rates_ptr + part + 2 * K, acc_nu, mask=rmask)
    tl.store(grad_rates_ptr + part + 3 * K, acc_gr, mask=rmask)
    tl.store(grad_rates_ptr + part + 4 * K, acc_dtb, mask=rmask)
    tl.store(grad_rates_ptr + part + 5 * K, acc_alpha, mask=rmask)


@triton.jit
def _phase_linoss_prepare_micro_indices_kernel(
    cu_seqlens_ptr,
    micro_offsets_ptr,
    micro_indices_ptr,
    NUM_MICRO_MAX: tl.constexpr,
    MICRO_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = pid // NUM_MICRO_MAX
    micro = pid % NUM_MICRO_MAX
    seq_start = tl.load(cu_seqlens_ptr + batch).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + batch + 1).to(tl.int32)
    num_micro = tl.cdiv(seq_end - seq_start, MICRO_SIZE)
    if micro < num_micro:
        packed = tl.load(micro_offsets_ptr + batch).to(tl.int32) + micro
        tl.store(micro_indices_ptr + packed * 2, batch)
        tl.store(micro_indices_ptr + packed * 2 + 1, micro)


@triton.autotune(configs=_warp_stage_configs(), key=["H", "K"])
@triton.jit
def _phase_linoss_varlen_wy_factor_kernel(
    q_ptr,
    k_ptr,
    g_ptr,
    clock_ptr,
    rates_ptr,
    cu_seqlens_ptr,
    micro_indices_ptr,
    q_bar_ptr,
    lambda_ptr,
    end_key_ptr,
    interaction_ptr,
    gram_ptr,
    frame_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    MICRO_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TRANSPORT: tl.constexpr,
    A_PER_OSC: tl.constexpr,
    CLOCK_PER_OSC: tl.constexpr,
    HAS_CLOCK: tl.constexpr,
    ARG_MAX: tl.constexpr,
):
    """Build WY factors from damped interval products, without prefix solves.

    A hyperbolic rotation prefix can be ill-conditioned even though its
    determinant is one. Carry V[t, s] = T[t] ... T[s+1] k[s] upward in t for
    all sources at once, including decay in each T, so neither an inverse nor
    a growing undamped basis is materialized. Each source's inclusive diagonal
    is exactly k[s]. Tiles are [state, source], so the interaction and gram
    rows are contractions over the state axis.
    """
    factor_group = tl.program_id(0)
    head = factor_group % H
    packed_micro = factor_group // H
    batch = tl.load(micro_indices_ptr + packed_micro * 2).to(tl.int32)
    micro = tl.load(micro_indices_ptr + packed_micro * 2 + 1).to(tl.int32)
    times = tl.arange(0, MICRO_SIZE)
    rows = tl.arange(0, BLOCK_K)
    rmask = rows < K
    seq_start = tl.load(cu_seqlens_ptr + batch).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + batch + 1).to(tl.int32)
    local_start = micro * MICRO_SIZE
    valid_len = tl.minimum(seq_end - seq_start - local_start, MICRO_SIZE)
    token_base = seq_start + local_start
    vector_base = factor_group * MICRO_SIZE * (2 * K)
    matrix_base = factor_group * MICRO_SIZE * MICRO_SIZE
    om, mu, nu, gr, dtb, alpha = _fused_load_rates(rates_ptr, head, rows, rmask, H, K)

    vy = tl.zeros((BLOCK_K, MICRO_SIZE), dtype=tl.float32)
    vp = tl.zeros((BLOCK_K, MICRO_SIZE), dtype=tl.float32)
    f00 = tl.full((BLOCK_K,), 1.0, tl.float32)
    f01 = tl.zeros((BLOCK_K,), tl.float32)
    f10 = tl.zeros((BLOCK_K,), tl.float32)
    f11 = tl.full((BLOCK_K,), 1.0, tl.float32)
    for target in range(MICRO_SIZE):
        target_valid = target < valid_len
        row_mask = rmask & target_valid
        row_key = ((token_base + target) * H + head) * (2 * K) + rows
        ky = tl.load(k_ptr + row_key, mask=row_mask, other=0.0).to(tl.float32)
        kp = tl.load(k_ptr + row_key + K, mask=row_mask, other=0.0).to(tl.float32)
        qy = tl.load(q_ptr + row_key, mask=row_mask, other=0.0).to(tl.float32)
        qp = tl.load(q_ptr + row_key + K, mask=row_mask, other=0.0).to(tl.float32)
        t00, t01, t10, t11, _ = _phase_linoss_transition(
            g_ptr, clock_ptr, token_base + target, head, rows, row_mask,
            om, mu, nu, gr, dtb, alpha,
            H, K, TRANSPORT, A_PER_OSC, CLOCK_PER_OSC, HAS_CLOCK, ARG_MAX)
        target_col = (times == target)[None, :]
        next_vy = tl.where(target_col, ky[:, None], t00[:, None] * vy + t01[:, None] * vp)
        vp = tl.where(target_col, kp[:, None], t10[:, None] * vy + t11[:, None] * vp)
        vy = next_vy
        next_f00 = t00 * f00 + t01 * f10
        next_f01 = t00 * f01 + t01 * f11
        f10 = t10 * f00 + t11 * f10
        f11 = t10 * f01 + t11 * f11
        f00 = next_f00
        f01 = next_f01

        row_vector = vector_base + target * (2 * K) + rows
        tl.store(q_bar_ptr + row_vector, f00 * qy + f10 * qp, mask=row_mask)
        tl.store(q_bar_ptr + row_vector + K, f01 * qy + f11 * qp, mask=row_mask)
        tl.store(lambda_ptr + row_vector, f00 * ky + f10 * kp, mask=row_mask)
        tl.store(lambda_ptr + row_vector + K, f01 * ky + f11 * kp, mask=row_mask)
        interaction_row = tl.sum(qy[:, None] * vy + qp[:, None] * vp, axis=0)
        gram_row = tl.sum(ky[:, None] * vy + kp[:, None] * vp, axis=0)
        row_matrix = matrix_base + target * MICRO_SIZE + times
        tl.store(interaction_ptr + row_matrix, interaction_row,
                 mask=(times <= target) & target_valid)
        tl.store(gram_ptr + row_matrix, gram_row,
                 mask=(times < target) & target_valid)

    frame_base = (factor_group * K + rows) * 4
    tl.store(frame_ptr + frame_base, f00, mask=rmask)
    tl.store(frame_ptr + frame_base + 1, f01, mask=rmask)
    tl.store(frame_ptr + frame_base + 2, f10, mask=rmask)
    tl.store(frame_ptr + frame_base + 3, f11, mask=rmask)
    end_offsets = vector_base + times[None, :] * (2 * K) + rows[:, None]
    end_mask = rmask[:, None] & (times < valid_len)[None, :]
    tl.store(end_key_ptr + end_offsets, vy, mask=end_mask)
    tl.store(end_key_ptr + end_offsets + K, vp, mask=end_mask)


@triton.jit
def _phase_linoss_varlen_wy_frame_kernel(
    q_ptr, k_ptr, g_ptr, clock_ptr, rates_ptr,
    cu_seqlens_ptr, micro_indices_ptr,
    q_bar_ptr, lambda_ptr, frame_ptr,
    H: tl.constexpr, K: tl.constexpr, MICRO_SIZE: tl.constexpr, BLOCK_K: tl.constexpr,
    TRANSPORT: tl.constexpr, A_PER_OSC: tl.constexpr, CLOCK_PER_OSC: tl.constexpr,
    HAS_CLOCK: tl.constexpr, ARG_MAX: tl.constexpr,
):
    """The prefix-frame half of the factor pass, for the backward: q_bar,
    lambda and the block frame need only the per-row 2x2 frame recurrence,
    not the [state, source] interval tiles, so they are rebuilt here instead
    of being kept from the forward. Same arithmetic as the factor pass."""
    factor_group = tl.program_id(0)
    head = factor_group % H
    packed_micro = factor_group // H
    batch = tl.load(micro_indices_ptr + packed_micro * 2).to(tl.int32)
    micro = tl.load(micro_indices_ptr + packed_micro * 2 + 1).to(tl.int32)
    rows = tl.arange(0, BLOCK_K)
    rmask = rows < K
    seq_start = tl.load(cu_seqlens_ptr + batch).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + batch + 1).to(tl.int32)
    local_start = micro * MICRO_SIZE
    valid_len = tl.minimum(seq_end - seq_start - local_start, MICRO_SIZE)
    token_base = seq_start + local_start
    vector_base = factor_group * MICRO_SIZE * (2 * K)
    om, mu, nu, gr, dtb, alpha = _fused_load_rates(rates_ptr, head, rows, rmask, H, K)
    f00 = tl.full((BLOCK_K,), 1.0, tl.float32)
    f01 = tl.zeros((BLOCK_K,), tl.float32)
    f10 = tl.zeros((BLOCK_K,), tl.float32)
    f11 = tl.full((BLOCK_K,), 1.0, tl.float32)
    for target in range(MICRO_SIZE):
        target_valid = target < valid_len
        row_mask = rmask & target_valid
        row_key = ((token_base + target) * H + head) * (2 * K) + rows
        ky = tl.load(k_ptr + row_key, mask=row_mask, other=0.0).to(tl.float32)
        kp = tl.load(k_ptr + row_key + K, mask=row_mask, other=0.0).to(tl.float32)
        qy = tl.load(q_ptr + row_key, mask=row_mask, other=0.0).to(tl.float32)
        qp = tl.load(q_ptr + row_key + K, mask=row_mask, other=0.0).to(tl.float32)
        t00, t01, t10, t11, _ = _phase_linoss_transition(
            g_ptr, clock_ptr, token_base + target, head, rows, row_mask,
            om, mu, nu, gr, dtb, alpha,
            H, K, TRANSPORT, A_PER_OSC, CLOCK_PER_OSC, HAS_CLOCK, ARG_MAX)
        next_f00 = t00 * f00 + t01 * f10
        next_f01 = t00 * f01 + t01 * f11
        f10 = t10 * f00 + t11 * f10
        f11 = t10 * f01 + t11 * f11
        f00 = next_f00
        f01 = next_f01
        row_vector = vector_base + target * (2 * K) + rows
        tl.store(q_bar_ptr + row_vector, f00 * qy + f10 * qp, mask=row_mask)
        tl.store(q_bar_ptr + row_vector + K, f01 * qy + f11 * qp, mask=row_mask)
        tl.store(lambda_ptr + row_vector, f00 * ky + f10 * kp, mask=row_mask)
        tl.store(lambda_ptr + row_vector + K, f01 * ky + f11 * kp, mask=row_mask)
    frame_base = (factor_group * K + rows) * 4
    tl.store(frame_ptr + frame_base, f00, mask=rmask)
    tl.store(frame_ptr + frame_base + 1, f01, mask=rmask)
    tl.store(frame_ptr + frame_base + 2, f10, mask=rmask)
    tl.store(frame_ptr + frame_base + 3, f11, mask=rmask)


@triton.jit
def _phase_linoss_varlen_wy_solve_kernel(
    beta_ptr,
    cu_seqlens_ptr,
    micro_indices_ptr,
    lambda_ptr,
    gram_ptr,
    w_ptr,
    transform_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    MICRO_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    head = pid % H
    packed_micro = pid // H
    batch = tl.load(micro_indices_ptr + packed_micro * 2).to(tl.int32)
    micro = tl.load(micro_indices_ptr + packed_micro * 2 + 1).to(tl.int32)

    times = tl.arange(0, MICRO_SIZE)
    rows = tl.arange(0, BLOCK_K)
    rmask = rows < K
    seq_start = tl.load(cu_seqlens_ptr + batch).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + batch + 1).to(tl.int32)
    seq_len = seq_end - seq_start
    local_start = micro * MICRO_SIZE
    remaining = seq_len - local_start
    valid_len = tl.where(remaining > 0, tl.minimum(remaining, MICRO_SIZE), 0)
    time_mask = times < valid_len

    matrix_base = ((packed_micro * H + head) * MICRO_SIZE) * MICRO_SIZE
    matrix_offsets = matrix_base + times[:, None] * MICRO_SIZE + times[None, :]
    lower_mask = (times[:, None] > times[None, :]) & time_mask[:, None] & time_mask[None, :]
    gram = tl.load(gram_ptr + matrix_offsets, mask=lower_mask, other=0.0).to(tl.float32)
    token_offsets = (seq_start + local_start + times) * H + head
    beta = tl.load(beta_ptr + token_offsets, mask=time_mask, other=0.0).to(tl.float32)

    transform = tl.zeros((MICRO_SIZE, MICRO_SIZE), dtype=tl.float32)
    for row_idx in range(MICRO_SIZE):
        select_row = times == row_idx
        gram_row = tl.sum(tl.where(select_row[:, None], gram, 0.0), axis=0)
        beta_row = tl.sum(tl.where(select_row, beta, 0.0), axis=0)
        correction = tl.sum(gram_row[:, None] * transform, axis=0)
        new_row = beta_row * select_row - beta_row * correction
        transform = tl.where(select_row[:, None], new_row[None, :], transform)

    tl.store(transform_ptr + matrix_offsets, transform)

    vector_base = ((packed_micro * H + head) * MICRO_SIZE) * (2 * K)
    vector_offsets = times[:, None] * (2 * K) + rows[None, :]
    factor_mask = time_mask[:, None] & rmask[None, :]
    lambda_y = tl.load(lambda_ptr + vector_base + vector_offsets, mask=factor_mask, other=0.0).to(tl.float32)
    lambda_p = tl.load(lambda_ptr + vector_base + K + vector_offsets, mask=factor_mask, other=0.0).to(tl.float32)
    w_y = _phase_linoss_dot(transform, lambda_y)
    w_p = _phase_linoss_dot(transform, lambda_p)
    tl.store(w_ptr + vector_base + vector_offsets, w_y, mask=factor_mask)
    tl.store(w_ptr + vector_base + K + vector_offsets, w_p, mask=factor_mask)


@triton.autotune(
    # tl.dot needs COLS >= 16.
    configs=_col_warp_configs((16, 32, 64), (1, 2, 4)), key=["H", "K", "V"],
    prune_configs_by={"early_config_prune": _prune_value_cols},
)
@triton.jit
def _phase_linoss_varlen_wy_apply_kernel(
    v_ptr,
    cu_seqlens_ptr,
    micro_offsets_ptr,
    y0_ptr,
    p0_ptr,
    q_bar_ptr,
    w_ptr,
    end_key_ptr,
    interaction_ptr,
    transform_ptr,
    frame_ptr,
    out_ptr,
    y_out_ptr,
    p_out_ptr,
    pseudo_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    SCALE: tl.constexpr,
    MICRO_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    col_block = pid % (V // COLS)
    bh = pid // (V // COLS)
    head = bh % H
    batch = bh // H

    rows = tl.arange(0, BLOCK_K)
    times = tl.arange(0, MICRO_SIZE)
    cols = col_block * COLS + tl.arange(0, COLS)
    rmask = rows < K
    cmask = cols < V
    state_mask = rmask[:, None] & cmask[None, :]
    seq_start = tl.load(cu_seqlens_ptr + batch).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + batch + 1).to(tl.int32)
    seq_len = seq_end - seq_start
    num_micro = tl.cdiv(seq_len, MICRO_SIZE)

    state_base = ((batch * H + head) * K + rows[:, None]) * V + cols[None, :]
    y = tl.load(y0_ptr + state_base, mask=state_mask, other=0.0).to(tl.float32)
    p = tl.load(p0_ptr + state_base, mask=state_mask, other=0.0).to(tl.float32)

    for micro in tl.range(0, num_micro, 1, num_stages=2):
        local_start = micro * MICRO_SIZE
        remaining = seq_len - local_start
        valid_len = tl.minimum(remaining, MICRO_SIZE)
        time_mask = times < valid_len
        packed_micro = tl.load(micro_offsets_ptr + batch).to(tl.int32) + micro
        factor_group = packed_micro * H + head
        vector_base = factor_group * MICRO_SIZE * (2 * K)
        matrix_base = factor_group * MICRO_SIZE * MICRO_SIZE
        vector_offsets = times[:, None] * (2 * K) + rows[None, :]
        factor_mask = time_mask[:, None] & rmask[None, :]

        q_y = tl.load(q_bar_ptr + vector_base + vector_offsets, mask=factor_mask, other=0.0).to(tl.float32)
        q_p = tl.load(q_bar_ptr + vector_base + K + vector_offsets, mask=factor_mask, other=0.0).to(tl.float32)
        w_y = tl.load(w_ptr + vector_base + vector_offsets, mask=factor_mask, other=0.0).to(tl.float32)
        w_p = tl.load(w_ptr + vector_base + K + vector_offsets, mask=factor_mask, other=0.0).to(tl.float32)
        end_key_y = tl.load(
            end_key_ptr + vector_base + times[None, :] * (2 * K) + rows[:, None],
            mask=rmask[:, None] & time_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        end_key_p = tl.load(
            end_key_ptr + vector_base + K + times[None, :] * (2 * K) + rows[:, None],
            mask=rmask[:, None] & time_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        matrix_offsets = matrix_base + times[:, None] * MICRO_SIZE + times[None, :]
        matrix_mask = time_mask[:, None] & time_mask[None, :]
        causal_mask = (times[:, None] >= times[None, :]) & matrix_mask
        transform = tl.load(transform_ptr + matrix_offsets, mask=matrix_mask, other=0.0).to(tl.float32)
        interaction = tl.load(interaction_ptr + matrix_offsets, mask=causal_mask, other=0.0).to(tl.float32)

        value_offsets = ((seq_start + local_start + times[:, None]) * H + head) * V + cols[None, :]
        values = tl.load(v_ptr + value_offsets, mask=time_mask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
        pseudo = _phase_linoss_dot(transform, values)
        pseudo -= _phase_linoss_dot(w_y, y)
        pseudo -= _phase_linoss_dot(w_p, p)
        tl.store(pseudo_ptr + value_offsets, pseudo, mask=time_mask[:, None] & cmask[None, :])

        output = _phase_linoss_dot(q_y, y)
        output += _phase_linoss_dot(q_p, p)
        output += _phase_linoss_dot(interaction, pseudo)
        tl.store(out_ptr + value_offsets, SCALE * output, mask=time_mask[:, None] & cmask[None, :])

        frame_base = (factor_group * K + rows) * 4
        frame_00 = tl.load(frame_ptr + frame_base, mask=rmask, other=0.0).to(tl.float32)
        frame_01 = tl.load(frame_ptr + frame_base + 1, mask=rmask, other=0.0).to(tl.float32)
        frame_10 = tl.load(frame_ptr + frame_base + 2, mask=rmask, other=0.0).to(tl.float32)
        frame_11 = tl.load(frame_ptr + frame_base + 3, mask=rmask, other=0.0).to(tl.float32)
        y_base = frame_00[:, None] * y + frame_01[:, None] * p
        p_base = frame_10[:, None] * y + frame_11[:, None] * p
        y = y_base + _phase_linoss_dot(end_key_y, pseudo)
        p = p_base + _phase_linoss_dot(end_key_p, pseudo)

    tl.store(y_out_ptr + state_base, y, mask=state_mask)
    tl.store(p_out_ptr + state_base, p, mask=state_mask)


@triton.autotune(
    configs=_col_warp_configs((16, 32, 64), (2, 4, 8)), key=["H", "K", "V"],
    prune_configs_by={"early_config_prune": _prune_value_cols},
    # gy/gp start alias the final-state adjoints and are updated in place.
    restore_value=["gy_final_ptr", "gp_final_ptr"],
)
@triton.jit
def _phase_linoss_varlen_wy_backward_state_kernel(
    cu_seqlens_ptr,
    micro_offsets_ptr,
    q_bar_ptr,
    w_ptr,
    end_key_ptr,
    interaction_ptr,
    frame_ptr,
    grad_out_ptr,
    gy_final_ptr,
    gp_final_ptr,
    gy_micro_ptr,
    gp_micro_ptr,
    gy_start_ptr,
    gp_start_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    SCALE: tl.constexpr,
    MICRO_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    col_block = pid % (V // COLS)
    bh = pid // (V // COLS)
    head = bh % H
    batch = bh // H

    rows = tl.arange(0, BLOCK_K)
    times = tl.arange(0, MICRO_SIZE)
    cols = col_block * COLS + tl.arange(0, COLS)
    rmask = rows < K
    cmask = cols < V
    state_mask = rmask[:, None] & cmask[None, :]

    seq_start = tl.load(cu_seqlens_ptr + batch).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + batch + 1).to(tl.int32)
    seq_len = seq_end - seq_start
    num_micro = tl.cdiv(seq_len, MICRO_SIZE)
    state_base = ((batch * H + head) * K + rows[:, None]) * V + cols[None, :]
    gy = tl.load(gy_final_ptr + state_base, mask=state_mask, other=0.0).to(tl.float32)
    gp = tl.load(gp_final_ptr + state_base, mask=state_mask, other=0.0).to(tl.float32)

    for reverse_micro in tl.range(0, num_micro, 1, num_stages=2):
        micro = num_micro - 1 - reverse_micro
        local_start = micro * MICRO_SIZE
        remaining = seq_len - local_start
        valid_len = tl.minimum(remaining, MICRO_SIZE)
        time_mask = times < valid_len
        packed_micro = tl.load(micro_offsets_ptr + batch).to(tl.int32) + micro
        factor_group = packed_micro * H + head
        vector_base = factor_group * MICRO_SIZE * (2 * K)
        matrix_base = factor_group * MICRO_SIZE * MICRO_SIZE

        micro_state_base = (factor_group * K + rows[:, None]) * V + cols[None, :]
        tl.store(gy_micro_ptr + micro_state_base, gy, mask=state_mask)
        tl.store(gp_micro_ptr + micro_state_base, gp, mask=state_mask)

        vector_offsets = times[:, None] * (2 * K) + rows[None, :]
        factor_mask = time_mask[:, None] & rmask[None, :]
        end_key_y = tl.load(
            end_key_ptr + vector_base + vector_offsets,
            mask=factor_mask,
            other=0.0,
        ).to(tl.float32)
        end_key_p = tl.load(
            end_key_ptr + vector_base + K + vector_offsets,
            mask=factor_mask,
            other=0.0,
        ).to(tl.float32)

        value_offsets = (
            ((seq_start + local_start + times[:, None]) * H + head) * V
            + cols[None, :]
        )
        go = tl.load(
            grad_out_ptr + value_offsets,
            mask=time_mask[:, None] & cmask[None, :],
            other=0.0,
        ).to(tl.float32)
        matrix_offsets = matrix_base + times[:, None] * MICRO_SIZE + times[None, :]
        causal_mask = (
            (times[:, None] >= times[None, :])
            & time_mask[:, None]
            & time_mask[None, :]
        )
        interaction = tl.load(
            interaction_ptr + matrix_offsets,
            mask=causal_mask,
            other=0.0,
        ).to(tl.float32)

        du = _phase_linoss_dot(end_key_y, gy)
        du += _phase_linoss_dot(end_key_p, gp)
        du += SCALE * _phase_linoss_dot(tl.trans(interaction), go)

        # q/w are not needed while constructing du. Loading them here keeps
        # their four factor tiles from overlapping the end-key live range.
        q_y = tl.load(
            q_bar_ptr + vector_base + vector_offsets,
            mask=factor_mask,
            other=0.0,
        ).to(tl.float32)
        w_y = tl.load(
            w_ptr + vector_base + vector_offsets,
            mask=factor_mask,
            other=0.0,
        ).to(tl.float32)

        frame_base = (factor_group * K + rows) * 4
        frame_00 = tl.load(frame_ptr + frame_base, mask=rmask, other=0.0).to(tl.float32)
        frame_10 = tl.load(frame_ptr + frame_base + 2, mask=rmask, other=0.0).to(tl.float32)
        next_gy = frame_00[:, None] * gy + frame_10[:, None] * gp
        next_gy += SCALE * _phase_linoss_dot(tl.trans(q_y), go)
        next_gy -= _phase_linoss_dot(tl.trans(w_y), du)

        q_p = tl.load(
            q_bar_ptr + vector_base + K + vector_offsets,
            mask=factor_mask,
            other=0.0,
        ).to(tl.float32)
        w_p = tl.load(
            w_ptr + vector_base + K + vector_offsets,
            mask=factor_mask,
            other=0.0,
        ).to(tl.float32)
        frame_01 = tl.load(frame_ptr + frame_base + 1, mask=rmask, other=0.0).to(tl.float32)
        frame_11 = tl.load(frame_ptr + frame_base + 3, mask=rmask, other=0.0).to(tl.float32)
        next_gp = frame_01[:, None] * gy + frame_11[:, None] * gp
        next_gp += SCALE * _phase_linoss_dot(tl.trans(q_p), go)
        next_gp -= _phase_linoss_dot(tl.trans(w_p), du)
        gy = next_gy
        gp = next_gp

    tl.store(gy_start_ptr + state_base, gy, mask=state_mask)
    tl.store(gp_start_ptr + state_base, gp, mask=state_mask)


@triton.jit
def _phase_linoss_varlen_wy_backward_apply_pseudo_kernel(
    pseudo_ptr,
    cu_seqlens_ptr,
    micro_indices_ptr,
    grad_out_ptr,
    gy_micro_ptr,
    gp_micro_ptr,
    grad_end_key_part_ptr,
    grad_interaction_part_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    SCALE: tl.constexpr,
    MICRO_SIZE: tl.constexpr,
    NUM_COL_BLOCKS: tl.constexpr,
    VALUE_BLOCKS_PER_PART: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COLS: tl.constexpr,
):
    tl.static_assert(NUM_COL_BLOCKS * VALUE_BLOCKS_PER_PART * COLS == V)
    pid = tl.program_id(0)
    col_block = pid % NUM_COL_BLOCKS
    factor_group = pid // NUM_COL_BLOCKS
    head = factor_group % H
    packed_micro = factor_group // H
    batch = tl.load(micro_indices_ptr + packed_micro * 2).to(tl.int32)
    micro = tl.load(micro_indices_ptr + packed_micro * 2 + 1).to(tl.int32)

    times = tl.arange(0, MICRO_SIZE)
    rows = tl.arange(0, BLOCK_K)
    rmask = rows < K
    seq_start = tl.load(cu_seqlens_ptr + batch).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + batch + 1).to(tl.int32)
    local_start = micro * MICRO_SIZE
    valid_len = tl.minimum(seq_end - seq_start - local_start, MICRO_SIZE)
    time_mask = times < valid_len
    factor_mask = time_mask[:, None] & rmask[None, :]
    grad_end_y = tl.zeros((MICRO_SIZE, BLOCK_K), dtype=tl.float32)
    grad_end_p = tl.zeros((MICRO_SIZE, BLOCK_K), dtype=tl.float32)
    grad_interaction = tl.zeros((MICRO_SIZE, MICRO_SIZE), dtype=tl.float32)
    for value_block_offset in range(VALUE_BLOCKS_PER_PART):
        value_col_block = (
            col_block * VALUE_BLOCKS_PER_PART + value_block_offset
        )
        cols = value_col_block * COLS + tl.arange(0, COLS)
        cmask = cols < V
        state_mask = rmask[:, None] & cmask[None, :]
        value_mask = time_mask[:, None] & cmask[None, :]
        state_offsets = (
            (factor_group * K + rows[:, None]) * V + cols[None, :]
        )
        gy = tl.load(
            gy_micro_ptr + state_offsets,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)
        gp = tl.load(
            gp_micro_ptr + state_offsets,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)
        value_offsets = (
            (seq_start + local_start + times[:, None]) * H + head
        ) * V + cols[None, :]
        pseudo = tl.load(
            pseudo_ptr + value_offsets,
            mask=value_mask,
            other=0.0,
        ).to(tl.float32)
        go = tl.load(
            grad_out_ptr + value_offsets,
            mask=value_mask,
            other=0.0,
        ).to(tl.float32)

        grad_end_y += _phase_linoss_dot(pseudo, tl.trans(gy))
        grad_end_p += _phase_linoss_dot(pseudo, tl.trans(gp))
        grad_interaction += SCALE * _phase_linoss_dot(
            go,
            tl.trans(pseudo),
        )

    vector_offsets = times[:, None] * (2 * K) + rows[None, :]
    part_group = factor_group * NUM_COL_BLOCKS + col_block
    part_vector_base = part_group * MICRO_SIZE * (2 * K)
    tl.store(
        grad_end_key_part_ptr + part_vector_base + vector_offsets,
        grad_end_y,
        mask=factor_mask,
    )
    tl.store(
        grad_end_key_part_ptr + part_vector_base + K + vector_offsets,
        grad_end_p,
        mask=factor_mask,
    )

    matrix_mask = time_mask[:, None] & time_mask[None, :]
    causal_mask = (times[:, None] >= times[None, :]) & matrix_mask
    part_matrix_base = part_group * MICRO_SIZE * MICRO_SIZE
    part_matrix_offsets = (
        part_matrix_base
        + times[:, None] * MICRO_SIZE
        + times[None, :]
    )
    tl.store(
        grad_interaction_part_ptr + part_matrix_offsets,
        grad_interaction,
        mask=causal_mask,
    )


@triton.autotune(configs=_warp_stage_configs(), key=["H", "K", "V", "NUM_COL_BLOCKS"])
@triton.jit
def _phase_linoss_varlen_wy_backward_apply_recompute_kernel(
    v_ptr,
    cu_seqlens_ptr,
    micro_offsets_ptr,
    y0_ptr,
    p0_ptr,
    grad_out_ptr,
    gy_micro_ptr,
    gp_micro_ptr,
    end_key_ptr,
    interaction_ptr,
    transform_ptr,
    frame_ptr,
    pseudo_ptr,
    grad_v_ptr,
    grad_qbar_part_ptr,
    grad_w_part_ptr,
    grad_frame_part_ptr,
    grad_transform_part_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    SCALE: tl.constexpr,
    MICRO_SIZE: tl.constexpr,
    NUM_COL_BLOCKS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COLS: tl.constexpr,
):
    tl.static_assert(2 * COLS <= 2 * K)
    pid = tl.program_id(0)
    col_block = pid % NUM_COL_BLOCKS
    bh = pid // NUM_COL_BLOCKS
    head = bh % H
    batch = bh // H

    times = tl.arange(0, MICRO_SIZE)
    rows = tl.arange(0, BLOCK_K)
    cols = col_block * COLS + tl.arange(0, COLS)
    rmask = rows < K
    cmask = cols < V
    state_mask = rmask[:, None] & cmask[None, :]
    seq_start = tl.load(cu_seqlens_ptr + batch).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + batch + 1).to(tl.int32)
    seq_len = seq_end - seq_start
    num_micro = tl.cdiv(seq_len, MICRO_SIZE)

    state_base = ((batch * H + head) * K + rows[:, None]) * V + cols[None, :]
    y = tl.load(y0_ptr + state_base, mask=state_mask, other=0.0).to(tl.float32)
    p = tl.load(p0_ptr + state_base, mask=state_mask, other=0.0).to(tl.float32)

    for micro in tl.range(0, num_micro, 1, num_stages=1):
        local_start = micro * MICRO_SIZE
        valid_len = tl.minimum(seq_len - local_start, MICRO_SIZE)
        time_mask = times < valid_len
        factor_mask = time_mask[:, None] & rmask[None, :]
        value_mask = time_mask[:, None] & cmask[None, :]
        packed_micro = tl.load(micro_offsets_ptr + batch).to(tl.int32) + micro
        factor_group = packed_micro * H + head

        # Replay the same FP32 state carry used by the forward pass.
        y_block = y
        p_block = p
        state_offsets = (factor_group * K + rows[:, None]) * V + cols[None, :]
        gy = tl.load(
            gy_micro_ptr + state_offsets,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)
        gp = tl.load(
            gp_micro_ptr + state_offsets,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)

        vector_base = factor_group * MICRO_SIZE * (2 * K)
        vector_offsets = times[:, None] * (2 * K) + rows[None, :]
        end_y = tl.load(
            end_key_ptr + vector_base + vector_offsets,
            mask=factor_mask,
            other=0.0,
        ).to(tl.float32)
        end_p = tl.load(
            end_key_ptr + vector_base + K + vector_offsets,
            mask=factor_mask,
            other=0.0,
        ).to(tl.float32)
        matrix_base = factor_group * MICRO_SIZE * MICRO_SIZE
        matrix_offsets = (
            matrix_base + times[:, None] * MICRO_SIZE + times[None, :]
        )
        matrix_mask = time_mask[:, None] & time_mask[None, :]
        causal_mask = (times[:, None] >= times[None, :]) & matrix_mask
        interaction = tl.load(
            interaction_ptr + matrix_offsets,
            mask=causal_mask,
            other=0.0,
        ).to(tl.float32)
        transform = tl.load(
            transform_ptr + matrix_offsets,
            mask=causal_mask,
            other=0.0,
        ).to(tl.float32)

        value_offsets = (
            (seq_start + local_start + times[:, None]) * H + head
        ) * V + cols[None, :]
        go = tl.load(
            grad_out_ptr + value_offsets,
            mask=value_mask,
            other=0.0,
        ).to(tl.float32)

        du = _phase_linoss_dot(end_y, gy)
        du += _phase_linoss_dot(end_p, gp)
        du += SCALE * _phase_linoss_dot(
            tl.trans(interaction),
            go,
        )
        part_group = factor_group * NUM_COL_BLOCKS + col_block
        part_vector_base = part_group * MICRO_SIZE * (2 * K)
        part_frame_base = (part_group * K + rows) * 4

        tl.store(
            grad_frame_part_ptr + part_frame_base,
            tl.sum(gy * y_block, axis=1),
            mask=rmask,
        )
        tl.store(
            grad_frame_part_ptr + part_frame_base + 1,
            tl.sum(gy * p_block, axis=1),
            mask=rmask,
        )
        tl.store(
            grad_frame_part_ptr + part_frame_base + 2,
            tl.sum(gp * y_block, axis=1),
            mask=rmask,
        )
        tl.store(
            grad_frame_part_ptr + part_frame_base + 3,
            tl.sum(gp * p_block, axis=1),
            mask=rmask,
        )
        grad_v = _phase_linoss_dot(tl.trans(transform), du)
        tl.store(grad_v_ptr + value_offsets, grad_v, mask=value_mask)

        tl.store(
            grad_qbar_part_ptr + part_vector_base + vector_offsets,
            SCALE * _phase_linoss_dot(go, tl.trans(y_block)),
            mask=factor_mask,
        )
        tl.store(
            grad_qbar_part_ptr + part_vector_base + K + vector_offsets,
            SCALE * _phase_linoss_dot(go, tl.trans(p_block)),
            mask=factor_mask,
        )

        # Accumulate each tile in FP32; stage partial gradients in BF16.
        du_factor = du
        grad_w_y = -_phase_linoss_dot(
            du_factor,
            tl.trans(y_block),
        )
        grad_w_p = -_phase_linoss_dot(
            du_factor,
            tl.trans(p_block),
        )
        # w = transform @ lambda: the lambda and transform terms of grad_w
        # are linear in its value-column sum, so the solve pass applies them.
        tl.store(
            grad_w_part_ptr + part_vector_base + vector_offsets,
            grad_w_y,
            mask=factor_mask,
        )
        tl.store(
            grad_w_part_ptr + part_vector_base + K + vector_offsets,
            grad_w_p,
            mask=factor_mask,
        )

        values = tl.load(
            v_ptr + value_offsets,
            mask=value_mask,
            other=0.0,
        ).to(tl.float32)
        grad_transform = _phase_linoss_dot(
            du_factor,
            tl.trans(values),
        )

        part_matrix_base = part_group * MICRO_SIZE * MICRO_SIZE
        tl.store(
            grad_transform_part_ptr
            + part_matrix_base
            + times[:, None] * MICRO_SIZE
            + times[None, :],
            grad_transform,
            mask=causal_mask,
        )

        pseudo = tl.load(
            pseudo_ptr + value_offsets,
            mask=value_mask,
            other=0.0,
        ).to(tl.float32)
        frame_base = (factor_group * K + rows) * 4
        frame_00 = tl.load(
            frame_ptr + frame_base,
            mask=rmask,
            other=0.0,
        ).to(tl.float32)
        frame_01 = tl.load(
            frame_ptr + frame_base + 1,
            mask=rmask,
            other=0.0,
        ).to(tl.float32)
        frame_10 = tl.load(
            frame_ptr + frame_base + 2,
            mask=rmask,
            other=0.0,
        ).to(tl.float32)
        frame_11 = tl.load(
            frame_ptr + frame_base + 3,
            mask=rmask,
            other=0.0,
        ).to(tl.float32)
        y_base = frame_00[:, None] * y + frame_01[:, None] * p
        p_base = frame_10[:, None] * y + frame_11[:, None] * p
        # Re-read the end-keys rather than keeping them live across the whole
        # body: they are needed once at the top for du and once here, and the
        # span between the two is what pushes this kernel into spilling.
        end_y = tl.load(
            end_key_ptr + vector_base + vector_offsets,
            mask=factor_mask,
            other=0.0,
        ).to(tl.float32)
        end_p = tl.load(
            end_key_ptr + vector_base + K + vector_offsets,
            mask=factor_mask,
            other=0.0,
        ).to(tl.float32)
        y = y_base + _phase_linoss_dot(tl.trans(end_y), pseudo)
        p = p_base + _phase_linoss_dot(tl.trans(end_p), pseudo)


@triton.jit
def _phase_linoss_varlen_wy_backward_solve_kernel(
    beta_ptr,
    cu_seqlens_ptr,
    micro_indices_ptr,
    gram_ptr,
    transform_ptr,
    lambda_ptr,
    grad_transform_part_ptr,
    grad_w_part_ptr,
    grad_gram_ptr,
    grad_beta_ptr,
    grad_lambda_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    MICRO_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_COL_BLOCKS: tl.constexpr,
):
    factor_group = tl.program_id(0)
    head = factor_group % H
    packed_micro = factor_group // H
    batch = tl.load(micro_indices_ptr + packed_micro * 2).to(tl.int32)
    micro = tl.load(micro_indices_ptr + packed_micro * 2 + 1).to(tl.int32)
    times = tl.arange(0, MICRO_SIZE)
    seq_start = tl.load(cu_seqlens_ptr + batch).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + batch + 1).to(tl.int32)
    local_start = micro * MICRO_SIZE
    valid_len = tl.minimum(seq_end - seq_start - local_start, MICRO_SIZE)
    time_mask = times < valid_len
    matrix_mask = time_mask[:, None] & time_mask[None, :]
    lower_mask = (times[:, None] >= times[None, :]) & matrix_mask
    strict_lower = (times[:, None] > times[None, :]) & matrix_mask

    matrix_base = factor_group * MICRO_SIZE * MICRO_SIZE
    matrix_offsets = matrix_base + times[:, None] * MICRO_SIZE + times[None, :]
    gram = tl.load(gram_ptr + matrix_offsets, mask=strict_lower, other=0.0).to(tl.float32)
    transform = tl.load(transform_ptr + matrix_offsets, mask=lower_mask, other=0.0).to(tl.float32)
    grad_transform = tl.zeros((MICRO_SIZE, MICRO_SIZE), dtype=tl.float32)
    for col_block in tl.static_range(NUM_COL_BLOCKS):
        grad_transform += tl.load(
            grad_transform_part_ptr
            + (factor_group * NUM_COL_BLOCKS + col_block) * MICRO_SIZE * MICRO_SIZE
            + times[:, None] * MICRO_SIZE
            + times[None, :],
            mask=lower_mask,
            other=0.0,
        ).to(tl.float32)
    # w = transform @ lambda, with grad_w summed over value columns here.
    # The y and p halves are handled one at a time to bound live tiles.
    # Pad the state contraction for supported non-power-of-two K (e.g. 96).
    cols = tl.arange(0, BLOCK_K)
    vector_base = factor_group * MICRO_SIZE * (2 * K)
    vector_offsets = times[:, None] * (2 * K) + cols[None, :]
    vector_mask = time_mask[:, None] & (cols < K)[None, :]
    for half in tl.static_range(2):
        grad_w = tl.zeros((MICRO_SIZE, BLOCK_K), dtype=tl.float32)
        for col_block in tl.static_range(NUM_COL_BLOCKS):
            grad_w += tl.load(
                grad_w_part_ptr
                + (factor_group * NUM_COL_BLOCKS + col_block) * MICRO_SIZE * (2 * K)
                + half * K
                + vector_offsets,
                mask=vector_mask,
                other=0.0,
            ).to(tl.float32)
        lam = tl.load(
            lambda_ptr + vector_base + half * K + vector_offsets,
            mask=vector_mask,
            other=0.0,
        )
        grad_transform += tl.where(lower_mask, _phase_linoss_dot(grad_w, tl.trans(lam)), 0.0)
        tl.store(
            grad_lambda_ptr + vector_base + half * K + vector_offsets,
            _phase_linoss_dot(tl.trans(transform), grad_w),
            mask=vector_mask,
        )

    token_offsets = (seq_start + local_start + times) * H + head
    beta = tl.load(beta_ptr + token_offsets, mask=time_mask, other=0.0).to(tl.float32)
    z = tl.zeros((MICRO_SIZE, MICRO_SIZE), dtype=tl.float32)
    for reverse_row in range(MICRO_SIZE):
        row_idx = MICRO_SIZE - 1 - reverse_row
        select_row = times == row_idx
        h_row = tl.sum(tl.where(select_row[:, None], grad_transform, 0.0), axis=0)
        gram_col = tl.sum(
            tl.where(times[None, :] == row_idx, gram, 0.0), axis=1
        )
        coeff = tl.where(times > row_idx, beta * gram_col, 0.0)
        correction = tl.sum(coeff[:, None] * z, axis=0)
        new_row = tl.where(row_idx < valid_len, h_row - correction, 0.0)
        z = tl.where(select_row[:, None], new_row[None, :], z)

    grad_l = -_phase_linoss_dot(z, tl.trans(transform))
    grad_gram = beta[:, None] * grad_l
    grad_beta = tl.sum(grad_l * gram, axis=1)
    grad_beta += tl.sum(tl.where(times[:, None] == times[None, :], z, 0.0), axis=1)
    tl.store(grad_gram_ptr + matrix_offsets, grad_gram, mask=strict_lower)
    tl.store(grad_beta_ptr + token_offsets, grad_beta, mask=time_mask)


@triton.autotune(
    configs=_warp_stage_configs(), key=["H", "K", "NUM_COL_BLOCKS", "PSEUDO_PARTS"],
    # The transitions are overwritten in place with their adjoints.
    restore_value=["trans_ptr"],
)
@triton.jit
def _phase_linoss_varlen_wy_backward_factors_kernel(
    q_ptr, k_ptr, trans_ptr, plane,
    cu_seqlens_ptr, micro_indices_ptr,
    grad_qbar_part_ptr, grad_lambda_ptr, grad_frame_part_ptr,
    grad_interaction_part_ptr, grad_gram_ptr, grad_end_key_part_ptr,
    grad_q_ptr, grad_k_ptr,
    H: tl.constexpr, K: tl.constexpr, MICRO_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr, NUM_COL_BLOCKS: tl.constexpr,
    PSEUDO_PARTS: tl.constexpr,
):
    """Differentiate direct damped products; no inverse-prefix cancellation.

    Adjoints run downward in t: G[t, s] = local_s(t) + T[t+1].T G[t+1, s]
    for each source interval, and likewise dF[t] for the prefix frame F[t].
    V[t, s] = T[t] ... T[s+1] k[s] and F[t] = T[t] ... T[0] only have stable
    upward recurrences, so V[t-1, :] and F[t-1] are replayed instead of
    inverting T: from k and I, or from the checkpoints at t = 3, 7, 11 taken
    in one upward pass. Tiles are [state, source] so every source contraction
    stays inside a warp. Value-column partials are summed as they are loaded.

    T is read from the materialized [4, N, H, K] planes at trans_ptr, and each
    token's transition adjoint E = dL/dT overwrites its own T in place: the
    targets run downward and every replay only reads T[step] for step below
    the current target, so T[target] is dead once E[target] is known.
    _phase_linoss_transport_backward_kernel chains E to the gates and rates.
    """
    tl.static_assert(MICRO_SIZE == 16)
    factor_group = tl.program_id(0)
    head = factor_group % H
    packed_micro = factor_group // H
    batch = tl.load(micro_indices_ptr + packed_micro * 2).to(tl.int32)
    micro = tl.load(micro_indices_ptr + packed_micro * 2 + 1).to(tl.int32)
    times = tl.arange(0, MICRO_SIZE)
    rows = tl.arange(0, BLOCK_K)
    rmask = rows < K
    seq_start = tl.load(cu_seqlens_ptr + batch).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + batch + 1).to(tl.int32)
    local_start = micro * MICRO_SIZE
    valid_len = tl.minimum(seq_end - seq_start - local_start, MICRO_SIZE)
    token_base = seq_start + local_start
    tile_mask = rmask[:, None] & (times < valid_len)[None, :]
    key_offsets = ((token_base + times[None, :]) * H + head) * (2 * K) + rows[:, None]
    vector_base = factor_group * MICRO_SIZE * (2 * K)
    matrix_base = factor_group * MICRO_SIZE * MICRO_SIZE

    k_y = tl.load(k_ptr + key_offsets, mask=tile_mask, other=0.0).to(tl.float32)
    k_p = tl.load(k_ptr + key_offsets + K, mask=tile_mask, other=0.0).to(tl.float32)
    one = tl.full((BLOCK_K,), 1.0, tl.float32)
    zero = tl.zeros((BLOCK_K,), tl.float32)
    # (V, F) before T[0]: no interval has advanced yet and F is the identity.
    initial = (k_y, k_p, one, zero, zero, one)
    # Checkpoints of (V, F) after T[3], T[7] and T[11], from one upward pass.
    c3 = _phase_linoss_replay_loaded_2x2(
        *initial, trans_ptr, plane,
        token_base, head, rows, rmask, valid_len, times, 0, 4, H, K)
    c7 = _phase_linoss_replay_loaded_2x2(
        *c3, trans_ptr, plane,
        token_base, head, rows, rmask, valid_len, times, 4, 8, H, K)
    c11 = _phase_linoss_replay_loaded_2x2(
        *c7, trans_ptr, plane,
        token_base, head, rows, rmask, valid_len, times, 8, 12, H, K)

    gy = tl.zeros((BLOCK_K, MICRO_SIZE), tl.float32)
    gp = tl.zeros((BLOCK_K, MICRO_SIZE), tl.float32)
    for part in tl.static_range(PSEUDO_PARTS):
        part_offsets = (
            ((factor_group * PSEUDO_PARTS + part) * MICRO_SIZE + times[None, :]) * (2 * K)
            + rows[:, None]
        )
        gy += tl.load(grad_end_key_part_ptr + part_offsets, mask=tile_mask, other=0.0).to(tl.float32)
        gp += tl.load(grad_end_key_part_ptr + part_offsets + K, mask=tile_mask, other=0.0).to(tl.float32)
    # The frame adjoint enters at the last row; padded rows are identities.
    h00 = zero
    h01 = zero
    h10 = zero
    h11 = zero
    for col_block in tl.static_range(NUM_COL_BLOCKS):
        frame_base = ((factor_group * NUM_COL_BLOCKS + col_block) * K + rows) * 4
        h00 += tl.load(grad_frame_part_ptr + frame_base, mask=rmask, other=0.0).to(tl.float32)
        h01 += tl.load(grad_frame_part_ptr + frame_base + 1, mask=rmask, other=0.0).to(tl.float32)
        h10 += tl.load(grad_frame_part_ptr + frame_base + 2, mask=rmask, other=0.0).to(tl.float32)
        h11 += tl.load(grad_frame_part_ptr + frame_base + 3, mask=rmask, other=0.0).to(tl.float32)
    # T[t+1] for the adjoint step is the previous (later) target's T[t].
    n00 = one
    n01 = zero
    n10 = zero
    n11 = one
    for reverse_block in tl.static_range(4):
        block = 3 - reverse_block
        if block == 3:
            base = c11
        elif block == 2:
            base = c7
        elif block == 1:
            base = c3
        else:
            base = initial
        for reverse_offset in range(4):
            target = 4 * block + 3 - reverse_offset
            target_valid = target < valid_len
            row_mask = rmask & target_valid
            row_key = ((token_base + target) * H + head) * (2 * K) + rows
            row_param = ((token_base + target) * H + head) * K + rows
            # Issue this row's loads before any compute or store.
            row_vector = vector_base + target * (2 * K) + rows
            dly = tl.load(grad_lambda_ptr + row_vector, mask=row_mask, other=0.0)
            dlp = tl.load(grad_lambda_ptr + row_vector + K, mask=row_mask, other=0.0)
            dqby = zero
            dqbp = zero
            for col_block in tl.static_range(NUM_COL_BLOCKS):
                row_part = (
                    (factor_group * NUM_COL_BLOCKS + col_block) * MICRO_SIZE + target
                ) * (2 * K) + rows
                dqby += tl.load(grad_qbar_part_ptr + row_part, mask=row_mask, other=0.0).to(tl.float32)
                dqbp += tl.load(grad_qbar_part_ptr + row_part + K, mask=row_mask, other=0.0).to(tl.float32)
            qy_t = tl.load(q_ptr + row_key, mask=row_mask, other=0.0).to(tl.float32)
            qp_t = tl.load(q_ptr + row_key + K, mask=row_mask, other=0.0).to(tl.float32)
            ky_t = tl.load(k_ptr + row_key, mask=row_mask, other=0.0).to(tl.float32)
            kp_t = tl.load(k_ptr + row_key + K, mask=row_mask, other=0.0).to(tl.float32)
            gi = tl.zeros((MICRO_SIZE,), tl.float32)
            for part in tl.static_range(PSEUDO_PARTS):
                gi += tl.load(
                    grad_interaction_part_ptr
                    + ((factor_group * PSEUDO_PARTS + part) * MICRO_SIZE + target) * MICRO_SIZE
                    + times,
                    mask=(times <= target) & target_valid, other=0.0).to(tl.float32)
            gg = tl.load(grad_gram_ptr + matrix_base + target * MICRO_SIZE + times,
                         mask=(times < target) & target_valid, other=0.0)

            next_gy = n00[:, None] * gy + n10[:, None] * gp + qy_t[:, None] * gi[None, :] + ky_t[:, None] * gg[None, :]
            gp = n01[:, None] * gy + n11[:, None] * gp + qp_t[:, None] * gi[None, :] + kp_t[:, None] * gg[None, :]
            gy = next_gy
            next_h00 = n00 * h00 + n10 * h10 + qy_t * dqby + ky_t * dly
            next_h01 = n00 * h01 + n10 * h11 + qy_t * dqbp + ky_t * dlp
            h10 = n01 * h00 + n11 * h10 + qp_t * dqby + kp_t * dly
            h11 = n01 * h01 + n11 * h11 + qp_t * dqbp + kp_t * dlp
            h00 = next_h00
            h01 = next_h01

            # V[t - 1, :] and F[t - 1], replayed from this block's checkpoint.
            vy, vp, f00, f01, f10, f11 = _phase_linoss_replay_loaded_2x2(
                *base, trans_ptr, plane,
                token_base, head, rows, rmask, valid_len, times, 4 * block, target,
                H, K)
            m00, m01, m10, m11 = _phase_linoss_load_transition(
                trans_ptr, plane, token_base + target, head, rows, row_mask, H, K)
            n00 = m00
            n01 = m01
            n10 = m10
            n11 = m11
            started = (times < target)[None, :]
            pvy = vy
            pvp = vp
            vy = tl.where(started, m00[:, None] * pvy + m01[:, None] * pvp, pvy)
            vp = tl.where(started, m10[:, None] * pvy + m11[:, None] * pvp, pvp)
            g00 = m00 * f00 + m01 * f10
            g01 = m00 * f01 + m01 * f11
            g10 = m10 * f00 + m11 * f10
            g11 = m10 * f01 + m11 * f11

            target_col = (times == target)[None, :]
            tl.store(grad_q_ptr + row_key,
                     g00 * dqby + g01 * dqbp + tl.sum(vy * gi[None, :], axis=1), mask=row_mask)
            tl.store(grad_q_ptr + row_key + K,
                     g10 * dqby + g11 * dqbp + tl.sum(vp * gi[None, :], axis=1), mask=row_mask)
            tl.store(grad_k_ptr + row_key,
                     g00 * dly + g01 * dlp
                     + tl.sum(vy * gg[None, :] + tl.where(target_col, gy, 0.0), axis=1),
                     mask=row_mask)
            tl.store(grad_k_ptr + row_key + K,
                     g10 * dly + g11 * dlp
                     + tl.sum(vp * gg[None, :] + tl.where(target_col, gp, 0.0), axis=1),
                     mask=row_mask)
            # Only T[source+1:] belongs to an interval. The inclusive source
            # diagonal depends on k[source] and has exactly zero transition adjoint.
            e00 = h00 * f00 + h01 * f01 + tl.sum(tl.where(started, gy * pvy, 0.0), axis=1)
            e01 = h00 * f10 + h01 * f11 + tl.sum(tl.where(started, gy * pvp, 0.0), axis=1)
            e10 = h10 * f00 + h11 * f01 + tl.sum(tl.where(started, gp * pvy, 0.0), axis=1)
            e11 = h10 * f10 + h11 * f11 + tl.sum(tl.where(started, gp * pvp, 0.0), axis=1)
            # E[target] replaces T[target]; no later (smaller) target reads it.
            tl.store(trans_ptr + row_param, e00, mask=row_mask)
            tl.store(trans_ptr + plane + row_param, e01, mask=row_mask)
            tl.store(trans_ptr + 2 * plane + row_param, e10, mask=row_mask)
            tl.store(trans_ptr + 3 * plane + row_param, e11, mask=row_mask)


class _Parallel_Delta_Phase_Oscillator_Triton(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        beta,
        y0,
        p0,
        g,
        clock_gate,
        rates,
        cu_seqlens,
        chunk_size,
        scale,
        transport_cfg,
    ):
        transport, a_per_osc, clock_per_osc, has_clock, arg_max = transport_cfg
        kernel_cfg = dict(
            TRANSPORT=int(transport), A_PER_OSC=bool(a_per_osc),
            CLOCK_PER_OSC=bool(clock_per_osc), HAS_CLOCK=bool(has_clock), ARG_MAX=float(arg_max),
        )
        # Supply a valid pointer when HAS_CLOCK disables the optional clock.
        clock_arg = q if clock_gate is None else clock_gate
        H_, K_ = q.shape[1], q.shape[2] // 2
        V_ = v.shape[2]
        Bsz = cu_seqlens.numel() - 1
        seq_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        max_seqlen = int(seq_lengths.max().item())

        output = torch.empty_like(v)
        y_final = torch.empty_like(y0)
        p_final = torch.empty_like(p0)

        block_k = triton.next_power_of_2(K_)
        if not (
            K_ > 0
            and (K_ == 16 or (K_ % 32 == 0 and K_ <= 256))
            and V_ == 2 * K_
            and int(chunk_size) % 16 == 0
        ):
            raise ValueError(
                "parallel_rnn requires state dim K == 16 or a multiple of 32 "
                "in [32, 256], q/k head dim == value dim V == 2K, and "
                "chunk_size divisible by 16; got "
                f"K={K_}, V={V_}, chunk_size={chunk_size}."
            )
        micro_size = 16
        num_micro_max = triton.cdiv(max_seqlen, micro_size)
        micro_counts = torch.div(
            seq_lengths + micro_size - 1,
            micro_size,
            rounding_mode="floor",
        ).to(torch.int32)
        micro_offsets = torch.cat(
            (
                torch.zeros(1, device=q.device, dtype=torch.int32),
                torch.cumsum(micro_counts, dim=0, dtype=torch.int32),
            )
        )
        num_micro_total = int(micro_offsets[-1].item())
        micro_indices = torch.empty(
            (num_micro_total, 2),
            device=q.device,
            dtype=torch.int32,
        )
        _phase_linoss_prepare_micro_indices_kernel[(Bsz * num_micro_max,)](
            cu_seqlens,
            micro_offsets,
            micro_indices,
            NUM_MICRO_MAX=int(num_micro_max),
            MICRO_SIZE=micro_size,
            num_warps=1,
        )
        vector_shape = (num_micro_total, H_, micro_size, 2 * K_)
        matrix_shape = (num_micro_total, H_, micro_size, micro_size)
        # Use BF16 factor storage and Tensor Core operands for throughput.
        # Transition products, triangular solves, state carries, and final
        # factor-adjoint reductions remain FP32.
        q_bar = torch.empty(vector_shape, device=q.device, dtype=torch.bfloat16)
        lambda_raw = torch.empty(vector_shape, device=q.device, dtype=torch.bfloat16)
        w = torch.empty(vector_shape, device=q.device, dtype=torch.bfloat16)
        end_key = torch.empty(vector_shape, device=q.device, dtype=torch.bfloat16)
        interaction = torch.empty(matrix_shape, device=q.device, dtype=torch.float32)
        gram = torch.empty(matrix_shape, device=q.device, dtype=torch.float32)
        transform = torch.empty(matrix_shape, device=q.device, dtype=torch.float32)
        frame = torch.empty(
            (num_micro_total, H_, K_, 4),
            device=q.device,
            dtype=torch.float32,
        )
        pseudo = torch.empty(v.shape, device=v.device, dtype=torch.bfloat16)
        factor_grid = (num_micro_total * H_,)
        _phase_linoss_varlen_wy_factor_kernel[factor_grid](
            q,
            k,
            g,
            clock_arg,
            rates,
            cu_seqlens,
            micro_indices,
            q_bar,
            lambda_raw,
            end_key,
            interaction,
            gram,
            frame,
            H_,
            K_,
            MICRO_SIZE=micro_size,
            BLOCK_K=block_k,
            **kernel_cfg,
        )
        _phase_linoss_varlen_wy_solve_kernel[factor_grid](
            beta,
            cu_seqlens,
            micro_indices,
            lambda_raw,
            gram,
            w,
            transform,
            H_,
            K_,
            MICRO_SIZE=micro_size,
            BLOCK_K=block_k,
            num_warps=1,
        )
        apply_grid = lambda meta: (Bsz * H_ * (V_ // meta["COLS"]),)
        _phase_linoss_varlen_wy_apply_kernel[apply_grid](
            v,
            cu_seqlens,
            micro_offsets,
            y0,
            p0,
            q_bar,
            w,
            end_key,
            interaction,
            transform,
            frame,
            output,
            y_final,
            p_final,
            pseudo,
            H_,
            K_,
            V_,
            float(scale),
            MICRO_SIZE=micro_size,
            BLOCK_K=block_k,
        )
        # q_bar, lambda_raw, frame (prefix frames) and w, transform (the
        # solve) are cheap to rebuild, so only the factors that need the
        # interval tiles or the state pass are kept for the backward.
        ctx.block_factors = (
            end_key,
            interaction,
            gram,
            pseudo,
            micro_offsets,
            micro_indices,
        )
        ctx.num_micro_total = num_micro_total
        ctx.micro_size = micro_size

        ctx.save_for_backward(
            q,
            k,
            v,
            beta,
            y0,
            p0,
            g,
            clock_gate,
            rates,
            cu_seqlens,
        )
        ctx.scale = float(scale)
        ctx.batch_size = int(Bsz)
        ctx.kernel_cfg = kernel_cfg
        return output, y_final, p_final

    @staticmethod
    def backward(ctx, grad_output, grad_y_final, grad_p_final):
        (
            q,
            k,
            v,
            beta,
            y0,
            p0,
            g,
            clock_gate,
            rates,
            cu_seqlens,
        ) = ctx.saved_tensors
        needs_grad = ctx.needs_input_grad[:9]

        if not any(needs_grad):
            return (None,) * 13
        kernel_cfg = ctx.kernel_cfg

        H_, K_ = q.shape[1], q.shape[2] // 2
        V_ = v.shape[2]
        Bsz = ctx.batch_size
        block_k = triton.next_power_of_2(K_)

        if grad_output is None:
            grad_output = torch.zeros_like(v)
        grad_output = grad_output.contiguous()

        if grad_y_final is None:
            gy_curr = torch.zeros((Bsz, H_, K_, V_), device=q.device, dtype=torch.float32)
        else:
            gy_curr = grad_y_final.contiguous().to(torch.float32).clone()
        if grad_p_final is None:
            gp_curr = torch.zeros_like(gy_curr)
        else:
            gp_curr = grad_p_final.contiguous().to(torch.float32).clone()

        (
            end_key,
            interaction,
            gram,
            pseudo,
            micro_offsets,
            micro_indices,
        ) = ctx.block_factors
        ctx.block_factors = None
        num_micro_total = ctx.num_micro_total
        micro_size = ctx.micro_size
        factor_grid = (num_micro_total * H_,)
        vector_shape = (num_micro_total, H_, micro_size, 2 * K_)
        q_bar = torch.empty(vector_shape, device=q.device, dtype=torch.bfloat16)
        lambda_raw = torch.empty(vector_shape, device=q.device, dtype=torch.bfloat16)
        w = torch.empty(vector_shape, device=q.device, dtype=torch.bfloat16)
        transform = torch.empty_like(gram)
        frame = torch.empty((num_micro_total, H_, K_, 4), device=q.device, dtype=torch.float32)
        clock_arg = q if clock_gate is None else clock_gate
        _phase_linoss_varlen_wy_frame_kernel[factor_grid](
            q, k, g, clock_arg, rates, cu_seqlens, micro_indices,
            q_bar, lambda_raw, frame,
            H_, K_, MICRO_SIZE=micro_size, BLOCK_K=block_k, **kernel_cfg,
            num_warps=1,
        )
        _phase_linoss_varlen_wy_solve_kernel[factor_grid](
            beta, cu_seqlens, micro_indices, lambda_raw, gram, w, transform,
            H_, K_, MICRO_SIZE=micro_size, BLOCK_K=block_k,
            num_warps=1,
        )
        gy_micro = torch.empty(
            (num_micro_total, H_, K_, V_), device=q.device, dtype=torch.bfloat16
        )
        gp_micro = torch.empty_like(gy_micro)
        # Wider value blocks mean fewer programs re-reading the same microblock
        # factors (16 columns left this pass L2 bound); on A100 64 columns
        # beat 32 at K=64. The width and warps are now autotuned per GPU.
        state_grid = lambda meta: (Bsz * H_ * (V_ // meta["COLS"]),)
        _phase_linoss_varlen_wy_backward_state_kernel[state_grid](
            cu_seqlens,
            micro_offsets,
            q_bar,
            w,
            end_key,
            interaction,
            frame,
            grad_output,
            gy_curr,
            gp_curr,
            gy_micro,
            gp_micro,
            gy_curr,
            gp_curr,
            H_,
            K_,
            V_,
            ctx.scale,
            MICRO_SIZE=micro_size,
            BLOCK_K=block_k,
        )
        del q_bar, w

        # Narrow value tiles keep large state dimensions within the register
        # and shared-memory limits.
        local_cols = 32 if K_ in (32, 64) else 16
        local_num_col_blocks = V_ // local_cols
        # At K in (32, 64) one pseudo part per microblock is 1.4 ms faster
        # than two. Kept in FP32 it costs the same bytes as two BF16 parts
        # (so peak memory is unchanged) and drops a BF16 rounding of the
        # end-key and interaction adjoints; as one BF16 part the gate and
        # clock-scale gradients lost 1.6-2.6x accuracy against serial_rnn.
        pseudo_value_blocks_per_part = (
            local_num_col_blocks if K_ in (32, 64) else 2
        )
        pseudo_part_dtype = (
            torch.float32 if pseudo_value_blocks_per_part == local_num_col_blocks
            else torch.bfloat16
        )
        pseudo_num_parts = (
            local_num_col_blocks // pseudo_value_blocks_per_part
        )
        factor_vector_part_shape = (
            num_micro_total,
            H_,
            local_num_col_blocks,
            micro_size,
            2 * K_,
        )
        pseudo_vector_part_shape = (
            num_micro_total,
            H_,
            pseudo_num_parts,
            micro_size,
            2 * K_,
        )
        grad_end_key_part = torch.empty(
            pseudo_vector_part_shape, device=q.device, dtype=pseudo_part_dtype
        )
        factor_matrix_part_shape = (
            num_micro_total,
            H_,
            local_num_col_blocks,
            micro_size,
            micro_size,
        )
        pseudo_matrix_part_shape = (
            num_micro_total,
            H_,
            pseudo_num_parts,
            micro_size,
            micro_size,
        )
        grad_interaction_part = torch.empty(
            pseudo_matrix_part_shape, device=q.device, dtype=pseudo_part_dtype
        )
        local_grid = (num_micro_total * H_ * pseudo_num_parts,)
        _phase_linoss_varlen_wy_backward_apply_pseudo_kernel[local_grid](
            pseudo,
            cu_seqlens,
            micro_indices,
            grad_output,
            gy_micro,
            gp_micro,
            grad_end_key_part,
            grad_interaction_part,
            H_,
            K_,
            V_,
            ctx.scale,
            MICRO_SIZE=micro_size,
            NUM_COL_BLOCKS=pseudo_num_parts,
            VALUE_BLOCKS_PER_PART=pseudo_value_blocks_per_part,
            BLOCK_K=block_k,
            COLS=local_cols,
            num_warps=2,
        )
        grad_qbar_part = torch.empty(
            factor_vector_part_shape, device=q.device, dtype=torch.bfloat16
        )
        grad_w_part = torch.empty_like(grad_qbar_part)
        grad_frame_part = torch.empty(
            (num_micro_total, H_, local_num_col_blocks, K_, 4),
            device=q.device,
            dtype=torch.bfloat16,
        )
        grad_transform_part = torch.empty(
            factor_matrix_part_shape, device=q.device, dtype=torch.bfloat16
        )
        grad_v = torch.empty(v.shape, device=v.device, dtype=v.dtype)
        recompute_grid = (Bsz * H_ * local_num_col_blocks,)
        _phase_linoss_varlen_wy_backward_apply_recompute_kernel[recompute_grid](
            v,
            cu_seqlens,
            micro_offsets,
            y0,
            p0,
            grad_output,
            gy_micro,
            gp_micro,
            end_key,
            interaction,
            transform,
            frame,
            pseudo,
            grad_v,
            grad_qbar_part,
            grad_w_part,
            grad_frame_part,
            grad_transform_part,
            H_,
            K_,
            V_,
            ctx.scale,
            MICRO_SIZE=micro_size,
            NUM_COL_BLOCKS=local_num_col_blocks,
            BLOCK_K=block_k,
            COLS=local_cols,
        )
        del (
            gy_micro,
            gp_micro,
            end_key,
            interaction,
            pseudo,
            micro_offsets,
        )
        grad_gram = torch.empty(
            (num_micro_total, H_, micro_size, micro_size),
            device=q.device,
            dtype=torch.float32,
        )
        grad_beta = torch.empty(beta.shape, device=beta.device, dtype=beta.dtype)
        grad_lambda = torch.empty(
            lambda_raw.shape, device=q.device, dtype=torch.float32
        )
        _phase_linoss_varlen_wy_backward_solve_kernel[factor_grid](
            beta,
            cu_seqlens,
            micro_indices,
            gram,
            transform,
            lambda_raw,
            grad_transform_part,
            grad_w_part,
            grad_gram,
            grad_beta,
            grad_lambda,
            H_,
            K_,
            MICRO_SIZE=micro_size,
            BLOCK_K=block_k,
            NUM_COL_BLOCKS=local_num_col_blocks,
            num_warps=1,
        )
        del grad_transform_part, grad_w_part, gram, transform, lambda_raw

        grad_q = torch.empty_like(q)
        grad_k = torch.empty_like(k)
        grad_g = torch.empty_like(g, dtype=torch.float32)
        # Retention/clock gate adjoints and per-microblock rate partials.
        grad_clock = grad_g if clock_gate is None else torch.empty_like(clock_gate, dtype=torch.float32)
        # Build every T once; the factor adjoint replays read it, then
        # overwrite it in place with dL/dT for the gate chain rule.
        num_tokens = q.shape[0]
        plane = num_tokens * H_ * K_
        trans = torch.empty((4, num_tokens, H_, K_), device=q.device, dtype=torch.float32)
        cfg = _GATE_PASS_CFG
        _phase_linoss_transitions_kernel[
            (triton.cdiv(num_tokens, cfg["trans_tokens"]) * H_,)
        ](
            g, clock_arg, rates, trans, num_tokens, plane,
            H_, K_, BLOCK_K=block_k, TOKENS=cfg["trans_tokens"], **kernel_cfg,
            num_warps=cfg["trans_warps"],
        )
        # Adjoints contract only over time; each program owns all of a
        # microblock's state rows, so no reduction buffer is needed.
        _phase_linoss_varlen_wy_backward_factors_kernel[factor_grid](
            q, k, trans, plane, cu_seqlens, micro_indices,
            grad_qbar_part, grad_lambda, grad_frame_part,
            grad_interaction_part, grad_gram, grad_end_key_part,
            grad_q, grad_k,
            H_, K_, MICRO_SIZE=micro_size, BLOCK_K=block_k,
            NUM_COL_BLOCKS=local_num_col_blocks, PSEUDO_PARTS=pseudo_num_parts,
        )
        num_gate_blocks = triton.cdiv(num_tokens, cfg["bwd_tokens"])
        grad_rates = torch.empty(
            (num_gate_blocks * H_, NUM_FUSED_RATES, K_), device=q.device, dtype=torch.float32)
        _phase_linoss_transport_backward_kernel[(num_gate_blocks * H_,)](
            g, clock_arg, rates, trans, num_tokens, plane,
            grad_g, grad_clock, grad_rates,
            H_, K_, BLOCK_K=block_k, TOKENS=cfg["bwd_tokens"], SUB_TOKENS=cfg["bwd_sub"],
            **kernel_cfg,
            num_warps=cfg["bwd_warps"],
        )
        del trans
        grad_rates = grad_rates.view(num_gate_blocks, H_, NUM_FUSED_RATES, K_).sum(0).transpose(0, 1)
        grad_g = grad_g.to(g.dtype)
        grad_clock = None if clock_gate is None else grad_clock.to(clock_gate.dtype)

        result = [
            grad_q if needs_grad[0] else None,
            grad_k if needs_grad[1] else None,
            grad_v.to(v.dtype) if needs_grad[2] else None,
            grad_beta.to(beta.dtype) if needs_grad[3] else None,
            gy_curr if needs_grad[4] else None,
            gp_curr if needs_grad[5] else None,
            grad_g if needs_grad[6] else None,
            grad_clock if needs_grad[7] else None,
            grad_rates if needs_grad[8] else None,
        ]
        return (*result, None, None, None, None)


@torch.compiler.disable
def delta_phase_oscillator_fused_transport(
    q,
    k,
    v,
    beta,
    y0,
    z0,
    g,
    clock_gate,
    rates,
    cu_seqlens,
    chunk_size,
    transport,
    arg_max=15.0,
):
    """Chunked delta oscillator whose transitions are built inside the kernels.

    Instead of per-token ``a/b/c/d/log_decay`` it takes the gates and
    builds every transition in registers in the forward. Backward builds a
    temporary buffer reused for transition adjoints.

    g:          (B*N, H, K) or (B*N, H), raw retention gate (before dt_bias)
    clock_gate: (B*N, H, K) or (B*N, H), activated clock gate; None for one
    rates:      (6, H, K) fp32 omega, mu, nu, guard, dt_bias, alpha, with the
                clock scale folded into the first four (see ``parallel_rnn``)
    transport:  ``"so2"`` (mu/nu ignored) or ``"sl2"``
    """
    if transport not in ("so2", "sl2"):
        raise ValueError(f"transport must be 'so2' or 'sl2', got {transport!r}.")
    assert q.dtype == k.dtype == v.dtype and q.dtype != torch.float32
    assert q.shape == k.shape and q.shape[:3] == v.shape[:3] and beta.shape == q.shape[:3]
    Bsz, N, H_, K2_ = q.shape
    K_ = K2_ // 2
    V_ = v.shape[-1]
    if int(chunk_size) <= 0 or int(chunk_size) % 16 != 0:
        raise ValueError(f"chunk_size must be a positive multiple of 16; got {chunk_size}.")
    if not (K_ == 16 or (K_ % 32 == 0 and 32 <= K_ <= 256)) or V_ != 2 * K_:
        raise ValueError(
            "parallel_rnn requires state dim K == 16 or a multiple of 32 in [32, 256] "
            f"and q/k head dim == value dim V == 2K; got K={K_}, V={V_}."
        )
    tokens = Bsz * N

    def gate(x, name):
        if x.shape == (tokens, H_, K_):
            return x.contiguous(), True
        if x.shape == (tokens, H_):
            return x.contiguous(), False
        raise ValueError(f"{name} must be [B*N, H, K] or [B*N, H]; got {tuple(x.shape)}.")

    g, a_per_osc = gate(g, "g")
    clock_per_osc = True
    if clock_gate is not None:
        clock_gate, clock_per_osc = gate(clock_gate, "clock_gate")
    if rates.shape != (NUM_FUSED_RATES, H_, K_):
        raise ValueError(f"rates must be [6, H, K]; got {tuple(rates.shape)}.")
    rates = rates.float().contiguous()

    q = q.reshape(tokens, H_, K2_).contiguous()
    k = k.reshape(tokens, H_, K2_).contiguous()
    v = v.reshape(tokens, H_, V_).contiguous()
    beta = beta.reshape(tokens, H_).contiguous()
    if cu_seqlens is None:
        cu_seqlens = torch.arange(0, (Bsz + 1) * N, N, dtype=torch.int32, device=q.device)
    else:
        assert Bsz == 1, "When cu_seqlens is provided, leading batch dim must be 1."
    cu_seqlens = cu_seqlens.contiguous().to(torch.int32)
    if y0.dim() == 3 and z0.dim() == 3:
        expand_dim = cu_seqlens.numel() - 1
        y0 = y0.unsqueeze(0).expand(expand_dim, -1, -1, -1)
        z0 = z0.unsqueeze(0).expand(expand_dim, -1, -1, -1)
    expected_state_shape = (cu_seqlens.numel() - 1, H_, K_, V_)
    if y0.shape != expected_state_shape or z0.shape != expected_state_shape:
        raise ValueError(f"y0/z0 must have shape {expected_state_shape}.")

    code = TRANSPORT_SL2 if transport == "sl2" else TRANSPORT_SO2
    cfg = (code, a_per_osc, clock_per_osc, clock_gate is not None, float(arg_max))
    output, y_final, z_final = _Parallel_Delta_Phase_Oscillator_Triton.apply(
        q, k, v, beta, y0.contiguous(), z0.contiguous(),
        g, clock_gate, rates,
        cu_seqlens, chunk_size, k.shape[-1] ** -0.5, cfg,
    )
    return output.reshape(Bsz, N, H_, V_), y_final, z_final


def parallel_rnn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    y0: torch.Tensor,
    z0: torch.Tensor,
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
    cu_seqlens: Optional[torch.Tensor] = None,
):
    """Chunked transported delta rule with the transport built in-kernel.

    Like ``chunk_kda`` with ``use_gate_in_kernel=True``, the kernel takes the
    gates and their parameters instead of precomputed per-token transitions,
    so no per-token ``a/b/c/d/log_retention`` is materialized or saved:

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
    y0/z0: float32 states, ``[N_seq, H, m, V]`` or shared ``[H, m, V]``.
    Returns ``(output, y_final, z_final)``; q/k normalization belongs to the caller.
    """
    if not q.is_cuda:
        raise RuntimeError("parallel_rnn requires CUDA tensors.")
    if (phi is None) != (psi is None):
        raise ValueError("phi and psi must be given together (ODN-SL(2)) or both omitted.")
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
    omega = omega.float().reshape(num_heads, m)
    scale = clock_scale.float().reshape(num_heads, 1)
    zeros = torch.zeros_like(omega)
    if phi is None:
        mu = nu = guard = zeros
    else:
        phi = phi.float().reshape(num_heads, m)
        psi = psi.float().reshape(num_heads, m)
        mu, nu = omega * phi, omega * psi
        guard = sl2_guard_rate(omega, phi, psi) if hyperbolic_guard else zeros
    dt_bias = dt_bias.float().reshape(num_heads, -1).expand(num_heads, m)
    alpha = A_log.float().exp().reshape(num_heads, 1).expand(num_heads, m)
    rates = torch.stack((omega * scale, mu * scale, nu * scale, guard * scale, dt_bias, alpha))

    if cu_seqlens is not None:
        torch._assert_async(
            cu_seqlens[-1] == num_tokens,
            "cu_seqlens must describe all packed tokens in q/k/v",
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
    return output.to(q.dtype), y, z
