"""Pack transport parameters without a graph of tiny CUDA operations."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pack_rates(W, S, P, Z, A, D, R, M: tl.constexpr, H: tl.constexpr,
                KIND: tl.constexpr, GUARD: tl.constexpr, LOG: tl.constexpr,
                SHARED_DT: tl.constexpr, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    off, valid = h * M + j, j < M
    w = tl.load(W + off, valid, 0).to(tl.float32)
    s = tl.load(S + h).to(tl.float32)
    if LOG:
        w, s = libdevice.exp(w), libdevice.exp(s)
    mu, nu, guard = tl.full((BLOCK,), 0, tl.float32), tl.full((BLOCK,), 0, tl.float32), tl.full((BLOCK,), 0, tl.float32)
    if KIND != 0:
        p = tl.load(P + off, valid, 0).to(tl.float32)
        z = tl.load(Z + off, valid, 0).to(tl.float32)
        if KIND == 1:
            mu, nu = w * p, w * z
            if GUARD:
                excess = tl.maximum(p * p + z * z - 1., 0.)
                guard = w * (libdevice.sqrt_rn(excess + 1.e-6) - 0.001)
        else:
            mu, nu = p, z
            if GUARD:
                excess = tl.maximum(p * p + z * z - w * w, 0.)
                guard = libdevice.sqrt_rn(excess + 1.e-6) - 0.001
    if SHARED_DT:
        dt = tl.load(D + h).to(tl.float32)
    else:
        dt = tl.load(D + off, valid, 0).to(tl.float32)
    alpha = libdevice.exp(tl.load(A + h).to(tl.float32))
    tl.store(R + off, w * s, valid)
    tl.store(R + H * M + off, mu * s, valid)
    tl.store(R + 2 * H * M + off, nu * s, valid)
    tl.store(R + 3 * H * M + off, guard * s, valid)
    tl.store(R + 4 * H * M + off, dt, valid)
    tl.store(R + 5 * H * M + off, alpha, valid)


@triton.jit
def _unpack_rates(W, S, P, Z, A, DR, DW, DS, DP, DZ, DA, DD,
                  M: tl.constexpr, H: tl.constexpr, KIND: tl.constexpr,
                  GUARD: tl.constexpr, LOG: tl.constexpr, SHARED_DT: tl.constexpr,
                  BLOCK: tl.constexpr):
    h = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    off, valid = h * M + j, j < M
    w = tl.load(W + off, valid, 0).to(tl.float32)
    s = tl.load(S + h).to(tl.float32)
    if LOG:
        w, s = libdevice.exp(w), libdevice.exp(s)
    r0 = tl.load(DR + off, valid, 0)
    r1 = tl.load(DR + H * M + off, valid, 0)
    r2 = tl.load(DR + 2 * H * M + off, valid, 0)
    r3 = tl.load(DR + 3 * H * M + off, valid, 0)
    dw, ds = r0 * s, r0 * w
    if KIND != 0:
        p = tl.load(P + off, valid, 0).to(tl.float32)
        z = tl.load(Z + off, valid, 0).to(tl.float32)
        if KIND == 1:
            dw = dw + r1 * s * p + r2 * s * z
            dp, dz = r1 * s * w, r2 * s * w
            ds = ds + r1 * (w * p) + r2 * (w * z)
            if GUARD:
                excess = p * p + z * z - 1.
                root = libdevice.sqrt_rn(tl.maximum(excess, 0.) + 1.e-6)
                guard_base = root - 0.001
                dw = dw + r3 * s * guard_base
                dbase = tl.where(excess > 0., r3 * s * w / root, 0.)
                dp, dz = dp + dbase * p, dz + dbase * z
                ds = ds + r3 * (w * guard_base)
        else:
            dp, dz = r1 * s, r2 * s
            ds = ds + r1 * p + r2 * z
            if GUARD:
                excess = p * p + z * z - w * w
                root = libdevice.sqrt_rn(tl.maximum(excess, 0.) + 1.e-6)
                dbase = tl.where(excess > 0., r3 * s / root, 0.)
                dp, dz, dw = dp + dbase * p, dz + dbase * z, dw - dbase * w
                ds = ds + r3 * (root - 0.001)
        tl.store(DP + off, dp, valid)
        tl.store(DZ + off, dz, valid)
    if LOG:
        dw = dw * w
    tl.store(DW + off, dw, valid)
    ds_head = tl.sum(tl.where(valid, ds, 0.), 0)
    if LOG:
        ds_head = ds_head * s
    tl.store(DS + h, ds_head)
    dr_dt = tl.load(DR + 4 * H * M + off, valid, 0)
    if SHARED_DT:
        tl.store(DD + h, tl.sum(dr_dt, 0))
    else:
        tl.store(DD + off, dr_dt, valid)
    dr_alpha = tl.load(DR + 5 * H * M + off, valid, 0)
    alpha = libdevice.exp(tl.load(A + h).to(tl.float32))
    tl.store(DA + h, tl.sum(dr_alpha, 0) * alpha)


class _PackRates(torch.autograd.Function):
    @staticmethod
    def forward(ctx, omega, scale, phi, psi, A_log, dt_bias, kind, guard, log_space):
        heads, m = omega.shape
        rates = torch.empty((6, heads, m), device=omega.device, dtype=torch.float32)
        ctx.options = dict(M=m, H=heads, KIND=kind, GUARD=guard, LOG=log_space,
                           SHARED_DT=dt_bias.numel() == heads, BLOCK=triton.next_power_of_2(m))
        # Disabling contraction preserves the FP32 guard near its parabolic boundary.
        _pack_rates[(heads,)](omega, scale, phi, psi, A_log, dt_bias, rates,
                             **ctx.options, num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(omega, scale, phi, psi, A_log, dt_bias)
        return rates

    @staticmethod
    def backward(ctx, grad_rates):
        omega, scale, phi, psi, A_log, dt_bias = ctx.saved_tensors
        grads = [torch.empty_like(x) if x is not None else None
                 for x in (omega, scale, phi, psi, A_log, dt_bias)]
        _unpack_rates[(omega.shape[0],)](
            omega, scale, phi, psi, A_log, grad_rates.contiguous(), *grads,
            **ctx.options, num_warps=4, enable_fp_fusion=False,
        )
        return (*grads, None, None, None)


def pack_rates(omega, clock_scale, phi, psi, A_log, dt_bias, transport,
               hyperbolic_guard=False, log_space=False):
    """Build [6, H, m] FP32 rates; log_space exponentiates omega and scale."""
    heads, m = omega.shape
    if clock_scale.numel() != heads or A_log.numel() != heads:
        raise ValueError("clock_scale and A_log must have one value per head.")
    if dt_bias.numel() not in (heads, heads * m):
        raise ValueError("dt_bias must have one value per head or per oscillator.")
    if transport != "so2" and (phi.numel() != heads * m or psi.numel() != heads * m):
        raise ValueError("phi and psi must have one value per oscillator.")
    inputs = (omega, clock_scale, phi, psi, A_log, dt_bias)
    inputs = tuple(x.contiguous() if x is not None else None for x in inputs)
    return _PackRates.apply(*inputs, {"so2": 0, "sl2": 1, "generic_sl2": 2}[transport],
                            hyperbolic_guard, log_space)
