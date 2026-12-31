import torch
import triton
import triton.language as tl


def _cols_per_program(value_dim: int) -> int:
    for cols in (16, 8, 4, 2, 1):
        if value_dim % cols == 0:
            return cols
    raise ValueError(f"Unsupported PhaseOscillator value_dim: {value_dim}")


@triton.jit
def _phase_linoss_dynamic_recurrent_forward_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    beta_ptr,
    y0_ptr,
    p0_ptr,
    a_ptr,
    b_ptr,
    c_ptr,
    d_ptr,
    cu_seqlens_ptr,
    out_ptr,
    y_out_ptr,
    p_out_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    SCALE: tl.constexpr,
    USE_DELTA_RULE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    col_block = pid % (V // COLS)
    bh = pid // (V // COLS)
    head = bh % H
    batch = bh // H

    rows = tl.arange(0, BLOCK_K)
    cols = col_block * COLS + tl.arange(0, COLS)
    rmask = rows < K
    cmask = cols < V
    state_mask = rmask[:, None] & cmask[None, :]

    state_base = ((batch * H + head) * K + rows[:, None]) * V + cols[None, :]
    seq_start = tl.load(cu_seqlens_ptr + batch).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + batch + 1).to(tl.int32)
    T_b = seq_end - seq_start

    y = tl.load(y0_ptr + state_base, mask=state_mask, other=0.0).to(tl.float32)
    p = tl.load(p0_ptr + state_base, mask=state_mask, other=0.0).to(tl.float32)

    for t in tl.range(0, T_b, 1, num_stages=3):
        n = seq_start + t
        key_base = (n * H + head) * (2 * K)
        val_base = (n * H + head) * V

        k_cos = tl.load(k_ptr + key_base + rows, mask=rmask, other=0.0).to(tl.float32)
        k_sin = tl.load(k_ptr + key_base + K + rows, mask=rmask, other=0.0).to(tl.float32)
        q_cos = tl.load(q_ptr + key_base + rows, mask=rmask, other=0.0).to(tl.float32)
        q_sin = tl.load(q_ptr + key_base + K + rows, mask=rmask, other=0.0).to(tl.float32)
        v_t = tl.load(v_ptr + val_base + cols, mask=cmask, other=0.0).to(tl.float32)
        beta_t = tl.load(beta_ptr + n * H + head).to(tl.float32)

        dynamic_param_base = (n * H + head) * K + rows
        a = tl.load(a_ptr + dynamic_param_base, mask=rmask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + dynamic_param_base, mask=rmask, other=0.0).to(tl.float32)
        c = tl.load(c_ptr + dynamic_param_base, mask=rmask, other=0.0).to(tl.float32)
        d = tl.load(d_ptr + dynamic_param_base, mask=rmask, other=0.0).to(tl.float32)

        y_rotated = (a + c)[:, None] * y + (b - d)[:, None] * p
        p_rotated = -(b + d)[:, None] * y + (a - c)[:, None] * p

        residual = v_t
        if USE_DELTA_RULE:
            pred = tl.sum(
                k_cos[:, None] * y_rotated + k_sin[:, None] * p_rotated,
                axis=0,
            )
            residual = residual - pred

        update = beta_t * residual
        y = y_rotated + k_cos[:, None] * update[None, :]
        p = p_rotated + k_sin[:, None] * update[None, :]

        out_t = SCALE * tl.sum(q_cos[:, None] * y + q_sin[:, None] * p, axis=0)
        tl.store(out_ptr + val_base + cols, out_t, mask=cmask)

    tl.store(y_out_ptr + state_base, y, mask=state_mask)
    tl.store(p_out_ptr + state_base, p, mask=state_mask)


@torch.compiler.disable
def fused_recurrent_delta_phase_oscillator_dynamic_t(
    q,
    k,
    v,
    beta,
    y0,
    z0,
    a,
    b,
    c,
    d,
    cu_seqlens,
    use_delta_rule=True,
):
    """Forward-only recurrent dynamic-time phase oscillator kernel.

    This is the lightweight decode path.  It intentionally has no autograd
    wrapper; callers should use the PyTorch recurrent path when gradients are
    required.
    """

    if not q.is_cuda:
        raise RuntimeError(
            "fused_recurrent_delta_phase_oscillator_dynamic_t requires CUDA tensors."
        )
    assert q.shape == k.shape
    assert q.shape[:3] == v.shape[:3]
    assert beta.shape == q.shape[:3]
    if q.shape[-1] % 2 != 0:
        raise ValueError(
            "fused_recurrent_delta_phase_oscillator_dynamic_t requires an even q/k head dimension; "
            f"got {q.shape[-1]}."
        )

    scale = k.shape[-1] ** -0.5
    Bsz, N, H_, K2_ = q.shape
    K_ = K2_ // 2
    V_ = v.shape[-1]

    q = q.reshape(Bsz * N, H_, K2_)
    k = k.reshape(Bsz * N, H_, K2_)
    v = v.reshape(Bsz * N, H_, V_)
    beta = beta.reshape(Bsz * N, H_)

    if cu_seqlens is None:
        cu_seqlens = torch.arange(
            0, (Bsz + 1) * N, N, dtype=torch.int32, device=q.device
        )
    elif cu_seqlens[-1].item() != Bsz * N:
        raise ValueError(
            "cu_seqlens must describe all packed tokens in q/k/v; "
            f"got cu_seqlens[-1]={cu_seqlens[-1].item()} and q={tuple(q.shape)}."
        )

    if y0.dim() == 3 and z0.dim() == 3:
        expand_dim = cu_seqlens.numel() - 1
        y0 = y0.unsqueeze(0).expand(expand_dim, -1, -1, -1)
        z0 = z0.unsqueeze(0).expand(expand_dim, -1, -1, -1)

    expected_state_shape = (cu_seqlens.numel() - 1, H_, K_, V_)
    if y0.shape != expected_state_shape or z0.shape != expected_state_shape:
        raise ValueError(
            "y0/z0 must match the split q/k component dimension; "
            f"expected {expected_state_shape}, got y0={tuple(y0.shape)}, z0={tuple(z0.shape)}."
        )
    expected_param_shape = (Bsz * N, H_, K_)
    if (
        a.shape != expected_param_shape
        or b.shape != expected_param_shape
        or c.shape != expected_param_shape
        or d.shape != expected_param_shape
    ):
        raise ValueError(
            "Dynamic a/b/c/d must have one [H, K] matrix per token; "
            f"expected {expected_param_shape}, got a={tuple(a.shape)}, b={tuple(b.shape)}, "
            f"c={tuple(c.shape)}, d={tuple(d.shape)}."
        )

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    beta = beta.contiguous()
    y0 = y0.contiguous()
    z0 = z0.contiguous()
    a = a.contiguous()
    b = b.contiguous()
    c = c.contiguous()
    d = d.contiguous()
    cu_seqlens = cu_seqlens.contiguous().to(torch.int32)

    output = torch.empty_like(v)
    y_final = torch.empty_like(y0, dtype=torch.float32)
    z_final = torch.empty_like(z0, dtype=torch.float32)

    block_k = triton.next_power_of_2(K_)
    cols_per_program = _cols_per_program(V_)
    grid = ((cu_seqlens.numel() - 1) * H_ * (V_ // cols_per_program),)

    _phase_linoss_dynamic_recurrent_forward_kernel[grid](
        q,
        k,
        v,
        beta,
        y0,
        z0,
        a,
        b,
        c,
        d,
        cu_seqlens,
        output,
        y_final,
        z_final,
        H_,
        K_,
        V_,
        float(scale),
        bool(use_delta_rule),
        BLOCK_K=block_k,
        COLS=cols_per_program,
        num_warps=1,
    )
    output = output.reshape(Bsz, N, H_, V_)
    return output, y_final, z_final
