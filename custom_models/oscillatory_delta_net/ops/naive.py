import torch


def naive_recurrent_oscillatory_delta_rule(
    q,
    k,
    v,
    beta,
    a,
    b,
    c,
    d,
    y0,
    z0,
    cu_seqlens,
):
    """Token-by-token PyTorch reference of the transported delta rule.

    q/k:      (B, T, H, 2m), split into the two rows of every oscillator.
    v:        (B, T, H, V)
    beta:     (B, T, H)
    a/b/c/d:  (B*T, H, m), per-token transport with retention folded in.
    y0/z0:    (N, H, m, V) float32 state of the N sequences in ``cu_seqlens``.

    The 2x2 transport of oscillator r acts on state rows (y_r, z_r) as
    ``y' = (a+c) y + (b-d) z`` and ``z' = -(b+d) y + (a-c) z``.  Returns the
    output in the dtype of ``q`` and the final float32 ``(y, z)``.
    """
    orig_dtype = q.dtype
    output_shape = v.shape
    bsz, seqlen, num_heads, head_k_dim = q.shape

    q = q.reshape(bsz * seqlen, num_heads, head_k_dim).float()
    k = k.reshape(bsz * seqlen, num_heads, head_k_dim).float()
    v = v.reshape(bsz * seqlen, num_heads, v.shape[-1]).float()
    beta = beta.reshape(bsz * seqlen, num_heads).float()
    q = q * (head_k_dim ** -0.5)

    if cu_seqlens is None:
        cu_seqlens = torch.arange(bsz + 1, device=q.device, dtype=torch.long) * seqlen
    elif cu_seqlens[-1].item() != bsz * seqlen:
        raise ValueError(
            "cu_seqlens must describe all packed tokens in q/k/v; "
            f"got cu_seqlens[-1]={cu_seqlens[-1].item()} and v={tuple(output_shape)}"
        )

    key_y, key_z = k.chunk(2, dim=-1)
    query_y, query_z = q.chunk(2, dim=-1)

    outputs = []
    final_y = []
    final_z = []
    for seq in range(cu_seqlens.numel() - 1):
        yb = y0[seq]
        zb = z0[seq]
        for t in range(cu_seqlens[seq].item(), cu_seqlens[seq + 1].item()):
            a_t, b_t, c_t, d_t = (m[t].unsqueeze(-1) for m in (a, b, c, d))
            y_bar = (a_t + c_t) * yb + (b_t - d_t) * zb
            z_bar = -(b_t + d_t) * yb + (a_t - c_t) * zb

            pred = (
                torch.einsum("hd,hde->he", key_y[t], y_bar)
                + torch.einsum("hd,hde->he", key_z[t], z_bar)
            )
            residual = v[t] - pred
            beta_t = beta[t, :, None, None]
            yb = y_bar + beta_t * torch.einsum("hd,he->hde", key_y[t], residual)
            zb = z_bar + beta_t * torch.einsum("hd,he->hde", key_z[t], residual)

            out = (
                torch.einsum("hd,hde->he", query_y[t], yb)
                + torch.einsum("hd,hde->he", query_z[t], zb)
            )
            outputs.append(out.to(orig_dtype))
        final_y.append(yb)
        final_z.append(zb)

    output = torch.stack(outputs, dim=0).reshape(output_shape)
    return output, torch.stack(final_y, dim=0), torch.stack(final_z, dim=0)
