# -*- coding: utf-8 -*-

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import functional as F

from fla.layers.utils import get_unpad_data, index_first_axis, pad_input
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from .ops import (
    chunk_oscillatory_delta_rule,
    fused_recurrent_oscillatory_delta_rule,
)
from .transport import build_transport

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.utils import Cache


def elu_p1(x):
    return (F.elu(x, 1., False) + 1.).to(x)


def sum_norm(x):
    return (x / x.sum(-1, keepdim=True)).to(x)


class OscillatoryDeltaNet(nn.Module):
    r"""Oscillatory Delta Network layer.

    Per head, with key ``k_t``, query ``q_t``, value ``v_t`` and write gate
    ``beta_t`` as in Gated DeltaNet, the state is transported before each
    delta-rule write:

        S_bar_t = rho_t T_t S_{t-1},
        S_t     = S_bar_t + beta_t k_t^T (v_t - k_t S_bar_t),
        o_t     = q_t S_t.

    ``T_t = oplus_r kappa_{t,r} exp(Delta_t A_r)`` advances all ``m``
    oscillators of the head along their orbits by one input-dependent clock
    step ``Delta_t``.  See :mod:`.transport` for the orbit families.

    Args:
        mode: ``chunk`` (training) or ``fused_recurrent``. Sequences of at
            most 64 tokens use the recurrent path during inference.
        transport: ``so2``, ``sl2`` or ``generic_sl2``.
        clock_scale: initial value of a positive clock scale for every head.
        learnable_scale: learn the per-head scale when the clock gate is enabled.
            False freezes the scale while keeping the gate learnable.
        use_clock_gate: learn the input-dependent clock gate; otherwise the
            configured scale is fixed (unit-clock ablation).
        clock_activation: ``sigmoid`` or ``tanh`` on the clock projection.
        clock_gate_init_std: std of the clock projection's initial weight.
        independent_clock: one clock gate per oscillator (ablation).
        independent_retention: one retention per oscillator (ablation).
        use_gate: enable output gating.
        output_gate_type: ``full_rank`` (default) uses one bias-free projection;
            ``low_rank`` uses the original bottleneck through ``head_v_dim``
            with a bias on the second projection.
        output_gate_activation: ``silu`` (default) or ``sigmoid``.

    The remaining arguments configure the spectrum and orbits and are passed
    to the transport; see :class:`OscillatoryDeltaNetConfig`.
    """

    def __init__(
        self,
        mode: str = 'chunk',
        hidden_size: int = 2048,
        expand_k: float = 1.0,
        expand_v: float = 1.0,
        num_heads: int = 16,
        use_beta: bool = True,
        use_gate: bool = True,
        use_short_conv: bool = True,
        conv_size: int = 4,
        conv_bias: bool = False,
        layer_idx: int = None,
        qk_activation: str = 'silu',
        qk_norm: str = 'l2',
        norm_eps: float = 1e-6,
        chunk_size: int = 64,
        transport: str = "so2",
        hyperbolic_guard: bool = True,
        sl2_init: str = "rotation",
        clock_scale: float = 1.0,
        learnable_scale: bool = True,
        use_clock_gate: bool = True,
        clock_activation: str = "sigmoid",
        clock_gate_init_std: float = 0.0,
        independent_clock: bool = False,
        independent_retention: bool = False,
        T_min: float = 256.0,
        T_max: float = 16384.0,
        spectrum_init: str = "log_uniform",
        spectrum_init_noise_std: Optional[float] = None,
        omega_max: float = math.pi,
        learnable_spectrum: bool = True,
        output_gate_type: str = "full_rank",
        output_gate_activation: str = "silu",
        **kwargs
    ) -> OscillatoryDeltaNet:
        super().__init__()

        self.mode = mode
        self.qk_activation = qk_activation
        self.qk_norm = qk_norm

        assert mode in ['chunk', 'fused_recurrent'], f"Not supported mode `{mode}`."
        assert self.qk_activation in ['silu', 'relu', 'elu', 'identity']
        assert self.qk_norm in ['l2', 'sum']
        if clock_activation not in ['sigmoid', 'tanh']:
            raise ValueError(f"clock_activation must be 'sigmoid' or 'tanh', got {clock_activation!r}.")
        if output_gate_type not in ("full_rank", "low_rank"):
            raise ValueError(f"output_gate_type must be 'full_rank' or 'low_rank', got {output_gate_type!r}.")
        if output_gate_activation not in ("silu", "sigmoid"):
            raise ValueError(f"output_gate_activation must be 'silu' or 'sigmoid', got {output_gate_activation!r}.")

        self.hidden_size = hidden_size
        self.expand_k = expand_k
        self.expand_v = expand_v
        self.num_heads = num_heads
        self.use_beta = use_beta
        self.use_gate = use_gate
        self.output_gate_type = output_gate_type
        self.output_gate_activation = output_gate_activation
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias
        self.chunk_size = chunk_size
        self.layer_idx = layer_idx
        self.use_clock_gate = bool(use_clock_gate)
        self.learnable_scale = bool(learnable_scale)
        self.clock_activation = clock_activation
        self.clock_gate_init_std = float(clock_gate_init_std)
        self.independent_clock = bool(independent_clock)
        self.independent_retention = bool(independent_retention)

        self.key_dim = int(hidden_size * expand_k)
        self.value_dim = int(hidden_size * expand_v)
        self.head_k_dim = self.key_dim // num_heads
        self.head_v_dim = self.value_dim // num_heads
        assert self.key_dim % num_heads == 0, f"key dim must be divisible by num_heads of {num_heads}"
        assert self.value_dim % num_heads == 0, f"value dim must be divisible by num_heads of {num_heads}"
        if self.head_k_dim % 2 != 0:
            raise ValueError(f"head_k_dim must be even to form 2x2 oscillators, got {self.head_k_dim}.")
        self.num_oscillators = self.head_k_dim // 2

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        if self.use_beta:
            self.b_proj = nn.Linear(hidden_size, self.num_heads, bias=False)

        gate_dim = self.num_heads * self.num_oscillators
        if self.independent_retention:
            # KDA's fine-grained low-rank forget projection: one retention
            # logit per head and oscillator.
            self.a_proj = nn.Sequential(
                nn.Linear(hidden_size, self.head_v_dim, bias=False),
                nn.Linear(self.head_v_dim, gate_dim, bias=False),
            )
        else:
            # Gated DeltaNet's head-level retention logits.
            self.a_proj = nn.Linear(hidden_size, self.num_heads, bias=False)

        self.clock_proj = None
        if self.use_clock_gate:
            if self.independent_clock:
                self.clock_proj = nn.Sequential(
                    nn.Linear(hidden_size, self.head_v_dim, bias=False),
                    nn.Linear(self.head_v_dim, gate_dim, bias=True),
                )
                clock_out = self.clock_proj[-1]
            else:
                self.clock_proj = nn.Linear(hidden_size, self.num_heads, bias=True)
                clock_out = self.clock_proj
            # A zero std starts every clock at act(0); the flag tells the
            # model's _init_weights to preserve this initialization.
            clock_out._clock_init_std = self.clock_gate_init_std
            if self.clock_gate_init_std > 0.0:
                nn.init.normal_(clock_out.weight, mean=0.0, std=self.clock_gate_init_std)
            else:
                nn.init.zeros_(clock_out.weight)
            nn.init.zeros_(clock_out.bias)

        self.transport = build_transport(
            transport,
            num_heads=self.num_heads,
            num_oscillators=self.num_oscillators,
            clock_scale=clock_scale,
            learnable_scale=self.learnable_scale and self.use_clock_gate,
            T_min=T_min,
            T_max=T_max,
            spectrum_init=spectrum_init,
            spectrum_init_noise_std=spectrum_init_noise_std,
            omega_max=omega_max,
            learnable_spectrum=learnable_spectrum,
            independent_clock=self.independent_clock,
            independent_retention=self.independent_retention,
            hyperbolic_guard=hyperbolic_guard,
            sl2_init=sl2_init,
        )
        if use_short_conv:
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu' if qk_activation == 'silu' else None
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu' if qk_activation == 'silu' else None
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.value_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu'
            )
        else:
            warnings.warn(
                "ShortConvolution is crucial to the performance. "
                "Do not turn it off, i.e., setting `use_short_conv=False` unless you know what you are doing."
            )
        if use_gate:
            if output_gate_type == "low_rank":
                self.g_proj = nn.Sequential(
                    nn.Linear(hidden_size, self.head_v_dim, bias=False),
                    nn.Linear(self.head_v_dim, self.value_dim, bias=True),
                )
            else:
                self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
            self.o_norm = FusedRMSNormGated(
                self.head_v_dim, activation=self.output_gate_activation, eps=norm_eps,
            )
        else:
            self.o_norm = RMSNorm(self.head_v_dim, eps=norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def _per_oscillator(self, x: torch.Tensor) -> torch.Tensor:
        return rearrange(x, '... (h m) -> ... h m', h=self.num_heads, m=self.num_oscillators)

    def _project_gates(self, hidden_states: torch.Tensor, fuse: bool = True):
        if fuse and self.independent_retention and self.independent_clock and self.clock_proj is not None:
            # Keep separate parameters/state_dict entries while reading the input
            # once for the two low-rank projections' first matrix multiplication.
            rank = self.a_proj[0].out_features
            weight = torch.cat((self.a_proj[0].weight, self.clock_proj[0].weight))
            hidden = F.linear(hidden_states.reshape(-1, hidden_states.shape[-1]), weight)
            a_hidden, clock_hidden = hidden.split(rank, dim=-1)
            # Explicit 2D inputs keep Linear's fused bias GEMM even though
            # the two hidden views have a strided leading dimension.
            shape = (*hidden_states.shape[:-1], self.a_proj[1].out_features)
            return self.a_proj[1](a_hidden).reshape(shape), self.clock_proj[1](clock_hidden).reshape(shape)
        return self.a_proj(hidden_states), self.clock_proj(hidden_states) if self.clock_proj is not None else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        output_attentions: Optional[bool] = False,
        **kwargs: Unpack[Dict]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Cache]]:
        if attention_mask is not None:
            assert len(attention_mask.shape) == 2, (
                "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
                "for padding purposes (0 indicating padding). "
                "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
            )

        batch_size, q_len, _ = hidden_states.shape
        # change to inference mode.
        mode = 'fused_recurrent' if not self.training and q_len <= 64 else self.mode

        last_state = None
        if past_key_values is not None and len(past_key_values) > self.layer_idx:
            last_state = past_key_values[self.layer_idx]

        cu_seqlens = kwargs.get('cu_seqlens', None)
        if attention_mask is not None:
            indices, cu_seqlens, _ = get_unpad_data(attention_mask[:, -q_len:])
            hidden_states = index_first_axis(rearrange(hidden_states, "b s ... -> (b s) ..."), indices).unsqueeze(0)

        if self.use_short_conv:
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
            q, conv_state_q = self.q_conv1d(
                x=self.q_proj(hidden_states),
                cache=conv_state_q,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            k, conv_state_k = self.k_conv1d(
                x=self.k_proj(hidden_states),
                cache=conv_state_k,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            v, conv_state_v = self.v_conv1d(
                x=self.v_proj(hidden_states),
                cache=conv_state_v,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
        else:
            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            if self.qk_activation == 'silu':
                q, k = F.silu(q), F.silu(k)
            v = F.silu(self.v_proj(hidden_states))

        q, k = map(lambda x: rearrange(x, '... (h d) -> ... h d', d=self.head_k_dim), (q, k))
        v = rearrange(v, '... (h d) -> ... h d', d=self.head_v_dim)

        if self.qk_activation != 'silu':
            if self.qk_activation == 'relu':
                q, k = q.relu(), k.relu()
            elif self.qk_activation == 'elu':
                q, k = elu_p1(q), elu_p1(k)
            elif self.qk_activation != 'identity':
                raise NotImplementedError

        if self.qk_norm == 'sum':
            q = sum_norm(q).to(q)
            k = sum_norm(k).to(k)

        if self.use_beta:
            beta = self.b_proj(hidden_states).sigmoid()
        else:
            beta = torch.ones_like(q[..., 0])

        a_logits, clock_logits = self._project_gates(hidden_states, fuse=mode == 'chunk')
        if self.independent_retention:
            a_logits = self._per_oscillator(a_logits)
        if self.clock_proj is None:
            clock_shape = (*beta.shape, self.num_oscillators) if self.independent_clock else beta.shape
            clock_gate = beta.new_ones(clock_shape)
        else:
            clock_gate = clock_logits
            clock_gate = clock_gate.sigmoid() if self.clock_activation == 'sigmoid' else clock_gate.tanh()
            if self.independent_clock:
                clock_gate = self._per_oscillator(clock_gate)

        recurrent_state = last_state['recurrent_state'] if last_state is not None else None
        use_qk_l2norm_in_kernel = self.qk_norm == 'l2'
        # All chunk training uses the new fused kernel, including head-level
        # retention and the generic SL(2) ablation.
        transport = self.transport
        if mode == 'chunk':
            phi = psi = None
            if transport.transport != 'so2':
                phi, psi = transport.phi, transport.psi
                if not (transport.learnable_spectrum or transport._orbits_always_trainable):
                    phi, psi = phi.detach(), psi.detach()
            log_omega = transport.log_omega
            if not transport.learnable_spectrum:
                log_omega = log_omega.detach()
            o, recurrent_state = chunk_oscillatory_delta_rule(
                q=q,
                k=k,
                v=v,
                beta=beta,
                g=a_logits,
                A_log=transport.A_log,
                dt_bias=transport.dt_bias,
                clock_gate=None if self.clock_proj is None else clock_gate,
                omega=log_omega,
                clock_scale=transport.log_clock_scale,
                log_space_rates=True,
                phi=phi,
                psi=psi,
                hyperbolic_guard=getattr(transport, 'hyperbolic_guard', False),
                transport=transport.transport,
                chunk_size=self.chunk_size,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
        elif mode == 'fused_recurrent':
            num_tokens = beta.shape[0] * beta.shape[1]
            a, b, c, d, log_retention = transport(
                a_logits.reshape(num_tokens, *a_logits.shape[2:]),
                clock_gate.reshape(num_tokens, *clock_gate.shape[2:]),
            )
            retention = torch.exp(log_retention)
            if retention.ndim == 2:
                retention = retention.unsqueeze(-1)
            o, recurrent_state = fused_recurrent_oscillatory_delta_rule(
                q=q,
                k=k,
                v=v,
                beta=beta,
                a=retention * a,
                b=retention * b,
                c=retention * c,
                d=retention * d,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
        else:
            raise NotImplementedError(f"Not supported mode `{mode}`.")

        if past_key_values is not None:
            past_key_values.update(
                recurrent_state=recurrent_state,
                conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
                layer_idx=self.layer_idx,
                offset=q_len
            )

        if self.use_gate:
            g = rearrange(self.g_proj(hidden_states), '... (h d) -> ... h d', d=self.head_v_dim)
            o = self.o_norm(o, g)
        else:
            o = self.o_norm(o)
        o = rearrange(o, 'b t h d -> b t (h d)')
        o = self.o_proj(o)
        if attention_mask is not None:
            o = pad_input(o.squeeze(0), indices, batch_size, q_len)

        return o, None, past_key_values
