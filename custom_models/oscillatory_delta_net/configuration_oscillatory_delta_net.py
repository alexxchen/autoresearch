# -*- coding: utf-8 -*-

import math
import warnings
from typing import Dict, Optional

from transformers.configuration_utils import PretrainedConfig


# Kept in sync with transport.py and frequency_initialization.py, duplicated
# here so loading a config never pulls in the Triton kernels.
TRANSPORTS = ("so2", "sl2", "generic_sl2")
SL2_INITS = ("rotation", "balanced")
SPECTRUM_INIT_MODES = (
    "log_uniform", "linear_frequency", "odd_harmonics",
    "hippo_legs",
)
CLOCK_ACTIVATIONS = ("sigmoid", "tanh")


class OscillatoryDeltaNetConfig(PretrainedConfig):
    r"""Configuration of an Oscillatory Delta Network (ODN).

    ODN keeps Gated DeltaNet's delta-rule write and readout, and
    replaces its scalar retention ``rho_t I`` by a structured transport
    ``rho_t T_t`` of ``m = head_k_dim / 2`` planar oscillators per head.

    Output gate (when ``use_gate=True``):
        output_gate_type: ``full_rank`` (default) uses one bias-free projection.
            ``low_rank`` retains the original two projections through
            ``head_v_dim``, with a bias on the second projection.
        output_gate_activation: ``silu`` (default) or ``sigmoid``, independent
            of the projection structure.

    Transport:
        transport: ``so2`` (ODN-SO(2), rotational orbits), ``sl2``
            (ODN-SL(2), learned equivolumetric orbits) or ``generic_sl2``
            (the generic SL(2) ablation with independent rates).
        hyperbolic_guard: ODN-SL(2) only. Cancel the growth of hyperbolic
            orbits with ``kappa_{t,r} = exp(-omega_r^+ Delta_t)``.
        sl2_init: ODN-SL(2) only. ``rotation`` starts at ODN-SO(2);
            ``balanced`` spreads the initial orbits evenly over elliptic,
            near-parabolic and hyperbolic classes.

    Clock ``Delta_t = exp(log_clock_scale_h) * act(clock_proj(x_t))``:
        clock_scale: initial value of the positive scale for every head. All
            heads start from this value.
        learnable_scale: learn the per-head scale when the clock gate is
            enabled. ``False`` freezes the scale while keeping the gate learnable.
        use_clock_gate: ``False`` gives the unit-clock ablation
            with the per-head scale fixed at ``clock_scale``.
        clock_activation: ``sigmoid`` or ``tanh`` (signed clock).
        clock_gate_init_std: std of the clock projection's initial weight;
            zero starts every clock at ``act(0)``.
        independent_clock: one clock gate per oscillator instead of one
            shared clock per head (ablation).

    Retention ``rho_t = exp(-exp(A_log) * softplus(a_proj(x_t) + dt_bias))``:
        independent_retention: one KDA-style retention per oscillator
            instead of one per head (ablation).

    Spectrum:
        T_min, T_max: range of initial oscillator periods, in tokens at
            ``Delta_t = 1``.
        spectrum_init: ``log_uniform`` (paper default), ``linear_frequency``,
            ``odd_harmonics`` of ``2 pi / T_max``, or ``hippo_legs``
            (HiPPO-LegS normal-part frequencies times one common scale, fastest period ``T_min``; ratios are preserved, so
            ``T_max`` is ignored and the slowest period may exceed it).
        spectrum_init_noise_std: Gaussian noise on the initial log
            frequencies. Defaults to 0.05, or 0 for ``odd_harmonics`` and
            HiPPO-LegS.
        omega_max: deprecated compatibility field; ignored.
        learnable_spectrum: ``False`` freezes the frequencies (and the
            ODN-SL(2) orbit geometry) at initialization.

    Loss (as KDA):
        fuse_cross_entropy: fuse LM head and CE during labeled training;
            evaluation returns logits and uses fused CE. Set both loss flags
            to ``False`` to use ordinary cross entropy and training logits.
        fuse_linear_cross_entropy: legacy alternative switch for the same
            fused training loss. Existing serialized configs remain supported.
        use_l2warp: use KDA's fused-loss penalty normalization during training.
    """

    model_type = 'oscillatory_delta_net'
    keys_to_ignore_at_inference = ['past_key_values']

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        # Translate model-family labels only when reading an older saved config.
        config_dict = dict(config_dict)
        legacy_type = config_dict.get("output_gate_type")
        if legacy_type in ("kda", "deltanet"):
            config_dict["output_gate_type"] = "low_rank" if legacy_type == "kda" else "full_rank"
            config_dict.setdefault("output_gate_activation", "sigmoid" if legacy_type == "kda" else "silu")
        return super().from_dict(config_dict, **kwargs)

    def __init__(
        self,
        attn_mode: str = "chunk",
        hidden_size: int = 2048,
        expand_k: float = 1.0,
        expand_v: float = 1.0,
        use_gate: bool = True,
        use_short_conv: bool = True,
        conv_size: int = 4,
        chunk_size: int = 64,
        use_beta: bool = True,
        num_heads: int = 16,
        qk_norm: str = 'l2',
        qk_activation: str = 'silu',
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
        max_position_embeddings: int = 2048,
        hidden_ratio: Optional[int] = 4,
        intermediate_size: Optional[int] = None,
        hidden_act: str = "swish",
        num_hidden_layers: int = 24,
        norm_eps: float = 1e-6,
        attn: Optional[Dict] = None,
        use_cache: bool = True,
        pad_token_id: Optional[int] = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        initializer_range: float = 0.02,
        fuse_norm: bool = True,
        fuse_swiglu: bool = True,
        fuse_cross_entropy: bool = True,
        fuse_linear_cross_entropy: bool = False,
        use_l2warp: bool = False,
        vocab_size: int = 32000,
        output_gate_type: str = "full_rank",
        output_gate_activation: str = "silu",
        **kwargs
    ):
        if output_gate_type not in ("full_rank", "low_rank"):
            raise ValueError(f"output_gate_type must be 'full_rank' or 'low_rank', got {output_gate_type!r}.")
        if output_gate_activation not in ("silu", "sigmoid"):
            raise ValueError(f"output_gate_activation must be 'silu' or 'sigmoid', got {output_gate_activation!r}.")
        self.attn_mode = attn_mode
        self.hidden_size = hidden_size
        self.expand_k = expand_k
        self.expand_v = expand_v
        self.use_gate = use_gate
        self.output_gate_type = output_gate_type
        self.output_gate_activation = output_gate_activation
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.chunk_size = chunk_size
        self.use_beta = use_beta
        self.num_heads = num_heads
        self.qk_norm = qk_norm
        self.qk_activation = qk_activation
        self.transport = transport
        self.hyperbolic_guard = bool(hyperbolic_guard)
        self.sl2_init = sl2_init
        self.clock_scale = float(clock_scale)
        self.learnable_scale = bool(learnable_scale)
        self.use_clock_gate = bool(use_clock_gate)
        self.clock_activation = clock_activation
        self.clock_gate_init_std = float(clock_gate_init_std)
        self.independent_clock = bool(independent_clock)
        self.independent_retention = bool(independent_retention)
        self.T_min = T_min
        self.T_max = T_max
        self.spectrum_init = spectrum_init
        self.spectrum_init_noise_std = spectrum_init_noise_std
        self.omega_max = float(omega_max)
        self.learnable_spectrum = bool(learnable_spectrum)
        self.max_position_embeddings = max_position_embeddings

        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.num_hidden_layers = num_hidden_layers
        self.norm_eps = norm_eps
        self.attn = attn
        self.use_cache = use_cache
        self.initializer_range = initializer_range
        self.fuse_norm = fuse_norm
        self.fuse_swiglu = fuse_swiglu
        self.fuse_cross_entropy = fuse_cross_entropy
        self.fuse_linear_cross_entropy = fuse_linear_cross_entropy
        self.use_l2warp = use_l2warp
        self.vocab_size = vocab_size

        if attn_mode not in ("chunk", "fused_recurrent"):
            raise ValueError(f"attn_mode must be 'chunk' or 'fused_recurrent', got {attn_mode!r}.")
        if transport not in TRANSPORTS:
            raise ValueError(f"transport must be one of {TRANSPORTS}, got {transport!r}.")
        if sl2_init not in SL2_INITS:
            raise ValueError(f"sl2_init must be one of {SL2_INITS}, got {sl2_init!r}.")
        if clock_activation not in CLOCK_ACTIVATIONS:
            raise ValueError(
                f"clock_activation must be one of {CLOCK_ACTIVATIONS}, got {clock_activation!r}."
            )
        if not math.isfinite(self.clock_gate_init_std) or self.clock_gate_init_std < 0.0:
            raise ValueError(
                f"clock_gate_init_std must be finite and non-negative, got {clock_gate_init_std}."
            )
        if self.clock_scale <= 0.0:
            raise ValueError(f"clock_scale must be positive, got {clock_scale}.")
        if spectrum_init not in SPECTRUM_INIT_MODES:
            raise ValueError(
                f"spectrum_init must be one of {SPECTRUM_INIT_MODES}, got {spectrum_init!r}."
            )
        if spectrum_init_noise_std is not None and (
            not math.isfinite(spectrum_init_noise_std) or spectrum_init_noise_std < 0.0
        ):
            raise ValueError("spectrum_init_noise_std must be finite and non-negative.")
        if fuse_cross_entropy and fuse_linear_cross_entropy:
            raise ValueError(
                "`fuse_cross_entropy` and `fuse_linear_cross_entropy` cannot be True at the same time."
            )
        if fuse_linear_cross_entropy:
            warnings.warn(
                "`fuse_linear_cross_entropy` is enabled, which can improves memory efficiency "
                "at the potential cost of reduced precision. "
                "If you observe issues like loss divergence, consider disabling this setting."
            )

        if attn is not None:
            if not isinstance(attn, Dict):
                raise ValueError("attn must be a dictionary")
            if 'layers' not in attn:
                raise ValueError("Layer indices must be provided to initialize hybrid attention layers")
            if 'num_heads' not in attn:
                raise ValueError("Number of heads must be provided to initialize hybrid attention layers")
            attn['num_kv_heads'] = attn.get('num_kv_heads', attn['num_heads'])
            attn['qkv_bias'] = attn.get('qkv_bias', False)
            attn['window_size'] = attn.get('window_size', None)
            attn['rope_theta'] = attn.get('rope_theta', 10000.)

        # Accept legacy configs without carrying the removed optimizer knob
        # into newly serialized ODN configs.
        kwargs.pop("transport_lr_scale", None)
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
