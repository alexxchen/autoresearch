"""Memory transports of Oscillatory Delta Networks.

Every head holds ``m`` planar oscillators.  Before each delta-rule write the
state is transported by ``rho_t T_t`` (Eq. ``odn_update`` in the paper) with

    T_t = oplus_r kappa_{t,r} exp(Delta_t A_r),

where ``Delta_t`` is one input-dependent clock step per head, ``A_r`` is the
learned generator of oscillator ``r`` and ``rho_t`` is a Gated DeltaNet
retention.  The flow and the log retention are produced separately so the
chunked kernels can scan them associatively.

Oscillator ``r`` of a head owns state rows ``r`` and ``r + m`` (the first and
second halves of the key dimension), which is the paper's consecutive-pair
layout up to a fixed permutation.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .frequency_initialization import HIPPO_INIT_MODES, SPECTRUM_INIT_MODES, initial_log_omega
from .ops.sl2_flow import SL2_RATE_EPS as _SL2_RATE_EPS, sl2_flow, sl2_guard_rate

try:
    from torch.distributed.tensor import DTensor, distribute_tensor
except ImportError:  # pragma: no cover - only needed for older PyTorch builds
    DTensor = None
    distribute_tensor = None


TRANSPORTS = ("so2", "sl2", "generic_sl2")
SL2_INITS = ("rotation", "balanced")

# Largest hyperbolic argument fed to cosh/sinh. This bounds a flow that has run
# far into the hyperbolic regime, where the transition is already numerically
# rank one. Elliptic arguments remain uncapped because sin/cos are bounded.
_SL2_HYPERBOLIC_ARG_MAX = 15.0

# Discriminant intervals used by ``sl2_init="balanced"``.  Equal-sized strata
# are assigned to an elliptic interior, a narrow band around the parabolic
# boundary, and a mildly hyperbolic interior.  Sampling the discriminant first
# and then a uniform angle avoids concentrating every initial generator on
# one shear axis.
_SL2_BALANCED_ELLIPTIC = (0.2, 1.0)
_SL2_BALANCED_PARABOLIC = (-0.05, 0.05)
_SL2_BALANCED_HYPERBOLIC = (-1.0, -0.2)


def _distribute_like(tensor, target):
    if DTensor is not None and isinstance(target, DTensor):
        return distribute_tensor(
            tensor,
            device_mesh=target.device_mesh,
            placements=target.placements,
        )
    return tensor


def _to_local(tensor):
    if DTensor is not None and isinstance(tensor, DTensor):
        return tensor.to_local()
    return tensor


def _sl2_cos_sinc(x):
    """Return ``cos(sqrt x)`` and ``sin(sqrt x) / sqrt x`` continued to ``x < 0``.

    Both are entire functions of ``x`` (Eq. ``sl2_entire``), so the elliptic
    (``x > 0``), parabolic (``x = 0``) and hyperbolic (``x < 0``) branches of
    an ``sl(2)`` flow join smoothly.  The closed forms below are a numerically
    stable way to evaluate them.
    """
    magnitude = x.abs()
    root = torch.sqrt(magnitude.clamp_min(1e-12))
    elliptic = x > 0
    hyperbolic_root = root.clamp(max=_SL2_HYPERBOLIC_ARG_MAX)
    cos_like = torch.where(elliptic, torch.cos(root), torch.cosh(hyperbolic_root))
    sinc_like = torch.where(
        elliptic,
        torch.sin(root) / root,
        torch.sinh(hyperbolic_root) / hyperbolic_root,
    )
    # Both closed forms lose precision around the parabolic point.
    parabolic = magnitude < 1e-8
    cos_like = torch.where(parabolic, 1.0 - 0.5 * x, cos_like)
    sinc_like = torch.where(parabolic, 1.0 - x / 6.0, sinc_like)
    return cos_like, sinc_like


class SO2Transport(nn.Module):
    r"""ODN-SO(2): rotational orbits ``A_r = omega_r J``.

    Parameters:
        log_omega (``[H, m]``): unconstrained log frequencies; the effective
            frequencies are ``exp(log_omega)``.
        log_clock_scale (``[H]``): unconstrained per-head log clock scales.
            Their effective values are ``exp(log_clock_scale)`` and initialize to
            the configured scalar ``clock_scale``.
        A_log (``[H]``), dt_bias (``[H]`` or ``[H, m]``): Gated DeltaNet
            retention ``rho_t = exp(-exp(A_log) * softplus(a_t + dt_bias))``.

    Args:
        omega_max: deprecated compatibility argument; ignored.
        learnable_scale: whether the per-head clock scales receive gradients.
        independent_clock: one clock step per oscillator instead of per head.
        independent_retention: one KDA-style retention per oscillator.
        learnable_spectrum: whether the frequencies (and, for ODN-SL(2), the
            orbit geometry they scale) receive gradients.
    """

    transport = "so2"

    def __init__(
        self,
        num_heads: int,
        num_oscillators: int,
        clock_scale: float = 1.0,
        T_min: float = 256.0,
        T_max: float = 16384.0,
        spectrum_init: str = "log_uniform",
        spectrum_init_noise_std: Optional[float] = None,
        omega_max: float = math.pi,
        learnable_spectrum: bool = True,
        independent_clock: bool = False,
        independent_retention: bool = False,
        learnable_scale: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_oscillators = num_oscillators
        self.clock_scale_init = float(clock_scale)
        self.learnable_scale = bool(learnable_scale)
        self.T_min = float(T_min)
        self.T_max = float(T_max)
        self.spectrum_init = spectrum_init
        self.learnable_spectrum = bool(learnable_spectrum)
        self.independent_clock = bool(independent_clock)
        self.independent_retention = bool(independent_retention)
        if spectrum_init_noise_std is None:
            spectrum_init_noise_std = 0.0 if spectrum_init in ("odd_harmonics", *HIPPO_INIT_MODES) else 0.05
        self.spectrum_init_noise_std = float(spectrum_init_noise_std)

        if not (0.0 < self.T_min < self.T_max):
            raise ValueError(f"Expected 0 < T_min < T_max, got {T_min} and {T_max}.")
        if self.spectrum_init not in SPECTRUM_INIT_MODES:
            raise ValueError(
                f"spectrum_init must be one of {SPECTRUM_INIT_MODES}, got {spectrum_init!r}."
            )
        if not math.isfinite(self.spectrum_init_noise_std) or self.spectrum_init_noise_std < 0.0:
            raise ValueError("spectrum_init_noise_std must be finite and non-negative.")
        if self.clock_scale_init <= 0.0:
            raise ValueError(f"clock_scale must be positive, got {clock_scale}.")
        self.log_clock_scale = nn.Parameter(
            torch.empty(num_heads), requires_grad=self.learnable_scale,
        )
        self.log_omega = nn.Parameter(
            torch.empty(num_heads, num_oscillators),
            requires_grad=self.learnable_spectrum,
        )
        self.A_log = nn.Parameter(torch.empty(num_heads))
        self.dt_bias = nn.Parameter(
            torch.empty((num_heads, num_oscillators) if self.independent_retention else (num_heads,))
        )
        self._build_orbits()

        self.reset_parameters()

    @property
    def per_oscillator_retention(self) -> bool:
        """Whether the log retention carries one value per oscillator."""
        return self.independent_retention

    def extra_repr(self) -> str:
        return (
            f"heads={self.num_heads}, oscillators={self.num_oscillators}, "
            f"independent_clock={self.independent_clock}, "
            f"independent_retention={self.independent_retention}, "
            f"learnable_scale={self.learnable_scale}, "
            f"learnable_spectrum={self.learnable_spectrum}"
        )

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    @staticmethod
    def _mark_no_weight_decay(param):
        param._no_weight_decay = True

    def _mark_parameters(self):
        """(Re-)apply the optimizer marker attributes on every parameter.

        FSDP2 replaces each ``nn.Parameter`` with a fresh DTensor-backed one
        when it shards the module, so attributes set in ``__init__`` are gone
        by the time ``reset_parameters`` runs again after sharding.
        """
        self._mark_no_weight_decay(self.log_omega)
        self.log_clock_scale._no_weight_decay = True
        self.A_log._no_weight_decay = True
        self.dt_bias._no_weight_decay = True

    def reset_parameters(self):
        self._mark_parameters()
        with torch.no_grad():
            # Initialize in log space so exp(log_clock_scale) matches the config.
            log_clock_scale = torch.full(
                self.log_clock_scale.shape,
                math.log(self.clock_scale_init),
                device=self.log_clock_scale.device,
                dtype=self.log_clock_scale.dtype,
            )
            self.log_clock_scale.copy_(_distribute_like(log_clock_scale, self.log_clock_scale))

            log_omega = initial_log_omega(
                self.num_heads,
                self.num_oscillators,
                self.T_min,
                self.T_max,
                self.spectrum_init,
                self.log_omega.device,
            ).squeeze(-1).to(self.log_omega.dtype)
            log_omega = _distribute_like(log_omega, self.log_omega)
            if self.spectrum_init_noise_std:
                log_omega = log_omega + torch.randn_like(self.log_omega) * self.spectrum_init_noise_std
            self.log_omega.copy_(log_omega)

            # Gated DeltaNet samples A in [0, 16]; KDA keeps A away from zero
            # for its fine-grained per-channel gate.
            A = torch.empty(self.A_log.shape, device=self.A_log.device, dtype=torch.float32)
            A.uniform_(1 if self.independent_retention else 0, 16)
            self.A_log.copy_(_distribute_like(torch.log(A).to(self.A_log.dtype), self.A_log))

            self._init_orbits()

            # Gated DeltaNet/KDA log-uniform dt initialization.
            dt_min, dt_max, dt_init_floor = 0.001, 0.1, 1e-4
            dt = torch.exp(
                torch.rand(self.dt_bias.shape, device=self.dt_bias.device, dtype=torch.float32)
                * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            )
            dt = torch.clamp(dt, min=dt_init_floor)
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias.copy_(_distribute_like(inv_dt.to(self.dt_bias.dtype), self.dt_bias))

    def _build_orbits(self):
        """Register the orbit-geometry parameters beyond the spectrum."""

    def _init_orbits(self):
        """Initialize the orbit-geometry parameters beyond the spectrum."""

    # ------------------------------------------------------------------
    # Spectrum and orbit geometry
    # ------------------------------------------------------------------
    def omega(self) -> torch.Tensor:
        """Effective angular frequency of every oscillator, ``[H, m]``."""
        log_omega = self.log_omega if self.learnable_spectrum else self.log_omega.detach()
        return torch.exp(log_omega.float())

    def effective_clock_scale(self) -> torch.Tensor:
        """Positive clock scale for every head, ``[H]``."""
        return torch.exp(self.log_clock_scale.float())

    @torch.no_grad()
    def omega_for_logging(self) -> torch.Tensor:
        log_omega = _to_local(self.log_omega.detach())
        return torch.exp(log_omega.float())

    def flow(self, clock: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Determinant-one ``exp(clock * A_r)`` in ``(a, b, c, d)`` form."""
        theta = self.omega().unsqueeze(0) * clock
        a = torch.cos(theta)
        b = torch.sin(theta)
        zeros = torch.zeros_like(a)
        return a, b, zeros, zeros

    def guard_rate(self) -> Optional[torch.Tensor]:
        """Per-oscillator decay rate ``omega_r^+`` added to the retention."""
        return None

    # ------------------------------------------------------------------
    # Per-token transport
    # ------------------------------------------------------------------
    def retention_step(self, a_logits: torch.Tensor) -> torch.Tensor:
        """Positive retention step ``softplus(a_t + dt_bias)`` in fp32."""
        return F.softplus(a_logits.float() + self.dt_bias.float().unsqueeze(0))

    def forward(
        self,
        a_logits: torch.Tensor,
        clock_gate: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """Build the per-token transport from flattened gates.

        Args:
            a_logits: raw retention logits, ``[N, H]`` or ``[N, H, m]`` with
                independent retention.
            clock_gate: activated clock gate, ``[N, H]`` or ``[N, H, m]``
                with independent clocks.  The clock step is the gate times
                the positive learned scale for its head.

        Returns:
            ``(a, b, c, d, log_retention)``: the determinant-one flow, each
            ``[N, H, m]``, and the log retention ``log(rho_t kappa_t)``,
            ``[N, H]`` or ``[N, H, m]`` (see ``per_oscillator_retention``).
            Coefficients are built in fp32 even when the projections are bf16.
        """
        retention_step = self.retention_step(a_logits)
        if not self.independent_retention:
            retention_step = retention_step.unsqueeze(-1)
        clock = clock_gate.float()
        if not self.independent_clock:
            clock = clock.unsqueeze(-1)
        clock = clock * self.effective_clock_scale().reshape(1, self.num_heads, 1)

        a, b, c, d = self.flow(clock)
        log_retention = -self.A_log.float().exp().reshape(1, self.num_heads, 1) * retention_step
        guard_rate = self.guard_rate()
        if guard_rate is not None:
            log_retention = log_retention - guard_rate.unsqueeze(0) * clock
        if not self.per_oscillator_retention:
            log_retention = log_retention.squeeze(-1)
        return a, b, c, d, log_retention


class SL2Transport(SO2Transport):
    r"""ODN-SL(2): equivolumetric orbits with learned geometry.

    The generator of oscillator ``r`` is (Eq. ``odn_generator``)

        A_r = omega_r * [[phi_r, -1 + psi_r], [1 + psi_r, -phi_r]],
        delta_r = 1 - phi_r^2 - psi_r^2,

    whose sign selects elliptic, parabolic or hyperbolic dynamics;
    ``phi = psi = 0`` recovers ODN-SO(2).  The exact exponential keeps the
    shared clock: ``exp(D A) exp(D' A) = exp((D + D') A)``.  With
    ``hyperbolic_guard`` the retention also carries
    ``kappa_{t,r} = exp(-omega_r^+ Delta_t)``, which cancels the growth of a
    hyperbolic eigenmode and vanishes on the other branches.

    ``phi``/``psi`` are frozen together with the spectrum when
    ``learnable_spectrum=False``.
    """

    transport = "sl2"
    # Generic SL(2) keeps its squeeze and shear rates trainable when the
    # spectrum is frozen.
    _orbits_always_trainable = False

    def __init__(
        self,
        num_heads: int,
        num_oscillators: int,
        hyperbolic_guard: bool = True,
        sl2_init: str = "rotation",
        **kwargs,
    ):
        if sl2_init not in SL2_INITS:
            raise ValueError(f"sl2_init must be one of {SL2_INITS}, got {sl2_init!r}.")
        # Plain attributes read by _init_orbits, which runs inside the base
        # initializer's reset_parameters.
        self.hyperbolic_guard = bool(hyperbolic_guard)
        self.sl2_init = sl2_init
        super().__init__(num_heads, num_oscillators, **kwargs)

    def _build_orbits(self):
        trainable = self.learnable_spectrum or self._orbits_always_trainable
        shape = (self.num_heads, self.num_oscillators)
        self.phi = nn.Parameter(torch.empty(shape), requires_grad=trainable)
        self.psi = nn.Parameter(torch.empty(shape), requires_grad=trainable)

    @property
    def per_oscillator_retention(self) -> bool:
        # The guard is an omega-dependent, per-oscillator rate.
        return self.independent_retention or self.hyperbolic_guard

    def extra_repr(self) -> str:
        return (
            f"{super().extra_repr()}, hyperbolic_guard={self.hyperbolic_guard}, "
            f"sl2_init={self.sl2_init!r}"
        )

    def _mark_parameters(self):
        super()._mark_parameters()
        self._mark_no_weight_decay(self.phi)
        self._mark_no_weight_decay(self.psi)

    def _init_orbits(self):
        zeros = torch.zeros(self.phi.shape, device=self.log_omega.device, dtype=self.log_omega.dtype)
        if self.sl2_init == "rotation":
            phi = _distribute_like(zeros, self.phi)
            psi = _distribute_like(zeros, self.psi)
        else:
            # Cycle over three equal-sized discriminant strata.  Within each
            # stratum sample the discriminant continuously, then a uniform
            # direction in the (phi, psi) plane at radius sqrt(1 - delta).
            # Stratum counts differ by at most one when the oscillator count
            # is not divisible by three.
            flat_idx = torch.arange(zeros.numel(), device=zeros.device, dtype=torch.int64)
            stratum = _distribute_like((flat_idx % 3).reshape(zeros.shape), self.phi)
            unit = torch.rand_like(self.phi, dtype=torch.float32)
            angle = 2.0 * math.pi * torch.rand_like(self.phi, dtype=torch.float32)

            def sample(bounds):
                lo, hi = bounds
                return lo + (hi - lo) * unit

            discriminant = torch.where(
                stratum == 0,
                sample(_SL2_BALANCED_ELLIPTIC),
                torch.where(
                    stratum == 1,
                    sample(_SL2_BALANCED_PARABOLIC),
                    sample(_SL2_BALANCED_HYPERBOLIC),
                ),
            )
            radius = torch.sqrt((1.0 - discriminant).clamp_min(0.0))
            phi = self._scale_initial_orbit((radius * torch.cos(angle)).to(zeros.dtype))
            psi = self._scale_initial_orbit((radius * torch.sin(angle)).to(zeros.dtype))
        self.phi.copy_(phi)
        self.psi.copy_(psi)

    def _scale_initial_orbit(self, normalized):
        """Map unit-boundary coefficients to this parametrization's units."""
        return normalized

    def _orbit(self):
        # fp32 like every other transport coefficient: in bf16 the guard's
        # phi^2 + psi^2 - 1 rounds to zero near the parabolic boundary while
        # the fp32 flow is still hyperbolic, leaving its growth unguarded.
        phi, psi = self.phi.float().unsqueeze(0), self.psi.float().unsqueeze(0)
        if self.learnable_spectrum or self._orbits_always_trainable:
            return phi, psi
        return phi.detach(), psi.detach()

    def flow(self, clock):
        phi, psi = self._orbit()
        if clock.is_cuda:
            # Same flow as below in one fused pass; phi/psi are in units of omega.
            omega = self.omega()
            return sl2_flow(
                clock, omega, omega * phi.squeeze(0), omega * psi.squeeze(0), _SL2_HYPERBOLIC_ARG_MAX)
        theta = self.omega().unsqueeze(0) * clock
        x = theta.square() * (1.0 - phi.square() - psi.square())
        cos_like, sinc_like = _sl2_cos_sinc(x)
        b = theta * sinc_like
        # a^2 + b^2 - c^2 - d^2 = cos_like^2 + x * sinc_like^2 = 1.
        return cos_like, b, b * phi, -b * psi

    def guard_rate(self):
        """Spectral abscissa ``omega_r * sqrt(max(-delta_r, 0))``, ``[H, m]``."""
        if not self.hyperbolic_guard:
            return None
        phi, psi = self._orbit()
        return sl2_guard_rate(self.omega(), phi.squeeze(0), psi.squeeze(0))

    @torch.no_grad()
    def discriminant_for_logging(self) -> torch.Tensor:
        """``delta_r = 1 - phi^2 - psi^2``: >0 elliptic, 0 parabolic, <0 hyperbolic."""
        phi = _to_local(self.phi.detach())
        psi = _to_local(self.psi.detach())
        return 1.0 - phi.square() - psi.square()


class GenericSL2Transport(SL2Transport):
    r"""Generic ODN-SL(2) ablation with independent generator rates.

        A_r = omega_r J + phi_r sigma_3 + psi_r sigma_1,
        det A_r = omega_r^2 - phi_r^2 - psi_r^2.

    Unlike :class:`SL2Transport`, ``phi`` and ``psi`` are absolute squeeze
    and shear rates rather than coefficients in units of ``omega``, so
    changing a frequency never rescales them.  They stay trainable when the
    spectrum is frozen.
    """

    transport = "generic_sl2"
    _orbits_always_trainable = True

    def _scale_initial_orbit(self, normalized):
        # The branch boundary is sqrt(phi^2 + psi^2) = omega rather than one.
        return normalized * self.omega()

    def flow(self, clock):
        phi, psi = self._orbit()
        if clock.is_cuda:
            return sl2_flow(
                clock, self.omega(), phi.squeeze(0), psi.squeeze(0), _SL2_HYPERBOLIC_ARG_MAX)
        rotation_step = self.omega().unsqueeze(0) * clock
        squeeze_step = phi * clock
        shear_step = psi * clock
        x = rotation_step.square() - squeeze_step.square() - shear_step.square()
        cos_like, sinc_like = _sl2_cos_sinc(x)
        # a^2 + b^2 - c^2 - d^2 = cos_like^2 + x * sinc_like^2 = 1.
        return cos_like, rotation_step * sinc_like, squeeze_step * sinc_like, -shear_step * sinc_like

    def guard_rate(self):
        """Spectral abscissa ``sqrt(max(phi^2 + psi^2 - omega^2, 0))``."""
        if not self.hyperbolic_guard:
            return None
        phi, psi = self._orbit()
        excess = F.relu(phi.square() + psi.square() - self.omega().unsqueeze(0).square())
        rate = torch.sqrt(excess + _SL2_RATE_EPS) - math.sqrt(_SL2_RATE_EPS)
        return rate.squeeze(0)

    @torch.no_grad()
    def discriminant_for_logging(self) -> torch.Tensor:
        """``det A_r``; its sign identifies the conjugacy class."""
        phi = _to_local(self.phi.detach())
        psi = _to_local(self.psi.detach())
        return self.omega_for_logging().square() - phi.square() - psi.square()


TRANSPORT_CLASSES = {
    cls.transport: cls
    for cls in (SO2Transport, SL2Transport, GenericSL2Transport)
}


def build_transport(transport: str, **kwargs) -> SO2Transport:
    if transport not in TRANSPORT_CLASSES:
        raise ValueError(f"transport must be one of {TRANSPORTS}, got {transport!r}.")
    cls = TRANSPORT_CLASSES[transport]
    if cls is SO2Transport:
        kwargs.pop("hyperbolic_guard", None)
        kwargs.pop("sl2_init", None)
    return cls(**kwargs)
