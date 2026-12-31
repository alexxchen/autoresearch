"""Initial oscillator frequency spectra for Oscillatory Delta Networks."""

import math

import torch


HIPPO_INIT_MODES = ("hippo_legs",)
SPECTRUM_INIT_MODES = ("log_uniform", "linear_frequency", "odd_harmonics", *HIPPO_INIT_MODES)


def _hippo_log_omega(num_oscillators: int, T_min: float, T_max: float) -> torch.Tensor:
    """Imaginary spectrum of the normal HiPPO-LegS part, fastest period ``T_min``.

    For state size ``2m``, the rank-one correction gives
    ``A + P^T P = -I/2 + S`` with skew-symmetric ``S = (A - A^T)/2``. Take one
    positive frequency per conjugate pair.
    See https://github.com/state-spaces/s4/blob/main/src/models/hippo/hippo.py.
    The eigensolve runs on CPU in double precision, including for meta init.
    """
    if num_oscillators == 1:
        return torch.tensor(
            [math.log(2.0 * math.pi) - 0.5 * (math.log(T_min) + math.log(T_max))],
            dtype=torch.float32,
            device="cpu",
        )
    index = torch.arange(2 * num_oscillators, dtype=torch.float64, device="cpu")
    weights = (2.0 * index + 1.0).sqrt()
    half_outer = 0.5 * torch.outer(weights, weights)
    skew = half_outer.triu(1) - half_outer.tril(-1)
    frequency = torch.linalg.eigvalsh(-1j * skew)[num_oscillators:].flip(0)
    # A single scale (a HiPPO timestep) preserves every frequency ratio.
    # Anchor the fastest oscillator at T_min; the slowest period is then
    # T_min * lambda_max / lambda_min, set by the spectrum, not by T_max.
    log_frequency = frequency.log()
    return (log_frequency - log_frequency[0] + math.log(2.0 * math.pi / T_min)).float()


def initial_log_omega(
    num_heads: int,
    num_oscillators: int,
    T_min: float,
    T_max: float,
    mode: str,
    device: torch.device,
) -> torch.Tensor:
    """Return ``[heads, oscillators, 1]`` log angular frequencies.

    ``odd_harmonics`` uses odd multiples of the fundamental ``2π/T_max``
    whose periods remain at least ``T_min``. If there are fewer distinct odd
    harmonics than oscillators, the nearest available harmonics are repeated.
    ``hippo_legs`` uses the positive imaginary eigenvalues of
    the rank-corrected HiPPO-LegS matrix of size ``2 * num_oscillators``, multiplied by one common scale so the fastest
    period is ``T_min``. All HiPPO frequency ratios are preserved, so
    ``T_max`` is not used: the slowest period is
    ``T_min * lambda_max / lambda_min`` and may exceed it. A single oscillator uses the geometric midpoint period of
    ``[T_min, T_max]``. No HiPPO decay or low-rank term is imported.
    """
    if mode not in SPECTRUM_INIT_MODES:
        raise ValueError(
            f"spectrum_init must be one of {SPECTRUM_INIT_MODES}, got {mode!r}."
        )
    if num_oscillators < 1:
        raise ValueError("num_oscillators must be positive.")

    if mode == "log_uniform":
        position = (
            torch.arange(num_oscillators, device=device, dtype=torch.float32) + 0.5
        ) / num_oscillators
        log_period = math.log(T_min) + position * (math.log(T_max) - math.log(T_min))
        base_log_omega = math.log(2.0 * math.pi) - log_period
    elif mode == "linear_frequency":
        position = (
            torch.arange(num_oscillators, device=device, dtype=torch.float32) + 0.5
        ) / num_oscillators
        frequency = (1.0 / T_min) + position * (1.0 / T_max - 1.0 / T_min)
        base_log_omega = torch.log(2.0 * math.pi * frequency)
    elif mode in HIPPO_INIT_MODES:
        base_log_omega = _hippo_log_omega(num_oscillators, T_min, T_max).to(device)
    else:
        max_odd_index = math.floor((T_max / T_min - 1.0) / 2.0)
        harmonic_index = torch.linspace(
            max_odd_index, 0, num_oscillators, device=device, dtype=torch.float64
        ).round()
        harmonic = 2.0 * harmonic_index + 1.0
        base_log_omega = (math.log(2.0 * math.pi / T_max) + harmonic.log()).float()
    per_head = [
        torch.roll(base_log_omega, shifts=(h * num_oscillators) // num_heads)
        for h in range(num_heads)
    ]
    return torch.stack(per_head).unsqueeze(-1)
