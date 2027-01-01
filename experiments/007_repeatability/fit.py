"""Poisson maximum-likelihood fits of many XRR scans at once: air | Au | Cr | Si, seven parameters and,
where asked for, what a sweep may do to one scan: a shift and a stretch of q, a slope and a bend of the intensity.

The model is the one of the data's authors (three slabs, absorption fixed, their bounds), the likelihood works on raw
counts: expected = factor * scale * R(q) + background. `scale` belongs to each scan, so its intensity is no noise.
Fisher scoring with a Levenberg damping per scan; all scans and starts of a batch advance together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

NAMES = (
    "scale",
    "d_Au",
    "sld_Au",
    "s_Au",
    "d_Cr",
    "s_Cr",
    "s_Si",
    "q_shift",
    "q_stretch",
    "slope",
    "bend",
)
FILM = 7  # the first seven; the others are 0 unless freed
LOW = (0.2, 100.0, 50.0, 0.1, 60.0, 0.1, 0.1, -5.0, -20.0, -2.0, -2.0)
HIGH = (3.0, 400.0, 200.0, 12.0, 110.0, 12.0, 20.0, 5.0, 20.0, 2.0, 2.0)
ABSORB = (13.7159, 1.34961, 0.09052)  # Im SLD of Au, Cr, Si, 1e-6 / Å^2
SLD_CR, SLD_SI = 57.17324, 19.83797
STEP = 1e-3  # central differences; q_shift in 1e-3 / Å, q_stretch in 1e-3
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(3)


@dataclass
class Batch:
    """Scans on one q grid as (B, Q) tensors; `use` is 1 where a point counts, or the number of times it was measured."""

    q: Tensor
    sigma_q: Tensor
    counts: Tensor
    factor: Tensor
    background: Tensor
    use: Tensor


def batch(scans: list, device: str = "cpu", dtype: torch.dtype = torch.float64) -> Batch:
    """Scans of one length; another length needs another batch."""

    def stack(name: str) -> Tensor:
        return torch.as_tensor(
            np.stack([getattr(s, name) for s in scans]), dtype=dtype, device=device
        )

    q = stack("q")
    return Batch(
        q,
        stack("fwhm") / 2.3548,
        stack("counts"),
        stack("factor"),
        stack("background"),
        torch.ones_like(q),
    )


def reflectivity(q: Tensor, p: Tensor) -> Tensor:
    """R for q (B, Q) and the six film parameters p (B, 6): d_Au, sld_Au, s_Au, d_Cr, s_Cr, s_Si."""
    ctype = torch.complex128 if q.dtype == torch.float64 else torch.complex64
    c = 4e-6 * math.pi
    k0 = 0.5 * q
    square = (k0 * k0).to(ctype)
    k1 = torch.sqrt(square - c * torch.complex(p[:, 1:2], torch.full_like(p[:, 1:2], -ABSORB[0])))
    k2 = torch.sqrt(square - c * complex(SLD_CR, -ABSORB[1]))
    k3 = torch.sqrt(square - c * complex(SLD_SI, -ABSORB[2]))
    r3 = (k2 - k3) / (k2 + k3) * torch.exp(-2.0 * k2 * k3 * p[:, 5:6] ** 2)
    r2 = (k1 - k2) / (k1 + k2) * torch.exp(-2.0 * k1 * k2 * p[:, 4:5] ** 2)
    r1 = (k0 - k1) / (k0 + k1) * torch.exp(-2.0 * k0 * k1 * p[:, 2:3] ** 2)
    x = r3 * torch.exp(2j * k2 * p[:, 3:4])
    x = (r2 + x) / (1.0 + r2 * x) * torch.exp(2j * k1 * p[:, 0:1])
    x = (r1 + x) / (1.0 + r1 * x)
    return x.real**2 + x.imag**2


def smeared(b: Batch, p: Tensor) -> Tensor:
    """R(q) with the resolution of each point, for p (B, 11) without its scale."""
    q = b.q * (1.0 + 1e-3 * p[:, 8:9]) + 1e-3 * p[:, 7:8]
    return sum(
        w / math.sqrt(2 * math.pi) * reflectivity(q + n * b.sigma_q, p[:, 1:7])
        for n, w in zip(NODES, WEIGHTS, strict=True)
    )


def along(b: Batch) -> Tensor:
    """Place of a point in the scan, -1 to 1."""
    low, high = b.q.min(1, keepdim=True).values, b.q.max(1, keepdim=True).values
    return 2.0 * (b.q - low) / (high - low) - 1.0


def drift(b: Batch, p: Tensor) -> Tensor:
    x = along(b)
    return torch.exp(p[:, 9:10] * x + p[:, 10:11] * (1.5 * x * x - 0.5))


def jacobian(
    b: Batch, p: Tensor, free: tuple[int, ...] = tuple(range(FILM))
) -> tuple[Tensor, Tensor]:
    """Expected counts (B, Q) and their derivatives (B, Q, len(free))."""
    shaped = [k for k in free if 1 <= k <= 8]
    m = 1 + 2 * len(shaped)
    shifted = p[:, None].repeat(1, m, 1)
    for i, k in enumerate(shaped):
        shifted[:, 1 + 2 * i, k] += STEP
        shifted[:, 2 + 2 * i, k] -= STEP
    wide = Batch(b.q.repeat_interleave(m, 0), b.sigma_q.repeat_interleave(m, 0), *(None,) * 4)
    r = smeared(wide, shifted.reshape(-1, p.shape[1])).reshape(p.shape[0], m, -1)
    gain = b.use * b.factor * drift(b, p)
    signal = gain * p[:, :1] * r[:, 0]
    x = along(b)
    column = {0: gain * r[:, 0], 9: signal * x, 10: signal * (1.5 * x * x - 0.5)}
    for i, k in enumerate(shaped):
        column[k] = gain * p[:, :1] * (r[:, 1 + 2 * i] - r[:, 2 + 2 * i]) / (2 * STEP)
    return signal + b.use * b.background, torch.stack([column[k] for k in free], -1)


def deviance(b: Batch, mu: Tensor) -> Tensor:
    n = b.counts
    return 2.0 * (
        mu
        - n
        + torch.where(
            n > 0,
            n * torch.log(torch.clamp(n, min=1e-30) / torch.clamp(mu, min=1e-30)),
            torch.zeros_like(n),
        )
    ).sum(1)


def fit(
    b: Batch,
    start: Tensor,
    iterations: int = 60,
    tolerance: float = 1e-6,
    free: tuple[int, ...] = tuple(range(FILM)),
) -> dict[str, Tensor]:
    """{p, deviance, information, converged, on_bound}. `information` is the Fisher matrix of Poisson counts at the end."""
    """`start` (B, 7) or (B, 11); what is not in `free` keeps its starting value."""
    if start.shape[1] == FILM:
        start = torch.cat(
            [
                start,
                torch.zeros(
                    start.shape[0], len(NAMES) - FILM, dtype=start.dtype, device=start.device
                ),
            ],
            1,
        )
    at = list(free)
    low, high = (
        torch.as_tensor(a, dtype=start.dtype, device=start.device)[at] for a in (LOW, HIGH)
    )
    p = start.clone()
    p[:, at] = torch.minimum(torch.maximum(p[:, at], low), high)
    damp = torch.full((p.shape[0],), 1e-2, dtype=p.dtype, device=p.device)
    done = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
    mu, jac = jacobian(b, p, free)
    dev = deviance(b, mu)
    for _ in range(iterations):
        weight = torch.where(mu > 0, 1.0 / torch.clamp(mu, min=1e-30), torch.zeros_like(mu))
        info = torch.einsum("bqi,bq,bqj->bij", jac, weight, jac)
        score = torch.einsum("bqi,bq->bi", jac, weight * (b.counts - mu))
        held = ((p[:, at] <= low) & (score < 0)) | ((p[:, at] >= high) & (score > 0))
        score = torch.where(held, torch.zeros_like(score), score)
        loose = (~held).to(p.dtype)
        info = info * loose[:, :, None] * loose[:, None, :] + torch.diag_embed(1.0 - loose)
        diag = torch.diagonal(info, dim1=1, dim2=2)
        root = torch.sqrt(diag)
        scaled = info / (root[:, :, None] * root[:, None, :]) + torch.diag_embed(
            damp[:, None].expand_as(diag)
        )
        step = torch.linalg.solve(scaled, (score / root)[:, :, None])[:, :, 0] / root
        trial = p.clone()
        trial[:, at] = torch.minimum(torch.maximum(p[:, at] + step, low), high)
        mu_new, jac_new = jacobian(b, trial, free)
        dev_new = deviance(b, mu_new)
        better = torch.isfinite(dev_new) & (dev_new <= dev) & ~done
        gain = dev - dev_new
        p = torch.where(better[:, None], trial, p)
        mu = torch.where(better[:, None], mu_new, mu)
        jac = torch.where(better[:, None, None], jac_new, jac)
        dev = torch.where(better, dev_new, dev)
        done = done | (better & (gain < tolerance) & (damp < 1e-1)) | (damp > 1e8)
        damp = torch.where(better, damp * 0.2, damp * 5.0)
        if bool(done.all()):
            break
    weight = torch.where(mu > 0, 1.0 / torch.clamp(mu, min=1e-30), torch.zeros_like(mu))
    info = torch.einsum("bqi,bq,bqj->bij", jac, weight, jac)
    return {
        "p": p,
        "deviance": dev,
        "information": info,
        "converged": done,
        "on_bound": ((p[:, at] <= low) | (p[:, at] >= high)).any(1),
        "mu": mu,
        "jacobian": jac,
    }


def random_starts(n: int, rng: np.random.Generator) -> np.ndarray:
    low, high = np.array(LOW[:FILM]), np.array(HIGH[:FILM])
    out = low + (high - low) * rng.random((n, FILM))
    out[:, 0] = rng.uniform(0.8, 1.3, n)
    return out
