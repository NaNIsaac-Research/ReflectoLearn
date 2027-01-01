"""Experiment 007: its own reflectivity against ReflectoSim, the error rule, and the counting plan. No measured data needed."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from reflectosim.kernel import parratt as reference

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "007_repeatability"))
import fit as xrr
import plan
import wander

FILM = [1.05, 304.3, 127.2, 5.9, 83.2, 2.66, 8.1]


@pytest.fixture(scope="module")
def curve():
    q = torch.linspace(0.04, 0.35, 300, dtype=torch.float64)[None]
    b = xrr.Batch(
        q,
        torch.full_like(q, 2e-4),
        torch.zeros_like(q),
        1e5 * (q / 0.04) ** 3,
        torch.ones_like(q),
        torch.ones_like(q),
    )
    p = torch.tensor([FILM + [0.0] * 4], dtype=torch.float64)
    b.counts, jac = xrr.jacobian(b, p)
    return b, p, jac[0].numpy()


def test_reflectivity_is_the_one_of_reflectosim():
    q = np.linspace(0.03, 0.36, 400)
    sld = np.array(
        [
            [
                0,
                FILM[2] + 1j * xrr.ABSORB[0],
                xrr.SLD_CR + 1j * xrr.ABSORB[1],
                xrr.SLD_SI + 1j * xrr.ABSORB[2],
            ]
        ]
    )
    want = reference(
        q[None],
        sld,
        np.array([[0, FILM[1], FILM[4], 0]]),
        np.array([[0, FILM[3], FILM[5], FILM[6]]]),
    )
    got = xrr.reflectivity(torch.as_tensor(q)[None], torch.tensor([FILM[1:]], dtype=torch.float64))
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-9)


def test_fit_finds_the_film_again(curve):
    b, p, _ = curve
    start = p[:, :7] * torch.tensor([[0.95, 1.002, 1.01, 0.9, 0.99, 1.1, 0.9]], dtype=torch.float64)
    r = xrr.fit(b, start)
    assert bool(r["converged"][0])
    np.testing.assert_allclose(r["p"][0, :7].numpy(), FILM, rtol=1e-4)


def test_a_stretched_scale_is_read_as_thickness(curve):
    b, p, _ = curve
    off = p.clone()
    off[:, 8] = 1.0
    shifted = xrr.Batch(b.q, b.sigma_q, xrr.jacobian(b, off)[0], b.factor, b.background, b.use)
    assert float(xrr.fit(shifted, p[:, :7])["p"][0, 1] / FILM[1] - 1) == pytest.approx(
        1e-3, rel=0.05
    )


def test_rule_without_terms_is_the_poisson_error(curve):
    b, _, jac = curve
    mu = b.counts[0].numpy()
    rule = {
        "gain": 0.0,
        "gain_length": 10.0,
        "shift": 0.0,
        "shift_length": 10.0,
        "offset": 0.0,
        "stretch": 0.0,
    }
    poisson = np.sqrt(np.diag(np.linalg.inv((jac / mu[:, None]).T @ jac)))
    np.testing.assert_allclose(
        wander.errors(jac, mu, wander.covariance(mu, mu, mu, rule)), poisson, rtol=1e-6
    )


def test_plan_keeps_the_total_and_beats_even_counting(curve):
    b, _, jac = curve
    mu = b.counts[0].numpy()
    flat = np.ones_like(mu)
    even = plan.spread(np.full(len(mu), float(plan.MEAN)), jac, mu, flat)
    for guard in (None, 1.25):
        times = plan.optimum(jac, mu, flat, guard)
        assert times.sum() == plan.MEAN * len(mu)
        assert times.min() >= 0
        assert times.max() <= plan.MOST
        got = plan.spread(times.astype(float), jac, mu, flat)
        assert got[1] < even[1]
        if guard:
            assert np.sqrt(np.delete(got / even, 1)).max() <= guard + 1e-6
