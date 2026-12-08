"""The opt-in likelihood preset of refine (ReflectoLearn#25): the Poisson deviance loss, the stages,
and that the preset reaches the maximum-likelihood fit where the default strategy stops short.

The curve is a Poisson draw from refine's own forward model, so the model is exact and only the
search is tested. About half a minute on CPU.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reflectolearn.refine import (
    RefineConfig,
    RefineStage,
    likelihood_stages,
    poisson_deviance_loss,
    refine,
    refine_multistart,
)
from reflectolearn.refine.pipeline import _default_stages, make_forward

WL = 1.5406
S = 1e6  # counts at R = 1
RANGES = SimpleNamespace(thickness=(10.0, 1200.0), roughness=(0.0, 15.0), sld=(5.0, 100.0))
SUB = torch.tensor([[20.07, 3.0]])
TRUTH = {
    "thickness": 240.0,
    "roughness": 6.0,
    "sld": 45.0,
    "i0": 1.0,
    "bkg": -7.0,
    "tth_offset": 0.0,
    "dq": 0.002,
    "kalpha2_ratio": 0.5,
    "footprint": 500.0,
    "oxide_thickness": 0.0,
    "oxide_sld": 18.9,
    "oxide_roughness": 3.0,
}
EFFECTS = {"tth_offset", "dq", "kalpha2", "footprint"}


def deviance(lam: np.ndarray, y: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / lam), 0.0) - (y - lam)
    return 2 * t


def test_poisson_loss_is_the_mean_deviance():
    r = torch.tensor([[1e-1, 1e-3, 1e-5, 2e-7]])
    y = np.array([[99_000.0, 1_050.0, 7.0, 0.0]])  # last point: zero counts
    log_r_obs = torch.log10(torch.as_tensor(np.maximum(y, S * 1e-15) / S)).float()
    mask = torch.ones_like(r)
    got = float(poisson_deviance_loss(S)(r, log_r_obs, mask))
    y_in = S * 10.0 ** log_r_obs.double().numpy()  # the counts the float32 input carries
    want = deviance(S * r.double().numpy(), y_in).mean()
    assert got == pytest.approx(want, rel=1e-5)


def test_per_point_scale_weights_each_point_by_its_counts():
    """A stitched curve: the first two points come from a segment counted with a 100x attenuator."""
    r = torch.tensor([[1e-1, 1e-3, 1e-5, 2e-7]])
    s = np.array([S / 100, S / 100, S, S])
    y = np.array([[990.0, 11.0, 7.0, 0.0]])
    log_r_obs = torch.log10(torch.as_tensor(np.maximum(y, s * 1e-15) / s)).float()
    got = float(poisson_deviance_loss(torch.as_tensor(s))(r, log_r_obs, torch.ones_like(r)))
    y_in = s * 10.0 ** log_r_obs.double().numpy()
    want = deviance(s * r.double().numpy(), y_in).mean()
    assert got == pytest.approx(want, rel=1e-5)
    one_scale = float(poisson_deviance_loss(S)(r, log_r_obs, torch.ones_like(r)))
    assert one_scale > 10 * got


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_counts_scale_must_be_positive(bad):
    with pytest.raises(ValueError, match="counts_scale"):
        poisson_deviance_loss(torch.tensor([S, bad]))


def test_multistart_repeats_a_per_curve_scale():
    """(B, Q) scales follow their curves into the stacked starts of refine_multistart."""
    q = torch.linspace(0.02, 0.2, 50)
    scale = torch.stack([torch.full((50,), S), torch.full((50,), S / 100)])
    stage = RefineStage("p", optimize=("thickness",), loss="poisson", steps=2, lr=0.01)
    p, info = refine_multistart(
        torch.tensor([[240.0, 6.0, 45.0], [300.0, 6.0, 45.0]]),
        SUB,
        q,
        torch.full((2, 50), -3.0),
        torch.ones(2, 50),
        RANGES,
        wavelength=WL,
        config=RefineConfig(stages=[stage], counts_scale=scale),
    )
    assert p.shape == (2, 3)
    assert len(info["alias"]["starts"]) == 4


def test_default_stages_unchanged():
    cfg = RefineConfig()
    assert cfg.counts_scale is None
    assert [(s.name, s.loss, s.steps, s.lr) for s in cfg.stages] == [
        ("1.scale", "linear_mse", 120, 0.05),
        ("2.structure", "correlation", 200, 0.03),
        ("3.fine", "log_mse", 300, 0.03),
    ]


def test_fine_lr_001_gives_the_stages_before_69():
    """The stages the likelihood preset, C_refine and the original-path tests were run with."""
    old = _default_stages(fine_lr=0.01)
    assert [(s.name, s.loss, s.steps, s.lr) for s in old] == [
        ("1.scale", "linear_mse", 120, 0.05),
        ("2.structure", "correlation", 200, 0.03),
        ("3.fine", "log_mse", 300, 0.01),
    ]
    assert [s.optimize for s in old] == [s.optimize for s in _default_stages()]


def test_likelihood_stages():
    assert [(s.name, s.loss, s.steps, s.lr) for s in likelihood_stages()] == [
        ("1.scale", "linear_mse", 1200, 0.05),
        ("3.fine", "poisson", 3000, 0.01),
        ("4.polish0.001", "poisson", 3000, 1e-3),
        ("4.polish0.0001", "poisson", 3000, 1e-4),
    ]


def test_poisson_stage_needs_counts_scale():
    q = torch.linspace(0.02, 0.2, 50)
    with pytest.raises(ValueError, match="counts_scale"):
        refine(
            torch.tensor([[240.0, 6.0, 45.0]]),
            SUB,
            q,
            torch.full((1, 50), -3.0),
            torch.ones(1, 50),
            RANGES,
            wavelength=WL,
            config=RefineConfig(stages=likelihood_stages(budget=1)),
        )


def test_likelihood_preset_reaches_the_ml_fit():
    """From a start 10 % off in thickness, the preset ends at least as well as the truth itself
    (whose deviance is above the maximum likelihood's by about the number of free parameters)."""
    tth = np.linspace(0.2, 6.0, 291)
    q = torch.as_tensor(4 * math.pi / WL * np.sin(np.radians(tth / 2)), dtype=torch.float32)
    cfg = RefineConfig.likelihood(S, fit_oxide=False)
    fwd = make_forward(q, SUB, wavelength=WL, config=cfg, device=torch.device("cpu"))

    def lam(state):
        with torch.no_grad():
            return S * fwd({k: v.reshape(1) for k, v in state.items()}, EFFECTS).double().numpy()[0]

    truth = {k: torch.tensor(v) for k, v in TRUTH.items()}
    y = np.random.default_rng(0).poisson(lam(truth)).astype(float)
    log_r_obs = torch.as_tensor(np.log10(np.maximum(y, S * 1e-15) / S), dtype=torch.float32)

    def fit(config):
        _, info = refine(
            torch.tensor([[264.0, 4.8, 45.0]]),
            SUB,
            q,
            log_r_obs[None],
            torch.ones(1, len(q)),
            RANGES,
            wavelength=WL,
            config=config,
        )
        return {k: v[0] for k, v in info["state"].items()}

    d_truth = deviance(lam(truth), y).sum()
    end = fit(cfg)
    assert deviance(lam(end), y).sum() <= d_truth
    assert abs(float(end["thickness"]) / TRUTH["thickness"] - 1) < 0.002


def test_likelihood_preset_keeps_the_default_offset_bound():
    """The offset bound is a per-instrument setting: the preset does not widen it (ReflectoLearn#71)."""
    assert (
        RefineConfig.likelihood(S).tth_offset_bounds
        == RefineConfig().tth_offset_bounds
        == (-0.08, 0.08)
    )
    assert RefineConfig.likelihood(S, tth_offset_bounds=(-0.2, 0.2)).tth_offset_bounds == (
        -0.2,
        0.2,
    )


def test_an_instrument_with_a_large_offset_needs_a_wider_bound():
    """A stitched curve like a beamline's, 2θ below 1° counted with a 100x attenuator, true offset
    +0.11°. With the default bound the offset rests on +0.08 and SLD is biased (measured 41.65);
    passing ±0.20 recovers both (measured +0.1118, SLD 45.27)."""
    tth = np.linspace(0.2, 6.0, 291)
    q = torch.as_tensor(4 * math.pi / WL * np.sin(np.radians(tth / 2)), dtype=torch.float32)
    scale = torch.as_tensor(np.where(tth < 1.0, S / 100, S))
    cfg = RefineConfig.likelihood(scale, fit_oxide=False)
    fwd = make_forward(q, SUB, wavelength=WL, config=cfg, device=torch.device("cpu"))
    truth = {k: torch.tensor([v]) for k, v in (TRUTH | {"tth_offset": 0.11}).items()}
    with torch.no_grad():
        r = fwd(truth, EFFECTS).double().numpy()[0]
    s = scale.numpy()
    y = np.random.default_rng(0).poisson(s * r).astype(float)
    log_r_obs = torch.as_tensor(np.log10(np.maximum(y, s * 1e-15) / s), dtype=torch.float32)

    def fit(bounds):
        config = RefineConfig.likelihood(scale, fit_oxide=False, tth_offset_bounds=bounds)
        p, info = refine(
            torch.tensor([[264.0, 4.8, 45.0]]),
            SUB,
            q,
            log_r_obs[None],
            torch.ones(1, len(q)),
            RANGES,
            wavelength=WL,
            config=config,
        )
        return float(info["tth_offset"][0]), bool(info["tth_offset_at_bound"][0]), float(p[0, 2])

    offset, at_bound, sld = fit((-0.08, 0.08))
    assert at_bound
    assert sld < 0.95 * TRUTH["sld"]
    offset, at_bound, sld = fit((-0.20, 0.20))
    assert offset == pytest.approx(0.11, abs=0.015)
    assert not at_bound
    assert sld == pytest.approx(TRUTH["sld"], rel=0.02)
