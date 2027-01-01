"""The rule for an honest error: counts, an intensity and an angle that wander along each scan, and an angle scale that
differs from scan to scan.

Covariance of the counts of one scan: diag(mu) + m m^T g^2 K(L_g) + m' m'^T [s^2 K(L_s) + a^2 + b^2 x x^T], m the
expected signal, m' its slope in q, x the place in the scan from -1 to 1, K exponential. Six numbers, learned by
Gaussian likelihood on the residuals of repeated scans about the mean curve of their sweep direction; lengths in
detector points, shifts in 1e-3 / Å.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

NUMBERS = ("gain", "gain_length", "shift", "shift_length", "offset", "stretch")


def covariance(mu: np.ndarray, signal: np.ndarray, slope: np.ndarray, rule: dict) -> np.ndarray:
    """`signal`: expected counts without background; `slope`: its derivative in q, per 1e-3 / Å."""
    n = len(mu)
    gap = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    x = np.linspace(-1.0, 1.0, n)
    angle = (
        rule["shift"] ** 2 * np.exp(-gap / rule["shift_length"])
        + rule["offset"] ** 2
        + rule["stretch"] ** 2 * np.outer(x, x)
    )
    return (
        np.diag(mu)
        + np.outer(signal, signal) * rule["gain"] ** 2 * np.exp(-gap / rule["gain_length"])
        + np.outer(slope, slope) * angle
    )


def learn(groups: list[dict]) -> dict:
    """`groups`: per direction {residuals (n, Q), mu, signal, slope}; residuals about the direction's own mean."""

    def cost(t: np.ndarray) -> float:
        rule = dict(zip(NUMBERS, np.exp(t), strict=True))
        total = 0.0
        for g in groups:
            try:
                c = cho_factor(covariance(g["mu"], g["signal"], g["slope"], rule), lower=True)
            except np.linalg.LinAlgError:
                return 1e12
            r = g["residuals"]
            total += (
                0.5 * np.einsum("iq,qi->", r, cho_solve(c, r.T))
                + (len(r) - 1) * np.log(np.diag(c[0])).sum()
            )
        return total

    start = np.log([0.05, 40.0, 0.2, 40.0, 0.1, 0.2])
    limits = [
        (np.log(a), np.log(b))
        for a, b in ((1e-3, 0.5), (1, 400), (1e-3, 3), (1, 400), (1e-3, 3), (1e-3, 3))
    ]
    best = minimize(cost, start, method="L-BFGS-B", bounds=limits, options={"maxiter": 60})
    return dict(zip(NUMBERS, map(float, np.exp(best.x)), strict=True)) | {
        "cost": float(best.fun),
        "converged": bool(best.success),
    }


def errors(jac: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Standard errors of a Poisson maximum-likelihood fit whose counts really have the covariance `cov`."""
    w = jac / mu[:, None]
    a = np.linalg.inv(w.T @ jac)
    return np.sqrt(np.diag(a @ (w.T @ cov @ w) @ a))
