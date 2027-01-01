"""Runs the registered questions R1 to R4 of docs/repeatability/PREREG.md and keeps every fit.

    uv run python experiments/007_repeatability/run.py fits <series> [--device cpu|cuda] [--threads 1]
    uv run python experiments/007_repeatability/run.py reference

`fits` writes docs/repeatability/results/<series>.json: per scan the best of eight starts, the five stated errors, the
fits with angle or intensity freed, and the fits of summed scans.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import fit as xrr
import series
import wander

OUT = Path(__file__).resolve().parents[2] / "docs" / "repeatability" / "results"
FILM = tuple(range(xrr.FILM))
FREED = {"shift": (7,), "stretch": (8,), "shift+stretch": (7, 8), "slope+bend": (9, 10)}
SUMS = (2, 4, 6, 12, 25)
SEED = 20270101
TRAIN = 50


def summed(scans: list[series.Scan]) -> series.Scan:
    """Counts of several scans on one grid added up; each enters with its own factor."""
    first = scans[0]
    add = {
        n: sum(getattr(s, n) for s in scans) for n in ("counts", "background", "factor", "exposure")
    }
    return series.Scan(q=first.q, fwhm=first.fwhm, **add)


def best_of(
    scans: list[series.Scan],
    start: np.ndarray,
    rng: np.random.Generator,
    device: str,
    random: int = 7,
) -> dict:
    """Every scan from `start` and from random points; the lowest deviance counts."""
    n = len(scans)
    b = xrr.batch(scans, device)
    m = 1 + random
    wide = xrr.Batch(
        *(
            getattr(b, k).repeat_interleave(m, 0)
            for k in ("q", "sigma_q", "counts", "factor", "background", "use")
        )
    )
    starts = np.stack(
        [np.concatenate([start[None, :7], xrr.random_starts(random, rng)]) for _ in range(n)]
    ).reshape(-1, 7)
    r = xrr.fit(wide, torch.as_tensor(starts, device=device))
    dev = r["deviance"].reshape(n, m)
    pick = dev.argmin(1)
    at = torch.arange(n, device=device) * m + pick
    gap = (dev - dev.min(1, keepdim=True).values).cpu().numpy()
    out = {
        k: r[k][at].cpu().numpy()
        for k in ("p", "deviance", "information", "converged", "on_bound", "mu", "jacobian")
    }
    return out | {
        "first_start_gap": gap[:, 0],
        "random_elsewhere": float((gap[:, 1:] > 1.0).mean()),
        "picked_random": int((pick > 0).sum()),
    }


def by_direction(scans: list[series.Scan]) -> list[list[int]]:
    return [list(range(0, len(scans), 2)), list(range(1, len(scans), 2))]


def learned(scans: list[series.Scan], start: np.ndarray, device: str) -> tuple[list[dict], dict]:
    """Per direction the mean curve of the training scans with its residuals, and the covariance rule."""
    groups = []
    for ix in by_direction(scans):
        some = [scans[i] for i in ix]
        n = len(some)
        b = xrr.batch([summed(some)], device)
        r = xrr.fit(b, torch.as_tensor(start[None, :7], device=device))
        mu, jac = xrr.jacobian(b, r["p"], (*FILM, 7))
        mu, jac = mu[0].cpu().numpy() / n, jac[0].cpu().numpy() / n
        counts = np.array([s.counts for s in some])
        net = np.array([(s.counts - s.background).sum() for s in some])
        res = counts / (net / net.mean())[:, None]
        mean = res.mean(0)
        groups.append(
            {
                "residuals": res - mean,
                "misfit": mean / mu,
                "mu": mu,
                "signal": mu - b.background[0].cpu().numpy() / n,
                "slope": jac[:, 7],
                "jacobian": jac[:, :7],
                "deviance": float(r["deviance"][0]),
                "p": r["p"][0, :7].cpu().numpy(),
            }
        )
    return groups, wander.learn(
        [{k: g[k] for k in ("residuals", "mu", "signal", "slope")} for g in groups]
    )


def fits(key: str, device: str) -> dict:
    rng = np.random.default_rng([SEED, list(series.SERIES).index(key)])
    scans = series.load(key)
    grids = [{len(scans[i].q) for i in ix} for ix in by_direction(scans)]
    assert all(len(g) == 1 for g in grids), grids
    begin = np.array(
        [1.08, 304.4, 127.4, 5.9, 82.9, 2.7, 7.8]
    )  # the pilot's fit of the summed 9.95 ms scans
    start = {}
    for d, ix in enumerate(by_direction(scans)):
        start[d] = best_of([summed([scans[i] for i in ix if i < TRAIN])], begin, rng, device, 31)[
            "p"
        ][0]
    train, rule = learned(scans[:TRAIN], start[0], device)
    out: dict = {
        "series": key,
        "exposure_s": series.SERIES[key][2],
        "rule": rule,
        "directions": [],
        "names": xrr.NAMES,
    }
    for d, ix in enumerate(by_direction(scans)):
        some = [scans[i] for i in ix]
        g = train[d]
        r = best_of(some, start[d], rng, device)
        q = some[0].q
        spread = g["residuals"].var(0, ddof=1)
        nu = len(q) - xrr.FILM
        rows = []
        for i, scan in enumerate(ix):
            jac, mu = r["jacobian"][i], r["mu"][i]
            size = (
                r["p"][i, 0]
                * some[i].factor.sum()
                / (g["p"][0] * np.mean([s.factor.sum() for s in some[: TRAIN // 2]]))
            )
            poisson = np.sqrt(np.diag(np.linalg.inv(r["information"][i])))
            signal = mu - some[i].background
            slope = g["slope"] * size
            whole = wander.errors(jac, mu, wander.covariance(mu, signal, slope, rule))
            rows.append(
                {
                    "scan": scan,
                    "p": r["p"][i, :7].tolist(),
                    "deviance": float(r["deviance"][i]),
                    "points": len(q),
                    "converged": bool(r["converged"][i]),
                    "on_bound": bool(r["on_bound"][i]),
                    "first_start_gap": float(r["first_start_gap"][i]),
                    "size": float(size),
                    "errors": {
                        "poisson": poisson.tolist(),
                        "scaled": (poisson * np.sqrt(r["deviance"][i] / nu)).tolist(),
                        "points": wander.errors(
                            jac, mu, np.diag(mu * np.maximum(spread / g["mu"], 1e-3))
                        ).tolist(),
                        "rule": whole.tolist(),
                    },
                }
            )
        entry: dict = {
            "scans": rows,
            "q": [float(q.min()), float(q.max())],
            "step": float(np.median(np.diff(q))),
            "random_elsewhere": r["random_elsewhere"],
            "picked_random": r["picked_random"],
            "summed_fit": {"p": g["p"].tolist(), "deviance_per_point": g["deviance"] / nu},
        }
        b = xrr.batch(some, device)
        p = torch.as_tensor(r["p"], device=device)
        entry["freed"] = {}
        for name, more in FREED.items():
            f = xrr.fit(b, p, free=FILM + more)
            try:
                err = np.sqrt(np.linalg.inv(f["information"].cpu().numpy())[:, 1, 1]).tolist()
            except np.linalg.LinAlgError:
                err = None
            entry["freed"][name] = {
                "p": f["p"].cpu().numpy().tolist(),
                "d_Au_error": err,
                "deviance": f["deviance"].tolist(),
                "on_bound": f["on_bound"].tolist(),
            }
        corrected = [
            series.Scan(s.q, s.counts, s.background, s.factor * g["misfit"], s.fwhm, s.exposure)
            for s in some
        ]
        entry["misfit_added"] = (
            xrr.fit(xrr.batch(corrected, device), p)["p"][:, :7].cpu().numpy().tolist()
        )
        entry["sums"] = {}
        for n in SUMS:
            parts = [summed(some[i : i + n]) for i in range(0, len(some) - n + 1, n)]
            f = xrr.fit(
                xrr.batch(parts, device),
                torch.as_tensor(start[d], device=device)[None].expand(len(parts), -1),
            )
            entry["sums"][n] = f["p"][:, :7].cpu().numpy().tolist()
        entry["train"] = {k: g[k].tolist() for k in ("mu", "signal", "slope", "jacobian")}
        single = wander.learn([{k: g[k] for k in ("residuals", "mu", "signal", "slope")}])
        entry["rule_alone"] = single
        out["directions"].append(entry)
    return out


def reference() -> dict:
    rng = np.random.default_rng([SEED, 888])
    scan = series.reference()
    r = best_of([scan], np.array([1.0, 304.6, 127.0, 5.6, 82.4, 2.7, 7.5]), rng, "cpu", 31)
    poisson = np.sqrt(np.diag(np.linalg.inv(r["information"][0])))
    return {
        "p": r["p"][0, :7].tolist(),
        "poisson": poisson.tolist(),
        "scaled": (poisson * np.sqrt(r["deviance"][0] / (len(scan.q) - 7))).tolist(),
        "deviance": float(r["deviance"][0]),
        "points": len(scan.q),
    }


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["fits", "reference"])
    a.add_argument("series", nargs="?", choices=list(series.SERIES))
    a.add_argument("--device", default="cpu")
    a.add_argument("--threads", type=int, default=1)
    o = a.parse_args()
    torch.set_num_threads(o.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    result = reference() if o.what == "reference" else fits(o.series, o.device)
    result["made"] = {
        "seconds": round(time.perf_counter() - began, 1),
        "device": o.device,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "seed": SEED,
    }
    name = "scan888" if o.what == "reference" else o.series
    (OUT / f"{name}.json").write_text(json.dumps(result), encoding="utf-8", newline="\n")
    print(name, result["made"])


if __name__ == "__main__":
    main()
