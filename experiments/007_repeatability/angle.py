"""Not registered: what an error of the angle does to the fit, and whether the scans carry its signature.

1. A calculated, noise-free curve with q stretched, fitted as if it were not.
2. Change of each parameter for a shift of q and for a tilt about the middle of the scan.
3. Correlation of d_Au with the SLD of Au over the scans, as found and as the learned rule foresees it.

    uv run python experiments/007_repeatability/angle.py
"""

from __future__ import annotations

import json
import math

import fit as xrr
import numpy as np
import run
import series
import torch
import wander

WAVELENGTH = 0.68939
OFF = dict.fromkeys(("gain", "shift", "offset", "stretch"), 0.0)


def stretched(film: list[float]) -> dict:
    p0 = torch.tensor([film + [0.0] * 4], dtype=torch.float64)
    b = xrr.batch([series.load("9.95ms")[0]])
    out = {}
    for x in (-10, -5, 5, 10):
        p = p0.clone()
        p[:, 8] = x / 10.0
        b.counts = xrr.jacobian(b, p)[0]
        f = xrr.fit(b, p0[:, :7])
        change = (f["p"][0, :7] / p0[0, :7] - 1.0) * 1e4
        out[str(x)] = {
            "d_Au": float(change[1]),
            "sld_Au": float(change[2]),
            "d_Cr": float(change[4]),
            "deviance": float(f["deviance"][0]),
        }
    return out


def correlation(c: np.ndarray) -> float:
    return float(c[1, 2] / math.sqrt(c[1, 1] * c[2, 2]))


def signature(r: dict) -> dict:
    found, rule, counting, shift, tilt = [], [], [], [], []
    for d in r["directions"]:
        t = {k: np.array(v) for k, v in d["train"].items()}
        w = t["jacobian"] / t["mu"][:, None]
        a = np.linalg.inv(w.T @ t["jacobian"])
        found.append(np.cov(np.array([s["p"] for s in d["scans"]]).T))
        for into, numbers in ((rule, r["rule"]), (counting, r["rule"] | OFF)):
            into.append(
                a @ (w.T @ wander.covariance(t["mu"], t["signal"], t["slope"], numbers) @ w) @ a
            )
        shift.append(a @ (w.T @ t["slope"]))
        tilt.append(a @ (w.T @ (t["slope"] * np.linspace(-1.0, 1.0, len(t["mu"])))))
    ends = math.hypot(r["rule"]["offset"], r["rule"]["stretch"], r["rule"]["shift"]) * 1e-3
    return {
        "d_Au_with_SLD": {
            "found": correlation(np.mean(found, 0)),
            "rule": correlation(np.mean(rule, 0)),
            "counting": correlation(np.mean(counting, 0)),
        },
        "per_1e-3_shift": {
            "d_Au": float(np.mean(shift, 0)[1]),
            "sld_Au": float(np.mean(shift, 0)[2]),
        },
        "per_1e-3_tilt": {"d_Au": float(np.mean(tilt, 0)[1]), "sld_Au": float(np.mean(tilt, 0)[2])},
        "angle_sd_at_the_ends_deg": math.degrees(ends * WAVELENGTH / (4 * math.pi)),
    }


def main() -> None:
    torch.set_num_threads(1)
    every = {
        k: json.loads((run.OUT / f"{k}.json").read_text(encoding="utf-8")) for k in series.SERIES
    }
    out = {
        "note": "not registered",
        "stretched_1e-4": stretched(every["9.95ms"]["directions"][0]["summed_fit"]["p"]),
        "series": {k: signature(r) for k, r in every.items()},
    }
    print(json.dumps(out, indent=1))
    (run.OUT / "angle.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
