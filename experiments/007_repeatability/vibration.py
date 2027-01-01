"""After the registration: does the thickness swing with a fixed frequency in the order of the scans?

Scans follow each other at twice the sweep frequency. Lines are searched in the whole series against shuffled scans; then
one sine is learned on scans 1 to 50 (frequency, size, phase) and carried on to scans 51 to 100.

    uv run python experiments/007_repeatability/vibration.py
"""

from __future__ import annotations

import json

import numpy as np
import run

SWEEP_HZ = {
    "9.95ms": 50,
    "2.45ms": 200,
    "950us-triangle": 500,
    "950us-sine": 500,
    "450us": 1000,
    "213us": 1900,
}
SHUFFLES = 200


def waves(t: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Orthonormal sine, cosine and mean at each frequency: (F, n, 3)."""
    a = 2 * np.pi * f[:, None] * t
    return np.linalg.qr(np.stack([np.cos(a), np.sin(a), np.ones_like(a)], -1))[0]


def explained(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Share of the variance of x (..., n) that the wave of each frequency takes: (..., F)."""
    y = x - x.mean(-1, keepdims=True)
    return (np.einsum("fnk,...n->...fk", basis, y) ** 2).sum(-1) / (y**2).sum(-1)[..., None]


def ordered(r: dict) -> np.ndarray:
    x = np.zeros(sum(len(d["scans"]) for d in r["directions"]))
    for d in r["directions"]:
        v = np.array([s["p"][1] for s in d["scans"]])
        x[[s["scan"] for s in d["scans"]]] = v - v[: run.TRAIN // 2].mean()
    return x


def main() -> None:
    rng = np.random.default_rng([run.SEED, 11])
    out: dict = {
        "note": "not registered; searched after the registered results were seen",
        "series": {},
    }
    for key, sweep in SWEEP_HZ.items():
        x = ordered(json.loads((run.OUT / f"{key}.json").read_text(encoding="utf-8")))
        rate = 2 * sweep
        t = np.arange(len(x)) / rate
        f = np.linspace(rate / 100, rate / 2 * 0.99, 500)
        basis = waves(t, f)
        share = explained(x, basis)
        chance = np.percentile(
            explained(rng.permuted(np.tile(x, (SHUFFLES, 1)), axis=1), basis).max(1), 95
        )
        peaks = [
            i
            for i in range(1, len(f) - 1)
            if share[i] > chance and share[i] >= share[max(0, i - 15) : i + 16].max()
        ]
        n = run.TRAIN
        early = waves(t[:n], f)
        best = f[explained(x[:n], early).argmax()]
        a = 2 * np.pi * best * t
        wave = np.stack([np.cos(a), np.sin(a), np.ones_like(a)], 1)
        size = np.linalg.lstsq(wave[:n], x[:n], rcond=None)[0]
        rest = x[n:] - wave[n:, :2] @ size[:2]
        entry = {
            "scans_per_s": rate,
            "chance_95": float(chance),
            "lines_Hz": [{"Hz": float(f[i]), "share": float(share[i])} for i in peaks],
            "learned_1_50": {
                "Hz": float(best),
                "amplitude": float(np.hypot(*size[:2])),
                "sd_51_100": float(x[n:].std(ddof=1)),
                "sd_51_100_wave_removed": float(rest.std(ddof=1)),
            },
        }
        out["series"][key] = entry
        print(
            key,
            "chance",
            round(float(chance), 2),
            [(round(p["Hz"]), round(p["share"], 2)) for p in entry["lines_Hz"]],
            {k: round(v, 3) for k, v in entry["learned_1_50"].items()},
        )
    (run.OUT / "vibration.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
