"""Numbers of R1 to R4 and R7 from the saved fits: docs/repeatability/results/summary.json and a table on the screen.

uv run python experiments/007_repeatability/report.py
"""

from __future__ import annotations

import json

import numpy as np
import run
import series
import wander

D = 1
RESAMPLES = 2000
TERMS = {"angle": ("shift", "offset", "stretch"), "intensity": ("gain",)}


def pooled(groups: list[np.ndarray]) -> np.ndarray:
    """SD about the mean of each direction, over the last axis."""
    squares = sum(((g - g.mean(-1, keepdims=True)) ** 2).sum(-1) for g in groups)
    return np.sqrt(squares / sum(g.shape[-1] - 1 for g in groups))


def again(
    groups: list[np.ndarray], rng: np.random.Generator, times: int = RESAMPLES
) -> list[np.ndarray]:
    """Scans drawn again within each direction; a group (..., n) becomes (..., times, n)."""
    return [g[..., rng.integers(0, g.shape[-1], (times, g.shape[-1]))] for g in groups]


def drawn_sd(groups: list[np.ndarray]) -> np.ndarray:
    """SD of scans drawn again: short by (n - 1) / n in variance, since some come twice."""
    n = sum(g.shape[-1] for g in groups)
    return pooled(groups) * np.sqrt(n / (n - len(groups)))


def percentiles(x: np.ndarray) -> list[float]:
    return np.percentile(x, [2.5, 97.5]).tolist()


def honest(values: list[np.ndarray], errors: list[np.ndarray], rng: np.random.Generator) -> dict:
    """Scatter of the values of each direction against their stated errors."""
    stated = float(np.median(np.concatenate(errors)))
    ratio = float(pooled(values) / stated)
    both = again([np.stack([v, e]) for v, e in zip(values, errors, strict=True)], rng)
    drawn = drawn_sd([g[0] for g in both]) / np.median(np.concatenate([g[1] for g in both], -1), -1)
    z = np.concatenate(
        [(v - v.mean()) / e / np.sqrt(1 - 1 / len(v)) for v, e in zip(values, errors, strict=True)]
    )
    return {
        "stated": stated,
        "ratio": ratio,
        "interval": percentiles(drawn),
        "within_1": float((abs(z) < 1).mean()),
        "within_2": float((abs(z) < 2).mean()),
        "honest": bool(0.8 <= ratio <= 1.25),
    }


def rule_error(direction: dict, rule: dict, size: float = 1.0) -> np.ndarray:
    t = {k: np.array(v) for k, v in direction["train"].items()}
    return wander.errors(
        t["jacobian"] * size,
        t["mu"] * size,
        wander.covariance(t["mu"] * size, t["signal"] * size, t["slope"] * size, rule),
    )


def one(key: str, every: dict, rng: np.random.Generator) -> dict:
    r = every[key]
    half = run.TRAIN // 2
    values = [np.array([s["p"] for s in d["scans"]]) for d in r["directions"]]
    test = [v[half:] for v in values]
    out: dict = {"exposure_s": r["exposure_s"], "R1": {}}
    for k, name in enumerate(r["names"][: run.xrr.FILM]):
        g = [v[:, k] for v in values]
        out["R1"][name] = {
            "mean": float(np.mean([x.mean() for x in g])),
            "sd": float(pooled(g)),
            "interval": percentiles(drawn_sd(again(g, rng))),
            "sd_all": float(np.concatenate(g).std(ddof=1)),
            "up_minus_down": float(g[0].mean() - g[1].mean()),
        }
    scans = [s for d in r["directions"] for s in d["scans"]]
    out["fits"] = {
        "not_converged": sum(not s["converged"] for s in scans),
        "on_bound": sum(s["on_bound"] for s in scans),
        "picked_random": sum(d["picked_random"] for d in r["directions"]),
        "random_elsewhere": float(np.mean([d["random_elsewhere"] for d in r["directions"]])),
    }
    numbers = {
        n: float(np.median([every[o]["rule"][n] for o in every if o != key]))
        for n in wander.NUMBERS
    }
    errors = {
        n: [np.array([s["errors"][n][D] for s in d["scans"]])[half:] for d in r["directions"]]
        for n in ("poisson", "scaled", "points", "rule")
    }
    errors["others"] = [
        np.array([rule_error(d, numbers, s["size"])[D] for s in d["scans"][half:]])
        for d in r["directions"]
    ]
    sd = float(pooled([v[:, D] for v in test]))
    d_au = [v[:, D] for v in test]
    out["R2"] = {
        "sd": sd,
        "interval": percentiles(drawn_sd(again(d_au, rng))),
        "errors": {n: honest(d_au, es, rng) for n, es in errors.items()},
    }
    why: dict = {"freed": {}}
    for name in run.FREED:
        p = [np.array(d["freed"][name]["p"])[half:, D] for d in r["directions"]]
        e = [np.array(d["freed"][name]["d_Au_error"])[half:] for d in r["directions"]]
        why["freed"][name] = {
            "sd": pooled(p),
            "stated": float(np.median(np.concatenate(e))),
            "on_bound": int(
                sum(np.sum(d["freed"][name]["on_bound"][half:]) for d in r["directions"])
            ),
        }
        why["freed"][name]["ratio"] = why["freed"][name]["sd"] / why["freed"][name]["stated"]
    poisson2 = np.mean(
        [
            rule_error(d, r["rule"] | dict.fromkeys(("gain", "shift", "offset", "stretch"), 0.0))[D]
            ** 2
            for d in r["directions"]
        ]
    )
    excess = sd**2 - poisson2
    why["terms"] = {}
    for name, keep in TERMS.items():
        off = {k: 0.0 for k in ("gain", "shift", "offset", "stretch") if k not in keep}
        v = np.mean([rule_error(d, r["rule"] | off)[D] ** 2 for d in r["directions"]])
        why["terms"][name] = float((v - poisson2) / excess)
    why["counting_share_of_variance"] = float(poisson2 / sd**2)
    step = r["directions"][0]["step"]
    dwell = r["exposure_s"] / len(r["directions"][0]["train"]["mu"])
    why["rule"] = {n: r["rule"][n] for n in wander.NUMBERS}
    why["rule_by_direction"] = [
        {n: d["rule_alone"][n] for n in wander.NUMBERS} for d in r["directions"]
    ]
    why["lengths"] = [
        {
            n: {
                "points": d["rule_alone"][n],
                "q": d["rule_alone"][n] * step,
                "ms": d["rule_alone"][n] * dwell * 1e3,
            }
            for n in ("gain_length", "shift_length")
        }
        for d in r["directions"]
    ]
    why["misfit"] = {
        "deviance_per_point_summed": [
            d["summed_fit"]["deviance_per_point"] for d in r["directions"]
        ],
        "sd_with_misfit_added": pooled(
            [np.array(d["misfit_added"])[half:, D] for d in r["directions"]]
        ),
    }
    out["why"] = why
    out["reference"] = beside(r, values, sd, out["R2"]["errors"]["poisson"]["stated"], rng)
    sums = {1: pooled([v[:, D] for v in values])}
    for n in run.SUMS:
        g = [np.array(d["sums"][str(n)])[:, D] for d in r["directions"]]
        sums[n] = pooled(g)
    out["R4"] = {str(n): {"exposure_s": n * r["exposure_s"], "sd": v} for n, v in sums.items()}
    return out


def beside(
    r: dict, values: list[np.ndarray], sd: float, counting: float, rng: np.random.Generator
) -> dict:
    """Not registered: the scatter as a stretch of the angle scale, and what a second measurement would take out.

    `next_scan` and `same_direction`: SD of the difference of two scans over the SD of one; 1.41 when they share nothing.
    `same_scan`: what the rule leaves when the angle is known, in Å.
    """
    x = np.zeros(sum(len(v) for v in values))
    for d, v in zip(r["directions"], values, strict=True):
        x[[s["scan"] for s in d["scans"]]] = v[:, D] - v[:, D].mean()

    def difference(y: np.ndarray, lag: int) -> float:
        return float((y[lag:] - y[:-lag]).std(ddof=1) / y.std(ddof=1))

    still = [
        rule_error(d, r["rule"] | dict.fromkeys(("shift", "offset", "stretch"), 0.0))[D] ** 2
        for d in r["directions"]
    ]
    mean = np.mean([v[:, D].mean() for v in values])
    return {
        "equivalent_stretch_1e-4": float(np.sqrt(sd**2 - counting**2) / mean * 1e4),
        "next_scan": difference(x, 1),
        "same_direction": difference(x, 2),
        "next_scan_by_chance": percentiles(
            np.array([difference(rng.permutation(x), 1) for _ in range(RESAMPLES)])
        ),
        "same_scan": float(np.sqrt(np.mean(still))),
    }


def slope(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.polyfit(np.log(x), np.log(y), 1)[0]


def against_time(every: dict, rng: np.random.Generator) -> dict:
    """Slope over the single scans of the six series, and over sums inside each series."""
    single = [
        [np.array([s["p"][D] for s in d["scans"]]) for d in r["directions"]] for r in every.values()
    ]
    t = np.array([r["exposure_s"] for r in every.values()])
    drawn = np.array([drawn_sd(again(g, rng)) for g in single])
    out: dict = {
        "across": {
            "slope": slope(t, np.array([pooled(g) for g in single])),
            "interval": percentiles(slope(t, drawn)),
        },
        "inside": {},
    }
    sizes = [n for n in (1, *run.SUMS) if n <= 12]
    for k, one_series in zip(every, single, strict=True):
        groups = [
            one_series
            if n == 1
            else [np.array(d["sums"][str(n)])[:, D] for d in every[k]["directions"]]
            for n in sizes
        ]
        x = np.array(sizes, float)
        boot = np.maximum(np.array([drawn_sd(again(g, rng)) for g in groups]), 1e-6)
        out["inside"][k] = {
            "slope": slope(x, np.array([pooled(g) for g in groups])),
            "interval": percentiles(slope(x, boot)),
        }
    return out


def alarms(z: np.ndarray, chart: str, limit: float) -> np.ndarray:
    """First alarm of each row of standardised values, its length when there is none."""
    if chart == "Shewhart":
        hit = abs(z) > limit
    else:
        up = np.zeros(len(z))
        down = np.zeros(len(z))
        hit = np.zeros(z.shape, bool)
        for i in range(z.shape[1]):
            if chart == "EWMA":
                up = 0.8 * up + 0.2 * z[:, i]
                wide = np.sqrt(0.2 / 1.8 * (1 - 0.8 ** (2 * (i + 1))))
                hit[:, i] = abs(up) > limit * wide
            else:
                up = np.maximum(0, up + z[:, i] - 0.5)
                down = np.maximum(0, down - z[:, i] - 0.5)
                hit[:, i] = np.maximum(up, down) > limit
    return np.where(hit.any(1), hit.argmax(1) + 1, z.shape[1])


def control(r: dict, rng: np.random.Generator) -> dict:
    """R7: the thicknesses in their order, each direction centred on its scans 1 to 50."""
    half = run.TRAIN // 2
    x = np.zeros(2 * len(r["directions"][0]["scans"]))
    for d in r["directions"]:
        v = np.array([s["p"][D] for s in d["scans"]])
        x[[s["scan"] for s in d["scans"]]] = v - v[:half].mean()
    sd = np.sqrt((x[: run.TRAIN] ** 2).sum() / (run.TRAIN - 2))
    z = x / sd
    usual = {"Shewhart": 3.0, "EWMA": 3.0, "CUSUM": 5.0}
    rest = z[run.TRAIN :]

    def paths(n: int, length: int) -> np.ndarray:
        blocks = rng.integers(0, len(rest) - 9, (n, length // 10 + 1))
        return (rest - rest.mean())[(blocks[:, :, None] + np.arange(10)).reshape(n, -1)[:, :length]]

    out: dict = {
        "sd": float(sd),
        "lag_1": float(np.corrcoef(z[:-1], z[1:])[0, 1]),
        "lag_2": float(np.corrcoef(z[:-2], z[2:])[0, 1]),
        "mean_shift_51_100_sd": float(rest.mean()),
        "charts": {},
    }
    null = paths(2000, 2000)
    for chart, limit in usual.items():
        hits = 0
        left = rest.copy()
        while len(left):
            at = int(alarms(left[None], chart, limit)[0])
            if at == len(left) and not (
                alarms(np.concatenate([left, [1e9]])[None], chart, limit)[0] <= len(left)
            ):
                break
            hits += 1
            left = left[at:]
        mean_run = float(alarms(null, chart, limit).mean())
        low, high = 0.5, 60.0
        for _ in range(14):
            mid = (low + high) / 2
            low, high = (mid, high) if alarms(null, chart, mid).mean() < 370 else (low, mid)
        entry = {
            "usual_limit": limit,
            "false_alarms_51_100": hits,
            "mean_run_length": mean_run,
            "limit_for_370": high,
            "drift": {},
        }
        for drift in (0.1, 0.3, 1.0):
            path = paths(2000, 1000) + drift / sd / 50.0 * np.arange(1, 1001)
            at = alarms(path, chart, high)
            entry["drift"][str(drift)] = {
                "median": float(np.median(at)),
                "p90": float(np.percentile(at, 90)),
                "drifted_by_then": float(np.median(at) * drift / 50),
            }
        out["charts"][chart] = entry
    return out


def main() -> None:
    rng = np.random.default_rng([run.SEED, 9])
    every = {
        k: json.loads((run.OUT / f"{k}.json").read_text(encoding="utf-8")) for k in series.SERIES
    }
    ref = json.loads((run.OUT / "scan888.json").read_text(encoding="utf-8"))
    out: dict = {
        "series": {k: one(k, every, rng) for k in every},
        "R4": against_time(every, rng),
        "R3": {"scan888": ref},
        "R7": control(every["9.95ms"], rng),
    }
    for k, s in out["series"].items():
        m = s["R1"]["d_Au"]
        se = float(np.hypot(m["sd"] / 10, ref["scaled"][D]))
        out["R3"][k] = {
            "d_Au": m["mean"],
            "minus_888": m["mean"] - ref["p"][D],
            "in_errors": (m["mean"] - ref["p"][D]) / se,
            "d_Cr": s["R1"]["d_Cr"]["mean"],
            "d_Cr_minus_888": s["R1"]["d_Cr"]["mean"] - ref["p"][4],
        }
        e = s["R2"]["errors"]
        w = s["why"]
        print(
            f"{k:15} d {m['mean']:.3f} sd {s['R2']['sd']:.3f} ({s['R2']['interval'][0]:.3f}-{s['R2']['interval'][1]:.3f}) all {m['sd_all']:.3f} |",
            " ".join(
                f"{n} {v['stated']:.3f} x{v['ratio']:.2f} {v['within_1']:.0%}/{v['within_2']:.0%}"
                for n, v in e.items()
            ),
        )
        print(
            "    share of excess",
            {n: round(v, 2) for n, v in w["terms"].items()},
            "counting",
            round(w["counting_share_of_variance"], 2),
            "| freed",
            {n: (round(v["sd"], 2), round(v["ratio"], 2)) for n, v in w["freed"].items()},
            "| misfit",
            [round(v, 1) for v in w["misfit"]["deviance_per_point_summed"]],
            round(w["misfit"]["sd_with_misfit_added"], 3),
        )
        print("    rule", {n: round(v, 3) for n, v in w["rule"].items()}, "fits", s["fits"])
        print(
            "    sums",
            {n: round(v["sd"], 3) for n, v in s["R4"].items()},
            "minus 888",
            round(out["R3"][k]["minus_888"], 3),
            "in errors",
            round(out["R3"][k]["in_errors"], 1),
        )
        print("    reference", {n: np.round(v, 2).tolist() for n, v in s["reference"].items()})
    print("slopes", out["R4"])
    print("control", json.dumps(out["R7"], default=float)[:1500])
    (run.OUT / "summary.json").write_text(
        json.dumps(out, indent=1, default=float), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
