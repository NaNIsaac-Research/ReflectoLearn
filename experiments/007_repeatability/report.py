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


def pooled(groups: list[np.ndarray]) -> float:
    """SD about the mean of each direction."""
    return float(
        np.sqrt(sum(((g - g.mean()) ** 2).sum() for g in groups) / sum(len(g) - 1 for g in groups))
    )


def interval(groups: list[np.ndarray], statistic, rng: np.random.Generator) -> list[float]:
    """Resampled scans within each direction; `groups` may be (n, k) arrays."""
    got = [
        statistic([g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(RESAMPLES)
    ]
    return np.percentile(got, [2.5, 97.5]).tolist()


def honest(groups: list[np.ndarray], rng: np.random.Generator) -> dict:
    """`groups`: per direction (n, 2) of value and stated error."""

    def ratio(gs: list[np.ndarray]) -> float:
        return pooled([g[:, 0] for g in gs]) / float(
            np.median(np.concatenate([g[:, 1] for g in gs]))
        )

    z = np.concatenate(
        [(g[:, 0] - g[:, 0].mean()) / g[:, 1] / np.sqrt(1 - 1 / len(g)) for g in groups]
    )
    r = ratio(groups)
    return {
        "stated": float(np.median(np.concatenate([g[:, 1] for g in groups]))),
        "ratio": r,
        "interval": interval(groups, ratio, rng),
        "within_1": float((abs(z) < 1).mean()),
        "within_2": float((abs(z) < 2).mean()),
        "honest": bool(0.8 <= r <= 1.25),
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
            "sd": pooled(g),
            "interval": interval(g, pooled, rng),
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
    sd = pooled([v[:, D] for v in test])
    out["R2"] = {
        "sd": sd,
        "interval": interval([v[:, D] for v in test], pooled, rng),
        "errors": {
            n: honest([np.stack([v[:, D], e], 1) for v, e in zip(test, es, strict=True)], rng)
            for n, es in errors.items()
        },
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
    sums = {1: pooled([v[:, D] for v in values])}
    for n in run.SUMS:
        g = [np.array(d["sums"][str(n)])[:, D] for d in r["directions"]]
        sums[n] = pooled(g)
    out["R4"] = {str(n): {"exposure_s": n * r["exposure_s"], "sd": v} for n, v in sums.items()}
    return out


def slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def against_time(every: dict, rng: np.random.Generator) -> dict:
    """Slope over the single scans of the six series, and over sums inside each series."""
    single = {
        k: [np.array([s["p"][D] for s in d["scans"]]) for d in r["directions"]]
        for k, r in every.items()
    }
    t = np.array([every[k]["exposure_s"] for k in single])
    y = np.array([pooled(g) for g in single.values()])
    got = [
        slope(
            t,
            np.array(
                [pooled([g[rng.integers(0, len(g), len(g))] for g in gs]) for gs in single.values()]
            ),
        )
        for _ in range(RESAMPLES)
    ]
    out: dict = {
        "across": {"slope": slope(t, y), "interval": np.percentile(got, [2.5, 97.5]).tolist()},
        "inside": {},
    }
    sizes = [n for n in (1, *run.SUMS) if n <= 12]
    for k, r in every.items():
        groups = [
            [
                np.array([s["p"] for s in d["scans"]])[:, D]
                if n == 1
                else np.array(d["sums"][str(n)])[:, D]
                for d in r["directions"]
            ]
            for n in sizes
        ]
        found = slope(np.array(sizes, float), np.array([pooled(g) for g in groups]))
        boot = []
        for _ in range(500):
            sd = [pooled([g[rng.integers(0, len(g), len(g))] for g in gs]) for gs in groups]
            boot.append(slope(np.array(sizes, float), np.maximum(sd, 1e-6)))
        out["inside"][k] = {"slope": found, "interval": np.percentile(boot, [2.5, 97.5]).tolist()}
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
    null = paths(4000, 3000)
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
        for _ in range(25):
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
            path = paths(4000, 1000) + drift / sd / 50.0 * np.arange(1, 1001)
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
    print("slopes", out["R4"])
    print("control", json.dumps(out["R7"])[:1500])
    (run.OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
