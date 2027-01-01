"""R5 of the registration: where to count. Plans from scans 1 to 50 of the 9.95 ms series, test by drawing from 51 to 100.

uv run python experiments/007_repeatability/plan.py [--device cpu|cuda] [--draws 400] [--resamples 40]
"""

from __future__ import annotations

import argparse
import json
import time

import fit as xrr
import numpy as np
import run
import series
import torch

MEAN, MOST = 2, 10
SERIES = "9.95ms"


def spread(times: np.ndarray, jac: np.ndarray, mu: np.ndarray, excess: np.ndarray) -> np.ndarray:
    """Variances of the parameters of a Poisson fit when point j is measured times[j] times and its counts vary `excess` times Poisson."""
    w = times / mu
    a = np.linalg.inv((jac * w[:, None]).T @ jac)
    return np.diagonal(a @ ((jac * (w * excess)[:, None]).T @ jac) @ a).copy()


def optimum(jac: np.ndarray, mu: np.ndarray, excess: np.ndarray, guard: float | None) -> np.ndarray:
    """Times per point, whole numbers from 0 to MOST with mean MEAN, for the least variance of d_Au.

    One measurement at a time moves from the least to the most useful point until no move helps. `guard`: no other
    standard error above that many times even counting.
    """
    even = spread(np.full(len(mu), float(MEAN)), jac, mu, excess)

    def worth(k: np.ndarray) -> tuple[float, np.ndarray]:
        """Logarithm of the variance, with a price on what the guard forbids, and its derivative in each k."""
        w = k / mu
        m = np.linalg.inv((jac * w[:, None]).T @ jac)
        middle = (jac * (w * excess)[:, None]).T @ jac
        v = np.diagonal(m @ middle @ m)
        g, h = jac @ m, jac @ (m @ middle @ m)
        each = (g * g * excess[:, None] - 2 * g * h) / mu[:, None] / v
        price = np.zeros(len(v))
        price[1] = 1.0
        value = np.log(v[1])
        if guard:
            over = np.log(v / even) - 2 * np.log(guard)
            over[1] = -1.0
            value += 30.0 * np.maximum(over, 0).sum()
            price += 30.0 * (over > 0)
        return value, each @ price

    k = np.full(len(mu), float(MEAN))
    value, slope = worth(k)
    for _ in range(20000):
        gain = np.argsort(np.where(k < MOST, slope, np.inf))[:12]
        lose = np.argsort(np.where(k > 0, -slope, np.inf))[:12]
        for a, b in (
            (a, b)
            for n in range(12)
            for a, b in ((gain[n], lose[0]), (gain[0], lose[n]), (gain[n], lose[n]))
        ):
            if a == b or k[a] >= MOST or k[b] <= 0:
                continue
            k[a] += 1
            k[b] -= 1
            new, new_slope = worth(k)
            if new < value - 1e-12:
                value, slope = new, new_slope
                break
            k[a] -= 1
            k[b] += 1
        else:
            break
    return k.astype(int)


def whole(times: np.ndarray, least: int = 0) -> np.ndarray:
    """Whole numbers with the same total; what is cut off goes to the largest remainders."""
    t = np.clip(times, least, MOST)
    low = np.floor(t).astype(int)
    short = MEAN * len(t) - low.sum()
    order = np.argsort(-(t - low))
    order = order[low[order] < MOST]
    low[order[: max(short, 0)]] += 1
    return low


def count_rule(mu: np.ndarray) -> np.ndarray:
    low, high = 1e-3, 1e9
    for _ in range(200):
        mid = np.sqrt(low * high)
        low, high = (mid, high) if np.clip(mid / mu, 1, MOST).mean() < MEAN else (low, mid)
    return whole(np.clip(low / mu, 1, MOST), 1)


def draw(
    times: np.ndarray, pool: dict, scans: np.ndarray, draws: int, rng: np.random.Generator
) -> list[series.Scan]:
    """Measurements put together from `scans`: point j from times[j] different ones."""
    n = len(times)
    rank = (
        rng.random((draws, len(scans), n)).argsort(1).argsort(1) < times
    )  # (draws, scans, points)
    use = rank.astype(float)
    take = {
        k: np.einsum("dsp,sp->dp", use, pool[k][scans]) for k in ("counts", "background", "factor")
    }
    return [
        series.Scan(
            pool["q"],
            take["counts"][i],
            take["background"][i],
            np.maximum(take["factor"][i], 1e-30),
            pool["fwhm"],
            times.astype(float),
        )
        for i in range(draws)
    ]


def scatter(
    times: np.ndarray,
    pool: dict,
    scans: np.ndarray,
    draws: int,
    rng: np.random.Generator,
    start: np.ndarray,
    device: str,
) -> np.ndarray:
    """SD and mean of the parameters over drawn measurements, points never counted left out."""
    keep = times > 0
    made = draw(times, pool, scans, draws, rng)
    made = [
        series.Scan(
            *(
                getattr(s, k)[keep]
                for k in ("q", "counts", "background", "factor", "fwhm", "exposure")
            )
        )
        for s in made
    ]
    r = xrr.fit(
        xrr.batch(made, device), torch.as_tensor(start, device=device)[None].expand(draws, -1)
    )
    p = r["p"][:, :7].cpu().numpy()
    return np.stack([p.std(0, ddof=1), p.mean(0)])


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--device", default="cpu")
    a.add_argument("--draws", type=int, default=400)
    a.add_argument("--resamples", type=int, default=40)
    a.add_argument("--threads", type=int, default=1)
    o = a.parse_args()
    torch.set_num_threads(o.threads)
    began = time.perf_counter()
    rng = np.random.default_rng([run.SEED, 5])
    scans = series.load(SERIES)
    train, test = scans[: run.TRAIN], scans[run.TRAIN :]
    b = xrr.batch([run.summed(train)], o.device)
    first = xrr.fit(
        b,
        torch.tensor(
            [[1.08, 304.4, 127.4, 5.9, 82.9, 2.7, 7.8]], dtype=torch.float64, device=o.device
        ),
    )
    mu, jac = (x[0].cpu().numpy() / run.TRAIN for x in (first["mu"], first["jacobian"]))
    net = np.array([(s.counts - s.background).sum() for s in train])
    res = np.array([s.counts for s in train]) / (net / net.mean())[:, None]
    excess = np.maximum(res.var(0, ddof=1) / mu, 0.5)
    start = first["p"][0, :7].cpu().numpy()
    plans = {
        "even": np.full(len(mu), MEAN),
        "A": optimum(jac, mu, excess, None),
        "B": optimum(jac, mu, excess, 1.25),
        "count": count_rule(mu),
    }
    for name, t in plans.items():
        assert t.sum() == MEAN * len(mu), (name, t.sum())
    alone = (
        xrr.fit(
            xrr.batch(test, o.device),
            torch.as_tensor(start, device=o.device)[None].expand(len(test), -1),
        )["p"][:, 0]
        .cpu()
        .numpy()
    )
    pool = {
        "q": test[0].q,
        "fwhm": test[0].fwhm,
        "counts": np.array([s.counts for s in test]),
        "background": np.array([s.background for s in test]),
        "factor": np.array([s.factor * k / alone.mean() for s, k in zip(test, alone, strict=True)]),
    }
    every = np.arange(len(test))
    out: dict = {
        "series": SERIES,
        "q": test[0].q.tolist(),
        "mu": mu.tolist(),
        "excess": excess.tolist(),
        "plans": {},
    }

    def finite(t: np.ndarray, n: int) -> np.ndarray:
        """Drawn without replacement the variance of a point is short by 1 - times / n."""
        keep = t > 0
        full = spread(t[keep].astype(float), jac[keep], mu[keep], excess[keep])
        return np.sqrt(
            full
            / spread(t[keep].astype(float), jac[keep], mu[keep], excess[keep] * (1 - t[keep] / n))
        )

    for name, t in plans.items():
        keep = t > 0
        foreseen = np.sqrt(spread(t[keep].astype(float), jac[keep], mu[keep], excess[keep]))
        sd, mean = scatter(t, pool, every, o.draws, rng, start, o.device)
        sd = sd * finite(t, len(test))
        out["plans"][name] = {
            "times": t.tolist(),
            "foreseen": foreseen.tolist(),
            "sd": sd.tolist(),
            "mean": mean.tolist(),
            "resampled": [],
        }
        print(name, "foreseen", np.round(foreseen, 3), "found", np.round(sd, 3), flush=True)
    for _ in range(o.resamples):  # the scans, not the draws, limit what is known
        some = np.sort(rng.choice(len(test), len(test)))
        for name, t in plans.items():
            sd = scatter(t, pool, some, 100, rng, start, o.device)[0] * finite(t, len(test))
            out["plans"][name]["resampled"].append(sd.tolist())
    even = out["plans"]["even"]
    for name in ("A", "B", "count"):
        p = out["plans"][name]
        ratio = (np.array(even["resampled"])[:, 1] / np.array(p["resampled"])[:, 1]) ** 2
        p["time_factor"] = (even["sd"][1] / p["sd"][1]) ** 2
        p["interval"] = np.percentile(ratio, [2.5, 97.5]).tolist()
        p["worst_other"] = float(max(np.delete(np.array(p["sd"]) / np.array(even["sd"]), 1)))
        p["moves_d_Au"] = p["mean"][1] - even["mean"][1]
        more = round(MEAN * p["time_factor"])
        if 1 <= more <= 20:
            t = np.full(len(mu), more)
            p["even_with_more"] = {
                "times": more,
                "sd": (
                    scatter(t, pool, every, o.draws, rng, start, o.device)[0] * finite(t, len(test))
                )[1],
            }
        print(
            name,
            {
                k: p[k]
                for k in ("time_factor", "interval", "worst_other", "moves_d_Au", "even_with_more")
                if k in p
            },
            flush=True,
        )
    out["made"] = {
        "seconds": round(time.perf_counter() - began, 1),
        "device": o.device,
        "draws": o.draws,
        "seed": run.SEED,
    }
    (run.OUT / "plan.json").write_text(json.dumps(out), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
