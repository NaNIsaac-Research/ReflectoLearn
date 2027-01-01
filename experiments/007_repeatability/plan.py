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
    return np.diag(a @ ((jac * (w * excess)[:, None]).T @ jac) @ a)


def optimum(jac: np.ndarray, mu: np.ndarray, excess: np.ndarray, guard: float | None) -> np.ndarray:
    """Times per point, 0 to MOST with mean MEAN, for the least variance of d_Au; `guard`: no other standard error above that many times even counting."""
    n = len(mu)
    j, m, e = (torch.as_tensor(x) for x in (jac / np.sqrt(mu)[:, None], mu, excess))
    even = torch.as_tensor(spread(np.full(n, float(MEAN)), jac, mu, excess))
    t = torch.zeros(n, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([t], lr=0.05)

    def shares() -> torch.Tensor:
        low, high = -60.0, 60.0
        with torch.no_grad():  # a shift so that the mean is kept
            for _ in range(60):
                mid = (low + high) / 2
                low, high = (
                    (mid, high)
                    if float((MOST * torch.sigmoid(t + mid)).mean()) < MEAN
                    else (low, mid)
                )
        return MOST * torch.sigmoid(t + (low + high) / 2)

    for _ in range(3000):
        k = shares()
        a = torch.linalg.inv((j * k[:, None]).T @ j)
        v = torch.diag(a @ ((j * (k * e)[:, None]).T @ j) @ a) / even
        loss = torch.log(v[1])
        if guard:
            loss = loss + 20.0 * torch.relu(torch.sqrt(v) / (guard * 0.98) - 1.0).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return shares().detach().numpy()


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
    """SD of the parameters over drawn measurements, points never counted left out."""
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
    return r["p"][:, :7].cpu().numpy().std(0, ddof=1)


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
        "A": whole(optimum(jac, mu, excess, None)),
        "B": whole(optimum(jac, mu, excess, 1.25)),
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
        sd = scatter(t, pool, every, o.draws, rng, start, o.device) * finite(t, len(test))
        out["plans"][name] = {
            "times": t.tolist(),
            "foreseen": foreseen.tolist(),
            "sd": sd.tolist(),
            "resampled": [],
        }
        print(name, "foreseen", np.round(foreseen, 3), "found", np.round(sd, 3), flush=True)
    for _ in range(o.resamples):  # the scans, not the draws, limit what is known
        some = np.sort(rng.choice(len(test), len(test)))
        for name, t in plans.items():
            sd = scatter(t, pool, some, 100, rng, start, o.device) * finite(t, len(test))
            out["plans"][name]["resampled"].append(sd.tolist())
    even = out["plans"]["even"]
    for name in ("A", "B", "count"):
        p = out["plans"][name]
        ratio = (np.array(even["resampled"])[:, 1] / np.array(p["resampled"])[:, 1]) ** 2
        p["time_factor"] = (even["sd"][1] / p["sd"][1]) ** 2
        p["interval"] = np.percentile(ratio, [2.5, 97.5]).tolist()
        p["worst_other"] = float(max(np.delete(np.array(p["sd"]) / np.array(even["sd"]), 1)))
        more = int(round(MEAN * p["time_factor"]))
        if 1 <= more <= 20:
            t = np.full(len(mu), more)
            p["even_with_more"] = {
                "times": more,
                "sd": (
                    scatter(t, pool, every, o.draws, rng, start, o.device) * finite(t, len(test))
                )[1],
            }
        print(
            name,
            {
                k: p[k]
                for k in ("time_factor", "interval", "worst_other", "even_with_more")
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
