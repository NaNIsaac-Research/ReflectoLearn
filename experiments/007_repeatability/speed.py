"""R6 of the registration: fits a second, one by one and batched, and whether all reach the same minimum.

uv run python experiments/007_repeatability/speed.py [--threads 8]
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import fit as xrr
import numpy as np
import run
import series
import torch

START = (1.08, 304.4, 127.4, 5.9, 82.9, 2.7, 7.8)


def timed(
    scans: list[series.Scan], size: int, device: str, dtype: torch.dtype = torch.float64
) -> tuple[float, np.ndarray, np.ndarray]:
    """Seconds, parameters and Poisson errors of all scans, `size` at a time."""
    start = torch.tensor([START], dtype=dtype, device=device)
    began = time.perf_counter()
    p, info = [], []
    for i in range(0, len(scans), size):
        b = xrr.batch(scans[i : i + size], device, dtype)
        r = xrr.fit(b, start.expand(b.q.shape[0], -1))
        p.append(r["p"][:, :7].cpu().numpy())
        info.append(r["information"].cpu().numpy())
    took = time.perf_counter() - began
    return (
        took,
        np.concatenate(p),
        np.sqrt(np.einsum("bii->bi", np.linalg.inv(np.concatenate(info)))),
    )


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--threads", type=int, default=8)
    o = a.parse_args()
    scans = series.load("9.95ms")
    out: dict = {
        "scans": len(scans),
        "points": len(scans[0].q),
        "cpu": platform.processor(),
        "ways": {},
    }
    torch.set_num_threads(1)
    timed(scans[:2], 1, "cpu")
    took, slow, err = timed(scans, 1, "cpu")
    out["ways"]["one by one, 1 CPU thread"] = {
        "fits_per_s": len(scans) / took,
        "largest_difference_in_errors": 0.0,
    }
    ways = [("batched, 1 CPU thread", 25, "cpu", 1, 1)]
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name()
        timed(scans[:4], 4, "cuda")
        ways += [("one by one, GPU", 1, "cuda", 1, 1), ("batched, GPU", 800, "cuda", 1, 8)]
    ways.append((f"batched, {o.threads} CPU threads", 25, "cpu", o.threads, 1))
    for name, size, device, threads, copies in ways:
        torch.set_num_threads(threads)
        took, p, _ = timed(scans * copies, size, device)
        off = abs(p[: len(scans)] - slow) / err
        out["ways"][name] = {
            "fits_per_s": len(scans) * copies / took,
            "largest_difference_in_errors": float(off.max()),
        }
    for name, v in out["ways"].items():
        print(
            f"{name:28} {v['fits_per_s']:8.1f} fits/s, largest difference {v['largest_difference_in_errors']:.2g} stated errors"
        )
    (run.OUT / "speed.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
