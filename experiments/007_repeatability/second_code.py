"""The ratios again with the cuts of the second code, beside the numbers that code gave.

The second code was written by another reader who did not see this one: own Parratt recursion, all 100 scans, q from 0.05 to
0.35 / Å, points near the turning of the sweep left out. Its numbers are copied here.

    uv run python experiments/007_repeatability/second_code.py [--device cuda]
"""

from __future__ import annotations

import argparse
import json

import fit as xrr
import numpy as np
import run
import series
import torch

FULL_BEAM = 0.228  # q from which the sample takes the whole beam
SECOND = {  # seven parameters as here; eight with the SLD of Cr free; eight with the sqrt(chi2) scaling
    "9.95ms": (4.59, 4.40, 2.97),
    "2.45ms": (4.43, 4.25, 3.80),
    "950us-triangle": (2.37, 2.22, 2.10),
    "950us-sine": (2.58, 2.48, 2.37),
    "450us": (2.24, 2.08, 2.05),
    "213us": (1.56, 1.54, 1.54),
}


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--device", default="cpu")
    o = a.parse_args()
    out = {}
    for key, (seven, eight, scaled) in SECOND.items():
        r = json.loads((run.OUT / f"{key}.json").read_text(encoding="utf-8"))
        scans = series.load(key)
        squares, errors = 0.0, []
        for d, ix in enumerate(run.by_direction(scans)):
            first = scans[ix[0]]
            dwell = first.exposure / np.minimum(first.q / FULL_BEAM, 1.0)
            dwell = dwell / np.median(dwell)
            keep = (first.q >= 0.05) & (dwell > 0.5) & (dwell < 2.0)
            some = [
                series.Scan(
                    *(
                        getattr(scans[i], n)[keep]
                        for n in ("q", "counts", "background", "factor", "fwhm", "exposure")
                    )
                )
                for i in ix
            ]
            start = torch.tensor(
                [s["p"] for s in r["directions"][d]["scans"]], dtype=torch.float64, device=o.device
            )
            f = xrr.fit(xrr.batch(some, o.device), start)
            v = f["p"][:, 1].cpu().numpy()
            squares += ((v - v.mean()) ** 2).sum()
            errors.append(np.sqrt(np.linalg.inv(f["information"].cpu().numpy())[:, 1, 1]))
        sd = float(np.sqrt(squares / (len(scans) - 2)))
        stated = float(np.median(np.concatenate(errors)))
        out[key] = {
            "sd": sd,
            "stated": stated,
            "ratio": sd / stated,
            "second_code": {"seven": seven, "eight": eight, "eight_scaled": scaled},
        }
        print(key, {k: np.round(v, 3) if k != "second_code" else v for k, v in out[key].items()})
    (run.OUT / "second_code.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
