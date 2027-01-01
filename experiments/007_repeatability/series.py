"""Measured scans of the public data set (Zenodo 10.5281/zenodo.18548583) as arrays of counts.

Every scan is one detector frame: raw counts, background per pixel, a scan's own normalisation, attenuation and effective
exposure per point, as the authors give them. The reduced R is not used for fitting.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("DATA", "data")) / "xrr-public" / "zenodo-18548583"
Q_MAX = 0.35
SERIES = {
    "9.95ms": ("9.95 ms_50 Hz triangle.ort", "43c35b4c4c0df452647328fe33e60f36", 9.95e-3),
    "2.45ms": ("2.45 ms_200 Hz triangle.ort", "c50bd4723dd1e975c2a59b6a98ac8b78", 2.45e-3),
    "950us-triangle": ("950 μs_500 Hz triangle.ort", "ad7dd87e5cebe7d917699c8e5264fd54", 950e-6),
    "950us-sine": ("950 μs_500 Hz sine.ort", "b811ba432b46332078b307c698e39e88", 950e-6),
    "450us": ("450 μs_1000 Hz sine.ort", "c7f8881ab60500a91ae4784ad9d6c43b", 450e-6),
    "213us": ("213 μs_1900 Hz sine.ort", "a267c3e43c5da498ad3d37d37e66666f", 213e-6),
}
REFERENCE = ("exported_scans.zip", "a22eabe5c5c0ad06b7bb7c4f5a08d33c", "Pilatus_888_expanded.csv")


@dataclass
class Scan:
    q: np.ndarray
    counts: np.ndarray
    background: np.ndarray
    factor: np.ndarray  # expected counts = factor * R + background
    fwhm: np.ndarray
    exposure: np.ndarray  # relative counting time of each point


def _checked(name: str, md5: str) -> bytes:
    blob = (DATA / name).read_bytes()
    if hashlib.md5(blob).hexdigest() != md5:
        raise SystemExit(f"{name}: md5 differs from the record")
    return blob


def load(key: str, q_max: float = Q_MAX) -> list[Scan]:
    name, md5, _ = SERIES[key]
    sets: list[list[list[float]]] = []
    for line in _checked(name, md5).decode("utf-8").splitlines():
        if line.startswith("# data_set:"):
            sets.append([])
        elif line and not line.startswith("#"):
            sets[-1].append([float(x) for x in line.split()])
    out = []
    for rows in sets:
        q, _, _, fwhm, raw, bg, norm, attenuation, exposure = np.array(rows).T
        keep = q <= q_max
        out.append(
            Scan(*(a[keep] for a in (q, raw, bg, norm * exposure / attenuation, fwhm, exposure)))
        )
    return out


def reference(q_max: float = Q_MAX) -> Scan:
    """The conventional scan 888, 1 s a point; its counts are divided by the monitor in `factor`."""
    archive, md5, member = REFERENCE
    with zipfile.ZipFile(io.BytesIO(_checked(archive, md5))) as z:
        rows = list(csv.DictReader(io.StringIO(z.read(member).decode("utf-8"))))
    col = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    keep = col["qz"] <= q_max
    factor = col["scale_const"] * col["footprint_fact"] / col["atten_factor"]
    return Scan(
        *(
            a[keep]
            for a in (
                col["qz"],
                col["raw_counts"],
                col["bg_counts"],
                factor,
                col["dqz"],
                np.ones(len(rows)),
            )
        )
    )
