"""The figure of docs/repeatability/README.md, drawn from the saved results.

uv run python experiments/007_repeatability/figure.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import run
import series

BLUE, ORANGE, AQUA, INK, SOFT, GRID = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#191919",
    "#666666",
    "#e6e6e6",
)
SHORT = {
    "9.95ms": "9.95 ms",
    "2.45ms": "2.45 ms",
    "950us-triangle": "950 µs tri",
    "950us-sine": "950 µs sin",
    "450us": "450 µs",
    "213us": "213 µs",
}


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": SOFT,
            "axes.labelcolor": SOFT,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "axes.titlesize": 10,
            "legend.frameon": False,
        }
    )
    s = json.loads((run.OUT / "summary.json").read_text(encoding="utf-8"))
    raw = json.loads((run.OUT / "9.95ms.json").read_text(encoding="utf-8"))
    plan = json.loads((run.OUT / "plan.json").read_text(encoding="utf-8"))
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(10.5, 7.6), layout="constrained")

    for g, colour, mark, name in zip(
        raw["directions"], (BLUE, ORANGE), ("o", "s"), ("sweep one way", "sweep back"), strict=True
    ):
        a.errorbar(
            [x["scan"] + 1 for x in g["scans"]],
            [x["p"][1] for x in g["scans"]],
            [x["errors"]["poisson"][1] for x in g["scans"]],
            fmt=mark,
            ms=4,
            color=colour,
            elinewidth=1.2,
            label=name,
        )
    a.set(
        title="a  Au thickness of 100 scans, 9.95 ms each; bars: stated error",
        xlabel="scan",
        ylabel="d(Au) (Å)",
    )
    a.legend(loc="upper left", ncols=2)
    a.margins(y=0.16)

    keys = list(reversed(series.SERIES))
    for off, colour, mark, name, label in (
        (-0.18, BLUE, "o", "poisson", "Poisson"),
        (0.0, ORANGE, "s", "rule", "rule from scans 1 to 50"),
        (0.18, AQUA, "^", "others", "rule from the other series"),
    ):
        r = [s["series"][k]["R2"]["errors"][name] for k in keys]
        y = np.array([v["ratio"] for v in r])
        e = np.array([v["interval"] for v in r]).T
        b.errorbar(
            np.arange(6) + off,
            y,
            abs(e - y),
            fmt=mark,
            ms=5,
            color=colour,
            elinewidth=1.4,
            label=label,
        )
    b.axhspan(0.8, 1.25, color=GRID, lw=0)
    b.set(
        title="b  scatter / stated error, scans 51 to 100; band: honest",
        ylabel="ratio for d(Au)",
        xticks=range(6),
        xticklabels=[SHORT[k] for k in keys],
        ylim=(0, None),
    )
    b.legend(loc="upper left")

    t = np.array([s["series"][k]["exposure_s"] for k in series.SERIES]) * 1e3
    sd = np.array([s["series"][k]["R1"]["d_Au"]["sd"] for k in series.SERIES])
    lim = np.array([s["series"][k]["R1"]["d_Au"]["interval"] for k in series.SERIES]).T
    stated = np.array([s["series"][k]["R2"]["errors"]["poisson"]["stated"] for k in series.SERIES])
    c.errorbar(
        t,
        sd,
        abs(lim - sd),
        fmt="o",
        ms=6,
        color=BLUE,
        elinewidth=1.4,
        label="scatter of single scans",
    )
    c.plot(t, stated, "s", ms=5, color=ORANGE, label="stated by the fit")
    x = np.array([t.min(), t.max()])
    c.plot(x, stated[-1] * np.sqrt(t[-1] / x), color=ORANGE, lw=1.2, ls="--", label="1 / √time")
    c.set(
        xscale="log",
        yscale="log",
        title="c  precision against exposure",
        xlabel="exposure of a scan (ms)",
        ylabel="error of d(Au) (Å)",
    )
    c.set_xticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
    c.set_yticks([0.05, 0.1, 0.2, 0.5], ["0.05", "0.1", "0.2", "0.5"])
    c.minorticks_off()
    c.legend(loc="lower left")

    q = np.array(plan["q"])
    d.step(
        q,
        plan["plans"]["B"]["times"],
        where="mid",
        color=BLUE,
        lw=1.4,
        label="plan B, no other parameter much worse",
    )
    d.axhline(2, color=ORANGE, lw=1.4, ls="--", label="even")
    f = plan["plans"]["B"]
    d.set(
        title=f"d  where to count; time factor {f['time_factor']:.2f} ({f['interval'][0]:.2f} to {f['interval'][1]:.2f})",
        xlabel="q (1/Å)",
        ylabel="times a point is measured",
        ylim=(0, 13),
    )
    d.legend(loc="upper right")
    for x in (a, b, c, d):
        x.grid(axis="y", color=GRID, lw=0.7)
        x.set_axisbelow(True)
    fig.savefig(run.OUT.parent / "repeatability.png", dpi=150)


if __name__ == "__main__":
    main()
