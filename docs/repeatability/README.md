# Error bars of an XRR fit, tested on 600 measured scans

[Back to all experiments](../research/README.md)

> **Question.** Is the error that a standard X-ray reflectivity fit states for a film thickness the scatter one finds when the measurement is repeated?
>
> **Result.** No. On 600 public scans of one Au film the thickness scatters 1.5 to 4.6 times as much as the fit says, by two codes written apart (1.8 to 4.6 here). A covariance rule learned on half of the scans, or on other series only, makes the error honest in four of six series. Most of the excess is an error of the angle.
>
> **Limits.** One film and one fast-scanning synchrotron instrument. What moved the angle is not identified. A diffractometer that steps point by point was not tested.

Registration: [`PREREG.md`](PREREG.md), committed before any fit of scans 51 to 100. Code: [`experiments/007_repeatability`](../../experiments/007_repeatability/). Numbers: [`results/`](results/).

## Data and fit

The scans are those of Haberl, Eder, Pfeiler, Schumi-Mareček, Bertram, Mikulík & Kowarik, *Microsecond X-ray reflectometry*, J. Appl. Cryst. 59 (2026), [doi:10.1107/S1600576726004449](https://doi.org/10.1107/S1600576726004449), data [doi:10.5281/zenodo.18548583](https://doi.org/10.5281/zenodo.18548583), CC BY 4.0. Six series of 100 scans, 213 µs to 9.95 ms a scan, show Au 300 Å / Cr 80 Å on Si at 18 keV. A galvanometer sweeps the angle up and down. Fits of 100 repeated scans are the authors' idea. Their article was not read in full: what it shows is taken from the abstract, search excerpts and the files of the record.

Each scan is fitted alone: three slabs, seven free parameters, Poisson likelihood on the raw counts, eight starts. In 5 of 600 scans a random start found a slightly better minimum than the start near the film; 93 % of the random starts ended elsewhere, so the fit needs a start near the film.

![Four panels: thickness of 100 scans with their stated errors; scatter over stated error for six exposures; precision against exposure; the counting plan](repeatability.png)

## The stated error

Scatter is the standard deviation of d(Au) within one sweep direction, scans 51 to 100. Ratios are scatter / stated error with 95 % intervals from resampling the scans. Honest was set beforehand as 0.8 to 1.25.

| Exposure | scatter (Å) | Poisson error (Å) | ratio: Poisson | ratio: × √χ² | ratio: rule, same series | ratio: rule, other series |
|---|---|---|---|---|---|---|
| 9.95 ms | 0.19 | 0.043 | 4.52 (3.78 to 5.18) | 3.10 (2.61 to 3.56) | **0.89** (0.76 to 1.02) | 0.59 (0.49 to 0.67) |
| 2.45 ms | 0.39 | 0.085 | 4.56 (3.78 to 5.28) | 4.04 (3.36 to 4.67) | **1.17** (0.97 to 1.35) | **1.13** (0.94 to 1.31) |
| 950 µs, triangle | 0.43 | 0.137 | 3.12 (2.57 to 3.65) | 2.83 (2.34 to 3.33) | 1.67 (1.36 to 1.96) | **1.01** (0.83 to 1.19) |
| 950 µs, sine | 0.31 | 0.148 | 2.12 (1.81 to 2.44) | 2.00 (1.69 to 2.30) | 0.77 (0.65 to 0.88) | 0.73 (0.63 to 0.84) |
| 450 µs | 0.41 | 0.182 | 2.28 (1.92 to 2.64) | 2.18 (1.83 to 2.50) | **0.99** (0.83 to 1.16) | **1.04** (0.88 to 1.21) |
| 213 µs | 0.52 | 0.293 | 1.76 (1.47 to 2.04) | 1.70 (1.40 to 1.97) | **1.12** (0.91 to 1.30) | **1.15** (0.94 to 1.32) |

Bold: honest.

- No Poisson error is honest, and every interval lies wholly above 1.25. The usual scaling by √(deviance / degrees of freedom) repairs little, since the error hides in the parameters and not in the residuals.
- The rule learned on scans 1 to 50 is honest in four series. It is too small at 950 µs triangle, clearly, and slightly too large at 950 µs sine, where the interval reaches into the band.
- The rule with the median numbers of the five other series is honest in four as well. It is too large at 9.95 ms, clearly, and at 950 µs sine, within the interval.

The rule adds three terms to the Poisson variance: an intensity that wanders along the scan, an angle that wanders, and a shift and a tilt of the angle that differ from scan to scan ([`wander.py`](../../experiments/007_repeatability/wander.py)).

## Checked with a second code

Another reader repeated the test with own code and own choices, without sight of this one: all 100 scans, q from 0.05 to 0.35 Å⁻¹, points near the turning of the sweep left out. The table gives scatter / Poisson error.

| Exposure | here, scans 51 to 100 | here, with those cuts and all scans | second code, same 7 parameters | second code, SLD of Cr free as well | that, × √χ² |
|---|---|---|---|---|---|
| 9.95 ms | 4.52 | 4.70 | 4.59 | 4.40 | 2.97 |
| 2.45 ms | 4.56 | 4.43 | 4.43 | 4.25 | 3.80 |
| 950 µs, triangle | 3.12 | 2.32 | 2.37 | 2.22 | 2.10 |
| 950 µs, sine | 2.12 | 2.59 | 2.58 | 2.48 | 2.37 |
| 450 µs | 2.28 | 2.24 | 2.24 | 2.08 | 2.05 |
| 213 µs | 1.76 | 1.56 | 1.56 | 1.54 | 1.54 |

With the same cuts and parameters the two codes agree within 0.11. The larger difference at 950 µs triangle comes from the choice of points and scans: leaving out the turning points raises the stated error from 0.14 to 0.17 Å, while the scatter stays. All intervals of the second code lie above 1.25 as well. It finds the exposure exponent −0.21, Poisson data drawn around the mean curve that scatter as stated, and fringes that move by 0.25 to 0.6 detector pixels from scan to scan. The covariance rule was not repeated.

## Where the scatter comes from

- **Angle.** In the rule its terms carry more than half of the excess variance in five of six series; 950 µs triangle is the exception with 22 %. Their size at the ends of a scan is 0.0006° to 0.002°. At 9.95 ms the angle wanders with a length of 83 points (0.037 Å⁻¹, 1.2 ms), the same in both directions. In the faster series a shift and a tilt of the whole scan take its place.
- **Intensity.** At most 21 % of the excess, at 9.95 ms, and 5 % or less in four series.
- **Model misfit.** The summed scans miss the model clearly (deviance per point up to 28 at 9.95 ms). Adding the mean residual to the model changes the scatter by less than 10 %.
- **Freeing the angle in the fit does not help.** With a free shift the thickness scatters 2.2 to 4.3 times more. A free scale of the angle cannot be told from a thickness.

A calculated curve shows why a fit cannot warn of it: with q stretched by 10 parts in 10 000 the fitted thickness grows by 10.06 parts in 10 000, and the deviance rises by 0.04 on 704 points. A pure stretch is not what happened here, though. It would lower the density of Au as the thickness grows, and over the scans both grow together. In the reader's terms, the scatter beyond counting is 6 to 14 parts in 10 000 of the thickness.

**A second scan does not take it out.** The difference of two neighbouring scans scatters 0.95 to 1.37 times as much as a single scan. By the rule, a reference seen in the same sweep could leave 0.10 to 0.29 Å; that is calculated and was not measured.

## Precision against time

- Across the exposures the scatter falls with time to the power −0.22 (−0.26 to −0.17) and not −0.5. A scan 47 times longer is 2.4 times more precise.
- Adding up scans works: inside each series the scatter falls at least as fast as −0.5 up to twelve scans, and no floor shows.
- The means disagree by more than they scatter. The series lie 0.2 to 1.0 Å below the conventional scan (304.69 Å here, 304.66 to 304.74 Å in the authors' table). At 9.95 ms the two sweep directions differ by 0.39 Å.

## Where to count

Plans come from the Fisher information of scans 1 to 50 at 9.95 ms. They were tested by drawing each point from different scans of 51 to 100.

| Plan, same total counting | scatter of d(Au) (Å) | time factor | shift of d(Au) (Å) |
|---|---|---|---|
| even, every point twice | 0.043 | 1 | 0 |
| least scatter of d(Au) | 0.023 | 3.6 (2.4 to 4.3) | +0.11 |
| the same, no other parameter above 1.25 times its error | 0.023 | 3.6 (2.1 to 4.5) | +0.10 |
| until a fixed number of counts | 0.047 | 0.8 (0.5 to 1.1) | +0.03 |

The plan that guards the other parameters reaches the scatter of even counting in 3.6 times less counting time (2.1 to 4.5), at the price of a shift of 0.10 Å, because the model does not describe the curve fully and other points pull elsewhere. Counting until a fixed number of counts is no better than even counting. It gives every point the same relative noise, and so spends its time where few photons arrive, whether or not the curve there depends on the thickness. Drawing points from different scans removes errors a whole scan shares, so this speaks for instruments that set each point on its own, and only for counting time.

## Speed

Batched on a GeForce RTX 5070 the fit runs at 214 scans a second, one by one on one CPU thread at 4.7. All ways end in the same minimum within 2 × 10⁻⁹ stated errors. On the CPU batching gains nothing. Other work ran on the processor during the timing.

## Not registered

- **Control charts** (R7) were computed, but their limits rest on 50 residuals and say nothing firm about rare alarms. They are in `summary.json`.
- **Vibration, a likely part of the cause.** In scan order the thickness swings with lines at 263 to 265 Hz in three series and at 100 Hz in two; the second code finds 261 to 266 Hz and 100 Hz in the same series. A line takes 16 to 36 % of the variance and stands above chance. The source is unknown. One sample a scan cannot tell a frequency from its aliases, but the three series have different scan rates or sweeps. It is no correction: a sine learned on scans 1 to 50 lowers the scatter of 51 to 100 in one series only (2.45 ms, 0.39 to 0.33 Å).

## Repeat it

Put the `.ort` files and `exported_scans.zip` of the record into `$DATA/xrr-public/zenodo-18548583/`. The fits took 13 to 24 minutes a series on one CPU thread.

```bash
for s in 9.95ms 2.45ms 950us-triangle 950us-sine 450us 213us; do
  uv run python experiments/007_repeatability/run.py fits $s
done
uv run python experiments/007_repeatability/run.py reference
uv run python experiments/007_repeatability/plan.py --device cuda
uv run python experiments/007_repeatability/report.py
uv run python experiments/007_repeatability/angle.py
uv run python experiments/007_repeatability/vibration.py
uv run python experiments/007_repeatability/second_code.py
uv run python experiments/007_repeatability/speed.py
uv run python experiments/007_repeatability/figure.py
```
