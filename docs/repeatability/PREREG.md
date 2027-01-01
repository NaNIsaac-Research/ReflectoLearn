# Experiment 007: repeatability of film thickness from 600 measured XRR scans (registration)

[Back to all experiments](../research/README.md)

> **Question.** How well do fits of repeated measured XRR scans repeat, is the error a fit states honest, and how much counting time does a Fisher-information plan save?
>
> **Result.** Registered, not run. A pilot on scans 1 to 50 of each series came before this text and is reported below.
>
> **Limits.** One film on one fast-scan synchrotron instrument. The data and the repeat fits over 100 scans are the work of Haberl et al.

Registered 2027-01-01, before any fit of scans 51 to 100. Later changes are new commits that give the reason.

## Data

Haberl, Eder, Pfeiler, Schumi-Mareček, Bertram, Mikulík & Kowarik, *Microsecond X-ray reflectometry*, J. Appl. Cryst. 59 (2026), doi:10.1107/S1600576726004449; data doi:10.5281/zenodo.18548583, CC BY 4.0. Au 300 Å / Cr 80 Å / Si, 18 keV, PETRA III P08. Six series of 100 scans, one detector frame a scan: 9.95 ms, 2.45 ms, 950 µs (triangle and sine sweep), 450 µs, 213 µs. Scan 888, 1 s a point, is the conventional reference.

What the authors show already: fits of 100 scans with several objectives, thickness and SLD that agree with the conventional scan, MCMC errors for some single scans. Read from the abstract, search excerpts of article and supplement, and the files of the record; the article itself could not be opened. Tested here and not found there: stated errors against the scatter of the repeats, precision against time, a counting plan.

## Model

Three slabs as the authors': seven parameters (scale, d_Au, SLD_Au, σ_Au, d_Cr, σ_Cr, σ_Si), absorption and the SLD of Cr and Si fixed, q ≤ 0.35 Å⁻¹, resolution as given per point. Poisson likelihood on raw counts: expected = normalisation × exposure / attenuation × scale × R + background. `scale` belongs to each scan. Each fit starts from the best fit of the summed scans 1 to 50 and from seven random points within the bounds; the lowest deviance counts. How often a single start ends elsewhere is reported.

## Pilot (scans 1 to 50)

- Scans alternate between two sweep directions. At 9.95 ms d_Au differs by 0.37 Å between them, and in both 950 µs series the two directions cover different q.
- Within a direction d_Au scatters 1.5 to 4.7 times as much as its Poisson error says: 0.206 against 0.043 Å at 9.95 ms, 0.43 against 0.29 Å at 213 µs.
- Residuals of neighbouring points correlate: 0.28 next to each other, 0.11 at ten points (9.95 ms).
- Causes tried one by one on two series. A free q shift in each scan makes the scatter of d_Au larger (1.15 Å at 9.95 ms); a free q stretch cannot be told from a thickness (error 1.6 Å, the fit runs to its bound); a free slope and bend of the intensity leave 0.19 Å. None makes the error honest.
- Regressing the residuals of each scan on a shift, a stretch and a bend of q: d_Au follows the stretch with a correlation of 0.75 to 0.97 in the four series looked at.
- A covariance rule with six numbers (`wander.py`) gives 0.22 Å at 9.95 ms against 0.21 Å found, and 0.25 to 0.46 Å against 0.36 to 0.51 Å in the other series. In four of them the stretch is the same, 0.32 to 0.35 × 10⁻³ Å⁻¹ at the ends of the scan; at 9.95 ms it is replaced by a wander with a length of 83 points.

R2 with the Poisson error and R4 are therefore expected to fail. Scans 51 to 100 decide.

## Questions and rules

The scatter is always the SD within a sweep direction, pooled over the two; over all scans it is given beside it. Intervals come from resampling scans.

| | Question | Measure | Rule |
|---|---|---|---|
| R2 | Is the stated error honest, and why not? | below | honest: SD / median stated error for d_Au in 0.8 to 1.25 |
| R1 | Repeatability | SD of each parameter over 100 single scans | none; the repeat fits are the authors' idea |
| R3 | Is it right? | mean d_Au, d_Cr of each series against scan 888 (same fit) and the authors' values, in Å and in combined standard errors | described, nothing tuned after |
| R4 | Precision against time | SD of d_Au against exposure for single scans of the six series, and for sums of 1 to 20 scans of one series and direction | slope −0.5 within its 95 % interval; otherwise the floor is named |
| R5 | Where to count | below | time factor ≥ 1.5 at equal SD of d_Au (lower end of the 95 % interval); otherwise not worth it |
| R6 | Speed | fits a second: one by one on a CPU thread, batched on CPU, batched on GPU | same minimum within 0.1 stated error |
| R7 | Control chart | below | described |

**R2.** SD of scans 51 to 100, and their share within 1 and 2 stated errors of the mean of their direction, for five errors:

- a. Poisson.
- b. a × √(deviance / degrees of freedom), the usual scaling.
- c. The variance of each point as measured on scans 1 to 50, points independent.
- d. The covariance rule learned on scans 1 to 50 of the same series.
- e. The covariance rule with the median of each number over the other five series: nothing learned on the series it is tested on.

The estimate itself is the same Poisson fit in all five. Why, for each series on scans 51 to 100:

1. Angle: a shift, a stretch, and both free in each scan. 2. Intensity: a slope and a bend free in each scan. For both: the SD that remains, the stated error, their ratio.
3. Correlated residuals: rule d with single terms left out, as shares of the variance of d_Au; correlation length in points, in q and in time, for each direction by itself.
4. Model misfit: deviance of the summed scans, and the ratio with the mean residual of scans 1 to 50 added to the model.

The terms are the angle (wander, offset, stretch together) and the intensity (gain). A cause is named when its term carries more than half of the excess variance of d_Au (scatter² − Poisson²) in at least four of the six series. The galvanometer, the sample holder and the beam cannot be told apart from these data.

**R5.** Series 9.95 ms. Plans come from scans 1 to 50: mean fit, Jacobian, variance of each point. Cost is the number of point measurements, equal to counting time for a sweep of constant speed; moving time is left out.

- Even: every point twice.
- Plan A: least variance of d_Au, at most 10 of a point, same total.
- Plan B: the same, and no other parameter with a standard error above 1.25 times that of even counting.
- Count rule: each point until a fixed expected number of counts, at least 1 and at most 10 times, same total.

The test takes scans 51 to 100. A simulated measurement draws for each point its number of measured counts from different scans without replacement, each with the fitted scale of its scan, and is fitted like a scan. SD over 400 measurements, each variance corrected for the finite 50 scans; interval by resampling the 50 scans. Time factor = (SD even / SD plan)². It is checked directly by even counting with that many more repeats.

Drawing each point from another scan takes away what a whole scan has in common. R5 therefore speaks of counting noise and the scatter of single points, as in an instrument that sets each point on its own, and not of these fast sweeps.

**R7.** d_Au of the 9.95 ms series in its order, each direction centred on its mean over scans 1 to 50. Shewhart (3 SD), EWMA (λ 0.2) and CUSUM (k 0.5) with limits from scans 1 to 50. False alarms on 51 to 100 are counted. Run lengths come from resampling the measured residuals in blocks of 10. Limits are then set to one false alarm in 370 for each chart, and a drift of 0.1, 0.3 and 1 Å over 50 measurements is added: median measurements until the alarm. The drift is added, not measured.
