# C4 jump rotation — Manual two-Lorentzian fitting

Import [sample.dat](sample.dat) as Sample and [resolution.dat](resolution.dat)
as Resolution, then apply the Resolution. Both files already have matching Q
representatives and meV energy units; no separate Q-bin file is needed.

The Barnes model has four equivalent sites on a circle with nearest-neighbour
jumps of distance **d = 2 Å**. For a powder, j₀(x) = sin(x)/x:

| Term | Integrated weight | Intrinsic FWHM |
|---|---|---:|
| Elastic | (1 + 2 j₀(Qd) + j₀(√2 Qd))/4 | — |
| Narrow (ℓ = 1, 3) | (1 − j₀(√2 Qd))/2 | 1 meV |
| Broad (ℓ = 2) | (1 − 2 j₀(Qd) + j₀(√2 Qd))/4 | 2 meV |

EISF is the elastic weight. The elastic term is δ ⊗ R; both Lorentzians
are exact Voigt profiles after convolution with R, a zero-centred Gaussian
of FWHM 0.1 meV. There is no background, Debye–Waller factor, or detailed
balance. The ezQENS convention τ = 2ħ/Γ gives **1.316 ps** and **0.658 ps**;
the mean residence time between jumps is **1.316 ps**.

[Expected values](expected.tsv) gives the analytic weights, widths, and
intended Q edges (0.1–4.1 Å⁻¹). The DAVE files assign the 20 centres
(0.2–4.0 Å⁻¹ by 0.2), not explicit edges. The energy grid is −10 to +10 meV by
0.02 meV. Expected counts per spectrum are 375,000 (Sample) and 3,750,000
(Resolution) on this grid, with independent Poisson sampling. For each bin
the file gives the exact Poisson standard deviation √μ of the expected count
μ, floored at one count: √max(μ, 1). Using √(observed count) instead would
give downward fluctuations more weight and bias fits low by about one count per bin.
The Resolution's zero-count tails are detected as edge padding.

Best Supported is a δ+2L variant at every Q ≥ 1.0 Å⁻¹. Most Recommended
includes a background at 19 of 20 Q values: δ+1L+B0 at 17, δ+1L+B1 at one,
and δ+2L+B0 at Q = 1.0 Å⁻¹. The remaining recommendation is δ+1L.
In the δ+1L+B0 and δ+1L+B1 fits, the background stands in for the broad
Lorentzian; the generated data have no background.

At Q ≲ 1.0 Å⁻¹ the free-width δ+2L FWHM errors understate the actual
scatter (the broad width has z = −40.6 at Q = 0.2 Å⁻¹). EISF errors
stay calibrated where estimated. A high-Q free-width fit can recover the
widths and EISF even with highly anticorrelated areas.

In Manual Fit, start at a high-Q anchor (for example 4.0 Å⁻¹), add δ and two
Lorentzians without a background, start the intrinsic widths near 1 and
2 meV, and run and adopt the fit. Optionally fix both FWHMs at the anchor's
fitted widths (here close to 1 and 2 meV) and refit the anchor, then use
**Fit to All Q** (transfer those Fixed settings if desired). Conditional
area and EISF errors are smaller because they exclude width uncertainty.
Relaxation times from fixed widths have no estimated statistical uncertainty.
For the free-width fits at Q ≥ 1.2 Å⁻¹ the signed
z-scores (fitted − true, divided by the reported standard error) exceeded
magnitude 2 once for each width and never for EISF, against about 0.68 expected
in each set of 15 under a standard normal reference. The positive/negative
counts were 7/8 for each width and 6/9 for EISF. The largest deviation in this
range was the broad width at Q = 1.4 Å⁻¹ (z = −3.79).

From the repository root, run
`uv run --locked python examples/generate_jump_rotation.py` to regenerate
both examples (base seed 94238, offset by site count). The data files shipped
in the repository are authoritative.
