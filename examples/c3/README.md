# C3 jump rotation — Quick Start

Import [sample.dat](sample.dat) as Sample and [resolution.dat](resolution.dat)
as Resolution, apply the Resolution to the Sample, and start AutoFit at
Q = 2.0 Å⁻¹. Both imports already have matching Q representatives and meV
energy units. No separate Q-bin file is needed.

The Barnes model uses three equivalent sites on a circle and nearest-neighbour
jumps, with a jump distance **d = 2 Å**. For a powder, j₀(x) = sin(x)/x,
EISF = (1 + 2 j₀(Qd))/3, and the remaining weight is one Lorentzian of
intrinsic FWHM 1 meV. The elastic term is δ ⊗ R and the Lorentzian is convolved
analytically with R (Voigt). R is a zero-centred Gaussian of FWHM 0.1 meV.
There is no background, Debye–Waller factor, or detailed-balance correction.

In ezQENS the linewidth gives a relaxation time τ = 2ħ/Γ = **1.316 ps**.
The mean residence time between jumps is **3ħ/Γ = 1.975 ps**, not τ.

[Expected values](expected.tsv) gives the analytic EISF, Lorentzian weight and
width, and the intended Q edges (0.1–4.1 Å⁻¹). DAVE Group Value imports the 20
centres (0.2–4.0 Å⁻¹ by 0.2), not explicit edges. Energy spans −10 to +10 meV
by 0.02 meV. The two files use independent Poisson samples with expected counts
of 375,000 (Sample) and 3,750,000 (Resolution) per spectrum on this grid.
For each bin the file gives the exact Poisson standard deviation √μ of the
expected count μ, floored at one count: √max(μ, 1). Using √(observed count)
instead would give downward fluctuations more weight and bias fits low
by about one count per bin. The Resolution's zero-count tails are detected as
edge padding.

AutoFit's Most Recommended fit was δ+1L at 18 of 20 Q values and δ+1L+B0
at 2 (1.4 and 3.8 Å⁻¹), even though the generator has no background.
Across noise draws, AutoFit selected a background at 2–7 of 20 Q values.
For the Manual δ+1L fits at Q ≥ 1.0 Å⁻¹, 0 of 16 FWHM and 2 of
16 EISF z-scores had magnitude above 2 (about 0.73 expected for each set under
a standard normal reference). Here z is (fitted − true) divided by the
reported standard error. Positive/negative counts were 10/6 and 7/9,
respectively.

From the repository root, run
`uv run --locked python examples/generate_jump_rotation.py` to regenerate
both examples (base seed 94238, offset by site count). The data files shipped
in the repository are authoritative.
