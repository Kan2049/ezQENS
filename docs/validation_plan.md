# Validation plan

## 1. Purpose and scope

ezQENS requires both software verification and scientific validation. Passing
tests demonstrates behavior against approved references; it does not by itself
establish scientific correctness. Scientific formulas and conventions must
never be altered merely to make tests pass.

This plan covers the v1.0 reduced-data path through scientific export,
lightweight reproducibility, the guided GUI, and macOS/Windows packaging. Raw
detector reduction, automatic molecular/structure-driven inference, and other
v1.0 non-goals are excluded. Temporal and spatial dynamics models are outside v1.0.

## 2. Validation principles

- Use independently generated synthetic public fixtures.
- Keep private benchmark data local, ignored, summarized, and absent from test
  output/artifacts.
- Test scientific invariants at module boundaries and across any implemented
  lightweight export/reload boundary.
- Compare against at least one independent implementation or analytic case for
  high-risk numerical operations.
- Separate optimizer convergence from statistical and scientific validity.
- Record tolerances with physical/numerical justification.
- Make stochastic tests deterministic through explicit seeds; avoid dependence
  on random luck.
- Run platform-independent core tests on macOS and Windows.
- Treat warnings and failure behavior as testable outputs.
- Keep structured diagnostics testable across import, preprocessing,
  resolution, fitting, parameter/covariance validity, derived quantities, and
  any later dynamics fitting.

## 3. Test layers

### 3.1 Unit tests

Early unit tests cover validators, units, Q mappings, masks, spectrum roles,
parameter bounds, minimal processing traceability, formula constants, and
result diagnostics. Tests are fast, deterministic, and do not read private
data. Section 9 specifies v1 Project format tests. Migration tests come only
with a later format version.

Required convention cases include:

- FWHM is persisted and displayed as FWHM, never silently HWHM;
- `tau_ps = 1.3164239138 / Gamma_meV` for representative positive widths;
- zero/negative/nonfinite FWHM yields invalid tau plus warning;
- arithmetic overflow or division by zero in tau or its propagated error
  yields unavailable tau plus warning; a total area whose square underflows
  to zero yields unavailable EISF plus warning;
- experimental EISF uses integrated elastic and individual quasielastic areas;
- relaxation-time uncertainty follows analytic FWHM-error propagation, while a
  fixed FWHM has unavailable rather than zero statistical uncertainty;
- EISF uncertainty uses full relevant covariance, including off-diagonal terms
  and derivative aggregation for explicitly tied area references;
- mixed fixed/free EISF uncertainty is conditional on fixed contributors, and
  all-fixed or missing/unusable covariance does not produce zero uncertainty;
- default residual sign is `model - data`;
- default weighting divides by valid `sigma`;
- only finite, strictly positive sigma is statistically valid;
- invalid sigma remains in original arrays and is automatically masked;
- the fit fails before nonpositive statistical degrees of freedom;
- three-point AutoFit handles coincident seed windows; larger seed windows
  retain the existing arithmetic and nonfinite seeds fail per candidate;
- Manual far-limit handling preserves core and ordinary user bounds, rejects
  out-of-limit optimizer results before adoption, and gives a structured
  fitting failure for optimizer input errors;
- repeated single-Q context resolution reuses bit-identical default Resolution
  preparation by dataset identity;
- direct elastic evaluation scales unit-area measured resolution without a
  discrete delta;
- batch and derived-result exclusions remain distinct; and
- original and processed resolution references cannot alias semantically.

### 3.2 Importer contract tests

Public synthetic text fixtures cover the following contracts.

#### 3.2.1 Format detection

- DAVE group blocks are detected from markers and compatible headers.
- Wide `x/yN/yerrN` tables are detected from paired columns.
- Single `x/y/yerr` tables are detected.
- Explicit user format overrides automatic detection.
- Ambiguous input returns plausible alternatives instead of guessing.
- Identical contents with different extensions classify identically.
- Malformed headers return structural diagnostics.
- Unreadable or undecodable text and blank DAVE group labels return structured
  import errors; UTF-8 BOMs are accepted by the DAVE Q-bin reader.
- Detection results include proposal, concise evidence, counts, required and
  extra columns, diagnostics, and alternatives.
- Detection contains no confidence, extension, override-history, or GUI
  confirmation state; explicit override still validates without fallback.

#### 3.2.2 Wide-table parsing

- One and multiple intensity/uncertainty pairs.
- Missing `yerrN` and missing `yN`.
- Duplicate and nonsequential suffixes.
- Reordered but valid paired columns.
- Inconsistent row width.
- NaN, positive/negative infinity, zero, and negative uncertainties.
- Exact preservation of the shared energy axis and original row order.
- Independent per-spectrum domain views over any matrix representation.
- No implicit generation of physical Q values.

#### 3.2.3 DAVE group-block parsing

- One and multiple groups.
- Unequal row counts, energy grids, and valid ranges.
- Required `x`, `y`, and `yerr`.
- Additional `ModelFit`, `Func1`, `Func2`, and recognized fit-component
  columns recorded and excluded from measured values.
- Malformed group boundaries.
- Preserved group/block and row order.
- Invalid uncertainties handled by an invalid-data mask without array mutation.

#### 3.2.4 Q mapping

- Arbitrary finite strictly increasing edges, including nonuniform bins.
- Edge midpoint representatives without a permanent midpoint invariant.
- Count-driven uniform outer-edge generation preserves both endpoints and uses
  `(upper_q_edge - lower_q_edge) / group_count`.
- Explicit representative values preserve nonlinear order and infer no edges.
- Q-bin/value count must match spectrum count.
- No silent sort, deduplication, truncation, padding, extrapolation, discard,
  interpolation, or combination.
- The supported DAVE four-value parser reconstructs complete bins from lower
  limit, upper limit, and step; it retains an exact-fit final bin despite binary
  rounding and excludes a genuinely incomplete final bin.
- DAVE source upper limits may exceed final actual edges, and disagreement
  between stored and reconstructed group counts warns without failing parsing.
- Regression tests explicitly distinguish DAVE step-driven bins from
  count-driven exact-coverage `uniform_q_bins()` results.
- Representative-Q plus explicit-step edge proposals preserve supplied values,
  tolerate step-scaled roundoff only, reject materially inconsistent spacing even
  at large coordinate magnitude, reject numerically unverifiable coordinate/step
  combinations, and require finite strictly increasing genuinely centered edges.

#### 3.2.5 Fitting selection and visualization

- Independent finite inclusive ranges for every group.
- One initial common range with immutable group overrides.
- Effective exclusion combines invalid measurement, (`AUTO` padding AND NOT
  manual `AUTO` re-inclusion), explicit manual point exclusion, and outside-range
  points while retaining `REVIEW` where otherwise usable.
- Manual exclusion and manual `AUTO`-reinclusion masks default to all false, are
  exact-length/read-only per group, can be replaced or cleared immutably, and are
  mutually exclusive. Re-inclusion targets only `AUTO` points and never restores
  invalid data; selections fail clearly if no usable point remains.
- Tests cover default `AUTO` application, single/multiple and per-Q re-inclusion,
  reset/clear workflows, unchanged source/proposal arrays, and identical retained
  inputs across all standard AutoFit candidates.
- Empty usable selections fail clearly and no original array is modified.
- Direct in-memory/source-independent datasets support the full milestone path.
- Plot tests verify figures/axes, plotted scientific values, selected ranges,
  and non-mutation without pixel-perfect comparisons.

#### 3.2.5a Rich DAVE group-block metadata

- Formal `#Group Number`, `#Group Value`, and
  `#X Value Intensity dIntensity` syntax imports alongside existing legacy DAVE
  blocks.
- Ordered header lines before `#Begin`, including repeated keys and free-form
  text, are preserved losslessly; typed source metadata promotes only reviewed
  fields and uses the source basename.
- Every nonempty explicit energy-unit declaration must be recognized and
  canonically agree; recognized/unsupported mixtures, sole unsupported values,
  recognized conflicts, and authoritative-header/explicit-caller conflicts fail.
- A declared DAVE Y unit is authoritative for both intensity and uncertainty,
  including when caller fallback units differ.
- Complete Q label/unit/value metadata assigns exact representative Q values
  with no inferred edges. Missing, malformed, or inconsistent Q metadata warns
  and leaves Q unassigned.
- Reported group-count mismatch warns. Reported channel count remains
  informational, and unequal group grids/row counts are retained.
- Formal DAVE headers retain trailing fitting-result columns as metadata-only;
  they never become measured intensity or uncertainty or cause row-width drift.
- Invalid optional temperature/wavelength metadata remains raw, leaves typed
  fields unset, and warns without blocking otherwise valid spectra.

#### 3.2.6 Edge-padding detection and custom input

- Long repeated pairs at left, right, and both boundaries.
- Different padding lengths by Q group.
- Matching boundary signatures across multiple groups.
- Two-point boundary runs promoted only by strong long-run cross-group
  evidence.
- Near-equal plateau values exercise the declared tolerances.
- Finite positive padding uncertainty is accepted.
- Invalid uncertainty remains solely in its invalid-data mask.
- Isolated negative interior points and noisy negative physical tails remain
  unmasked.
- A single strictly negative outermost point with a clear upward transition to
  a valid inward neighbor is `AUTO` on both left and right boundaries; weak
  transitions, invalid neighbors, and interior negative points are not promoted.
- Singleton `AUTO` remains exactly one point, distinct from repeated-run reasons,
  and remains reversible through manual AUTO re-inclusion.
- Repeated values inside a physical region are not automatically removed.
- Weak transitions are `REVIEW`, not default-on masks.
- Otherwise identical positive, zero, and negative plateaus receive equivalent
  status and mask behavior.
- No sigma-jump, nonpositive-intensity, or relative-run heuristic affects the
  decision.
- Detection has no hard-coded padding value.
- Exact boundary plateau membership includes the point adjacent to the first
  retained interior point.
- `AUTO` and `REVIEW` masks match spectrum length, are read-only, and are
  mutually exclusive.
- Detection does not mutate or baseline-shift imported arrays.
- Privacy-safe summaries contain group identities, statuses, counts, and
  retained energy bounds, not arrays or plateau values.
- Padding, invalid sigma, manual masks, fit range, resolution range, and Bragg
  warnings remain distinct.
- Generic custom mappings identify energy, intensity, uncertainty, optional
  group identity, and optional embedded Q without silent inference.
- Structural reports remain privacy-safe.

Golden fixtures should be short, human-readable, independently generated, and
reviewed. Do not derive their values or layout by copying private files.

### 3.3 Synthetic spectrum tests

Construct spectra from approved component definitions on controlled energy
grids, with known elastic/Lorentzian integrated areas, FWHM values, center
shifts, backgrounds, measured-resolution kernels, and uncertainty arrays.

Maintain tiers:

1. Noise-free analytic/near-analytic cases for exact bookkeeping.
2. Fixed-seed Gaussian-noise cases for realistic recovery.
3. Edge cases near bounds, overlapping Lorentzians, weak components, truncated
   windows, invalid points, and heterogeneous sigma.
4. Deliberate non-identifiability and failure cases that must warn.

Synthetic generation must be independent enough from the fitted evaluation
path to avoid testing code against itself. Where reuse is unavoidable, compare
against analytic integrals or a separately reviewed reference calculation.

### 3.4 Numerical convolution tests

Validate numerical convolution before using it in fitting:

- Gaussian × Gaussian, Lorentzian × Lorentzian, and Gaussian-resolution ×
  Lorentzian cases agree with analytic or independent numerical references;
- unit-area measured resolution multiplied directly by `A_elastic` integrates
  to the elastic area within tolerance;
- elastic evaluation does not construct or depend on a discrete numerical
  delta spike;
- a unit-area Lorentzian multiplied by `A_i` retains its integrated area after
  measured-resolution convolution within reviewed finite-grid tolerance;
- ordinary, sub-cell, and approximately `FWHM/h = 0.05` Lorentzians match their
  analytic cell probabilities and remain narrow-line safe relative to the
  measured resolution;
- direct discrete convolution agrees tightly with the power-of-two FFT path,
  output coordinates begin at the sum of input origins, and padding prevents
  circular signal at the opposite boundary;
- the discrete calculation applies exactly one `h` factor and changing
  numerical refinement does not systematically rescale area or peak;
- nonuniform measured resolution is linearly represented with zero outside
  support and a validated representation-only unit-area correction;
- different sample/resolution grid lengths and spacings, asymmetric sample
  intervals, asymmetric resolution support, and nonzero resolution peaks
  behave without hidden recentering;
- the derived model domain covers the original sample targets and only the
  convolved model is linearly evaluated back on those coordinates;
- a fixed plan supports sub-cell `E0/h` phases `0`, `0.1`, `0.25`, `0.5`,
  `0.75`, and `0.9` with stable centroid, peak shape, FWHM, and area;
- dimensionally equivalent problems remain stable from approximately `1e-3`
  to `1` meV, and explicitly converted `25 µeV` and `0.025 meV` inputs agree;
- repeated evaluation is deterministic and unusable/noncanonical coordinates
  fail without sorting, repair, extrapolation, or unit guessing;
- boundary and padded-tail detection does not modify originals; and
- prepared measured-resolution input retains exact ordered Q association.

Scale-aware profile/peak/FWHM/centroid/area criteria target about `5e-4` where
scientifically meaningful. Pure FFT/direct and normalization identities use
tighter floating-point tolerances without fragile machine-epsilon equality.

### 3.5 Parameter-recovery tests

For approved synthetic cases, fit enough fixed-seed replicates to test recovery
without asserting that every noisy realization equals truth. Evaluate:

- integrated elastic and Lorentzian areas;
- Lorentzian FWHM;
- optional elastic, Lorentzian-only, background-only, and mixed manual models;
- constant and linear background parameters;
- one and multiple Lorentzians with stable component identities and legacy or
  stable named center groups;
- typed same-family Area, Center, and FWHM equality ties, multiple
  independent/tied groups, and fixed/free/bounded shared parameters;
- identity-based parameter-result and component-curve lookup without parsing
  positional names;
- parameter names/counts, covariance/correlation dimensions, nominal DOF, and
  FWHM canonicalization with stable component/tie membership preserved;
- structured Manual readiness for runnable configurations and stable blocker
  diagnostics for selection/group/data/DOF, bounds/ties, center coverage,
  unusable prepared resolution, and nonfinite initial model/raw/standardized
  residual evaluation;
- deliberate `ParameterConfiguration` object reuse across independent references,
  proving only declared model structure creates optimizer ties;
- exactly nine elastic-containing single-shared-center standard Auto candidates
  with unchanged nominal parameter counts and no manual-only candidate;
- fixed/free states and active bounds;
- per-Q independence and optional previous-fit seeding; and
- derived tau and EISF.

The pre-GUI Manual bridge additionally verifies two-point B1 background seeds,
including horizontal and coincident zero-slope initialization without implicit B0 and measured-resolution-based elastic and Lorentzian interaction seeds,
including deterministic approximate width seeding for symmetric, asymmetric, and structured/discontinuous profiles without assuming
a unique inverse. It verifies user-limit/core-bound materialization without
mutating current draft values, one materialization per tied center group, and live
component/standardized-residual previews on exact retained sample coordinates.
These tests assert that no optimizer, adequacy, recommendation, or physical
classification is invoked.

Acceptance ranges are defined before looking at benchmark outcomes. Tests must
also verify bound-hit, covariance/Jacobian, and scientific-quality warnings.
Parameter recovery is not declared successful solely because the optimizer
reports convergence.

### 3.6 Regression tests

After a scientifically approved baseline exists, retain compact public inputs
and machine-readable expected summaries for:

- parsed structure and metadata;
- processed-resolution ranges, normalization, and grid identity;
- convolved values at selected indices plus whole-array hashes where stable;
- fit parameters and diagnostics with justified tolerances;
- anchor-outward batch traversal, seeding, and result selection;
- derived values;
- lightweight reproducibility/export records; and
- report/export schemas.

Update a scientific baseline only with documented cause, numerical diff,
reviewer approval, and confirmation that no convention changed inadvertently.

## 4. External and benchmark comparisons

### 4.1 DAVE comparison

Use public synthetic files that DAVE can read where practical. Compare group
boundaries, columns, energy values, intensities, uncertainties, and Q identity.
When DAVE produces additional `ModelFit`/`Func` columns, confirm ezQENS detects
but excludes them from primary imported data.

For comparable spectral configurations, compare model curves, component-area
meaning, linewidth convention, and fit summaries. Differences due to optimizer
or statistical convention must be explained rather than forced to equality.

### 4.2 Existing Python scripts

The scientific owner identifies current trusted scripts and their applicable
domains. Compare:

- preprocessed resolution arrays;
- convolution alignment/normalization;
- fitted parameters and model curves;
- FWHM-to-tau values;
- experimental EISF component bookkeeping.

Freeze script version/hash, inputs, environment, settings, and conventions in a
local validation record. Review discrepancies scientifically; neither
implementation is automatically authoritative.

### 4.3 Private benchmark validation

The confidential benchmark remains under `private_data/` and outside committed
test discovery. A local-only validation command may report:

- sample/resolution group counts;
- rows per group;
- detected/ignored column names;
- energy minima/maxima;
- invalid-value and padded-boundary counts;
- supplied Q mapping summary;
- fit success/warning counts by Q without full arrays.

It must not print full intensities, uncertainties, resolution arrays, or source
content. Outputs go to ignored `private_results/`, are
never uploaded automatically, and are manually checked before sharing.

The known benchmark expectations—14 groups, user Q range 0.46–2.02 `Å^-1`,
and extra DAVE fitting columns—are validation assertions only where the owner
supplies them explicitly. They are not code defaults or public fixtures.

Before the v1.0 release gate, validate representative DAVE- and
Mantid-preprocessed real workflows, including PSI FOCUS and ILL IN5/IN16 where
available. Compare structural and scientific results without embedding
instrument-specific policy in the core.

Milestone 1.2 private validation compares the prior and v2 automatic masks by
source basename, group identity, left/right counts, and retained energy bounds.
Any difference requires an explicit structural explanation and scientific-owner
review; no private arrays or absolute paths appear in the comparison.

## 5. Resolution validation

Create independent synthetic resolution inputs with valid central peaks,
nonfinite values, constant offsets, nonuniform grids, and repeated boundary
padding. Validate:

- exact sample/resolution Q count, order, representative-value, and known-edge
  matching within the fixed small tolerance;
- clear count/value/edge failure with no reordering, nearest-Q matching, or
  repair;
- independent sample and resolution padding results;
- matching retained boundaries and warning-only mismatch diagnostics without
  mask mutation;
- resolution `AUTO` exclusion from normalization and source-grid kernel
  contribution by default, independently of support;
- explicit per-group AUTO disabling restores otherwise valid points while a
  support-only change does not alter AUTO application;
- `REVIEW` retention by default;
- explicit support overrides distinct from sample fitting ranges;
- preview of original/accepted support and raw accepted values before use;
- automatic default KEEP for structurally valid normal groups with truthful
  automatic-QC provenance and no second confirmation;
- explicit unconfirmed review/override state remains blocking, while reviewed KEEP
  remains equivalent to automatic KEEP and the frozen M3 normalization path;
- confirmed low-, high-, and both-boundary contiguous exclusion before
  normalization, including unit area, identically scaled uncertainty, and zero
  source-grid contribution outside support;
- rejection of unchanged/out-of-bounds/insufficient exclusion support and any
  internal invalid hole without an arbitrary-mask escape hatch;
- independent decisions, supports, warnings, and signed-area ratios by Q,
  including a ratio above 1 after excluding a negative outer tail without any
  automatic warning, block, clamp, or policy;
- neutral retained-structure warning provenance without hidden correction;
- unit-area trapezoidal normalization on uniform and nonuniform measured grids;
- integrated-area rather than peak-height normalization;
- explicit failure on nonfinite, zero, and negative areas;
- finite, strictly increasing, unique accepted coordinates and enough points;
- blocking internal invalid energy/intensity holes without interpolation or a
  trapezoidal bridge, while support may exclude invalid boundary regions;
- original arrays and masks unchanged and referenced by prepared state;
- accepted energy coordinates unchanged, demonstrating no M3 interpolation;
- original uncertainty retained and normalized by the deterministic factor,
  with invalid uncertainty never replaced by zero; and
- inspection plots consuming the authoritative prepared state.

No fixed padding value is approved. The `edge-padding-v2.1.0` detector uses the
small explicit rule in `scientific_conventions.md`; changes require versioned
tests and scientific-owner review. M3 performs no baseline treatment,
recentring, or interpolation. Milestone 4 validates the common numerical grid,
interpolation, and convolution boundary behavior separately. Normalization-area
covariance propagation and analytic resolution sources remain deferred.

## 6. Fit diagnostics validation

Use hand-calculable residual cases to check raw/standardized residuals,
chi-square, degrees of freedom, and reduced chi-square. Verify that invalid
sigma is masked without modifying originals and that fitting fails when
`n_fitted_points - n_free_parameters <= 0`.

Test the approved absolute-sigma, unscaled `(J.T @ J)^-1` covariance against an
independent hand calculation. Test AIC/AICc/BIC under the declared
Gaussian-absolute-sigma convention, including small-sample/undefined AICc
cases. Cross-fit comparisons must reject differing data points, masks/Q
selection, uncertainty treatment, residual definitions, or likelihood
conventions.

Create Jacobians/covariances that are full rank, rank deficient, ill
conditioned, and unavailable. Verify standard-error status and warnings.
Explicitly test exact/near bound hits, insufficient points, invalid sigma,
optimizer failure, cancellation, and scientifically implausible parameters.

## 7. Batch and manual-review validation

Test interior and edge anchors. Lower-Q and higher-Q directions must proceed
outward independently, and each target must use the nearest successful
predecessor in its own direction as an execution-time seed. Manual Fit to All Q
uses the resolved target start for a free shared slot with unequal predecessor
member values; the default executor blocks that ambiguity. A failed target must
not seed the next fit, stop the direction, discard successful neighbors, or
couple otherwise independent per-Q parameters/results.

Include explicit representative Q values whose preserved group order is not
monotonic. Verify traversal follows nearest outward physical Q on each side,
while source Q/group order and ordered result identity remain unchanged.
Duplicate representative Q values must fail clearly rather than silently
falling back to group-index direction.

Test both entry paths. `Fit All Q from Current Fit` must behave identically for
a Current Fit created by Manual Run Fit or AutoFit-candidate Apply. Fresh
`AutoFit All Q` must ignore an existing Current Fit for discovery, run exactly
the frozen nine-candidate search at the anchor only, use Most Recommended on the
normal path, and refuse silent Best Supported fallback. Explicitly selected
usable anchor candidates must create independent branches with no shared fit
results or seeds.

Verify concrete Result/context binding at the executor boundary. A valid Manual
Current Result and a valid AutoFit candidate from the active context must enter
S1. Reject Results from a different dataset even when Q/group/topology match,
and reject stale Results after Q reassignment, retained-selection replacement,
or prepared-Resolution replacement. A dataset switch must not expose the prior
dataset's Current Result as an anchor. Pre-seed blockers must record no seed
group. An available optimizer-unsuccessful Result must remain `FAILED`, must not
become a seed, and must not prevent later same-side execution from resuming at
the nearest prior `SUCCESS`.

Verify that component identities and numbering remain those of the anchor
topology across each branch, including ambiguous decompositions; no automatic
FWHM/area rematching or relabeling may occur.

Test the generic Method application API separately from the desktop workflow.
Model topology is mandatory. With user-bound
transfer off, each target retains its own user-bound state; with transfer on,
the source Method state overwrites it. In both cases, target-local scientific
constraints are recomputed and remain authoritative.

For Manual Fit to All Q, verify that visible slots retain unchecked target
settings, checked items overwrite including cleared states, and keep-existing
keeps differing active own state. Cover atomic tie resolution, specific
per-Q materialization blockers, unchanged unambiguous predecessor starts, and
the Manual-only shared-slot fallback.

Exercise every per-Q state (`SUCCESS`, `FAILED`, `BLOCKED`, `EXCLUDED`,
`NOT_RUN`) and both branch states (`COMPLETED`, `CANCELLED`). Cancellation must
preserve completed results. Explicit fit exclusion, execution failure/readiness
blocking, and derived-result exclusion must remain distinct.

Verify Current Result replacement after rerunning an edited Current Fit and
retention of an additional immutable Result only through explicit `Save as New
Fit`. Test analogous Method Save versus Save as New Method behavior.

## 8. Later dynamics-model validation — provisional

The owner may schedule a concrete temporal or spatial dynamics model after
v1.0. Its numerical validation is blocked until the scientific owner
approves its equations, parameter definitions, applicability, diagnostics, and
independent reference cases. Tests must cover analytic limits, recovery,
parameter validity, uncertainty, residual structure, and cautious
interpretation as appropriate to that model.

Automatic coordinate/symmetry-driven candidate inference is a substantially
later capability. If that specific workflow is promoted, C2, C4, and isotropic
implementations still require approved equations and parameterizations.

For that later structure-driven workflow:

- test analytic limits and symmetry cases;
- compare predictions against independent hand/reference calculations;
- test x/y/z axes and fixed `(0, 0, 0)` center;
- retain all atoms while selecting only hydrogens for calculation;
- recover parameters from independent synthetic EISF;
- use identical experimental points, masks/Q selection, uncertainty treatment,
  residual definition, and approved likelihood convention across candidates;
- test invalid parameter and weak-discrimination warnings; and
- verify comparison language does not claim a unique mechanism.

## 9. Lightweight reproducibility and Project persistence

Verify that v1.0 shareable data and parameter exports carry a short
metadata header with software version, export time, input
file names, Result name, units, and per-Q Q value, fit status, and warnings.
Verify the fitting mask in the data export's used-in-fit column and confirm
that Methods and fit settings (bounds, Fixed state, ties) are not exported.

Round-trip synthetic Projects, including retired fittings, exact array
contents, masks, fitting and Method state, shared object references, and all
Result statuses. Compare derived quantities and exports across Open. A fit
that is stale when saved stays stale after Open. Status comes only from
comparing fit-time inputs with the active context by value, so a fit is
current again only if those inputs are restored. An app version change alone
must change neither loading nor fit
status. Each Open must make a new Project identity.

Open the checked-in synthetic v1 fixture without refitting. Reject unknown
formats or versions, invalid manifest keys or field types, extra or missing
members, disallowed arrays, invalid object references, incorrect record field
types, invalid constructor values, and truncated archives. Simulate a
failed atomic save and verify that neither a partial replacement nor a temp
file remains.

## 10. Cross-platform and packaging matrix

Continuous integration should eventually cover:

- supported CPython 3.12 and 3.13;
- supported macOS laptops;
- supported 64-bit Windows laptops before public release;
- best-effort Linux when it adds little complexity and does not delay release;
  and
- path, line-ending, locale, Unicode, archive, multiprocessing, and floating
  point behavior relevant to each platform.

Core tests must run headlessly. Platform-specific numerical differences use
reviewed tolerances, not blanket skips. Dependency wheels and packaging are
verified on clean systems.

## 11. GUI smoke and workflow tests

Before GUI Slice 3A-1, GUI-independent workflow tests lock the application
contract: stable project-local dataset identity, explicit Sample-to-Resolution
application, exact existing group/Q validation, confirmed transactional
replacement, and association invalidation after removal or role change. Context
tests cover missing or invalid association, missing committed selection,
invalid group, and measured-resolution preparation failure while preserving
the underlying structured diagnostics. Dataset-replacement tests require exact
preservation of group identity, units, and energy, intensity, and uncertainty
arrays before an existing `FittingSelection` may be rebound. Adding or changing
Q assignment alone preserves selection because it does not change measured-point
correspondence; same-shape array changes invalidate selection state, while a
true metadata-only replacement preserves it.

Manual workflow tests cover an initially empty per-group draft, pending Add
commands that do not mutate scientific state, delegation to the frozen
interaction initializers, immutable `ParameterReference` edits, explicit
same-family equality ties, removal and tie dissolution, group-local clone ID
regeneration, and atomic Apply-to-All validation. Preview, readiness, and run
tests verify thin delegation to the existing core and confirm that neither
clone nor Apply-to-All runs fitting or AutoFit. Intent/materialization tests
separately verify stored Current Value, optional user limits, Free/Fixed state,
intrinsic Area/FWHM constraints, active-group Center coverage, and fit-only
optimizer-start adjustment. Equality-tie tests verify one shared intent across
join, untie, and removal. Cross-group clone tests verify copied user intent is
rematerialized against target scientific coverage and that an incompatible
target blocks Apply-to-All atomically without mutating any setup.

GUI tests begin only after core scientific gates pass. Headless/offscreen smoke
tests cover application startup, each planned screen, lightweight analysis
restore where implemented, validation-error presentation, task progress,
cancellation, and results display.

A small number of end-to-end synthetic workflows cover import through export.
GUI tests verify delegation to the core; they do not duplicate formulas in UI
assertions. Manual usability review covers readability, units, warnings,
keyboard navigation, high-DPI scaling, and Windows/macOS behavior.

The v1.0 usability gate includes an external real user, including a non-QENS
expert, completing a guided reduced-data analysis on an ordinary macOS or
Windows laptop, inspecting warnings/results, and exporting the analysis.

## 12. Acceptance gates

### Gate A: import

Content-based detection and strict explicit override; DAVE group-block,
wide-table, and single-spectrum parsing; explicit sample/resolution roles;
preserved shared or
per-spectrum grids; structural diagnostics; privacy-safe summaries; and correct
group identity. Milestone 2 adds count-aligned dataset-level Q bins, the approved
DAVE parameter semantics, per-group fitting ranges, derived point selection,
and scientific inspection plots. Generic custom mapping remains deferred.

### Gate B: resolution and convolution

Milestone 3 first gates exact Q association, independent resolution support and
padding, original preservation, measured-grid validation, positive finite
trapezoidal area, unit normalization, and inspectable diagnostics. The
acceptance gate internally authorizes untouched normal default KEEP after existing QC,
while user-reviewed KEEP, any AUTO override, and contiguous EXCLUDE require explicit
confirmation; acceptance source distinguishes these origins and retains neutral warnings
and signed-area-ratio diagnostics. Milestone 4
then separately gates independent direct/FFT agreement, interpolation policy,
area preservation, and no wrap-around.

### Gate C: single-spectrum science

Approved component semantics, weighted residuals, parameter recovery,
diagnostics, warning behavior, and independent benchmark/script comparison.
Direct elastic-resolution evaluation and convolved integrated-area preservation
must pass. Dense narrow/sub-bin observable tests must cover multiple energy-
shift phases and coarse/irregular sample grids. Candidate evidence must remain
separate from the frozen Auto recommendation rule, including the distinction
between Best Supported and Most Recommended.

### Gate D: batch and derived quantities

Independent anchor-outward results; nearest-success branch seeding; failure and
cancellation lifecycle; anchor-only AutoFit discovery; independent candidate
branches; component-identity continuity; selective Manual Fit-to-all-Q
transfer; Current Result replacement versus explicit Save as New; FWHM/tau/EISF
convention tests;
and distinct fit/derived exclusion scopes.

The M6-S1 executor gate specifically covers middle and edge anchors, independent
lower/higher continuation chains, retained anchors, nearest-success recovery
after failed or blocked targets, no cross-side seeding, target-local bounds and
readiness, identity-based component propagation without rematching, independent
ordinary per-Q `FitResult` objects, and cancellation leaving untouched targets
as `NOT_RUN`. AutoFit/Manual origin is deliberately absent once a usable,
active-context-bound anchor `FitResult` enters the executor.

### Gate E: ezQENS v1.0 public release

Gates A–D plus guided GUI delegation to the core, durable data and parameter
exports meeting §9, user/scientific documentation, representative external-user
validation, minimal Project save/open, and supported macOS/Windows packages.
Dynamics models are not a v1.0 gate.
The Windows CI suite checks the locked Python environment and offscreen Qt
behavior; it does not replace testing the distributed package or external-user
validation.

### Gate F: later capabilities — provisional

Any post-v1.0 dynamics analysis requires approved equations and independent
references.
Any later Project file format version requires owner approval, must keep
opening v1 files, and needs migration where necessary plus privacy and
security tests.

## 13. Assumptions and explicit non-goals

This plan assumes the owner can run private DAVE/script comparisons locally and
review numerical tolerances. It does not assume private files can enter CI or
that one optimizer/reference implementation is infallible.

Version 1.0 does not validate raw reduction, detector operations, INS,
Bayesian/global fits, Arrhenius analysis, molecular interpretation,
candidate-motion comparison, or GPU acceleration.

## 14. Unresolved decisions, risks, and milestone dependencies

Unresolved items include detailed general parser grammar, explicit-list comment
policy, future edge-padding refinements, convolution grid
details, fit-quality thresholds, Auto information-criterion weighting/decision
rules, supported Windows versions, and post-v1.0 motion equations.
Q-bin edge/midpoint and DAVE
four-value semantics, invalid-sigma handling, and padding-v2 are approved.

Risks include circular tests, overfitting tolerances to one benchmark,
platform-specific false failures, leaking private data through artifacts, and
treating convergence as validity. Independent references, predeclared
tolerances, privacy checks, and staged gates mitigate these.

Detector/table-import tests precede Q mapping and resolution association.
Convolution tests precede
parameter recovery. Single-spectrum recovery precedes batch tests. Covariance
validation precedes EISF uncertainty. Core gates A–C precede GUI implementation;
gates A–D plus GUI/export/reproducibility/packaging validation precede the v1.0
release gate. Approved equations precede any post-v1.0 motion tests.
