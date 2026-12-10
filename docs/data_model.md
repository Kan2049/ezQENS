# Scientific data model

## 1. Scope

This document defines the small current scientific boundary and the minimum
near-term values needed for the v1.0 reduced-data workflow. It does not
prescribe production classes for post-v1.0 workflows. Section 5.2 specifies
the v1 Project file.

The design rule is to preserve scientific invariants while deriving state that
can be calculated reliably. General abstractions are introduced only after at
least two real implementations require them.

The stable scientific backbone comprises spectra/datasets, units, Q identity,
masks/selections, resolution semantics, spectral and fit-result semantics, and
basic derived quantities. Expanding import/export, visualization, GUI, and
later dynamics edges consume or produce these values without adding
source-specific or presentation-specific state to the stable core.

## 2. Current reduced-data boundary

```text
source-specific import or reduction
  -> ReducedDataset -> ordered Spectrum values
  -> downstream scientific operations
```

The current producer is the reduced text importer. A future raw-data reducer or
concrete interoperability adapter can produce the same domain values without
changing downstream analysis. No HDF/NeXus, instrument, Mantid, registry,
factory, adapter-base, or plugin model is declared now.

### 2.1 Spectrum

`Spectrum` is one immutable reduced energy spectrum.

**Required fields**

- `role`: `sample` or `resolution`;
- `group_index`: zero-based ordered index within its dataset;
- `group_label`: nonempty source/group identity;
- one-dimensional `energy`, `intensity`, and `uncertainty` arrays;
- explicit energy, intensity, and uncertainty units; and
- derived invalid-energy, invalid-intensity, and invalid-uncertainty masks.

**Validation and semantics**

- Arrays have equal nonzero length and are read-only after construction.
- Parsed numerical values remain unchanged; invalid values are masked, not
  repaired or deleted.
- Energy and intensity are invalid when nonfinite.
- Uncertainty is invalid unless finite and strictly greater than zero.
- Group order is explicit; no Q value is inferred.
- Unequal spectrum lengths and energy grids are valid.

`Spectrum` contains no text rows, column names, source layout, format-detection
state, generalized provenance object, or persistence identity. Those concepts
do not define the reduced scientific spectrum.

### 2.2 ReducedDataset

`ReducedDataset` is an ordered, immutable collection of `Spectrum` values.
The name intentionally does not imply that direct text import is its only
possible producer.

Every spectrum has the same `energy_unit`, `intensity_unit`, and
`uncertainty_unit` as the first spectrum. Construction rejects the first
mismatching group and names the differing field. Each label is uniform
independently; uncertainty units need not equal intensity units.
The read-only Dataset properties `energy_unit`, `intensity_unit`, and
`uncertainty_unit` expose this common unit set.
`assign_units(*, energy_unit, intensity_unit, uncertainty_unit)` returns a new
Dataset with all spectra relabeled, preserving numerical values, invalid masks,
Q bins, coverage, metadata and provenance. This operation neither guesses units
nor converts values. The GUI's source-unit editor explicitly chooses the
intensity label for uncertainty too; this is not a domain invariant.

**Required fields**

- `role`, shared by every contained spectrum; and
- one or more ordered spectra with contiguous group indices.

**Optional import-boundary fields**

- source basename/reference;
- resolved reduced-text layout;
- structured diagnostics; and
- ordered text column/row traceability aligned with spectra.

The import-boundary metadata is optional so future non-text producers do not
fabricate rows or columns. It is deliberately a small value, not a generalized
source/provenance hierarchy.

**Derived properties**

- whether all spectra share exactly the same energy grid;
- mapped required source columns;
- unique ignored/extra source columns; and
- privacy-safe structural summaries.

No shared energy-axis copy or shared-grid boolean is stored. An optimized
matrix representation may be introduced only after profiling and must remain
hidden behind the per-spectrum interface without interpolation or data loss.

#### 2.2.1 Fractional coverage and Q-rebin state

`ReducedDataset.fractional_coverage` is optional immutable per-spectrum state
whose arrays align exactly with the ordered energy, intensity, and uncertainty
points. Coverage values are finite and nonnegative. The
`confirmed_unrebinned_source` origin requires every value to equal one; a
`propagated_q_rebin` result preserves calculated values, including values above
one. Missing coverage remains missing and blocks Q rebinning.

One Q-rebin operation is represented by a `QRebinSpecification` containing
finite, strictly increasing target edges and explicit absolute-Q exclusion
intervals. The operation requires explicit current source edges, compatible
energy coordinates among source spectra contributing to each target, targets
inside current source coverage, and no target refinement relative to any
contributing current source bin. Exclusions affect only geometric Q overlap;
they are distinct from fitting exclusions and overlapping intervals are unioned.

The derived dataset contains target midpoint `QBins`, rebinned `Y` and Mantid
uncertainty `E`, and propagated `F`, using:

```text
g_ij    = unexcluded_length(source_i intersection target_j) / width(source_i)
S_jk    = sum_i Y_ik F_ik g_ij
V_jk    = sum_i (E_ik F_ik)^2 g_ij
Fnew_jk = sum_i F_ik g_ij
Ynew_jk = S_jk / Fnew_jk
Enew_jk = sqrt(V_jk) / Fnew_jk
```

A positively weighted invalid source uncertainty makes the corresponding
output uncertainty invalid without removing that contributor from `Y` or `F`.
Repeated operations consume current propagated coverage and append only the
ordered rebin specifications needed for later resolution replay. No source
array is mutated, and no interpolation, extrapolation, nearest-Q repair, or
coverage reset occurs.

### 2.3 Source and text-column metadata

`ReducedDataset.source_metadata` may contain a small typed `SourceMetadata`
value at an import boundary. For rich DAVE input it preserves the source
basename and the complete ordered header lines before `#Begin` without
normalizing, deduplicating, or dropping repeated/free-form lines. Instrument,
sample, and title are promoted when unambiguous. Temperature in K is promoted
only when finite and nonnegative; wavelength in Å only when finite and positive.
Invalid optional values remain in the raw header, leave the typed field unset,
and produce an import warning without blocking valid spectra. The lossless
header remains authoritative for other fields. Absolute source paths and full
data rows are not stored there.

For each imported text spectrum, the dataset may separately retain group
identity, mapped energy/intensity/uncertainty column names, ignored extra
columns, and original source row numbers. This metadata supports basic
traceability and importer tests. It belongs to the dataset import operation,
not `Spectrum`, and is not a general public provenance framework.

Formal DAVE Q metadata may create dataset-level `QBins` only when `Group Label`
identifies Q, `Group Units` identifies inverse angstrom, and every group has one
finite `Group Value`. Those values are ordered representatives and `edges`
remain `None`. Missing, malformed, or inconsistent metadata produces a warning
and leaves Q unassigned rather than inferring or repairing it. `Number of
Groups` is consistency metadata; `Number of Channels` is informational and
does not force equal row counts.

Mantid SaveDaveGrp stores counted axes before the intensity/uncertainty
groups. The energy axis must be Energy transfer (meV); micro-eV files are
rejected without conversion. Numbers are kept exactly as written; SaveDaveGrp
rounds to 6 significant digits. A `q (1/Angstroms)` axis assigns its finite
values as ordered Q centres with `QBins.edges` left unset. A different second axis or a nonfinite
Q value leaves Q unassigned with a warning.

### 2.4 FormatDetectionResult

The detector returns:

- proposed layout: `dave_group_blocks`, `mantid_dave_grp`, `mantid_xye_blocks`,
  `wide_qens_table`, `single_spectrum_table`, `ambiguous`, or `unknown`;
- concise evidence used by the current structural inspector;
- detected required and extra columns;
- detected group/pair count;
- structured diagnostics; and
- plausible alternatives when ambiguous.

It does not store a confidence tier, confirmation state, explicit-override
state, or extension hint. Explicit override is a function argument and must
validate the selected structure. User confirmation belongs to later
application/GUI workflow.

### 2.5 Import diagnostics and summaries

Diagnostics contain a stable code, severity, privacy-safe message, and optional
group, row, or column locator. They never contain full source rows or scientific
arrays.

Structural summaries may contain layout, spectrum count, row counts, mapped
and ignored columns, finite energy bounds, invalid-value counts, and derived
shared-grid status. They omit source arrays and absolute paths.

## 3. Current edge-padding results

Edge padding is preprocessing output, separate from import and invalid masks.

### 3.1 BoundaryPaddingResult

Each left/right result contains only:

- boundary side;
- boundary run length (one for a qualifying singleton);
- energy bounds when a usable candidate exists;
- behavioral status: `AUTO`, `REVIEW`, or `NONE`; and
- a compact reason code.

Internal plateau signatures, transition calculations, support counters, and
candidate structures are not durable domain state.

### 3.2 SpectrumPaddingResult

Each spectrum result contains:

- group index and identity;
- exact read-only `auto_mask`;
- exact read-only `review_mask`; and
- left and right boundary results.

The masks have the same length as the spectrum and are mutually exclusive.
Counts, aggregate status, and whether review is needed are derived properties.
`AUTO` is eligible to be default-on; `REVIEW` is not. Neither mask changes the
original arrays or invalid-value masks.

### 3.3 EdgePaddingDetectionResult

The dataset result contains ordered spectrum results and one algorithm version.
It does not copy the version, diagnostics, aggregate evidence, or derived
default-on flags into every spectrum result. Its privacy-safe summary reports
only group identity, side counts, total automatic/review counts, statuses, and
retained finite energy bounds.

## 4. Current and near-term scientific values

These values remain minimal immutable in-memory objects through the v1.0
scientific-core milestones.

### 4.1 QBins — milestone 2

`QBins` belongs to `ReducedDataset`, not `Spectrum`. It contains an ordered
read-only `q_values` array in `Å^-1` and an optional read-only `edges` array.
There is exactly one representative value per spectrum. Known edges contain
one additional value and are finite and strictly increasing.

`QBins.from_edges(...)` derives Milestone-2 midpoint representatives while the
base value permits a future reducer to supply a scientifically justified
weighted/effective representative with known edges. `QBins.from_q_values(...)`
preserves explicit nonlinear order and leaves edges unknown.
`QBins.from_q_values_and_uniform_step(...)` preserves supplied representatives
exactly and validates represented spacing using only step-scaled machine
roundoff. It rejects coordinate magnitudes whose floating-point ULP is too coarse
to verify the requested step. Centered edge construction additionally requires a
positive representable half-step, finite strictly increasing edges, and each
representative strictly inside its numerically centered bin. It proposes those
edges only for that explicit assignment mode. It does not establish a general midpoint
meaning for representative Q. Count-driven `uniform_q_bins(...)` uses
authoritative inclusive outer edges and group count and covers the range exactly.
`fixed_width_q_bins(...)` instead keeps an authoritative lower edge and nominal
step, includes only complete bins within a requested upper limit, and leaves any
sub-step upper remainder uncovered. It rejects nonfinite spans or counts and
float64 edge grids whose represented widths cannot faithfully preserve the
nominal step under the locally capped tolerance. Both return explicit validated
edges. No Q state is copied onto `Spectrum`, and no mapping provenance or GUI
confirmation state is stored in the scientific value.

`DAVEQBinsResult` keeps DAVE source metadata outside `QBins`: lower limit,
upper limit, step, reported group count, and diagnostics. The parser rebuilds
all complete fixed-width bins through the shared domain constructor. The upper
limit need not equal the final actual bin edge, and disagreement between the
reported and reconstructed group counts is a warning rather than a parse
failure.

### 4.2 FittingRange and FittingSelection — milestone 2

Each ordered group has its own finite inclusive `FittingRange`.
`FittingSelection` associates the unchanged `ReducedDataset`, stored padding
proposal, ordered range tuple, one read-only manual-exclusion mask per group, and
one read-only manual-`AUTO`-reinclusion mask per group. Both manual masks default
to all false, match the corresponding original spectrum length exactly, and can
be replaced or cleared immutably per group. Re-inclusion may target only `AUTO`
points, and manual exclusion and re-inclusion are mutually exclusive at a point.
The model derives invalid, in-range, excluded, and retained masks without
modifying source arrays or the padding proposal. Exclusion is invalid measurement
OR (`AUTO` AND NOT manual `AUTO` re-inclusion) OR manual exclusion OR outside the
selected group range. Invalid measurements remain non-overridable, and `REVIEW`
is not automatically excluded. A selection fails when a group retains no usable
measured points.

Whole-Q fitting exclusions and Bragg warnings remain separate concepts.

### 4.3 ResolutionDataset and processing values — milestone 3

`ResolutionPreparationPreview` is the per-Q review state before scientific use.
It references the immutable datasets and padding results and contains one
`ResolutionPreparationPreviewSpectrum` per group. Each spectrum exposes its
original valid support, proposed accepted support, accepted raw
energy/intensity/uncertainty, projected reciprocal normalization factor,
accepted pre-normalization signed area, optional signed-area ratio, diagnostics,
and explicit `ResolutionAcceptance`.

`ResolutionAcceptance` records an optional decision, `confirmed` authorization
boolean, truthful acceptance source, and neutral warnings. The boolean authorizes
use but does not by itself prove explicit user confirmation; source distinguishes
origin. Sources distinguish automatic structural-QC default KEEP from user-reviewed
KEEP or contiguous EXCLUDE. KEEP
requires unchanged support. EXCLUDE requires a strictly narrower interval within
the original support and is always user-reviewed. Warnings can record suspicious
structure retained by user judgement without identifying its physical origin.
Absence of a decision/authorization is valid preview state but cannot produce a
prepared resolution; omission of review state in the normal default path creates
an automatically accepted KEEP only after all existing preparation checks pass.

`PreparedResolution` is the accepted measured-resolution-only dataset result. It
references the immutable sample and resolution `ReducedDataset` values, their
independently calculated `EdgePaddingDetectionResult` values, one ordered
`PreparedResolutionSpectrum` per resolution group, per-Q padding comparisons,
and privacy-safe diagnostics. Association is by exact existing group/Q order;
Q values remain dataset-level and are not copied into `Spectrum`.

`PreparedResolutionSpectrum` is the accepted subtype of the preview spectrum.
It references its original resolution `Spectrum`, its resolution-specific
padding result, original and accepted `ResolutionSupport`, acceptance state,
pre-QC and retained raw signed integrals, signed-area ratio, reciprocal factor,
the declared trapezoidal method, and local diagnostics. It does not store copies of original or normalized
arrays. Accepted masks, accepted original coordinates, normalized intensity,
scaled uncertainty, normalized integral, and a source-grid representation with
zero outside accepted support are derived read-only properties.

`ResolutionSupport` is a finite inclusive energy interval distinct from sample
`FittingRange`. Its source is either the default valid measured bounds or an
explicit override. `PreparedResolutionSpectrum.auto_padding_applied` is a
separate boolean that defaults to true and can explicitly restore otherwise
valid AUTO-marked points inside the support. Changing support alone does not
change this state. `REVIEW` remains accepted by default. Invalid
energy/intensity is non-overridable; invalid uncertainty stays inspectable and
is scaled as supplied rather than replaced or included in normalization-area
covariance propagation.

The accepted support is always one interval; the model has no arbitrary point
mask or internal-hole representation for resolution QC. `signed_area_ratio` is
the accepted signed trapezoidal area divided by the valid pre-QC signed
trapezoidal area when that denominator is finite and positive. It is
dimensionless, may exceed 1, and is diagnostic provenance rather than a
probability or physical containment fraction. It has no policy threshold.

The accepted measured energy coordinates contain at least two finite, strictly
increasing, unique points. An invalid energy/intensity point between the first
and last coordinates selected by the support is a blocking internal hole; it is
not removed and bridged during trapezoidal integration. Trapezoidal area must
be finite and positive. No baseline, interpolation, FFT/convolution,
recentring, fit, optimizer, cache, or GUI state belongs to these values.

### 4.4 Spectral and convolution values — milestones 4–5

Milestone 4 adds two immutable computational values, not persistence entities.
`ConvolutionPlan` contains copied read-only original sample target coordinates,
the canonical-meV S1/4 spacing, zero-anchored intrinsic-model coordinates,
temporary resolution coordinates and unit-area values, explicit full-output
coordinates, the pre-correction representation area, FFT length, and fixed
resolution transform. It derives the corrected numerical resolution area,
full linear length, energy unit, and approximate temporary working memory.

`ConvolvedProfile` contains one read-only full linear-convolution energy/value
pair and its uniform spacing. It evaluates the fixed profile linearly at
arbitrary finite target coordinates, including `target - E0` queries,
only when those coordinates remain inside the calculated physical domain.
Neither value stores sample intensity/uncertainty, modifies source arrays,
duplicates M3 normalized source state for persistence, or owns fit/model/Q/GUI
policy.

`SpectralModelDefinition` minimally describes an optional elastic component, a
variable-length collection of zero or more unit-area Lorentzians, NONE/B0/B1
background, integrated-area amplitudes, FWHM linewidths, stable component
identities, legacy named center groups, and general same-family parameter ties.
Elastic and background have singleton function identities; a Lorentzian identity
is independent of tuple position and survives fitted FWHM reordering. A typed
`ParameterReference` combines function identity with AREA, CENTER, FWHM, OFFSET,
or SLOPE. `ParameterTieGroup` owns one `ParameterConfiguration` and one or more
compatible references. A singleton records persistent chain topology without
changing parameter count or DOF; two or more members share value, bounds,
free/fixed state, optimizer slot, covariance, and DOF exactly once. `CenterGroup` remains the compatible
legacy center-only representation, including single-member independent centers.
Legacy shared `energy_shift` and per-Lorentzian independent center configuration
remain supported. Python object identity of a reused `ParameterConfiguration`
does not declare a tie; only the named model structures above create shared
optimizer state. Duplicate, dangling, incompatible, overlapping, unused, or
conflicting references are invalid. A model may be elastic-only,
Lorentzian-only, background-only, or any nonempty supported combination; absent
elastic is not a fixed-zero component. The model has no software-level
Lorentzian-count maximum.

`FitResult` preserves the submitted model configuration separately from the
canonical fitted model and fitted parameter estimates. Each estimate carries its
stable member reference or tied-reference set, and each component curve carries
its function identity, so consumers do not parse positional names. It links both
to retained original sample coordinates, component-resolved values, raw and
standardized residuals, absolute-sigma
covariance/correlation, chi-square, reduced chi-square, AIC/AICc/BIC,
point/free-parameter counts, convergence, bound activity, Jacobian diagnostics,
and provenance. Residual diagnostics preserve the physical start/end energy and
span of the longest same-sign run in addition to its length, lag-1 correlation,
trend, RMS, and maximum magnitude. `ManualFitReadiness` reports a runnable boolean plus structured
severity/code diagnostics from the same validation used by `fit_single_q()`, with
group/component/parameter references where applicable. This preflight includes
finite initial model, raw-residual, and standardized-residual evaluation at the
actual optimizer-entry parameter values. Fit provenance embeds the
accepted resolution group/source,
original and accepted supports, decision, retained signed area/ratio,
normalization method/factor, acceptance origin/authorization, warning, and
AUTO-application state.
Each multistart record retains its submitted seed, fitted
output, and canonical component-order mapping. Missing covariance remains
distinct from zero uncertainty. `StandardModelCandidate` describes generated
search structure; it does not contain a recommendation.

AutoFitRecommendation is a GUI-independent policy result over existing
CandidateFitResult references for the fixed 0L/1L/2L × NONE/B0/B1 scope. It
does not duplicate FitResult arrays. It records both the best-supported concrete
candidate under traversed family-envelope AICc/BIC evidence and the stricter
Most Recommended adequacy-endorsed candidate and Lorentzian count, primary-family support, selected-family
residual adequacy and identifiability, Strong Alternative, Comparator, severe
interpretation limitations, advisory scientific warnings, resolution-
reliability provenance availability, the searched scope, and the complete
candidate-result tuple. That tuple must contain every one of the nine fixed
candidate keys exactly once; an explicit failed CandidateFitResult is retained,
whereas an absent key is invalid provenance. Successful fit configuration and
candidate count/background identity must agree. Numerical recommendation
unavailability uses NOT_EVALUABLE residual adequacy rather than substituting an
evaluated INADEQUATE classification.

Family IC-envelope representatives are distinct from concrete recommendation
candidates. A family envelope retains the unfiltered minimum-AICc/minimum-BIC
evidence across numerically usable backgrounds. `best_supported_candidate`
retains the minimum-AICc envelope candidate from the last adjacent family
reached using clear/strong IC evidence with matched-background support. Its
family traversal is derived directly from that typed model-selection evidence,
not from residual-dependent transition status or adequacy. The concrete family candidate
is chosen deterministically by AICc only among ADEQUATE or QUESTIONABLE
residual fits. INADEQUATE candidates remain inspectable evidence but cannot be
Most Recommended.

`auto_search_exhausted` is derived from the terminal SEARCH_LIMIT_REACHED
assessment, while `higher_complexity_manual_fit_available` exposes the existing
arbitrary-N manual continuation seam after that fixed search is exhausted.
These are workflow facts, not evidence that higher complexity is required. A
supported 2L recommendation and a residual-inadequate 2L terminal result both
exhaust the same Auto scope; the latter retains no Most Recommended candidate,
reports NO_ADEQUATE_MODEL, and retains its evaluated 2L candidate as the
comparator. Manual 3L-or-higher fits never become members of the Auto candidate
tuple.

AdditionalComplexityAssessment is separate from primary-family support. It
records an adjacent family transition, family-envelope AICc/BIC improvement,
matched-background comparisons, background robustness, transition disposition,
proposed candidate, interpretation limitations, and reason. The recommendation
retains all attempted transition assessments, including descriptively
supported transitions;
when evaluation reaches 2L it explicitly reports that the automatic search
limit was reached. Terminal SEARCH_LIMIT_REACHED and NOT_EVALUABLE assessments
contain no matched-background or candidate-specific interpretation evidence
for an unsearched transition; evaluated historical transition evidence remains
in the transition history. Thus a supported primary can coexist with marginal,
background-confounded, or statistically supported but uninterpretable
additional complexity.

SUPPORTED_TRANSITION records descriptive support for traversing to the next
observable family, not acceptance of a physical process.
SUPPORTED_BUT_RESIDUALLY_INADEQUATE preserves strong/clear descriptive
complexity evidence when no concrete candidate in the higher family has
eligible residual structure; the inadequate candidate remains a Comparator and
cannot replace an eligible primary. Severe multistart decomposition stability
uses FWHM-canonicalized Lorentzian areas and linewidths rather than nuisance
parameters.

Structured warning and limitation values contain a small stable meaning code,
message, and reference to the relevant candidate result. They are not
confidence percentages, a scoring registry, or persistence entities.
ResolutionReliabilityAssessment currently records that fit provenance lacks a
structured scientific resolution-containment assessment; it does not parse
free text or derive a threshold from support geometry or signed_area_ratio.

### 4.5 Batch and derived values — milestone 6

M6-S1 implements `MultiQBranchResult` as one ordered set of independent per-Q
`MultiQFitOutcome` values for a fixed anchor composition. Each outcome records
its group index, `SUCCESS`, `FAILED`, `BLOCKED`, or `NOT_RUN` state, an ordinary
`FitResult` when one exists, the same-side predecessor used for seeding, and
structured blocker or failure evidence. The branch records its anchor index and
`COMPLETED` or `CANCELLED` state. A nonconverged result may be retained as failed
evidence but never becomes a continuation seed. The retained anchor is a
`SUCCESS` outcome and is not refitted.

M6-S3A represents one caller-ordered selected-candidate operation as
`SelectedAutoFitMultiQResult`. Each `AutoFitCandidateBranchResult` keeps the
selected `CandidateFitResult` anchor evidence together with its independent
`MultiQBranchResult`; candidate identity remains the typed
`StandardModelCandidate`. A cancelled operation retains its completed or partial
branch prefix and does not synthesize results for later selections.

Multi-Q execution optionally publishes immutable terminal-outcome progress.
`execute_multi_q_branch(...)` first publishes the retained successful anchor,
then every already-authoritative fitting `EXCLUDED` outcome in dataset order,
then each finalized `SUCCESS`, `FAILED`, or `BLOCKED` target in physical-Q
execution order. The callback receives the same `MultiQFitOutcome` retained by
the returned branch, exactly once per published Q slot; `NOT_RUN` is never a
progress event, and callback return values do not affect execution or
cancellation. Ordinary callback exceptions are isolated at this observer
boundary and later notifications are still attempted; `BaseException` is not
intercepted. Selected-candidate continuation wraps each branch event in a frozen
`SelectedAutoFitProgressEvent` containing its typed
`StandardModelCandidate`. Candidate event blocks preserve caller selection
order, and cancellation emits nothing for a later candidate whose branch never
starts.

The executor also accepts an optional target-start observer. It publishes one
group index after that target's cancellation check passes and immediately before
configuration, seeding, readiness, or fitting work begins. The retained anchor,
predeclared fitting exclusions, cancelled-before-start targets, and future
`NOT_RUN` groups do not produce start events. A started target can terminate as
`SUCCESS`, `FAILED`, or `BLOCKED`. This observer has the same exception-isolation
boundary as terminal progress and is exposed unchanged by Manual `Fit to All Q`.

Each production `FitResult` carries a small runtime `FitContextBinding` to the
exact immutable `PreparedResolution`, `FittingSelection`, and group index used
for that execution. This is an object association, not a persistent UUID,
content hash, or Method identity. M6-S1 requires the anchor binding to match the
active scientific context before traversal; consequently an otherwise
topology-compatible Result from another dataset, Q assignment, retained
selection, or prepared Resolution cannot become the Current Result or a seed.
AutoFit candidates and Manual Current Fits acquire the same binding through the
shared Single-Q fitting path.

The executor derives lower-Q and higher-Q visit order from the assigned
representative `QBins.q_values`; group index is not a physical-Q ordering
contract. Representative Q values must be unique for an unambiguous branch.
This derived visit order neither sorts nor mutates `QBins`, and outcomes remain
stored in original dataset/group order.

Configurations supplied to M6-S1 are already resolved for their target Q.
Only fitted values for target-free parameters are propagated as execution-time
starts; target fixed values, bounds, Free/Fixed state, fitting selection,
prepared resolution, convolution plan, and legality validation stay
target-local. Component and parameter references are matched by stable identity,
never rematched by fitted values. Manual continuation orders target working
components like the anchor through their typed identities.
`seed_group_index` is populated only after a predecessor Result has actually
been materialized into the target's seeded model. A blocker detected before
that operation records no seed group. An optimizer-unsuccessful Result remains
failed evidence and never replaces the nearest successful same-side seed.
Explicit fit exclusions and selected-result state are supported by the
subsequent workflow. An excluded group never seeds a later fit.

M6-S4 implements immutable `DerivedQENSResult` and `DerivedQENSPoint` values as
a read-only view over one existing `MultiQBranchResult` and its explicit
`QBins`. Every point retains original group order, Q and execution status.
`FAILED`, `BLOCKED`, `EXCLUDED`, `NOT_RUN`, and separately derived-excluded
points contain no derived scientific values. A noncanonical FitResult energy
unit blocks only the affected successful point rather than triggering unit
guessing or conversion.

Each `LorentzianDerivedQuantity` is keyed by stable `ComponentIdentity` and
retains fitted intrinsic FWHM, derived relaxation time, their available
statistical uncertainties, validity, and fixed/unavailable uncertainty state.
Component order follows the anchor branch identity order; it is not recomputed
from fitted linewidth.

`EISFResult` retains its source `FitResult`, Q, elastic and individual
quasielastic `ComponentAreaEstimate` values, optimizer-sharing references,
value, uncertainty state, and warnings. Full relevant covariance is propagated
after derivatives for references sharing one optimizer parameter are
aggregated. Mixed fixed/free propagation is conditional on fixed contributors.
All-fixed or missing/unusable covariance produces unavailable statistical
uncertainty, never zero. `derive_qens(branch_result, q_bins)` performs no fit,
seeding, interpolation, smoothing, ranking, component rematching, or source
mutation.

### 4.6 Application/workflow state

The GUI-independent workflow layer uses small immutable values without adding
application identity to the scientific `ReducedDataset` model:

- `WorkflowProject` owns a project-local ID, ordered `ProjectDataset` entries,
  explicit Sample-to-Resolution associations, and committed per-Sample
  `FittingSelection` values.
- `ProjectDataset` pairs a stable project-local dataset ID with the current
  immutable `ReducedDataset`. Replacing the value preserves the project-local
  identity; removal or role change invalidates affected associations.
- `ResolutionApplyPreflight` exposes whether an existing association would be
  replaced. `apply_resolution(...)` never infers an association and changes
  state only after confirmation and exact group/Q validation succeed.
- `ManualFitContext` resolves one Sample group, the committed effective
  selection, the explicitly associated Resolution, and its
  `PreparedResolution`. Failure is represented by structured workflow blockers
  that retain underlying resolution-preparation diagnostics.
- `ManualFitDraft` contains ordered group-local setups whose `ManualModelState`
  may be absent. Each active independent parameter stores a
  `ManualParameterIntent`: Current Value, optional stored user lower/upper
  limits, an explicit user-bounds-enabled flag, and Free/Fixed state. Disabled
  user bounds remain stored for later re-enabling but do not replace scientific
  constraints during materialization. The enable flag is independent of whether
  either numeric side is present: clearing one side does not disable the other,
  and dormant limits need not be mutually ordered until re-enabled. This
  application empty state does not weaken the core rule that an empty
  `SpectralModelDefinition` is invalid.
- `PendingManualInteraction` records an Add command without modifying the
  scientific model. Completion retains the existing measured-resolution-aware
  initializer's result as editable Manual intent rather than persisting a
  projected optimizer start.

Parameter edits address stable `ParameterReference` values and replace
immutable intent state. An application equality tie owns one shared Manual
intent; it materializes as the core `ParameterTieGroup` for preview/fitting.
Joining adopts the tie's shared intent. Untying one member copies the group's
current authoritative intent into that departing independent parameter while
preserving any nonempty remainder, including a singleton; only an empty group is
removed. Component removal follows the same nonempty-remainder rule.
Cloning to another Q group copies composition, Current Values, optional stored
user limits, bounds-enabled state, Free/Fixed state, and tie structure while
regenerating Lorentzian component, center-group, and tie-group identities and
remapping their parameter references. Target scientific center coverage is
rematerialized from the target `ManualFitContext`; source-Q scientific bounds
are never copied as user limits. No mutable or cross-group shared parameter
state is retained; the
frozen elastic/background singleton identities remain scientifically local to
each setup's immutable parameter values.

`ManualModelMaterialization` is transient and contains separate preview and fit
`SpectralModelDefinition` values plus per-reference materialization facts.
Preview preserves Current Value and ignores user limits while retaining
intrinsic constraints. Fit materialization intersects enabled optional user
limits with core constraints, ignores disabled user limits without deleting
them, and may adjust only the optimizer start into a usable
interior. It never writes the adjusted value back into `ManualModelState`.

These are in-memory application values, not scientific persistence entities or
a final project-file contract.

For Manual Fit to All Q, `ActiveTransferableConstraints` is a read-only view
of all transfer items. The core offers a Bounds and
a Fixed item for every parameter, including cleared states (No limit and Free),
plus one atomic Tie item per Area, Center or FWHM relationship or a Not tied item
for an untied row. For transfer and conflict preview, a one-member center
group, parameter tie or legacy center is Not tied. Unless replaced by a
transferred tie or a checked Not tied item, the target's one-member relationship
is retained with the member's resolved Bounds and Fixed state. Offset and Slope
have no Tie item, so their stored one-member relationships are retained.
A kept relationship, including a one-member relationship, may receive a
different stored identifier, for example if its identifier collides with a
transferred relationship or it is represented as `legacy-centers`, without
changing the model.
Disabled bounds count as No limit.
`MultiQConstraintTransferPolicy` validates the checked items and their
keep-existing subset against the current anchor. The existing dialog offers
only active bounds, fixed values and center ties.

The Manual `Fit to All Q` path requires an existing successful Current
single-Q `FitResult` from the active anchor context and never fits or refits the
anchor. The anchor's current `ManualModelState` supplies mandatory composition
and stable component identities. Each target's own constraints are matched by
visible slot (Elastic, one-based Lorentzian position, or Background, plus
parameter family), never by target component identity. Unchecked items keep
the target's setting or clear when absent. Checked items overwrite with the
anchor state, including cleared states. Keep-existing protects only a differing
own active bound, fixed value or tie. Targets that are Free, have No limit, or
are Not tied receive the anchor state.
The read-only `preview_fit_all_q_transfer_conflicts` reports differing non-cleared
target settings for checked overwrite items, by item and group index, ignoring
the anchor and fit-excluded targets. Numerical values and membership by slot
are compared exactly.

For Bounds, keeping the target preserves the enabled flag and both stored
limits verbatim, even when disabled. An active anchor Bounds item enables its
limits; No limit only disables the target bounds and retains its stored
numbers. Anchor dormant numbers never transfer. Missing target slots start
disabled with no stored limits. Conflict preview compares only enabled limits.

Transferred relationships take anchor membership; each shared Bounds or Fixed
state takes the resolved member setting if it agrees across members, otherwise
the anchor's shared setting. An own tie survives only if all its slots exist,
none is overridden by an anchor tie or Not tied, and its anchor-resolved members
agree within each transferred category. It adopts each agreed category, or keeps
its own category if none was transferred. Otherwise members resolve independently.
Legacy shared centers, named center groups and parameter ties obey the same
rules. A Lorentzian-only legacy shared center may be represented as the named
center group `legacy-centers` when Elastic is not tied to it; this is physically
equivalent. Shared Bounds decisions compare effective limits only. If a resulting
relationship has no effective limits and members had different stored pairs,
it keeps the first target pair with any numbers in visible slot order, without
mixing pairs. An applied No limit disables that shared pair.

Free parameters take the existing nearest-success predecessor seed and
legal-start projection. When predecessor members of a free shared slot have
unequal fitted values, Manual Fit to All Q uses the resolved target's setting:
the target's own current value for a kept relationship or the anchor
relationship's current value for a transferred relationship.
The same legal-start projection applies, and the affected outcome records one
INFO diagnostic per fallback slot. Other executor callers retain the
default ambiguity blocker. Fixed parameters use the resolved value. A target that
cannot materialize its resolved constraints is blocked with the specific reason;
settings are not weakened to make it fit.

`fit_all_q_from_current_with_adoption(...)` returns the authoritative
`MultiQBranchResult`, a new `ManualFitDraft`, and a `ResultSnapshot`. For each successful
non-anchor target, that draft retains the exact Manual topology and constraint
intent used before fit materialization, with fitted Current Values adopted by
typed optimizer-parameter references. Failed, blocked, excluded, and unrun
targets keep their prior setups, including an absent setup. This editable
working state can later diverge from the immutable retained FitResult without
rewriting that result. The existing branch-only workflow call remains available.

`ResultSnapshot` contains one immutable `UnifiedResult` for the Sample: an ordered
`QResult` for every Q, with `SUCCESS`, `FAILED`, `BLOCKED`, `EXCLUDED`, or
`NOT_RUN` status, a fitted `FitResult` only at successful Qs, and the exact Manual
working-state object at fit time only for successful Qs. Per-Q origin records
Manual Fit, Manual Fit to All Q, Single-Q AutoFit adoption, or selected AutoFit
branch adoption; an AutoFit candidate is retained where applicable. The Result
reports fitted count out of total Q count and a status breakdown. A
`MultiQBranchResult` remains an execution output and becomes this same per-Q
Result at adoption. Only Result-producing workflow execution/adoption issues
snapshots; callers cannot construct or derive one for Current or Saved. Save
never reconstructs fit-time working state from a later draft.
Non-fitted Qs contain no `FitResult`, including within their retained outcome.
Only status, failure reason/readiness diagnostics, and scalar optimizer status
and message are retained for failure display and the workspace breakdown.
Full unsuccessful optimizer output remains in the execution branch, outside
the unified snapshot. The Result also retains the stable Project/Sample
identity; changing immutable dataset objects does not create a new Sample
identity.
Selected AutoFit branches are issued by their execution with the original
evaluation-owned `CandidateFitResult` and their per-Q execution working states
(the AutoFit-constrained anchor and clean targets). Explicit branch adoption
validates that ownership and the current scientific context,
then returns a converted Manual-representation branch snapshot and adopted
draft without refitting. Failed, blocked, excluded and unrun Q setups remain
unchanged.

`FittingWorkspaceState` is per Dataset. It stores ordered saved named entries,
at most one separate untitled `ResultWorkingCopy`, and the active item (a saved
entry by identity, the untitled item, or none for raw data). Each saved entry
may retain one modified working copy on itself; a copy contains an optional
Result snapshot and separate per-Q draft parameter states. Current and the
Manual draft project the active item's working copy, or the saved Result and
stored states when that entry has no modified copy. Switching Datasets retains
each Dataset's workspace. Untitled items are never appended to saved entries.
An entry stores the whole Fitting Parameters draft baseline, including setups
at unfitted Qs. This baseline is separate from snapshot fit-time working states,
which exist only at successful Qs and remain immutable fit evidence. All items
share one stable Project/Sample identity, but historical entries may have
different Q-group counts after regrouping. Q-count alignment is enforced within
each snapshot/working copy, not across the workspace.
A successful Single-Q Manual Run or AutoFit adoption replaces only its Q in
Current; a complete Manual or selected-AutoFit Multi-Q adoption replaces all Q.
These operations, draft edits, and position swaps update only the active item's
copy; a fit without an active item creates untitled work. Failed Manual Run
leaves Current unchanged. A Q is fitted-current only while
its draft references that exact fit-time working-state object and its active
scientific inputs are equal by value. `fit_evidence_is_current(...)` compares
only that Q's ordered measured energy/intensity/uncertainty values (including
aligned NaNs), representative Q, fitting range and effective exclusion mask,
prepared-resolution content and acceptance provenance, and energy unit.
`FitResult.context_binding` immutably retains those fit-time inputs. Re-created
equal objects remain current, and changing another Q has no effect. Edited or
non-current fitted Qs need refitting and non-current evidence is omitted from
derived values. Fit-to-all-Q requires a current anchor under this same rule;
strict running-execution and AutoFit-adoption guards are separate.

Unified Lorentzian numbering is local to each Q's working-state list, not the
FitResult's FWHM-canonicalized list. `ManualModelState.lorentzian_numbers` and
`QResult.lorentzian_numbers` expose typed identity/one-based-number pairs;
`ManualModelState.lorentzian_number(identity)` resolves one component.
Add appends and remove compacts numbers at that Q only. Unified FWHM/tau series
use `DerivedUnifiedQENSResult.lorentzian_series(number)` across compositions,
including unrelated internal identities; per-Q quantities and EISF are unchanged.
Branch-only derivation keeps its separate identity-based contract.
AutoFit adoption does not pair with previous fits or relabel for cross-Q links.
Adopted branch and Manual-continuation working states follow anchor order.
`swap_current_lorentzian_positions(state, draft, group_index, first, second)`
swaps two one-based numbers at a fitted-current Q. It installs one reordered
state in both Current and draft, retains the exact FitResult evidence, and
records `NumberingMark.POSITION_SWAP` in `QResult.numbering_marks`.

Working-copy transitions are immutable and atomic:

- `load_saved_result(...)` opens the entry's retained copy, leaving any outgoing
  saved entry's modifications on that entry. It installs all cached per-Q draft
  states, including clearing absent setups. `fresh_analysis(...)` instead opens
  a new empty untitled item. Either operation refuses to discard an outgoing
  untitled item holding a Result unless `discard_untitled=True` is explicit.
  Draft-only untitled work contains no Result and does not require that consent.
- `save_current_result(...)` overwrites the active saved entry's Result and
  whole draft baseline from its working copy, then clears that modified copy.
  Repeated Save retains this baseline, including unfitted setups. Untitled work
  requires a name and follows Save As.
  `save_current_result_as(..., name)` appends a new clean active saved entry;
  its Result and draft baseline come from the active working copy. The source
  saved entry drops only its modified copy and retains its stored baseline, or
  the source untitled item is cleared. Unfitted draft parameters are saved as
  parameter setups, never written into fit evidence by either Save operation.
- `revert_saved_result(...)` discards that entry's modifications and returns
  its parameters to the entry's stored draft baseline, not snapshot fit-time
  states; if active, Current/draft return to the saved Result and baseline too.
  `append_saved_result(...)` appends executed/adopted
  Results (e.g. checked AutoFit selections) without changing the active item.
- Removal drops the entry and its copy; removing the active entry leaves no
  active item. Rename and Best preserve copies, active association, and order.
  Operations target saved entries by identity; at most one is marked Best.

Per-item `has_result`, Result-level `modified`, and `has_draft_edits` distinguish
fitted evidence from parameters edited since fitting. `unsaved_result_items`
lists the untitled item when it holds a Result and all saved entries retaining
a modified copy; `draft_edit_items` separately lists cached, unfitted parameter
edits (including draft-only work). Such edits are not saveable as fit evidence.
Active item, Best entry and saved-entry order are directly queryable. There is
no automatic outgoing cache entry and no `cached_unsaved` saved-entry type.

Load rejects only a different stable Project/Sample identity or Q-group count.
Historical entries with a different group count remain visible but cannot be
loaded into the current Sample topology. They do not block fresh analysis or
draft updates for the regrouped Sample; their own cached states are retained.
Changed Q assignment, measured inputs, selection, or Resolution do not prevent
loading: evidence remains, retained working states are installed, and affected
Qs show needs-fit and have no available derived values. The same value-based
per-Q validity rule applies to every active copy, including restored modified
work. Execution-time/adoption context guards remain strict and separate. The
Project file preserves this lifecycle state; GUI prompts, naming and
default-view preferences remain application concerns.

### 4.7 Later dynamics values — provisional

Selected temporal or spatial QENS dynamics analysis may later consume validated
FWHM(Q), relaxation-time, EISF(Q), component-Q, and uncertainty results. If a
model is promoted, its minimal typed inputs/results are specified only after
authoritative equations, real workflows, diagnostics, and statistical
conventions are approved. No current class, registry, or interface exists
merely to anticipate a model catalogue.

Automatic model inference from molecular coordinates, symmetry, or structures
is a substantially later and separate capability. It does not shape current
derived-result values.

## 5. Lightweight v1.0 reproducibility

Version 1.0 saves one self-contained Project file. Data and parameter exports
are the shareable output and do not export Methods or fit settings.

### 5.1 v1.0 data and parameter files

`ezqens.workflow.export_data` writes one file per Sample or Resolution;
`export_parameters` writes one file per Sample Result item. Both take a caller
destination and display names and return the written path. An optional data
export Result, and the required parameter export Result, must belong by identity
to the supplied Sample workspace (a saved entry or its untitled item).
An entry's working copy and its own draft states, not the currently open item,
determine status under the same per-Q rule as the GUI. A historical item whose
Q count no longer matches the Sample contributes no fitted values.

Files use UTF-8 without a BOM, tab separators, dot-decimal round-trip floats,
and `NaN` for missing values. Leading `#Key: Value` lines record the ezQENS
version, local ISO 8601 export time with offset, dataset/Resolution names and
source basenames, Result name (or Untitled), X/Y/dY units, Q units and label,
group count, available typed source metadata, and per-Q value, label, status,
reduced chi-square and warning codes. They end with a column legend.
Source filenames appear only as basenames; raw source headers are excluded.
Caller-supplied display names, group labels, units, typed source metadata,
Notes, and diagnostic messages are preserved as given. Each tab, carriage
return, newline, and other control character becomes one space. Metadata stays
in plain comment lines. A column-name line precedes the rows; in both, each
`#` also becomes one space, and TSV fields use minimal CSV quoting (embedded
double quotes are doubled inside quoted fields). The file is written via a
temporary file in the destination directory and atomically replaced after a
complete write.

Both headers include dataset import and fit-outcome warning codes where
available. Prepared-Resolution warning codes describe the Sample's applied
Resolution and are reported at every Q where that context resolves, regardless
of fit status, for exports with a Result item. Only the
parameter file adds derived-quantity qualification codes, and only for Fitted
Qs whose derived results are exported, as in Notes. Other Qs have no derived
codes; their status and Notes explain why no values were exported. A code
missing from the data file is not evidence that the qualification is absent.

- **Data file:** Each Q occupies a side-by-side column group headed by a
  one-based zero-padded index, e.g. `Q01 E (meV)`. A Resolution or a Sample
  exported without a Result item contains only measured E, I and dI. For a
  Sample without a Result item, no fitting context is resolved, even if a
  Resolution is applied. Resolution, Resolution file, Result, and per-Q
  status and reduced chi-square are NaN; per-Q warnings are limited to dataset
  import warnings. The legend states that no fit result was exported.
  A Sample with a Result item adds Used in fit (1/0 from the current committed
  retained mask, NaN without one), total Fit, any Elastic, L1 through Lmax,
  and Background columns present in at least one current fitted Q, Residual
  (model minus data), Std residual (that difference over
  the exported dI at retained points, with no floor), and measured E res, I res
  and dI res.
  Elastic is the shifted, scaled prepared-Resolution profile. Each L is a
  Lorentzian convolved with the prepared kernel. Neither includes the background,
  which is added unconvolved: Fit = Elastic + ΣL + Background. The Resolution
  columns contain unprocessed measured values on their own energy grid, not
  the normalized fitting kernel. Their rows need not share the Sample energy.
  They are NaN without a compatible applied Resolution; no interpolation is
  used. Fit curves and residuals are copied from stored fits at their exact
  retained points only for current fitted Qs. At a non-Success Q, Used in fit
  = 1 means only mask eligibility. A component column, when present, appears
  in every Q group. It contains NaN where that component is absent, at points
  outside the retained mask, and at Qs without a current fit. An absent
  component contributes zero to Fit. All columns are padded with NaN to the
  longest physical column.
- **Parameter file:** Each row contains a one-based Q index, Q (1/Angstrom),
  status, local fitted parameters and statistical errors, tau and its error
  per Lorentzian, EISF and its error, and Notes. Components use the fit-time
  per-Q numbering and the parameter labels and units from
  `manual_parameter_metadata`. Lmax is the largest Lorentzian position in the
  exported current fits. Values are emitted only for fitted-current Qs; fixed
  or unavailable errors are NaN. Tau and EISF come from
  `derive_result_in_context`. Notes retain available failure/blocked and
  staleness reasons or derived qualifications, without attempting a refit.

### 5.2 Project file v1

One `.ezqens` file contains one Project. The ZIP_DEFLATED members, in write
order, are `manifest.json`, `document.json`, and `arrays/<n>.npy`. The
manifest identifies `ezqens-project`, integer format version 1, the writing
app's version and the UTC save time. The document is an object table: typed
records and containers are referenced by index so shared objects, such as a
draft and a Result's fitted model, stay shared. NPY members deduplicate equal
array dtype, shape and bytes, and never contain pickled objects.

Open validates the manifest and checks the type of every stored record field
before construction. Save applies the same field-type checks before writing.

The file embeds the measured datasets, display names and sidebar order,
applied Resolution associations, committed fitting selections, committed
AutoMask state, Q assignments and Q Methods, working and saved Methods,
saved Results with their draft baselines and modified copies, and the active
and untitled items. Preserved source datasets are embedded as well. Source
paths record provenance and are not read on Open. Both Project names are
retained, including when display and workflow names differ.

A retained fitting session also stores whether editing was retired. Its
unchanged template draft and workspace are kept even after a role or
Group-count change; Open does not revive editing. AutoFit candidates,
previews, notices, running fits, open Mask task drafts, pending Manual
interactions, view state and app preferences are not saved.

Open assigns a fresh Project id throughout the reconstructed document and
retains Dataset ids. Workflow issuers restore issued Result records. Fit-time
inputs in `FitContextBinding` are restored without rebinding; the existing
per-Q evidence check determines status against the active context. A stale
Result still opens. The per-Q display shows Refit needed where applicable, and
the Fitting Parameters Fit row shows Refit needed when refitting is available.
A different app version alone never invalidates a Result. Unknown file formats
or versions are rejected, without migration or partial restore.

The opening app recomputes invalid and fitting masks from stored data and
selections. Before changing mask derivation, a later version must compare each
fit's stored points against the active retained points per Q, so older files
show Refit needed rather than incorrectly appearing current.

Any later change to the stored records bumps `format_version`. Later versions
keep opening v1 files; the checked-in v1 fixture is never regenerated.

## 6. Relationship summary

```text
ReducedDataset -> ordered Spectrum
ReducedDataset -> optional text import metadata + diagnostics
EdgePaddingDetectionResult -> ordered SpectrumPaddingResult
SpectrumPaddingResult -> one Spectrum by group order/identity

v1.0 fitting and export sequence:
ReducedDataset + QBins -> FittingSelection + PreparedResolution
  -> SpectralModelDefinition -> FitResult -> per-Q Result evidence
  -> derived quantities, visualization and exports
Project + workflow state -> self-contained v1 Project file

later, if explicitly approved:
DerivedQENSResult -> selected temporal/spatial dynamics analysis

substantially later:
molecular/structure input -> automatic candidate inference
```

## 7. Acceptance criteria

- `ReducedDataset` / `Spectrum` is the common downstream input boundary for
  measured data.
- Sample and resolution roles are explicit and consistent.
- Arrays and invalid masks are immutable, exact, equal-length, and nonempty.
- Invalid uncertainty is finite-and-positive only and is never repaired.
- Text-specific traceability is outside `Spectrum`.
- Shared-grid and extra-column state are derived without caching.
- Detection has no confidence or GUI workflow state.
- `AUTO` and `REVIEW` masks are exact, read-only, mutually exclusive, and
  independent of invalid masks.
- Q bins are dataset-level, count-aligned, immutable, and absent from `Spectrum`.
- Per-group fitting ranges and derived masks preserve all original arrays.
- Prepared resolution references immutable sources, applies reversible
  resolution `AUTO` exclusion by default, retains `REVIEW`, and normalizes
  independently per Q.
- Exact ordered sample/resolution Q identity is required; nearest-Q association
  and Q interpolation are absent.
- Fractional Q rebinning follows the explicit-edge, propagated-coverage,
  no-refinement contract in section 2.2.1; it performs no interpolation,
  extrapolation, nearest-Q repair, baseline shift, or silent repair.
- Future sources can produce `ReducedDataset` without a predeclared framework.

## 8. Explicit non-goals and unresolved decisions

This model does not define raw reduction, HDF/NeXus schemas, Mantid or
instrument protocols, plugin systems, generic reduction factories, or GUI
view state.

Still unresolved are detailed general DAVE grammar, explicit-list comment
syntax, any
future explicit resolution baseline or energy-recentering operation,
normalization-integral covariance propagation, analytic resolution sources,
structured resolution-containment assessment, Bragg heuristics, and any future
project format. Post-v1.0 motion equations also remain unresolved. Production
AutoFit has a fixed reviewed M5 recommendation policy; user-configurable
thresholds and automatic search above 2L are not defined. None of the
unresolved items may be resolved from private benchmark values or by adding
premature abstraction.
