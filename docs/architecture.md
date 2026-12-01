# Architecture

## 1. Scope and goals

This document defines the current architectural boundary and near-term
direction. It keeps scientific computation independent of PySide6 and permits
a future internal Python API without committing to a stable public API in
version 1.0. The application targets ordinary CPU-based macOS and Windows
laptops; Linux support is best-effort.

The package remains under `src/ezqens`, uses typed Python, avoids global
mutable state, and passes explicit immutable or validated values between
layers.

Milestones 1–6 implement only minimal typed in-memory domain objects needed for
import through derived QENS results. Version 1.0 uses export as its durable output
(§7). The final project-container format and extension are unresolved; the
former `.qensfit` proposal is not a contract.

## 2. Architectural principles

1. **Scientific core first.** Import, resolution, convolution, fitting, and
   diagnostics are validated before GUI integration.
2. **Dependency direction is inward.** GUI and reporting call application/core
   services; scientific modules never import PySide6.
3. **Data is explicit.** Units, spectrum role, Q identity, masks, parameter
   meaning, source metadata, and warnings travel with data.
4. **Originals are immutable.** Imported sample and resolution values are
   preserved; processing creates derived records.
5. **Operations are reproducible.** Services accept configurations and return
   results rather than relying on process-wide settings.
6. **Ambiguity is visible.** Invalid inputs and unresolved mappings produce
   diagnostics or require a user decision; no silent deletion or guessing.
7. **Reproducibility follows science.** Minimal immutable in-memory models
   support early validation. Version 1.0 records the small set of information
   needed to identify and review an analysis without predeclaring an archive or
   database architecture.
8. **Private data stays local.** Core code has no external-upload behavior, and
   logs summarize rather than dump numerical arrays.
9. **Design seams, not scaffolding.** Extract a general abstraction only after
   at least two real implementations need it. Future raw HDF/NeXus, instrument,
   or Mantid sources may produce the same reduced domain, but no framework for
   them exists now.

The stable scientific flow is:

```text
source-specific import or reduction
  -> ReducedDataset -> ordered Spectrum values
  -> preprocessing / Q mapping / resolution / fitting
```

Downstream science depends on `ReducedDataset` / `Spectrum`, never the original
file type. The current producer is reduced text import. Future producers are
added from real schemas without changing this boundary.

### 2.1 Core stable, edges extensible

Relatively stable core concepts are `Spectrum`, `ReducedDataset`, scientific
units and conventions, Q identity, masks/selections, resolution semantics,
spectral-model semantics, fit-result semantics, and basic derived quantities.

Frequently evolving edges are input/reduction sources, export formats,
visualization, GUI workflows, and later dynamics models. A new edge capability
should normally be localized behind an existing scientific boundary and should
not require unrelated core changes. This is an extension-seam rule, not
permission to build registries, factories, plugins, or adapter hierarchies
before concrete implementations need them.

## 3. Current and near-term package boundaries

The names below include current boundaries and explicitly marked near-term
targets; a listed boundary does not imply that every later-M6 module exists.

```text
ezqens/
  domain/              typed scientific values and validation
  io/
    importers/         reduced DAVE and generic ASCII inputs
    exporters/         tables, machine-readable output, review reports
  preprocessing/       input validation, ranges, masks, explicit transforms
  resolution/          resolution processing and sample-group association
  spectral/            component definitions and spectral evaluation
  convolution/         grid construction and linear numerical convolution
  fitting/             optimizer adapters and fit orchestration
  diagnostics/         residual statistics, information criteria, warnings
  batch/               sequential independent per-Q execution
  derived/             FWHM-to-tau and experimental EISF
  reporting/           GUI-neutral tables, plots, and export view models
  workflow/            GUI-independent project and Manual Fit use cases
  gui/                 PySide6 views/controllers/adapters, added later
```

### 3.1 Domain

`domain` owns the scientific concepts in `data_model.md`, unit-bearing fields,
validation errors, warnings, and simple identifiers where useful. It has no
dependency on files, SciPy optimizers, plotting, or GUI types.

Dataclasses are appropriate for small immutable computational values. Pydantic
or equivalent validated types are appropriate at import boundaries. During
milestones 1–6, numerical arrays may be direct NumPy values held by typed
in-memory objects; UUIDs, entity schema versions, hash-addressed registries,
and migration machinery are not mandatory. No persistence schema is
anticipated before a concrete v1.0 reproducibility workflow requires one.

`Spectrum` contains only its scientific role, ordered group identity, immutable
energy/intensity/uncertainty arrays, units, and invalid-value masks.
`ReducedDataset` holds ordered spectra plus minimal source/import traceability.
Whether spectra share an energy grid and which extra columns were ignored are
derived rather than redundantly stored. Text row/column concepts stay at the
import boundary and do not burden future non-text producers.

### 3.2 Import and export

Importers translate untrusted files into reduced domain data plus diagnostics.
They do not preprocess, fit, or infer unspecified scientific meaning. The
detector examines content and returns proposed layout, concise evidence,
counts, required/extra columns, diagnostics, and plausible alternatives. It
stores no confidence, extension hint, explicit-override flag, or GUI
confirmation state. Detection precedence is explicit user choice, DAVE group
blocks, wide `x/yN/yerrN`, single `x/y/yerr`, then custom mapping. Extensions
do not determine layout; later application workflow owns confirmation.

DAVE group blocks, wide shared-grid tables, and single-spectrum tables convert
to the common spectrum interface. The DAVE path accepts both the established
legacy group blocks and formal `#Group Number` / `#Group Value` /
`#X Value Intensity dIntensity` syntax. It losslessly retains ordered header
lines before `#Begin`, promotes a small typed source-metadata subset only when
its physical values are valid, reads authoritative energy and Y-unit metadata,
and assigns header-declared per-group Q values as representatives without
inventing bin edges. Every explicit energy-unit declaration must be recognized
and canonically consistent, and any explicit non-default caller energy unit must
agree. A DAVE Y unit applies identically to measured intensity and uncertainty.
Incomplete or inconsistent Q metadata remains diagnostic and leaves Q
unassigned. Formal trailing fit-result columns and recognized legacy DAVE
fit-result columns are recorded and excluded from measured data. Generic ASCII uses
explicit mapping when ambiguous. Import preserves order, per-group
grids/lengths, original arrays, and source layout; it never interpolates.

Q identity is dataset-level `QBins`: one ordered representative value per
spectrum plus optional explicit edges. Count-driven `uniform_q_bins()` exactly
covers its inclusive outer edges. Step-driven `fixed_width_q_bins()` instead
constructs only complete bins from a fixed lower edge through a requested upper
limit, leaving a sub-step remainder uncovered. The DAVE parser reuses this
domain primitive, retains its source upper limit and stored group count as source
metadata, and warns if that count differs from the reconstructed count. Both
edge-defined paths produce midpoint representatives; explicit values leave edges
unknown. The explicit representative-values plus uniform-step constructor
preserves the supplied representative values and proposes centered uniform edges
only for that selected assignment mode; it creates no general midpoint assumption.
Source-specific metadata and diagnostics stay in `io`, while the scientific object
contains no parser, confirmation, or GUI state.

Reduced-data import and any future raw reduction remain distinct internal
responsibilities even if a later GUI presents both under “Import Data”:

```text
reduced source -> localized importer -> ReducedDataset -> scientific core
raw source -> source-specific reduction -> ReducedDataset -> scientific core
```

Future reduction learns only the required behavior from Mantid, DAVE, facility
software, and documented algorithms; it does not reproduce their architectures.

Exporters consume result/report models; they do not recompute fits. Every
scientific export includes units, FWHM labels, exclusions, warnings, software
version, and sufficient analysis/result context for traceability.

Export and visualization are first-class evolving boundaries. v1.0 exports
measured data, fit curves and residuals, fitted parameters, and experimental
derived quantities (FWHM, relaxation time, and EISF). Post-v1.0 export may grow
to include dynamics results. Visualization consumes scientific results and
never independently recomputes EISF, relaxation time, or other formulas.

### 3.3 Preprocessing and resolution

`preprocessing` expresses analysis-level masks and transformations as pure or
side-effect-free operations returning new data plus minimal trace records.
It keeps invalid values, per-group fit ranges, `AUTO` padding,
`REVIEW` padding, explicit manual point exclusions, and manual `AUTO`
re-inclusions as separate immutable state. `FittingSelection` derives effective
exclusion as invalid OR (`AUTO` AND NOT manual `AUTO` re-inclusion) OR manual
exclusion OR outside range while preserving original arrays; `REVIEW` remains
retained unless another rule excludes it. Invalid measurements are never
re-enabled, and user edits modify neither source arrays nor the stored automatic
padding proposal. Sigma is valid only when finite and
strictly positive; every other sigma is automatically invalid-masked without
changing original arrays.

Boundary-padding detection is a separate preprocessing service, not importer
logic. It examines boundary-connected repeated intensity/uncertainty pairs per
spectrum and compares signatures across the dataset. It also recognizes the
versioned one-point case where a strictly negative outermost intensity rises
clearly to a valid inward neighbor; only that edge point becomes `AUTO`. `AUTO`
and `REVIEW`
produce distinct, mutually exclusive immutable point masks; `NONE` masks
nothing. Boundary results retain only side, run length, energy bounds, status,
and a compact reason. Internal candidates and calculations are not public
domain state. The service never shifts intensity values or treats an internal
constant segment as edge padding.

`resolution` implements the measured-resolution-only Milestone-3 boundary and
the later corrective acceptance gate. It
requires exact ordered sample/resolution Q identity, runs padding detection
independently on both datasets, compares retained boundaries diagnostically,
represents a distinct per-Q resolution support, validates accepted measured
coordinates, previews the exact raw kernel proposed for use, and derives
unit-area normalization on the original grid after internal automatic structural-QC
authorization of an untouched default KEEP or an explicitly confirmed user review.

The preview and prepared result reference the immutable source datasets and
store only original/accepted support, KEEP or contiguous-EXCLUDE decision,
acceptance origin, neutral warning and authorization state, signed-area-ratio
diagnostics, normalization metadata, Q association by order, and diagnostics.
Normalized energy/intensity/uncertainty and source-grid contribution are
derived read-only properties. Resolution `AUTO` padding is applied by default
but has an independent reversible per-group application state; changing support
alone does not disable it. `REVIEW` remains accepted by default and invalid
energy/intensity remains non-overridable. An internal invalid point inside the
selected support blocks preparation rather than creating a trapezoidal bridge.
KEEP preserves the measured support without classifying its structure.
EXCLUDE can trim boundaries only and cannot express an arbitrary internal mask.
Pending explicit review state does not expose a normalized kernel to
convolution; normal groups need no second confirmation after automatic QC
acceptance.
Sample fitting ranges do not enter this state. There is no baseline operation,
automatic feature detection/correction, interpolation, convolution,
recentring, nearest-Q association, caching, or analytic fallback in this
preparation boundary.

### 3.4 Spectral models and convolution

`spectral` defines optional elastic, Lorentzian, and background components in
terms of integrated areas and FWHM parameters. Elastic and background use stable
singleton function identities; every Manual Lorentzian owns a stable machine
identity independent of tuple position or display order. Typed parameter
references combine that function identity with AREA, CENTER, FWHM, OFFSET, or
SLOPE. Stable named legacy center groups and general same-family equality-tie
groups each own one `ParameterConfiguration` shared by every referencing member.
Reusing the same `ParameterConfiguration` Python object elsewhere has no tie
semantics: optimizer sharing is derived only from legacy `energy_shift`
structure, a declared `CenterGroup`, or an explicit `ParameterTieGroup`.
Components expose identity-keyed numerical evaluation but know nothing about
optimizers or GUI-master state.

For unit-area processed resolution `R_Q`, the elastic evaluator returns
`A_elastic * R_Q(E - E0)` directly; it never constructs a discrete numerical
delta. Each quasielastic evaluator returns
`A_i * [R_Q convolved with L_i](E - E_i)` for a unit-area Lorentzian with FWHM
linewidth. `E_i` is tied to shared `E0` when the Lorentzian has no independent
center configuration; manual expert models may supply one. Convolution
preserves integrated areas within reviewed finite-grid tolerance.

`convolution` implements the Milestone-4 CPU numerical core as a reusable
per-Q `ConvolutionPlan` plus a `ConvolvedProfile`. The plan is built from the
authoritative ordered `PreparedResolution` association, validates canonical
meV coordinates, constructs the automatic S1/4 zero-anchored model lattice,
linearly represents and unit-area-corrects the measured resolution, and
precomputes only its fixed FFT state. It exposes explicit model, resolution,
and full-convolution coordinates rather than relying on implicit centering.

The plan accepts a theoretical density already evaluated on its model grid,
performs power-of-two-padded full FFT linear convolution with one spacing
factor, and linearly evaluates a fixed convolved profile on original sample
coordinates. The analytic cell-integrated Lorentzian is the only M4 spectral
primitive because narrow-line correctness requires it. `ConvolutionPlan` does
not contain fit parameters, model composition, optimizer, backend, registry,
cache, GUI, recentering, analytic-resolution fallback, or source-specific Q
policy. Future `E0` shifts change evaluation coordinates, not the plan/grid.

### 3.5 Fitting, diagnostics, and batch execution

`fitting` represents an optional elastic component, a variable-length
Lorentzian collection, general typed same-family equality ties, explicit stable
center tie groups or legacy shared/independent centers, and NONE/B0/B1 background.
It adapts this
manual configuration to `scipy.optimize.least_squares(method="trf")`, uses the
existing fitting selection and prepared resolution, constructs weighted
standardized residuals on retained original sample coordinates, honors
fixed/free state and bounds, and returns raw optimizer facts without hiding
failure. Each equality group enters optimizer, covariance, correlation, and DOF
bookkeeping exactly once; FWHM canonicalization preserves stable Lorentzian,
parameter-reference, and tie-group identity. Fit estimates and component curves
support identity-based lookup without parsing positional result names. A
structured Manual readiness service reuses the actual fit-time validation path
and reports stable blocker codes for selection/group/data/DOF, bounds/ties,
center coverage, prepared-resolution failures, and nonfinite initial
model/raw/standardized-residual evaluation before optimizer entry. The submitted
configuration
and canonical fitted model remain separately inspectable. The scientific model
has no Lorentzian-count ceiling; production
AutoFit remains elastic-containing, single-shared-center-only, and exactly
0L/1L/2L × NONE/B0/B1.

A thin Manual bridge converts component-only peak/width interaction hints into
initial integrated-area, intrinsic-FWHM, and center seeds through the selected
measured-resolution convolution, and converts press-release background geometry
into B1 coefficient seeds. Horizontal drags and application-classified clicks seed
`b1 = 0` without fixing the slope or selecting B0. Lorentzian width initialization uses a local,
deterministic coarse-to-fine forward search; it does not require or claim a unique
inverse for asymmetric, discrete, or structured measured-resolution profiles. It
separately materializes caller-owned current values and optional user limits into
strict preview/fit parameter configurations,
and evaluates live component curves plus standardized residuals on exact retained
sample coordinates. It owns no GUI draft, history, interaction events, optimizer,
adequacy judgement, or AutoFit policy.

Fit results expose component-resolved model values, raw/standardized residuals,
chi-square, reduced chi-square, unscaled absolute-sigma covariance/error
status, Jacobian singular values/rank/condition, bound activity, residual
structure including physical-energy location/span for the longest same-sign
run, multistart outcomes, and threshold-free identifiability metrics.
AIC/AICc/BIC use one declared convention. Candidate generation and evaluation
remain separate from recommendation. AutoFit exposes a best-supported candidate
under adjacent family-envelope AICc/BIC and matched-background evidence,
independent of residual-dependent transition disposition, separately from the
stricter residual-adequacy-endorsed Most Recommended result.

`batch` invokes the validated single-spectrum service repeatedly. One branch
has one anchor-defined model composition and independent per-Q `FitResult` values.
Traversal proceeds outward from the anchor through separate lower-Q and
higher-Q directions. A successful predecessor supplies execution-time starting
values to the next target in its direction without creating parameter coupling;
failed or blocked targets do not seed later fits. Cancellation preserves
already completed results. The M6-S1 core accepts one usable anchor `FitResult`
plus already-resolved per-Q model configurations, retains the anchor without
refitting it, and delegates each target to `manual_fit_readiness()` and
`fit_single_q()`. It preserves target bounds and Free/Fixed state and adjusts a
propagated free-parameter value only as needed to form a legal target-local
starting value; target fixed values are not continuation seeds. Manual Fit to
all Q alone opts in to the resolved target's legal start for a free shared
slot whose predecessor member values disagree.
Cancellation is a caller-owned callback checked between Q fits; it does not
alter the single-Q optimizer.

AutoFit candidate discovery is outside the batch executor: fresh AutoFit All-Q
runs the fixed candidate search at the anchor only. One or more selected usable
anchor candidates may each define a separate branch; all branches reuse the
same batch executor and share neither results nor seeds. The executor does not
perform component rematching or convert independent fits into global fitting.

### 3.6 Derived quantities

`derived` owns explicit FWHM-to-relaxation-time, experimental-EISF, component-Q,
and supported uncertainty-propagation calculations. It consumes completed fit
results and retains component inputs and warnings. Later approved temporal or
spatial dynamics analysis consumes these quantities without changing spectral
fit semantics. No generic model registry or mandatory catalogue is declared.
Automatic inference from coordinates, symmetry, or molecular structure is a
substantially later extension and does not shape current modules.

### 3.7 Application and GUI

`workflow` owns the minimal immutable application state and GUI-independent use
cases needed before the first Manual Fit screen. Stable project-local dataset
identities are separate from immutable `ReducedDataset` values. A Sample has no
implicit Resolution: `apply_resolution(...)` records one explicit sample-level
association only after the existing exact Q-association rules pass. Replacement
is preflighted and confirmed before it is validated and applied, so a failed
replacement leaves the prior association unchanged. Dataset removal or a role
change invalidates affected associations rather than repairing them.
An existing committed `FittingSelection` is rebound across immutable dataset
replacement only when group order/identity, units, and every measured energy,
intensity, and uncertainty value remain exactly unchanged. Q assignment is
independent of measured-point correspondence and may change without invalidating
the selection. Any measured-array change invalidates the selection instead of
transferring old ranges, masks, padding, or AUTO re-inclusions onto new point
coordinates.

`ManualFitContext` resolves one Sample group, its committed
`FittingSelection`, its explicitly associated Resolution, and the core-prepared
measured resolution. The workflow calls the existing resolution-preparation
service and preserves its structured diagnostics; it provides no analytic or
inferred fallback. Manual drafts can be empty and editable before context is
complete, while interaction completion, preview, readiness, and fitting require
the inputs their scientific operation needs. Immutable workflow operations own
pending component interactions, parameter edits, explicit same-family equality
ties, component removal, and group-local cloning. They delegate scientific
initialization, preview, readiness, and fitting to the established core.
Persistent editable parameter state is `ManualParameterIntent`: Current Value,
optional stored user limits (including genuine `None`), an explicit user-bounds
enabled state, and Free/Fixed state. Disabled user bounds retain their stored
values but do not participate in fit materialization; scientific/core bounds
remain active. The
workflow derives parameter kind from each typed reference and materializes
separate preview and fit configurations for the active group. Optimizer-boundary
projection never mutates stored intent. Cloning copies intent and topology, then
recomputes center coverage from each target group's own prepared resolution and
selection; incompatible target constraints block the atomic proposal.

The workflow distinguishes reusable Methods from execution Results. A Method
contains mandatory model topology and selectively reusable settings; ordinary
free-parameter Current/initial values belong to execution state, while a fixed
value remains part of its fixed constraint. A Result belongs to concrete data
and fitting scope and is not rewritten when its Method changes. AutoFit and
Manual Fit are alternative creation/refinement paths into this common
Method/Result lifecycle. Re-running an edited Current Fit replaces the Current
Result unless the user explicitly saves an additional Result.

The PySide6 GUI contains presentation and interaction only. Its principal
screens are Import, Spectrum Fit, Batch Results, and Export/Analysis Summary.
Controllers submit long operations to worker
infrastructure, receive progress/result messages, and support cancellation.
They never contain formulas, residual construction, convolution, or optimizer
logic.

Interaction exposes complexity progressively. Guided workflows emphasize safe
defaults, understandable choices, warnings, and basic physical outputs;
experienced workflows progressively expose ranges, masks, components,
parameters, bounds, resolution settings, batch behavior, diagnostics,
visualization, and export controls. This does not prescribe two literal UI
modes.

The Import screen eventually presents format proposal/evidence/warnings,
manual override, group or paired-column count, and array mapping preview. It
offers linear range, manual Q list, explicit-list file, DAVE Q-bin parameter
file, and supported imported-metadata modes; shows the resolved list and count
comparison; and requires confirmation before applying detected/generated data.

## 4. Dependency rules

```text
GUI -> workflow -> core services -> domain
reporting/export -> result/domain models
batch -> single-spectrum fitting -> spectral + convolution + diagnostics
AutoFit discovery -> anchor candidate(s) -> batch branches
```

Disallowed dependencies include:

- core or domain importing `ezqens.gui` or PySide6;
- importers calling fitters;
- exporters recomputing scientific results;
- spectral components reading files or process-global settings;
- Mantid types appearing in core signatures.

If a concrete interoperability source is implemented later, it stays outside
the core and produces `ezqens` domain values. No adapter base class, registry,
factory, or plugin protocol is predeclared now.

## 5. Core callable interfaces

Interfaces should accept typed values/configurations and return a result plus
structured diagnostics. Exceptions represent programmer errors or unrecoverable
I/O; expected scientific/data problems are validation issues in results.

Conceptual use cases include:

```text
detect_reduced_data_format(source, optional_override) -> FormatDetectionResult
import_reduced_data(source, role, units) -> ReducedDataset
QBins.from_edges(edges) / QBins.from_q_values(values) -> QBins
uniform_q_bins(lower_q_edge, upper_q_edge, group_count) -> QBins
fixed_width_q_bins(lower_q_edge, upper_q_limit, step) -> QBins
QBins.from_q_values_and_uniform_step(q_values, step) -> QBins
parse_dave_q_bins(source) -> DAVEQBinsResult
dataset.assign_q_bins(q_bins) -> ReducedDataset
FittingSelection.uniform(dataset, padding, energy_bounds) -> FittingSelection
preview_measured_resolution(sample, resolution, acceptance_decisions,
                            support_overrides, auto_padding_overrides)
  -> ResolutionPreparationPreview
prepare_measured_resolution(sample, resolution, acceptance_decisions,
                            support_overrides, auto_padding_overrides)
  -> PreparedResolution
fit_single_q(prepared_resolution, fitting_selection, group_index,
             configuration) -> FitResult
execute_multi_q_branch(prepared_resolution, fitting_selection,
                       configurations_by_group, anchor_group_index,
                       anchor_fit, cancellation) -> MultiQBranchResult
derive_qens(branch_result, q_bins) -> DerivedQENSResult
export_analysis(results, reproducibility_summary, destination) -> ExportRecord
```

These signatures describe responsibilities only. Concrete names and error
types can evolve before the internal API stabilizes.

## 6. Data flow and auditability

```text
source-specific import or reduction
  -> immutable ReducedDataset + minimal source traceability
  -> dataset-level QBins + per-group FittingSelection
  -> sample fitting selection + prepared measured resolution
  -> per-Q spectral fit configurations/results
  -> derived FWHM/tau/EISF records
  -> reports/exports + lightweight reproducibility summary
```

During milestones 1–6, each arrow returns immutable typed values plus the
minimal configuration, diagnostics, and simple links required to reproduce the
current calculation in memory. It need not create a UUID-backed entity,
hash-addressed payload, migration schema, or append-only project event.
Manual refits remain separate result objects rather than mutating successful
neighbors. Complete persistent history and migration semantics are not v1.0
requirements.

## 7. Reproducibility and future project-file format

Version 1.0 has no project save or reopen. Data and parameter files are the
durable output. Their short metadata header records software version, export
time, input file names, Result name, units, and per-Q Q value, fit status and
warnings. A used-in-fit column in the data export records the fitting mask.
Methods and fit settings (bounds, Fixed state, ties) are not exported.

Any later project-file design begins from stable scientific contracts and must
choose its format and extension explicitly. The former `.qensfit` proposal is
not permanent. If a container is introduced, its data-only security, redaction,
integrity, size, path-safety, and atomic-write requirements are reviewed then;
no current domain object or dependency exists solely to anticipate it.

## 8. Reporting and logging

Structured diagnostics use codes, severity, human-readable text, entity
references, and remediation hints. Logs include identifiers and structural
summaries, not full numerical arrays or confidential content. Reports clearly
separate:

- optimizer convergence;
- statistical diagnostics;
- scientific-quality warnings; and
- user exclusions or overrides.

Diagnostics remain available through import, preprocessing, resolution,
fitting, parameter/covariance validity, derived quantities, and any later
dynamics fitting. Optimizer convergence and scientific validity are distinct
whenever the underlying evidence allows that distinction.

Plots and tables receive prepared view models with units and FWHM semantics,
preventing UI-specific reinterpretation.

## 9. Acceptance criteria

- Core tests run without importing PySide6.
- Module boundaries cover every responsibility required by version 1.0.
- No scientific operation depends on global mutable state.
- Sample and resolution spectra are semantically distinct behind one common
  numerical interface.
- Group-block and wide-table inputs preserve their original grids and expose
  independent spectra without importer interpolation.
- Original and processed data are distinct and linked by processing records.
- Single and batch fitting share one validated single-spectrum path.
- Batch results remain independent per Q and support cancellation.
- Private numerical arrays cannot appear in routine logs.
- Windows-specific concerns are isolated behind filesystem/concurrency/UI
  adapters rather than embedded in scientific calculations.

For milestones 1–6, minimal in-memory typed objects and simple traceability are
sufficient. Before the v1.0 release gate, lightweight reproducibility, export,
GUI delegation, and macOS/Windows packaging must be validated. Complete
persistence is not a v1.0 acceptance criterion.

## 10. Assumptions and explicit non-goals

The architecture assumes in-memory NumPy arrays are practical for typical
reduced v1.0 datasets during early scientific milestones; later storage
references may enable lazy loading. It assumes one local user and one active
project per application window. Neither assumption changes a scientific
convention.

This design does not specify raw-data infrastructure, cloud sync, collaboration,
plugin execution, a public stable Python API, or a final GUI visual design.

## 11. Unresolved decisions and risks

Unresolved engineering choices include later result types, any future
persistence format and limits, worker process versus
thread execution, stable report formats, and concrete raw HDF/NeXus schemas if
raw reduction is ever added.

Risks include large-memory use, cancellation that leaves partial state, Windows
path/process differences, dependency leakage into the core, GUI/core drift, and
overgrown domain objects. Address these through immutable results, bounded
workers, interface tests, real-user validation, and narrow modules.

## 12. Milestone dependencies

Domain primitives and diagnostics vocabulary precede all other core work. The
content detector and DAVE/wide/single importers precede Q mapping and
resolution association. Resolution processing and grid validation precede
convolution. Convolution precedes single-spectrum fitting.
Validated single fits precede batch and derived results. Minimal in-memory
contracts evolve through milestones 1–6. Reporting follows stable result
contracts. GUI work follows scientific validation of the
importer-through-single-fit path, and the guided GUI, export, lightweight
reproducibility, documentation, and macOS/Windows packages precede v1.0 release.
