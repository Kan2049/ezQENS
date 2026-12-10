# Product requirements

## 1. Purpose

ezQENS is a lightweight, scientifically rigorous desktop application for
analysis of reduced quasielastic neutron scattering (QENS) data. It is designed
for both QENS experts and non-experts. A non-expert should eventually be able to
complete a trustworthy basic analysis through a guided GUI without knowing the
Python implementation or every advanced fitting option. The Python distribution
and import package are named `ezqens`.

Design priorities are scientific correctness, reliability, simplicity,
usability, performance, and feature count, in that order. For equally correct
solutions, prefer fewer concepts, less code, fewer dependencies, lower CPU and
memory use, and easier maintenance. The application targets ordinary personal
laptops and is CPU-first; GPU or HPC resources are not assumed.

The product comprises a desktop GUI, a GUI-independent Python analysis core,
standardized fitting workflows, independent batch analysis, lightweight
reproducibility information, and exports suitable for scientific review. A
public Python API is not a v1.0 user-facing deliverable, although the core must
be callable cleanly from the start.

ezQENS creates value through scientifically safe defaults, compression of
repetitive expert workflows, and progressive analytical depth from spectra to
basic physical quantities and later approved dynamics analysis.

## 2. Scope and assumptions

Version 1.0 operates on reduced sample data and corresponding measured
resolution data. Raw detector-data reduction is assumed complete before data
reach ezQENS. Detector-level calibration, grouping, and masking therefore
remain the responsibility of upstream reduction software.

The primary public-release platforms are macOS and Windows laptops. Linux may
be supported on a best-effort basis when this adds little complexity, but must
not delay the first public release. Initial reduced-input support is centered
on DAVE- and Mantid-preprocessed workflows. Real validation should include
workflows such as PSI FOCUS and ILL IN5/IN16 without hard-coded
instrument-specific assumptions. Mantid must not be a required core dependency.

### 2.1 Product and scientific backbone

The primary experience is a GUI with progressive depth. Non-experts receive a
guided path, understandable choices, trustworthy basic outputs, and meaningful
warnings. Experienced users can progressively access ranges, masks, model
components, parameters, bounds, resolution settings, batch behavior,
diagnostics, visualization, and exports. Both use the same scientific core.

The long-term scientific workflow is:

```text
reduced QENS data
  -> preprocessing and fitting-data selection
  -> measured-resolution treatment
  -> spectral fitting
  -> basic QENS quantities
  -> later approved physical dynamics analysis
```

Spectral analysis yields integrated elastic/quasielastic intensities, FWHM,
uncertainties, convergence information, diagnostics, and residuals. Basic QENS
quantities include FWHM(Q), relaxation time, EISF(Q), component intensity versus
Q, and supported uncertainty propagation. Later dynamics analysis may fit their
Q dependence to scientifically approved temporal or spatial models. Automatic
model inference from arbitrary coordinates, symmetry, or molecular structure is
a substantially later capability and must not drive current architecture.

## 3. Required version-1.0 workflow

A user must be able to:

1. Import reduced sample data.
2. Import corresponding measured resolution data.
3. Inspect `S(Q,E)`.
4. Define Q mapping and fitting ranges.
5. Preprocess sample and resolution data.
6. Configure a spectral model.
7. Fit one selected Q spectrum.
8. Sequentially batch-fit all selected Q spectra.
9. Review quality and manually refit problematic spectra.
10. Extract FWHM linewidths.
11. Calculate relaxation times.
12. Calculate experimental EISF.
13. Inspect diagnostics, warnings, residuals, and failure states.
14. Save and reopen a Project in one self-contained `.ezqens` file. Export data
    and parameters as the shareable scientific output.
15. Inspect the export metadata and the data export's used-in-fit column.

Within the open session, each stage must preserve sufficient provenance to
explain inputs, settings, transformations, exclusions, warnings, and results.

## 4. Supported inputs

Version 1.0 must support:

* DAVE group-block ASCII output;
* Mantid SaveDaveGrp (`.grp`) files and Mantid XYE spectrum blocks;
* wide QENS tables with shared `x` and paired `yN`/`yerrN` columns;
* single-spectrum `x`/`y`/`yerr` tables;
* generic ASCII, TXT, DAT, and CSV files through explicit custom mapping;
* measured resolution from vanadium or a low-temperature sample;
* uniform outer-edge bins, explicit representative values, approved DAVE
  Q-parameter files, and later validated explicit-list/imported-metadata Q
  mappings.

HDF5 input may follow only after the ASCII path is validated.

### 4.1 Shared spectrum representation and roles

All reduced-data layouts convert to `ReducedDataset`, an ordered collection of
`Spectrum` values exposing original energy/intensity/uncertainty arrays,
invalid-data masks, source metadata, and format provenance. Each spectrum is
unambiguously a sample or measured-resolution spectrum, either through a
required role or a validated role-specific wrapper around a shared numerical
structure. Role-specific validation and processing remain separate.

Downstream analysis depends on `ReducedDataset` / `Spectrum`, not the source
file layout. A future raw-data reducer or interoperability adapter may produce
the same boundary, but no raw HDF/NeXus, instrument, Mantid, registry, factory,
or plugin framework is part of the current milestone.

A shared-grid wide table may use energy shape `(n_energy,)` and intensity and
uncertainty shapes `(n_q, n_energy)` internally, while still exposing every
spectrum independently. Group-block data may retain unequal grids and lengths.
Import never interpolates or discards values to select a storage layout.

### 4.2 Reduced-data layouts

**DAVE group-block format:** repeated markers such as `# Group N` identify
blocks containing at least `x`, `y`, and `yerr`. Preserve block/group order,
row order, arrays, source columns, and invalid-value diagnostics. Groups may
have unequal grids, row counts, and valid ranges. Recognized `ModelFit`,
`Func1`, `Func2`, and other fit-component columns are recorded as ignored
source metadata, never interpreted as measured intensity or uncertainty.

**Wide QENS table:** exactly one shared energy column and one or more complete
`yN`/`yerrN` pairs. Suffixes identify and order groups unless an explicit
mapping is supplied. Missing, duplicate, or ambiguous suffixes and inconsistent
row widths produce diagnostics. The layout does not itself define physical Q
unless explicit Q metadata are present.

**Single-spectrum table:** one energy, intensity, and uncertainty triplet
without group markers represents one spectrum. Q-dependent analysis still
requires one explicit Q value.

**Generic custom mapping:** when classification is unsafe, the product lets the
user identify energy, intensity, uncertainty, optional group identity, and
optional embedded-Q columns. No scientific column meaning is guessed when
multiple interpretations are plausible.

### 4.3 Content-based format detection

Detection precedence is:

1. explicit user-selected format;
2. explicit Mantid XYE headers;
3. the Mantid SaveDaveGrp counted-axis preamble;
4. recognized legacy or formal DAVE group blocks;
5. recognized wide-table energy plus `yN`/`yerrN` pairs;
6. recognized single-spectrum `x`/`y`/`yerr`;
7. headerless Mantid XYE blocks;
8. custom mapping.

File extensions do not determine layout. The low-level detector returns the
proposed format, concise evidence, group/column count, required and extra
columns, structural diagnostics, and plausible alternatives. It has no
confidence score or confirmation state. The later application/GUI workflow
shows an automatic proposal for review and owns confirmation. Ambiguity must
not be resolved silently.

### 4.4 Q-mapping modes

Every current mode produces dataset-level `QBins` with exactly one finite
representative value per spectrum in `Å^-1`.

**Uniform edge range:** finite lower/upper Q values are authoritative inclusive
outer edges, the existing spectrum count `N` is authoritative, and the bins
exactly cover the range:

```text
delta_Q = (upper_q_edge - lower_q_edge) / N
q_value[i] = (edge[i] + edge[i + 1]) / 2
```

Generate `N + 1` contiguous edges and `N` midpoint representatives. The outer
edges are not first/last group centers. No private range is an application
default.

**Explicit representative values:** preserve arbitrary nonlinear supplied order
and leave edges unknown. Never infer edges, sort, deduplicate, interpolate, pad,
truncate, extrapolate, or replace entries.

**DAVE Q-bin parameter file:** support the approved four numeric values only:
lower limit, upper limit, reported group count, and step. Reconstruct all
complete fixed-width bins from the limits and step without extending to the
upper limit, merging the remainder, or creating a partial final bin. Retain the
source upper limit even when it exceeds the final actual edge. A reported-count
mismatch warns but does not replace the reconstructed bins.

For every mode, Q count must equal spectrum count. Supported imported-Q
metadata may assign ordered representative Q values only when its scientific
meaning, units, and values are explicit and complete; otherwise Q remains
unassigned with diagnostics. Explicit-list syntax remains a separate workflow
concern. Resolution association and application/GUI confirmation are handled
outside the low-level Q parser.

### 4.5 Boundary-padding detection

Sample and resolution imports preserve all original values. A separate
preprocessing service primarily inspects boundary-connected repeated
`(intensity, uncertainty)` plateaus and may use matching signatures across
groups as supporting evidence. The approved versioned singleton rule may also
mark exactly one strictly negative outermost point as `AUTO` only when the point
and its immediately inward neighbor are valid and the inward intensity rise is
clear under the scientific convention. Intensity sign alone is not a general
padding rule, and no sentinel value is hard-coded.

Padding status is behavioral rather than statistical. `AUTO` produces a
point-level reversible default-on mask, `REVIEW` produces a separate review
mask that is not default-on, and `NONE` produces no mask. A boundary result
retains only its side, run length, energy bounds, status, and compact reason.
The dataset-level result records the algorithm version once.

No padding operation shifts, subtracts, or adds an intensity baseline. Original
arrays remain immutable, internal constant segments are not edge padding, and
physical negative or near-zero interior values remain valid. Auto-padding masks
and suggestions remain distinct from invalid uncertainty, manual masks, general
fit range, resolution valid range, and Bragg warnings.

## 5. Spectral analysis capabilities

Measured-resolution convolution supports an optional elastic component, zero
or more Lorentzians, and NONE/B0/B1 background; at least one scientific component
is required. Manual models may therefore be elastic-only, Lorentzian-only,
background-only, or supported combinations without representing absent elastic
as fixed zero. Stable center groups own one value/bounds/free state shared by all
referencing elastic/Lorentzian components, and multiple tied or single-member
independent groups are supported. Production AutoFit remains the elastic-
containing single-shared-center 0L/1L/2L × NONE/B0/B1 family.

After accepted-support selection and unit-area normalization, let the measured
resolution be `R_Q(E)`. Evaluate
the elastic contribution directly as:

```text
A_elastic * R_Q(E - E0)
```

This is mathematically equivalent to convolving
`A_elastic * delta(E - E0)` with the measured resolution, but production fitting
must not construct a grid-dependent numerical delta spike. Because `R_Q` has
unit integrated area, `A_elastic` is the integrated elastic area.

Each quasielastic term is:

```text
A_i * [R_Q convolved with L_i](E - E_i)
```

where `L_i` is a unit-area Lorentzian, `A_i` is its integrated area, and its
linewidth is FWHM. By default `E_i = E0` through a true shared-parameter tie;
manual expert fitting may configure an independent `E_i` with its own bounds
and fixed/free state. An independent center is neutral fitted information and
must not be classified automatically as INS or another physical mechanism.
Numerical convolution preserves integrated-area semantics within a documented
finite-grid tolerance.

The default optimizer is `scipy.optimize.least_squares`. The default residual
is `(model - data) / sigma`, making weighted least squares the default
objective. A future optional robust weighted mode may use soft-L1 or Huber
loss. Unweighted and logarithmic relative losses are not defaults.

Every mature fit result records optimized values, estimable standard errors,
raw and standardized residuals, chi-square, reduced chi-square, AIC, AICc, BIC,
fitted-point count, free-parameter count, convergence, bound hits, invalid
covariance/Jacobian warnings, and scientific-quality warnings. Their production
calculation convention is defined from weighted Gaussian residuals using
supplied absolute sigma. AIC, AICc, and BIC are candidate evidence fields, not
an automatic scientific preference rule. They may be compared only for fits
using identical points, masks/Q selection, uncertainty treatment, residual
definition, and likelihood convention; a numerical minimum does not by itself
establish the preferred scientific model.

## 6. Batch analysis and masking

Batch fitting applies one fixed anchor-defined spectral composition through
ordinary independent Single-Q fits; it is not simultaneous or global fitting.
The current Q is the anchor. Execution proceeds outward independently through
lower-Q neighbors and higher-Q neighbors. Each target uses fitted values from
the nearest successful predecessor in its own direction only as execution-time
starting values. A failed or blocked target does not seed the next fit, stop
that direction, erase completed results, or couple parameters across Q.

`Fit All Q from Current Fit` treats a Current Fit produced by Manual Run Fit and
one produced by AutoFit-candidate Apply identically. `AutoFit All Q` instead
performs fresh frozen nine-candidate discovery at the anchor only; the normal
path uses Most Recommended and never silently falls back to Best Supported. A
user may explicitly select any anchor candidate with a usable fit as a separate
comparison branch. Branches share neither fit results nor seeds.

Component identity and Lorentzian numbering follow the anchor composition through
a branch; no automatic FWHM-, area-, or combined rematching/relabeling is
performed. Model composition is mandatory across Q. Other reusable Method
categories may be transferred selectively. Ordinary free-parameter Current,
initial, or fitted values are execution state rather than reusable Method
content; a fixed value remains part of its fixed constraint. Target-local
scientific/core constraints are always recomputed and remain authoritative.
Manual Fit to All Q takes composition and identities from the anchor. It
matches target Bounds, Fixed and Chain settings by visible parameter slot.
The settings table uses a separate Unit column.
Unchecked items keep the target setting if present; checked items overwrite
it, including with No limit, Free or None. A keep-existing choice preserves
a differing active target setting. When checked settings would replace differing
active target settings, a confirmation defaults to Use anchor for each item.
Cancel returns to the transfer dialog with its selections unchanged and does not
start a fit. A tie is one relationship, not a set of independently checked members.

Per-Q execution states distinguish `SUCCESS`, `FAILED`, `BLOCKED`, `EXCLUDED`,
and `NOT_RUN`; branch execution distinguishes `COMPLETED` from `CANCELLED`.
Cancellation preserves completed results. Explicit exclusion from spectral
fitting remains distinct from failed/blocked execution and from exclusion of a
fitted Q from later derived quantities. Manual refitting of problematic Q
spectra remains supported.

The system distinguishes invalid values, fitting-energy ranges, manually
masked energy points, Q spectra excluded from spectral fitting, and fitted Q
spectra excluded from later validated derived quantities. Possible Bragg
contamination may trigger a warning but never silent deletion. Every exclusion
is recorded in the analysis state. A complete append-only persistent history is
not a v1.0 requirement.

Automatic edge-padding masks are a further distinct point-level proposal.
`AUTO` is applied by default but is reversible per original sample point;
`REVIEW` remains separate and retained unless another rule excludes it. Padding
is not background subtraction and does not modify intensity values.

Explicit per-group manual-exclusion and manual-`AUTO`-reinclusion masks are
retained independently. Effective fitting exclusion is invalid OR (`AUTO` AND
NOT manual `AUTO` re-inclusion) OR manual exclusion OR outside the inclusive
fitting range. Invalid measurements cannot be re-enabled. Manual state modifies
neither the stored automatic proposal nor original arrays.

A statistically valid uncertainty is finite and strictly greater than zero.
NaN, positive/negative infinity, zero, and negative sigma values are flagged
and excluded from weighted fitting by an automatic invalid-data mask. They are
not replaced, made absolute, estimated, inferred from other groups, or deleted
from original arrays. The fitting service fails clearly when valid, in-range,
unmasked points are insufficient for the free-parameter count; the eventual
rule must at minimum require positive statistical degrees of freedom.

## 7. Resolution processing

Milestone 3 retains the immutable imported resolution dataset and stores only
minimal preparation state referencing it. Sample and resolution Q bins must
match one-to-one in count, order, representative values, and known edges within
small fixed floating-point tolerances. No group reordering, nearest-Q matching,
Q interpolation, or silent repair is supported.

Edge-padding detection runs independently on resolution spectra. Resolution
`AUTO` padding is excluded from the kernel and normalization by default, while
remaining explicitly reversible per Q. Disabling AUTO application restores its
otherwise valid points only when they are inside the independently selected
support. A support edit alone does not disable AUTO. `REVIEW` remains accepted
by default and visible; invalid energy/intensity is never restored. Default
support uses valid measured bounds and can be replaced by an explicit per-group
resolution support during preview. It is not the sample fitting range. Sample/resolution
retained boundaries are compared diagnostically without forcing either mask.

A normal resolution Q group that passes existing structural/preparation QC uses
automatic default KEEP with unchanged support and default AUTO-padding
application. Acceptance provenance distinguishes this from explicitly reviewed
KEEP or contiguous EXCLUDE; automatic acceptance does not claim user review or
a physical origin for measured structure. Explicit AUTO override requires an
authorized user decision. A suspicious or overlapping structure may be kept
with a neutral expert-judgement warning; no automatic correction follows.
EXCLUDE accepts only a narrower contiguous support inside the original valid
support, so it can trim one or both boundaries but cannot create an internal
hole. Different groups may have independent decisions, supports, warnings, and
signed-area ratios.

The pre-normalization preview exposes original and accepted supports, accepted
raw coordinates and values, retained pre-normalization signed area and signed-
area ratio, normalization factor, warnings, authorization state, and acceptance origin. The ratio
uses signed trapezoidal areas, is not constrained to `[0, 1]`, may exceed 1,
and is not a physical containment fraction or probability. It is diagnostic
only; no threshold approves or blocks a kernel. Suspicious internal
or overlapping structure is never automatically detected, classified,
subtracted, masked, interpolated, or reconstructed. When neither retaining the
measurement nor a justified outer-support exclusion is acceptable, users must
provide a better expert-prepared measured resolution.

Each automatically or explicitly accepted Q-specific resolution is normalized
independently to unit
integrated area by trapezoidal integration over its actual measured energy
coordinates. The original grid is preserved; M3 does not interpolate sample or
resolution data. Normalization fails on fewer than two usable points,
non-increasing or duplicate accepted energy coordinates, or a nonfinite,
zero, or negative integral. An internal invalid energy/intensity point inside
the selected support is a blocking hole and is not dropped, interpolated, or
bridged by trapezoidal integration. Boundary invalid points excluded by support
do not block preparation. Sample spectra are never normalized by this operation.

M3 performs no default or automatic baseline subtraction, tail estimate,
negative-value clipping, curve shifting, peak finding, or energy recentering.
Original uncertainty is retained; derived normalized uncertainty uses the same
deterministic scale factor, without covariance propagation for the estimated
area. The measured kernel is initially fixed for fitting. Uniform internal-grid
interpolation, numerical convolution, and wrap-around protection belong to
Milestone 4.

The complete imported energy range is not presumed valid. A future explicit
baseline treatment and a future analytic Gaussian/Lorentzian/ideal resolution
source remain deferred capabilities, not M3 behavior.

Milestone 4 consumes this prepared state on a temporary canonical-meV grid. It
uses automatic S1/4 spacing, a model domain derived exactly from sample and
resolution support bounds, linear measured-resolution interpolation with zero
outside accepted support, and a representation-only unit-area correction. It
performs full FFT linear convolution with explicit physical output coordinates
and evaluates only the convolved theoretical model on the unchanged original
sample energy coordinates. The grid remains fixed for future `E0` shifts.

Narrow intrinsic Lorentzians use analytic cell-integrated probability density
with FWHM input; intrinsic linewidth is not bounded below by instrumental
resolution. Sample/resolution data are not recentered, missing tails are not
extrapolated, and no analytic-resolution fallback is introduced. Unknown or
uncanonicalized physical energy units block convolution rather than being
guessed.

## 8. Derived quantities and later dynamics analysis

Spectral outputs use FWHM linewidths. Relaxation time and experimental EISF,
where scientifically validated, follow the authoritative formulas in
`scientific_conventions.md`. Component intensity versus Q and supported
uncertainty propagation are also part of progressive basic analysis.

Scientifically approved dynamics analysis may later fit the Q dependence of
these outputs to diffusion/jump-diffusion, characteristic/residence-time,
rotational/reorientational, EISF-geometry, confined/localized-motion, or other
validated QENS models. These are post-v1.0 capabilities, not a mandatory
catalogue.
Automatic molecular structure interpretation, XYZ-driven model selection, and
the currently unresolved C2/C4/isotropic candidate workflow remain outside
v1.0.

## 9. Reproducibility, export, visualization, and GUI requirements

Version 1.0 saves one self-contained file per Project. Reopening restores the
saved analysis without locating the original input files. Data and parameter
exports remain the shareable output. Both carry a short metadata header with
software version, export time, input file names, Result name, units, and per-Q
Q value, fit status, and warnings. The data export records the fitting mask in
a used-in-fit column.
Methods and fit settings (bounds, Fixed state, ties) are not exported in v1.0.

Reusable Methods are logically independent from the concrete data on which they
execute. Model definition/topology is mandatory when a Method is applied; other
validated categories, such as user bounds, Free/Fixed state and fixed values,
parameter relationships, Resolution, Q-bin configuration, and fitting
selection/context, may be reused selectively. Ordinary free-parameter Current
or initial values are execution state and are not reusable Method content, while
a fixed value belongs to the Method because it completes the fixed constraint.
AutoFit and Manual Fit are creation/refinement paths into the same Method/Result
lifecycle rather than permanently different result types.

A Result belongs to one Dataset and holds ordered, core-owned per-Q outcomes.
The active workspace working copy is the sole editable Manual parameter state.
Each named saved entry may retain its own modified copy; separate untitled work
is never added to history automatically. Manual Run Fit replaces only its Q in
the active item; Fit to All Q replaces the full Result. Failed runs leave the
Result unchanged. Parameter-value edits retain last-fit evidence while marking
the edited Q needs-fit; structural edits dismiss its fitted overlay and Info.
Save overwrites the active saved entry and its parameter baseline; Save As
appends and activates a named entry. Neither rewrites immutable fit-time evidence.

Dataset single-click restores its last active item, including fresh/untitled
work; otherwise it opens Best, the first saved entry, or raw data, in that order.
Deleting the active saved entry uses the same default. Dataset double-click
starts fresh analysis: raw data, empty parameters, no Result. Saved-entry click
or double-click loads its editable retained copy. Switching Datasets, Projects,
tasks, or saved entries retains saved working copies without prompting. A
different Q-group count blocks loading but does not remove history. Context-menu
Rename, Best, Revert to Saved, and confirmed Delete do not implicitly load.
Cmd/Ctrl-click toggles Saved Result selection and Shift-click selects a range
from the anchor, without loading or prompting. Selection is limited to one
Dataset; selecting another Dataset's entry resets it. Right-click preserves an
existing multi-selection, or selects just the clicked row without loading.
A multi-selection offers only Delete N Results, with one confirmation stating
the entry count and how many carry unsaved modifications that will be lost.
Deletion uses entry identity, skips stale entries, and applies the default-view
rule once if the active entry was removed. Rename, Best, and Revert are
single-selection actions only.
When the Workspace tree has focus and is not editing, Delete and Backspace use
the same confirmed single/bulk Result deletion for a Saved-Result-only selection,
or the existing removal flow and confirmations for one Project, Dataset, or
Q Method. Mixed and other selections do nothing. These shortcuts do not act
from parameter fields, dialogs, or other inputs, and do not intercept tree text
editing.

Replacing/retiring untitled fitted work requires Save / Discard / Cancel; Save
requires a non-empty name before continuing. Untitled edits without a fit require
Discard / Cancel and cannot be saved as fit evidence. Dataset removal collects
unsaved Results and unfitted edits in a Save All / Discard / Cancel dialog.
Save All updates modified saved entries and names untitled fitted items
together. Cancelling naming cancels removal. Unfitted untitled setups are
listed as discarded. Dataset removal leaves the source files in place.

The File menu offers New Project, Open Project…, Open Recent,
Close Project, Save Project, Save Project As…, Import Data…, Export…, and Quit,
in that order. The Quit command reads Exit on Windows. New, Open, Close, Save,
and Save As use platform shortcuts. Close and
both Save commands act on the Project selected in Workspace. Save opens the
Save As panel for an untitled Project. A Project name stays the same when the
file is saved under a different name. The last folder and up to ten recent
Project paths are application preferences. Opening an already open path
selects its Project. Distinct paths may have the same display name. Opening a
Project selects its row without opening a dataset.

A Project row shows “Edited” when its document content differs from its last
saved or opened state. Selecting or opening a dataset, a saved Result, or an
unedited working copy does not mark the Project Edited. The indicator has an
“Unsaved changes” tooltip. The Project name retains its file-path or “Not
saved” tooltip. The window's modified indicator reflects all open Projects.
A new empty Project starts clean. Save during a fit writes the committed
document state after delivering any queued run events. A subsequent fit
completion can modify the Project again.

Close Project removes the Project from Workspace and leaves both its Project
file and source files in place. It is unavailable while that Project owns a
running fit. During Fit to All Q, Quit first asks whether to stop the run and
quit. Close Project and Quit then resolve an unapplied Mask task, followed by
any unapplied Q edits in the affected Projects. The Q prompt offers Discard
unapplied Q edits and continue or Cancel. Each modified Project then prompts
for Save, Don't Save, or Cancel. Quit prompts in
sidebar order. Cancel, including cancelling a Save As panel, leaves the app
open. Earlier successful saves still apply. Clean Projects close without a
prompt. A direct Save or Save As with unapplied Mask edits offers Save Mask
and Project, Save Project Only, or Cancel. Save Project Only keeps the Mask
task open and writes the last committed Mask.

The Edit menu offers Undo Mask Edit and Redo Mask Edit with the platform
shortcuts. They are enabled in the Mask task when its edit history allows.
Focused text fields keep their own text undo and redo.

The spectrum toolbar sits at the right of the Dataset View spectrum title,
above the plotting area. It offers Reset View, Box Zoom and Pan. Reset View
matches a double-click on the spectrum. Box Zoom is the default left-drag
tool. Pan keeps the manual view, subject to the same Lock Y and Group
navigation rules as Box Zoom. Escape cancels an active drag.

Automatic spectrum framing uses finite retained measurements and their error
bars. In Mask it also includes the excluded markers. The intensity range
includes the curves currently drawn, including previews, within measured
energy support. On Log, the lowest positive plotted value is clamped to at
least P10 of the positive measurements in view divided by 100, using the same
point set and linear interpolation, before the axis margin. Opening a view,
changing Groups, accepting a scrub on a new Group, resetting (including a
double-click), and changing Y scale reframe the view, subject to Lock Y for
Group navigation. Mask edits, entering or leaving Mask, live previews, Run Fit,
AutoFit Apply, Fit to All Q progress and completion, and component changes keep
the current view.

Opening Mask selects Boundary. Box Zoom, Pan, Rectangle, Lasso and Boundary
are mutually exclusive. Rectangle and Lasso start in Exclude and offer
Restore. Apply to All Q copies the current energy boundary to every Q.
The centred Mask toolbar also offers Run AutoMask, Disable AutoMask, Reset Q,
Reset All, Undo, Redo, Save and Close. Closing Mask selects Box Zoom.
Run Fit, Fit to All Q, and AutoFit are unavailable while the Mask task has
unsaved edits.
The toolbar widens its column gaps when space permits. It adds a fixed-width
tool hint in two lines and then in one line as more space becomes available.
Each hint form starts at the standard gaps, and the controls and hint are
centred together. Rectangle and Lasso hints reflect Exclude or Restore.

One self-contained .ezqens file stores both Project names (display and
workflow), the full workflow and measured datasets, sidebar metadata and order,
committed Masks, Q Methods, preserved Q sources, and fitting sessions with their
drafts, saved Results, and Untitled Current. A pristine Manual Fit session
created by opening the editor is kept in memory and enters the Project file
once edited. Loaded and retired sessions are saved, and retired sessions
reopen with editing still retired. Source paths record provenance.
Group selection, display scales, expansion and zoom reset on Open. Active fits,
AutoFit previews, open Mask drafts, pending Manual interactions, execution
indicators and application preferences stay outside the file.


With no dataset open the Inspector defaults to collapsed, and its toggle
remains available in the view header. An open Sample
without an applied Resolution offers Apply Resolution and the Inspector toggle.
Apply Resolution is unavailable if the Project has no Resolution. Once a
Resolution is applied, AutoFit replaces Apply Resolution. Opening the Inspector
on a fit-ready Sample opens Fitting Parameters. The Analysis menu also offers
Fitting Parameters.

Model labels in the GUI use δ for elastic, nL for Lorentzians and B0 or B1
for background, joined with plus signs.

The S(Q,E) Heatmap shows a color scale. Masked cells use a translucent gray
fill and opaque diagonal hatching, with a lighter fill in Mask. The expanded
header shows the warning count below the Group navigator. Assign Q… and Set
Units… appear in the stage controls while that information is missing.
The Q editor keeps one unapplied draft per dataset. Switching datasets
restores the selected dataset's draft or its committed Q values. Closing the
editor with unapplied changes offers Apply, Discard, or Cancel.

Measured spectra use discrete markers and available error bars. Log hides
nonpositive values at the measured energies. Linear and SymLog include signed
values. AutoFit uses the same framing rule across all displayed candidates
when computing one shared intensity range. Mask shading for runs adjacent
to a dashed boundary extends to that line. The Y limits and scale transform
stay fixed during a scrub.

Window geometry and splitter sizes are stored in application preferences. The
first layout uses 260 px for the Workspace and 420 px for the Inspector,
subject to the available space. Workspace names elide in the middle and show
the full name in a tooltip when clipped. Dataset and Result markers follow the
name. Resolution uses its icon with the readiness color and the “Resolution”
label. Result coverage and Resolution labels keep room before names elide.

The Parameter Viewer action appears once the open Sample has a fit Result and
opens or raises one owned, non-modal `Parameter Viewer — <Dataset> · <Result | Untitled>` window.
FWHM, τ and EISF are three independently checkable, visibly toggled panels,
all initially shown. All may be off (`No panel selected`). The + menu lists
active-Result fitted parameters per function (δ, per-Q Lorentzian numbers and
Background), excluding Lorentzian FWHM and already-added panels. Added parameter
toggles/panels can be removed through their context menu. Panel choices are
window-only state shared across Results, keyed by display name: an absent item
is hidden and its toggle disabled with `Not in this Result`, then restored when
available again. The grid uses one column for 1–3 visible panels, two for 4–6,
and three thereafter, in FWHM / τ / EISF / added order, with linked Q axes.
Each panel's canvas
context menu offers Linear / Log and Reset View; scales and user zoom limits
persist where valid, independently for Y and linked for Q. These are display
operations only. τ defaults to Log; other panels default to Linear. A canvas
drag box zooms linked Q and only the touched panel's Y; releasing outside ends
the gesture normally. Clicking a point does not navigate the main window.
Main-window navigation only moves the existing amber marker, including
worker-driven navigation; it neither derives again nor resets the view.
Derivation follows active item, Result, draft and scientific-context changes,
and runs only while the viewer is open (or on opening). Without a Result it
shows `No Result open`.

Values, uncertainties, statuses, numbering marks and warnings come from workflow.
All panels use a stable physical-Q display ordering, including unavailable
NaN gaps; no segment bridges an unavailable Q, and navigation retains original
group indices. Added parameter panels read values/standard errors directly by
typed ParameterReference from each Q's FitResult, with typed metadata labels
and units. Only FITTED_CURRENT Qs have values; fixed parameters remain visible
with uncertainty-unavailable markers, and shared estimates note ties per
function. No values are derived or converted in these panels.
Stored Results are never reordered. Available error bars have
caps and hollow point markers, without enlarging scientific errors. Missing
uncertainty is marked and explained with its core uncertainty status, never
synthesized. The row below the panel controls shows Flagged value and No
uncertainty when those markers are present. Series legends stay in the plots.
Position-swap markers remain explained in the plot legend. EISF/δ use elastic colors, Background uses
its scientific color and Lorentzians their shared series palette. Warning and
uncertainty-unavailable markers share a neutral color distinct from series and
the current-Q marker. `Unavailable series at Q` have subtle axis ticks and
tooltips with their reasons. Point tooltips also show values, uncertainties,
Q status and numbering provenance. Closing only closes the view.

At each Q, L1, L2, … are compact one-based positions in that Q's ordered
working state (fit-time state for Result evidence, draft state for editing).
Adding appends; removing shifts later numbers down only at that Q. A single
Lorentzian is always L1, never a lone L2. Equal numbers across Q form one
FWHM/τ series regardless of internal identities or composition; EISF remains
per Q and includes every Lorentzian. AutoFit order is adopted as-is from its
submitted working configuration, not paired with a previous fit or renumbered
by fitted linewidth. Branch targets follow the anchor's order.
For a fitted-current Q with two or more Lorentzians, each component menu offers
`Swap Position with Lk`. This invokes the workflow position swap at that Q,
without refitting or changing FitResult evidence, and modifies only the active
working copy. Other Qs retain their numbers. The GUI performs no correspondence,
derived-value calculation or cross-Result component matching.
Number labels/colors in Parameter Viewer, Fitting Parameters, Fitting Info,
spectrum curves/legends and added parameter panels consume this per-Q mapping.
There is no Result-only series-label hint or width-pairing presentation.
Swaps require a fitted-current Q; with unfitted draft edits the action is
disabled with `Fit or revert this Q's changes before swapping`. The viewer
shows the workflow's position-swap mark. Parameter-panel units come from the
Dataset's common unit set, never a per-spectrum mixed-unit presentation.

Dataset dots represent readiness, not fit coverage. Result rows show fitted Qs
out of counted Qs (core total minus core EXCLUDED count), a status breakdown,
and all/partial/none coverage using semantic colors and text. Cached modified
copies have a marker. Best is first, then save order; the active entry is
highlighted, or the Dataset for untitled/fresh analysis.

The AutoFit dialog has one primary action, disabled with nothing checked.
Exactly one checked candidate not run across Q shows `Apply`: adopt its original
anchor evidence and replace only that Q in the active working copy. With no
Result this creates untitled work; an open untitled item retains other Qs, and
an open saved entry becomes modified. Apply closes on success.

One checked candidate run across Q, or multiple checked candidates, shows `Save`.
If any checked selections have not been run across Q, prompt
`N selected candidates have not completed Fit to All Q` with `Fit to All Q`,
`Discard them and Save`, and `Cancel`. Fit runs the missing selections through
the existing in-dialog progress workflow, then saves all checked branches;
cancelled or failed execution saves nothing and leaves the dialog open with
status. Discard saves only checked branches already run across Q; if none
remain it saves nothing and reports that. Cancel changes nothing.

Save appends all selected issued branches atomically, without installing their
adopted drafts or changing the open item. Only raw state auto-opens the first
new entry. A successful Save closes the dialog and updates history immediately;
failure leaves it open with its error. Names default to candidate labels with
the first free suffix ` (1)`, ` (2)`, etc.; user names must be non-empty but need
not be unique. There is no Save As action in this dialog. Recommendation and
scientific semantics and Method Save behavior remain unchanged.

Version 1.0 uses one self-contained `.ezqens` file per Project, as specified
in [data model §5.2](data_model.md#52-project-file-v1). Migration machinery
is post-v1.0 work.

Scientific export is a first-class evolving boundary. v1.0 exports data, fit
curves and residuals, fitted parameters, and experimental derived quantities.
Dynamics models are outside v1.0.

Visualization likewise consumes prepared scientific results and may grow from
spectra/resolution/fit inspection to derived-Q and later dynamics views,
comparison controls, and publication-oriented vector output. It must never
recompute EISF, relaxation times, or other authoritative quantities.

The final GUI uses PySide6 and initially provides:

1. Import
2. Spectrum Fit
3. Batch Results
4. Export or Analysis Summary

It must be small, elegant, scientific, guided for non-experts, free of formulas
and optimizer logic, and responsive during cancellable long-running fits
executed outside the GUI thread. It calls the same scientific core used by
Python workflows; no scientific operation is duplicated in GUI code. Component
interaction hints are converted into convolution-aware initial seeds by the core.
A mouse-drag Lorentzian width is approximate observed/convolved geometry: the core
chooses a deterministic positive intrinsic-width seed by forward convolution, not
an exact or physical deconvolution. Live Manual curves and standardized residuals
come from a core preview API on the current retained measured coordinates.
Temporary draft/history state remains application-owned.

The GUI exposes complexity progressively rather than requiring literal
“beginner” and “advanced” modes. Safe defaults, clear choices, basic outputs,
and warnings come first; detailed ranges, masks, components, parameters,
bounds, resolution settings, diagnostics, visualization, and export controls
appear when needed.

The planned Import screen includes a data-format section showing the automatic
proposal, evidence, warnings, manual override, group/pair count, and a preview
of energy/intensity/uncertainty mapping. Its Q-mapping section offers
linear range, manual list, explicit-list file, DAVE Q-bin parameter file, and
supported imported metadata. It shows the resolved explicit Q list and compares
its count with sample and applicable resolution spectra. Automatically
detected formats and generated/imported mappings require confirmation.

Future resolution/convolution inspection treats differing grids, spacings,
ranges, moderate nonuniformity, and asymmetric support as supported information,
not warnings by themselves. Warning candidates include possible incomplete
resolution-peak containment, non-negligible accepted-boundary signal,
suspiciously matching sample/resolution ends, padding/support mismatch, and
common or relative elastic-line offsets. They never trigger automatic
baseline subtraction, recentering, tail reconstruction, or Q changes.

## 10. Explicit v1.0 non-goals

Version 1.0 excludes:

* raw detector-data reduction;
* detector calibration or grouping;
* detector-level bad-detector masking;
* INS analysis and fixed-window scans;
* Bayesian fitting and MCMC;
* web deployment and multi-user collaboration;
* automatic publication-quality figure editing;
* multi-temperature Arrhenius fitting;
* simultaneous global spectrum fitting;
* arbitrary user-defined Python motion models;
* automatic molecular-model interpretation;
* XYZ-driven automatic motion-model selection;
* C2/C4/isotropic candidate-motion comparison;
* general crystal or symmetry analysis;
* GPU acceleration; and
* automatic derivation of unrestricted molecular dynamics from arbitrary
  crystal structures.

## 11. Privacy and benchmark constraints

The initial private benchmark has a reduced DAVE sample, matching measured
resolution, 14 Q groups, a user-supplied range of 0.46–2.02 inverse angstrom,
extra DAVE `ModelFit` and `Func` columns to ignore. These details validate
configurable behavior; none is a default.

Files in `private_data/` are confidential. They cannot be committed, staged,
copied to tests/docs/examples/packages, printed as full arrays, redistributed,
or uploaded. Local tools may expose structural summaries only. Public tests
must use independently generated synthetic data.

## 12. Acceptance criteria

Version 1.0 is acceptable when:

* the required workflow is usable end to end on reduced data;
* all mandatory formats and Q-mapping modes have validated import paths;
* original data and every user-visible transformation remain traceable;
* spectral fits expose the required diagnostics and warnings;
* linewidth/EISF conventions are explicit in UI, tables, plots,
  reproducibility records, and exports;
* sequential batch fits remain independent per Q;
* one self-contained Project file can be saved and reopened;
* data and parameter exports preserve the metadata and used-in-fit information
  specified in §9 without exporting Methods and fit settings;
* private-data rules are enforced by design and test;
* the scientific validation plan passes on macOS Apple Silicon and supported
  Windows targets; and
* documentation makes limitations and unresolved scientific decisions visible;
  and
* an external real user, including a non-QENS expert, can complete a guided
  reduced-data analysis end to end on an ordinary macOS or Windows laptop,
  inspect results and warnings, and export the analysis.

## 13. Unresolved decisions

* Detailed accepted syntax within DAVE and generic ASCII layout families.
* Blank-line/comment policy for explicit Q-list files.
* Bragg-contamination warning heuristic.
* Exact supported uncertainty-propagation and fallback policy for derived QENS
  quantities when covariance is unavailable or incomplete.
* Final public packaging, licensing, and Windows installer technology.
* Post-v1.0 molecular/motion-model equations and parameterizations.

## 14. Risks and milestone dependencies

The largest risks are silent format misinterpretation, invalid resolution
tails, convolution artifacts, parameter non-identifiability, loss of
traceability, GUI/core coupling, non-expert misuse, and leakage of private data.
The mitigation is staged scientific validation, guided interaction, explicit
warnings, and immutable originals.

The content detector and core table importers precede Q mapping and resolution
work. Resolution-grid processing precedes convolution. Convolution precedes
validated single-spectrum fitting.
Single-spectrum validation precedes batch fitting and derived quantities.
Minimal in-memory contracts evolve through the scientific milestones. GUI
implementation starts only after the importer, resolution, convolution, and
single-spectrum path are scientifically validated. GUI, export, lightweight
reproducibility, documentation, and macOS/Windows packaging all precede the
special v1.0 public-release gate.
