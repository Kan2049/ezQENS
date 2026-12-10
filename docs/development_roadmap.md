# Development Roadmap

## 1. Roadmap philosophy

ezQENS is developed incrementally as a lightweight, focused, scientifically
transparent QENS analysis application for experts and non-experts. It targets
ordinary CPU-based macOS and Windows laptops; Linux is best-effort.

The roadmap follows **rolling refinement**:

* completed milestones retain a concise record of validated behavior;
* the next active milestone is specified in enough detail to implement safely;
* near-term milestones describe scientific goals and validation boundaries;
* distant capabilities remain intentionally concise and provisional.

Detailed implementation decisions belong in the milestone-specific specification
written immediately before implementation, not in the long-term roadmap.

The guiding principles are:

1. Validate scientific behavior before adding interface breadth.
2. Preserve original numerical data and make analysis decisions explicit.
3. Keep the scientific core independent of GUI and source-specific infrastructure.
4. Add abstractions only when required by real implementations.
5. Prefer a small conceptual surface over speculative extensibility.
6. Design extension seams, not extension scaffolding.
7. Future data sources should converge on the common `ReducedDataset` / `Spectrum` boundary.
8. Scientific visualization should evolve alongside the analysis core rather than being postponed until the final GUI.
9. Desktop GUI development follows validation of the scientific fitting path and consumes the same GUI-independent core.
10. For equally correct solutions, prefer fewer concepts, less code, fewer dependencies, lower resource use, and easier maintenance.
11. Keep reusable fitting **Methods** logically independent from the data on which they are executed.
12. Keep historical **Results** distinct from editable Methods: changing a Method must not silently rewrite an already produced Result.
13. Treat AutoFit and Manual Fit as different ways of creating or refining reusable Methods, not as permanently different classes of scientific result.
14. Define scientific Models broadly enough to support both current free spectral fitting and later validated multi-Q/global motion models without moving scientific equations into the GUI.

When a milestone is completed, it is scientifically validated and frozen before
development proceeds. The roadmap is then reviewed and may be adjusted according
to newly discovered research needs.

### 1.1 High-level progression

The detailed milestone numbers retain their historical meaning. At product
level, work progresses through four overlapping phases:

1. **Phase I — Scientific foundation:** import, scientific data model, Q
   assignment, selection/masking, resolution, convolution, single-Q fitting,
   independent batch fitting, and basic derived quantities. The scientific core
   becomes trustworthy.
2. **Phase II — Complete QENS analysis:** validated FWHM, relaxation time, EISF,
   component-Q outputs, selected temporal/spatial dynamics models, diagnostics,
   visualization, and scientific output. Dynamics models are post-v1.0 work;
   no large catalogue is implied.
3. **Phase III — ezQENS application and v1.0 readiness:** progressively guided
   and advanced GUI workflows, reusable Methods, in-memory Results, usability,
   export, lightweight reproducibility, documentation, and macOS/Windows
   packaging. This culminates in the special v1.0 public-release gate.
4. **Phase IV — Expansion:** additional formats/instruments, richer output,
   additional dynamics, raw reduction, temperature workflows, molecular
   structure input, reusable/global fitting workflows, and advanced automation.
   These do not burden earlier architecture without a concrete requirement.

---

## 2. Milestone 0 — Scientific and architectural baseline ✅

Established the initial:

* product requirements;
* scientific conventions;
* architecture principles;
* validation strategy;
* privacy rules;
* Python package and development tooling.

Scientific conventions that remain unresolved stay explicitly unresolved rather
than being guessed or encoded.

---

## 3. Milestone 1 — Reduced-data core ✅

Completed and validated:

* immutable reduced `Spectrum` representation;
* source-independent `ReducedDataset` scientific boundary;
* explicit sample/resolution roles;
* DAVE group-block import;
* wide `x/yN/yerrN` import;
* single `x/y/yerr` import;
* content-based format detection;
* invalid-value classification without modifying originals;
* privacy-safe structural summaries;
* boundary-padding detection with `AUTO`, `REVIEW`, and `NONE`;
* reversible point masks.

### Milestone 1.2 — Core simplification ✅

The initial implementation was simplified before further feature growth.

The simplification:

* removed duplicated and derivable state;
* narrowed the public API;
* removed premature confidence and confirmation machinery;
* simplified boundary-padding heuristics;
* replaced confidence terminology with behavioral `AUTO`, `REVIEW`, and `NONE` states;
* removed unsupported sigma-transition, intensity-sign, relative-run, and regular-run heuristics;
* reduced runtime dependencies to those required by current production functionality;
* preserved validated automatic padding masks on available private benchmark data;
* retained a clean `ReducedDataset` / `Spectrum` boundary for future data sources and reduction workflows.

Milestone 1 forms the stable reduced-data baseline for later analysis.

---

## 4. Milestone 2 — Q-bin assignment and fitting-data selection ✅

Completed and validated:

* immutable dataset-level `QBins` with optional explicit edges;
* midpoint representative Q values for edge-created bins;
* explicit ordered representative Q values without inferred edges;
* uniform bins from inclusive outer edges and authoritative group count;
* the approved four-value DAVE Q-bin parameter parser;
* independent inclusive fitting-energy ranges for every spectrum;
* derived invalid/`AUTO`/outside-range fitting-point exclusion;
* reusable Q-bin and individual-spectrum inspection plots.

The conceptual workflow is:

```text
ReducedDataset + QBins
    ↓
per-group FittingRange values
    ↓
derived FittingSelection masks
    ↓
scientific inspection
```

### 4.1 Q assignment

Q identity is stored once on `ReducedDataset`, never duplicated on each
`Spectrum`. Edge-defined bins are preferred: `N` spectra require `N + 1`
finite strictly increasing edges, and Milestone-2 representative values are
the adjacent-edge midpoints. Explicit Q values preserve arbitrary nonlinear
order and leave edges unknown.

Count-driven uniform construction treats lower/upper inputs as inclusive outer
edges and derives
`delta_Q = (upper_q_edge - lower_q_edge) / group_count`, exactly covering the
range. The DAVE four-value parser intentionally differs: it reconstructs
complete fixed-width bins from lower limit, upper limit, and step, retains the
stored group count for a warning-producing consistency check, and permits an
unused remainder below the source upper limit.

Never silently:

* sort;
* deduplicate;
* truncate;
* pad;
* extrapolate;
* interpolate;
* combine;
* or otherwise repair a Q-count mismatch.

Q assignment remains logically separable from `Spectrum`, allowing future
reduction workflows to produce the same `ReducedDataset + QBins` boundary.

### 4.2 Point-level fitting selection

Each group has an independent inclusive fitting-energy range. One range may be
used as the initial value for all groups and then overridden group by group.
The effective exclusion is derived from invalid values, `AUTO` padding, and
outside-range points. `REVIEW` remains visible but is not automatically
excluded. Each reason remains separately inspectable.

Original numerical arrays remain unchanged.

### 4.3 Deferred masking

Manual single-point masking, whole-Q spectral exclusion, and automatic
Bragg/diffraction detection are deferred until a concrete fitting or batch
workflow requires them.

### 4.4 Q rebinning

Generic Q rebinning was deferred during Milestone 2. A later validated workflow
supports constrained Q rebinning of reduced data with explicit current source
and target Q-bin edges and propagated per-point fractional coverage. It
requires compatible contributing energy coordinates, keeps targets within
current source coverage, and does not refine contributing source bins. It does
not interpolate, extrapolate, repair Q by nearest neighbor, or silently
reconstruct missing coverage.

The core workflow remains validated and tested. The v1.0 desktop GUI does not
expose Q rebinning; it returns in v1.1 with the Resolution energy cut.

Other Q transformations of final reduced `S(Q,E)` spectra may require
information that is no longer available, such as:

* original detector contributions;
* Q-bin boundaries;
* detector coverage;
* normalization weights;
* geometry or event information.

Future intermediate or raw-data workflows may provide additional information
for scientifically distinct Q transformations.

The existing constrained transformation follows:

```text
reduced data with Q edges and fractional coverage
        ↓
constrained Q rebinning
        ↓
ReducedDataset + Q assignment
        ↓
existing analysis core
```

Detector-weight, geometry, registry, and instrument abstractions remain outside
the validated reduced-data operation.

### 4.5 Scientific visualization

Milestone 2 begins the reusable scientific visualization layer.

Initial visualization supports Q edges/intervals/representatives and individual
spectra with uncertainties, fitting range, invalid points, `AUTO`/`REVIEW`
padding, outside-range points, and retained points.

Visualization must remain usable from Python/Jupyter and must not depend on a
desktop GUI.

### Validation

Validate:

* exact Q/spectrum count matching;
* Q-order preservation;
* finite-Q requirements;
* uniform edge generation and midpoint representatives;
* independent mask sources;
* effective fitting-point selection;
* immutable original arrays;
* compatibility with manually constructed/source-independent `ReducedDataset` values;
* visualization consistency with the underlying analysis state.

---

## 5. Milestone 3 — Measured-resolution preparation (completed)

### Goal

Prepare measured resolution data for later numerical convolution while
preserving and referencing the immutable original measurement.

The completed implementation covers:

* exact ordered sample/resolution Q association, including known-edge checks;
* independent sample and resolution edge-padding detection;
* warning-only comparison of AUTO-retained energy boundaries;
* default resolution support derived from valid measured bounds;
* explicit immutable per-group support overrides distinct from sample ranges;
* default-on, reversible per-group `AUTO` application independent of support;
* default retention of `REVIEW` and non-overridable invalid energy/intensity;
* strict accepted-grid validation without interpolation or reordering;
* blocking diagnostics for internal invalid energy/intensity holes, with no
  deletion or trapezoidal bridging;
* independent per-Q unit-area trapezoidal normalization on actual coordinates;
* derived read-only normalized intensity and scaled uncertainty;
* explicit failure for unusable grids and nonfinite/nonpositive area; and
* minimal Python/Jupyter inspection of support, masks, Q association,
  normalization, retained-boundary comparison, and unchanged energy alignment.

The prepared value references source datasets/spectra and stores only support,
normalization, association, and diagnostic state. Normalized arrays are derived,
not persisted as duplicate scientific state. Sample spectra are not normalized.

M3 does not perform baseline subtraction, energy recentering, interpolation,
convolution, fitting, GUI work, or analytic-resolution fallback. Uniform-grid
construction and interpolation remain Milestone 4 responsibilities. A future
explicit baseline operation and analytic Gaussian/Lorentzian/ideal resolution
source remain deferred. Do not build speculative instrument or resolution-source
frameworks.

### Scientific visualization

Add resolution-specific inspection including:

* original measured resolution;
* accepted support and invalid/`AUTO`/`REVIEW` states;
* normalized resolution;
* exact sample-resolution Q association and retained-boundary comparison; and
* unchanged `E = 0` alignment inspection.

These plots form part of scientific validation and must remain accessible
outside the GUI.

---

## 6. Milestone 4 — Resolution convolution ✅

### Goal

Provide a validated GUI-independent numerical convolution core suitable for
QENS fitting.

The convolution path must support:

* the authoritative M3 prepared measured resolution and exact Q association;
* canonical-meV coordinate validation with unknown units blocking;
* automatic S1/4 spacing from sample/resolution median adjacent spacings;
* the mathematically required model domain from sample and resolution bounds;
* a fixed zero-anchored intrinsic-model lattice independent of future `E0`;
* linear temporary-grid resolution interpolation, zero outside accepted
  support, and representation-only unit-area correction;
* a cell-integrated unit-area Lorentzian primitive safe below one grid cell;
* explicit-coordinate full FFT linear convolution with one spacing factor and
  padding of at least `N_model + N_resolution - 1`;
* linear evaluation of only the convolved theory on original sample energies;
* scale-aware, narrow-line, asymmetric-support, shift-phase, unit, and direct
  reference validation; and
* privacy-safe real-data runtime/memory and visual owner validation.

The original sample data are never interpolated merely for residual evaluation.

The elastic component follows the approved measured-resolution convention
rather than using an artificial grid-dependent numerical delta spike.

Asymmetric support is supported and is not inherently a warning. Possible
incomplete resolution-peak containment is retained as a future warning
candidate without threshold, baseline, tail, recentering, or Q-repair logic in
M4. Production implementation, automated and private owner validation, and the
required code and scientific reviews are complete; Milestone 4 is frozen.

### Scientific visualization

Add numerical diagnostics capable of comparing:

* measured resolution;
* theoretical unconvolved model;
* convolved model;
* model evaluated on the original sample grid.

Visualization should help detect grid, normalization, centering, or
convolution-boundary problems.

---

## 7. Milestone 5 — Single-Q free fitting ✅ (completed and frozen)

### Goal

Fit one selected QENS spectrum reliably using the validated measured-resolution
and convolution path.

The frozen Single-Q core provides manual arbitrary-N Lorentzian fitting,
measured-resolution convolution, absolute-sigma weighted diagnostics and
covariance, and standard 0L/1L/2L × NONE/B0/B1 AutoFit candidate evaluation.
AutoFit keeps best-supported evidence distinct from its stricter Most
Recommended result and preserves residual, identifiability, and model-selection
evidence for inspection.

Measured-resolution preparation applies structural QC per Q. An untouched
normal group can receive default `AUTOMATIC_QC` KEEP authorization; explicit
changes require `USER_REVIEW`. The accepted support, signed-area ratio, and
normalization remain inspectable without automatic feature classification or
correction.

The validated manual workflow supports editable parameters, bounds, fixed/free
state, center relationships, readiness, fit execution, and result inspection.
AutoFit remains limited to the nine standard candidates; arbitrary-N fitting
is a separate manual continuation. Minimum AICc/BIC alone does not select a
scientific recommendation.

Structured resolution-containment assessment and reference-Q policy remain
unresolved. AutoFit records the current assessment limitation without applying
an unsupported geometric or signed-area threshold.

### Scientific visualization

Provide reusable plots for:

* measured spectrum;
* total fitted model;
* individual model components where useful;
* measured resolution;
* residuals;
* fitted range and excluded points;
* parameter/result summary.

This milestone establishes the first complete scientific workflow:

```text
load reduced data
    ↓
assign Q
    ↓
select fitting data
    ↓
prepare resolution
    ↓
resolution convolution
    ↓
single-Q free fit
    ↓
inspect result
```

---

## 8. Desktop GUI and reusable analysis workflow

Desktop GUI and workflow development is active. Existing GUI slices already
consume the validated Single-Q and Multi-Q scientific core.

The GUI must remain a thin interface over the validated scientific core.

Current GUI slices focus on the validated scientific workflow.

Implemented and planned interaction areas include:

* sample and resolution loading;
* spectrum/Q overview;
* fitting-range and mask inspection;
* whole-Q inclusion/exclusion;
* resolution inspection;
* single-Q model configuration;
* parameter editing;
* fit execution;
* fitted-curve and residual visualization;
* reusable fitting Methods;
* data-associated Results; and
* later reusable Q-bin configurations.

Scientific formulas, numerical convolution, masking rules, fitting logic, model
relationships, and data transformations must remain outside GUI controllers.

Core analysis must continue to function without the desktop GUI.

### 8.1 Workspace information architecture

The long-term desktop workspace should distinguish the following concepts:

```text
Project

Data
├─ Sample 1
│  └─ Results
├─ Sample 2
│  └─ Results
└─ Resolution data

Q Bins
├─ Q-bin configuration 1
└─ Q-bin configuration 2

Methods
├─ Method 1
├─ Method 2
└─ Method 3
```

`Results` belong under the data to which the analysis was applied.

`Methods` are independent reusable fitting recipes and are not children of a
specific Sample or Group.

`Q Bins` should be represented as a reusable workspace concept distinct from
Methods and Data. A Method may nevertheless record or reference a Q-bin
configuration when that forms part of the intended fitting recipe.

The initial implementation may remain narrower than this final hierarchy, but
new GUI state should not unnecessarily prevent this direction.

### 8.2 Method and Result separation

A **Method** describes how an analysis is intended to be performed.

A **Result** records what happened when a Method was executed on concrete data.

Conceptually:

```text
Method
   +
Data / fitting target
   ↓
Run
   ↓
Result
```

A Method is editable and reusable. It may be applied repeatedly to different
Groups of the same data or to scientifically related datasets such as a
temperature series.

A Result is associated with the concrete data and fitting scope on which it was
produced. Changing the reusable Method later must not silently change an
existing historical Result. Re-running an edited or reused Method produces a
new Result rather than rewriting the scientific meaning of an older Result.

Current workflow state distinguishes editable Methods, Current Results, and
saved in-memory Result snapshots. The v1 Project file preserves this workflow
state; GUI save/open wiring is a separate step.

### 8.3 Method contents and application semantics

A Method should be capable of storing a complete reusable fitting recipe,
including as applicable:

* Model definition;
* bounds;
* fixed/free states, including the fixed value when a parameter is fixed;
* parameter relationships or ties;
* Resolution choice/configuration;
* Q-bin choice/configuration;
* fitting selection/range/mask context; and
* other model-specific configuration required by a concrete validated model.

Ordinary free-parameter Current or initial values are execution state and are
not persisted as part of a reusable Method. They may exist in a Working
Analysis for a specific fit execution or be generated by the scientific
workflow when required. A fixed parameter value is part of the Method because
the fixed constraint is incomplete without that value.

Saving information in a Method does **not** imply that all of that information
must be copied whenever the Method is applied elsewhere.

The **Model definition is the mandatory part of applying a Method**. Other
stored configuration may be selectively reused.

Typical optional application categories may include:

* bounds;
* fixed/free state and fixed parameter values;
* parameter relationships;
* Resolution;
* Q-bin configuration; and
* fitting selection.

Generic Method application offers typed optional transfer categories. Any S5
Fit-to-all-Q checkbox preference belongs to the GUI, not the scientific core.

A Method may remember user-preferred application defaults. These preferences
are usage metadata rather than part of the scientific Model definition.

At minimum, application behavior should be able to distinguish two common
contexts:

1. applying a Method to another Group within the same dataset; and
2. applying a Method to another scientifically related dataset.

The useful defaults may differ between these contexts. User choices should be
able to override defaults rather than being encoded as universal scientific
rules.

A later version may allow Methods to be created and edited without any data
being loaded. This is a desired consequence of Method independence, but it does
not require a speculative framework in the current GUI slice.

### 8.4 AutoFit and Manual Fit as Method creation paths

AutoFit and Manual Fit should not create permanently different kinds of saved
Method or Result.

Conceptually:

```text
                  Blank fitting target
                         │
             ┌───────────┴───────────┐
             │                       │
          AutoFit                Manual Fit
             │                       │
   discover/compare models       user builds model
             │                       │
       candidate Methods          working Method
             │                       │
             └───────────┬───────────┘
                         ↓
                      Method
                         │
                       Run
                         ↓
                      Result
```

For the first free-spectral AutoFit workflow, AutoFit starts without a
user-specified spectral Model and uses the validated scientific core to
evaluate candidate model families. The GUI may present multiple candidates and
allow the user to save one or more of them.

Each saved AutoFit candidate becomes an ordinary editable Method. Once saved,
it has the same capabilities as a Method created manually: parameters, bounds,
fixed/free state, relationships, fitting context, and other applicable
configuration may be edited and the Method may be run again.

AutoFit origin may be retained as provenance, but it must not limit later
editing or result handling.

A candidate that is fitted against the current data may therefore yield both:

* a reusable Method; and
* a Result associated with the current Data/Group.

AutoFit is therefore best understood as a mechanism for **discovering and
comparing Method candidates**, not as a permanently separate result type.

### 8.5 Model abstraction and future fitting scope

The current free spectral model:

```text
elastic + N Lorentzian components + optional background
```

is one Model family, not the permanent definition of a Model.

The scientific Model concept must remain open to later concrete, validated
models with different fitting scopes, for example:

* single-Q free spectral fitting;
* multi-Q/global motion models;
* jump-diffusion models;
* three-site jump or related discrete-motion models;
* Chudley-Elliott-type models;
* rotational or reorientational models;
* confined/localized-motion models; and
* later multi-dataset global models where scientifically justified.

A future Model may therefore act on one Group, multiple Q Groups, or eventually
multiple related datasets.

The scientific core, not the GUI, must own:

* model equations;
* parameter meanings and identities;
* model-specific parameter relationships;
* required scientific inputs;
* valid fitting scope;
* evaluation;
* diagnostics; and
* fit/readiness rules.

The GUI should consume public model metadata and workflow capabilities rather
than contain model-specific scientific equations.

The architecture should preserve an extension seam for additional concrete
Model families. It should **not** prematurely introduce a generic plugin system,
large model registry, or abstract framework before a second concrete model
family requires that abstraction.

---

## 9. Milestone 6 — Multi-Q free fitting and derived QENS quantities ✅ (completed and frozen)

### Goal

Apply the validated single-Q free fit independently across Q.

The frozen milestone provides:

* anchor-outward independent Single-Q fits in physical-Q order, with separate
  lower/higher nearest-success seed chains and explicit per-Q outcomes;
* reusable Method application and a unified per-Q Result with in-memory Current,
  Saved, and working-copy state;
* continuation of caller-selected AutoFit candidates as independent Q branches;
* FWHM and relaxation time as per-Lorentzian series linked across Q by per-Q
  position;
* EISF as one value per Q, computed from the fitted elastic area and all
  fitted Lorentzian areas, with uncertainty availability and failed/excluded
  states retained for derived quantities;
* validated position swaps that change Lorentzian series membership without
  refitting;
* GUI comparison of selected AutoFit branches and derived QENS outputs;
* Manual Fit to All Q from a retained successful Current Single-Q anchor,
  selectively transferring Bounds, Fixed state, and center-Tie topology without
  silently refitting that anchor;
* terminal per-Q progress and target-start observation seams for Multi-Q runs;
* constrained Q-grid assignment and validated, tested fractional-coverage
  Q rebinning in the core. The v1.0 desktop GUI does not expose Q rebinning;
  it returns in v1.1 with the Resolution energy cut.

Batch fitting in this milestone remains a sequence of **independent free fits**
rather than an implicit global fit.

This does not define the long-term Model architecture as independent-only.
Later scientifically validated motion Models may perform genuine multi-Q/global
fitting through their own core-owned model relationships. Such global fitting
is a separate later capability and must not be simulated by GUI-side parameter
ties or by silently changing the semantics of Milestone-6 batch fitting.

Version 1.0 saves and reopens the in-memory workflow state in one self-contained
`.ezqens` Project document.

### Scientific visualization

Validated GUI views include Q-by-Q fit and residual inspection, fit status,
AutoFit branch comparison, and the Parameter Viewer for fitted parameters and
derived FWHM(Q), relaxation time, and EISF(Q).

The desktop GUI provides the v1.0 interactive workflow, backed by the same
scientific core used from Python/Jupyter.

---

## 10. Special Milestone — ezQENS v1.0 First Public Release

This release gate follows validation of the reduced-data scientific core. It
passes only when an external real user, including a non-QENS expert, can use a
guided workflow to complete a reduced-data analysis end to end on an ordinary
macOS or Windows laptop, inspect warnings and results, and export the analysis.

Required release capabilities are:

* a guided, responsive desktop GUI that delegates all science to the same
  GUI-independent Python core;
* minimal Project save/open, using one self-contained file per Project;
* data and parameter export as the shareable output. Files carry a short
  metadata header with software version, export
  time, input file names, Result name, units, and per-Q Q value, fit status,
  and warnings. The data export records the fitting mask in a used-in-fit
  column. Methods and fit settings (bounds, Fixed state, ties) are not exported;
* clear user and scientific documentation;
* validated macOS and Windows packages; and
* real-workflow validation centered on DAVE- and Mantid-preprocessed data,
  including representative PSI FOCUS and ILL IN5/IN16 workflows where
  available, without instrument-specific core assumptions.

The v1.0 scope includes reduced-data import and metadata/Q assignment, explicit
Resolution application, masking, Single-Q and Multi-Q fitting, Result
inspection and derived quantities, shareable exports, and self-contained
Project save/open. Raw-data reduction, automatic molecular interpretation,
dynamics-model fitting, Resolution energy cuts, and the Q-rebin GUI are
outside v1.0. The constrained Q-rebin core remains in place and tested.

---

## 11. Later scientific capabilities — provisional

The following directions are expected but intentionally not fully specified.

Their order after the first public release depends on scientific need and
explicit owner decisions.

### Selected QENS dynamics analysis

Potential scientifically approved temporal or spatial analyses include:

* diffusion and jump-diffusion models;
* discrete-site jump models where scientifically appropriate;
* characteristic or residence times;
* rotational or reorientational dynamics;
* EISF geometry models;
* confined or localized motion; and
* other concrete QENS dynamics models justified by real workflows.

Some of these Models may require genuine global fitting across multiple Q
Groups rather than independent per-Q spectral fitting.

Each model is added locally only after its:

* equations;
* parameters;
* fitting scope;
* required inputs;
* references;
* diagnostics; and
* validation cases

are scientifically approved.

When a second concrete Model family makes a shared abstraction necessary, the
core should provide the smallest common public Model interface required by the
real implementations. The interface should allow a Model to describe its
identity, fitting scope, parameter schema, requirements, evaluation, and
diagnostics without placing scientific logic in GUI code.

Do not create a speculative generic model registry, mandatory model catalogue,
plugin framework, or global-fitting framework before concrete validated models
require them.

### Automatic molecular or structure-driven analysis

Potential capabilities include:

* XYZ molecular structure input;
* hydrogen-coordinate handling;
* scientifically approved rotational/reorientational models;
* fitting theoretical EISF models against experimental EISF;
* comparison of candidate motion models.

Automatic generation or inference of candidates from coordinates, symmetry, or
molecular structure is a substantially later capability. Candidate models such
as C2, C4, isotropic reorientation, or later alternatives are implemented only
after their equations, parameter meanings, and reference cases are
scientifically reviewed.

### Additional QENS analysis tools

Possible future additions may include:

* temperature-dependent analysis;
* Arrhenius analysis;
* additional linewidth/diffusion models;
* additional EISF or dynamics models;
* scientifically justified auxiliary QENS analysis.

Reusable Methods should support workflows across scientifically related data,
such as temperature series, without assuming that every saved Method setting
must automatically be transferred to every target dataset.

These capabilities are added only when concrete research use cases require
them.

---

## 12. Post-v1.0 data-source and reduction capabilities — provisional

ezQENS may later expand upstream from reduced-data analysis toward raw-data
workflows. Raw reduction is not required for v1.0.

Possible future sources include:

* HDF5-based facility data;
* NeXus;
* Mantid workspaces;
* intermediate reduced detector spectra;
* instrument-specific raw or partially reduced formats.

The architectural target is:

```text
raw/source-specific data
        ↓
source-specific reader / reduction
        ↓
optional detector grouping / Q rebinning
        ↓
ReducedDataset
        ↓
existing QENS analysis core
```

Raw HDF/HDF5 is not treated as one universal scientific format.

Future support should be based on concrete documented schemas and instrument
workflows rather than a speculative generic HDF importer.

No raw-data adapter framework, instrument registry, plugin system, universal
reduction abstraction, or Mantid abstraction is implemented before a real
supported source requires it.

The existing reduced-data workflow must remain usable independently of future
raw-data capabilities.

---

## 13. Post-v1.0 application capabilities — provisional

Planned for v1.1:

* First slice: FWHM weighted average.
* Restore the Q-rebin GUI and add one energy cut per Resolution, shared by
  its Samples. Resuming cut work requires per-Q starting bounds when the
  uncut kernel fails QC.
* Add a core seam for mask and fitting-selection diagnostics. Decide whether
  one unusable group should block fitting for the whole Sample.
* Review AutoFit identifiability when 2L areas are strongly correlated but
  FWHM and EISF are well determined. Consider an explicit option to share
  FWHM across Q, separate from the independent per-Q v1.0 fits.
* Carry forward the pre-release audit leftovers: Q-bin read-error wording,
  derived arithmetic without squared intermediates, releasing the Resolution
  cache on Project close, MINOR-3/4, and the code NOTEs.

Possible later product work includes:

* richer scientific plotting;
* publication-oriented export;
* independent Method creation/editing without loaded data;
* reusable Method libraries;
* richer Method-application workflows across Groups and related datasets;
* expanded desktop workflows;
* additional platform packaging.

These capabilities consume the validated scientific core rather than redefine
scientific behavior.

The v1 Project file is specified in [data model §5.2](data_model.md#52-project-file-v1).
Migration and broader persistence work are considered with later format versions.

They are not current scientific-core requirements.

---

## 14. Cross-cutting requirements

At every active milestone:

* preserve original imported or reduced numerical values;
* make scientific transformations explicit;
* keep invalid data distinct from analysis exclusions;
* avoid silent repair or unsupported inference;
* maintain explicit units and scientific conventions;
* keep Method configuration distinct from execution Results;
* ensure historical Results retain enough execution context for scientific interpretation;
* keep scientific Model equations and relationships out of GUI code;
* use synthetic tests for public validation;
* keep private experimental data out of committed tests and logs;
* run pytest, Ruff, and strict mypy;
* use coverage as a development-quality check where appropriate;
* perform private scientific regression validation when relevant;
* provide an owner-facing validation procedure for real data;
* avoid adding dependencies before corresponding functionality exists.

When a milestone reveals that an earlier architectural assumption is unnecessary
or over-engineered, simplify before building additional layers on top of it.

Scientific visualization should be treated as part of validation and usability,
not merely final presentation.

---

## 15. Milestone completion and freeze procedure

Every milestone follows the same completion cycle:

```text
implementation
    ↓
automated tests
    ↓
synthetic/numerical validation
    ↓
owner validation with real data
    ↓
scientific review
    ↓
freeze
    ↓
commit and push stable baseline
    ↓
roadmap review
    ↓
next milestone specification
```

Before a milestone is frozen:

1. automated tests and static checks must pass;
2. milestone-specific scientific tests must pass;
3. relevant real/private data should be inspected when available;
4. the owner receives explicit instructions for manual/Jupyter validation;
5. unexpected scientific differences must be understood rather than silently accepted.

After freezing a milestone, review this roadmap with the scientific owner before
beginning the next milestone.

Newly discovered research needs may:

* change later milestone order;
* add or remove planned capabilities;
* split or merge future milestones;
* promote a provisional capability into the near-term roadmap.

A frozen milestone should not be reopened merely to anticipate distant
functionality unless a genuine architectural or scientific blocker is
discovered.

---

## 16. Roadmap maintenance

This roadmap is intentionally not a complete v1.0 implementation specification.

When a milestone becomes the next active milestone:

1. review current scientific requirements;
2. inspect the actual validated code;
3. collect relevant real workflow requirements;
4. resolve only the scientific decisions needed immediately;
5. write a short milestone-specific implementation specification;
6. implement;
7. test;
8. validate with real data;
9. simplify if necessary;
10. freeze the milestone;
11. review and update the roadmap.

Distant milestone details are provisional and must not be treated as frozen API,
dependency, file-format, or architecture contracts.
