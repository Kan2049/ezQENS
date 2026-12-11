# ezQENS User Guide

ezQENS fits quasielastic neutron scattering (QENS) spectra. You import reduced
sample and resolution data, fit each Q spectrum with an elastic line (δ),
Lorentzians and an optional background, and read off linewidths (FWHM),
relaxation times (τ) and the elastic incoherent structure factor (EISF) as a
function of Q.

**Highlights**

- **Compare models side by side across Q.** In AutoFit, check several
  candidate models and fit each of them at every Q. Their fits and residuals
  appear next to each other, and their FWHM and EISF are plotted across Q
  ([Compare models across Q](#compare-models-across-q)).
- **See many parameters against Q at once.** The Parameter Viewer shows FWHM,
  τ and EISF together, and **+** adds any other fitted parameter, such as a
  Lorentzian area ([Review results](#48-review-results)).

This guide is for ezQENS 1.0. Screenshots show macOS; Windows differences are
noted where they matter.

**Contents**

1. [Before you start](#1-before-you-start)
2. [Quick Start: your first fit](#2-quick-start-your-first-fit)
3. [The main window](#3-the-main-window)
4. [Tasks](#4-tasks)
5. [Advanced example: two Lorentzians](#5-advanced-example-two-lorentzians)
6. [Reference](#6-reference)
7. [Troubleshooting](#7-troubleshooting)

---

## 1. Before you start

### What you need

- **Reduced sample data**: one spectrum per Q group, with energy, intensity and
  uncertainty.
- **Measured resolution data**: from vanadium or a low-temperature sample,
  with the same Q groups.

ezQENS fits the data as given. It applies no detailed-balance, Debye–Waller or
multiple-scattering correction, so supply reduced data in which these are
handled as your analysis requires.

ezQENS reads these text formats:

- DAVE group-block ASCII (`# Group` blocks);
- Mantid SaveDaveGrp files (`.grp`);
- Mantid XYE spectrum blocks;
- wide tables with one energy column and `yN`/`yerrN` column pairs;
- single-spectrum `x`/`y`/`yerr` tables.

For SaveDaveGrp, save energy transfer in meV with `ToMicroEV` off, and use a
workspace with a Q axis (for example, from SofQW or ConvertSpectrumAxis) for
automatic Q assignment.
SaveDaveGrp writes intensities as stored and does not record whether they are
per bin or per meV. With unequal energy bins, convert the workspace to a
distribution before saving.

If a file does not say which Q each group belongs to, you can assign Q values
after import ([Check or assign Q values](#42-check-or-assign-q-values)).

### Example data

The `examples` folder of the ezQENS download contains two synthetic datasets:

| Folder | Use it for | What it contains |
|---|---|---|
| `c3` | Quick Start | One Lorentzian, FWHM 1 meV |
| `c4` | Advanced example | Two Lorentzians, FWHM 1 and 2 meV |

Each folder has a `sample.dat`, a `resolution.dat` and a README with the
expected results. Both files already contain their Q values and energy units.

---

## 2. Quick Start: your first fit

This walkthrough uses the `c3` example and takes about ten minutes.

### Step 1: Create a Project

![Welcome screen](images/user_guide/qs-01.png)

1. Click **+ Project** ① in the sidebar, or choose **File > New Project**.
   To continue earlier work, use **Open Project…** or **Open Recent** ②.

A Project holds your data, Masks and Results in one `.ezqens` file.

### Step 2: Import the data

![Main window after import](images/user_guide/qs-02.png)

1. Click **Import** ① and choose **Files…**, or choose **File > Import Data…**.
2. Select `sample.dat` and `resolution.dat` from the `c3` folder and click
   **Open**. Both files appear in the Workspace ②.
3. Right-click `resolution.dat` and choose **Mark as Resolution**. ezQENS
   cannot tell from a file whether it holds sample or resolution data, so you
   mark the resolution yourself. The Workspace then shows **Resolution** next
   to it. Until a dataset is marked, **Apply Resolution…** stays greyed out and
   you cannot fit.
4. Click `sample.dat` to open it.

The S(Q,E) heatmap ③ shows all Q groups at once. Click a column, or use
the **‹ ›** buttons next to **Group**, to choose the Q you want to look at.
For this walkthrough, choose **Group 10** (Q = 2.0 Å⁻¹).

> **Tip:** Right-click the spectrum and choose **Y Scale > Log** to see the
> quasielastic wings clearly.

### Step 3: Apply the resolution

1. Click **Apply Resolution…** ⑤ at the top of the window.
2. Check that `resolution.dat` is selected, then click **OK**.

![Apply Resolution dialog](images/user_guide/qs-03.png)

### Step 4: Get a first suggestion from AutoFit

> **Important:** AutoFit is an early, experimental feature in ezQENS 1.0. Its
> recommendation is not yet stable: it can change with small differences in the
> data, and it is for reference only. Compare the models yourself and decide
> which one is best ([Compare models and choose the Best](#compare-models-and-choose-the-best)).

1. Click **AutoFit…** at the top of the window. AutoFit tries a set of
   standard models on the current Q group.

![AutoFit dialog](images/user_guide/qs-04.png)

2. The model marked **Most Recommended** ① is already checked. For `c3` this
   is **δ+1L**: an elastic line plus one Lorentzian. The note below the list ②
   explains why it was chosen.
3. Click a model to preview its fit ③.
4. Click **Apply** ④.

> **Note:** For `c3`, AutoFit recommends δ+1L at 18 of the 20 Q values. At 1.4
> and 3.8 Å⁻¹ it adds a flat background (**B0**), even though the data contain
> none; with other noise it adds one at 2–7 of 20 Q values. Keep one model at
> every Q, and add a background only if your data need one. A background can
> absorb a broad Lorentzian and change the EISF.

### Step 5: Check the fit

![Fit at one Q](images/user_guide/qs-05.png)

- The total fit and its components are drawn over the data ①.
- The standardized residual ② should scatter evenly around zero.
- **Fitting Parameters** shows the model ③ and every fitted value.
- **Result · Success** ④ confirms the fit converged; open **Diagnostics** for
  warnings.

### Step 6: Fit all Q

1. Click **Fit to All Q…** ⑤ in Fitting Parameters.
2. In the dialog, keep the default settings and click **Fit to All Q**.

ezQENS fits every Q group, starting from the group you fitted (the anchor
group). Each group is fitted on its own, starting from the result of its
nearest fitted neighbour. Values are never shared between Q groups. When it
finishes, the status dots above the heatmap turn green ①.

![After Fit to All Q](images/user_guide/qs-06.png)

The Result is still **Unsaved** ②.

### Step 7: Save the Result and the Project

1. Click **Save As…** ③, type a name, and click **OK**. The Result appears
   under `sample.dat` in the Workspace with its coverage, for example
   **20/20 Q** ①.
2. Choose **File > Save Project** (Cmd+S; Ctrl+S on Windows) and choose a file
   name.

![Saved Result](images/user_guide/qs-08.png)

### Step 8: Look at FWHM, τ and EISF

1. Click **Parameter Viewer** at the top of the window.
2. FWHM, τ and EISF are shown together. Use their buttons ① to show or hide
   each plot. **+** adds a plot for any other fitted parameter, such as
   **L1 Area**.

![Parameter Viewer with FWHM, τ, EISF and L1 Area](images/user_guide/pv-01.png)

For `c3`, the FWHM stays within about 1% of 1 meV, with the largest error bars
at low Q where the Lorentzian is weak. The EISF falls to a minimum near
2.2 Å⁻¹ and then rises.

### Step 9: Export

1. Click **Export Parameters…** ② in the Parameter Viewer, or choose
   **File > Export…** for more choices.
2. In the Export dialog, tick the Results you want ①, choose **Data** and/or
   **Parameters** ②, and click **Export…** ③.
3. Choose a folder.

![Export dialog](images/user_guide/qs-09.png)

**Data** files contain the measured spectra, fit curves, residuals and a
**Used in fit** column that records the Mask. **Parameters** files contain the
fitted values with standard errors, FWHM, τ and EISF, and each Q's fit status.
A Q that is not fitted or needs a refit has no values. Bounds, Fixed states and
chains are not exported.

You have completed a full analysis. The sections below explain each part in
more detail.

---

## 3. The main window

![Main window](images/user_guide/qs-02.png)

| | Area | What it does |
|---|---|---|
| ① | **Import** | Adds data files or a folder to the selected Project. |
| ② | **Workspace** | Lists Projects, their datasets and saved Results. Click a dataset to open it. |
| ③ | **S(Q,E) heatmap and Group navigator** | Shows all Q groups. Click or drag to change the group; **‹ ›** step one group at a time. |
| ④ | **Spectrum toolbar** | **Reset View**, **Box Zoom** and **Pan** for the spectrum below. |
| ⑤ | **Stage button** | Shows the next step: **Apply Resolution…**, then **AutoFit…** and **Parameter Viewer**. |
| ⑥ | **Inspector** | Fitting Parameters, Result status, Diagnostics and dataset details. Show or hide it with **View > Inspector**. |

The **Export** button at the bottom of the Workspace opens the Export dialog.

---

## 4. Tasks

### 4.1 Import data

1. Select a Project in the Workspace, or create one with **+ Project**.
2. Click **Import** and choose **Files…** or **Folder…**.
3. Right-click your resolution file and choose **Mark as Resolution**.
   **Apply Resolution…** is available only after a dataset is marked. To undo,
   choose **Mark as Data**.

If your files do not declare energy units, right-click the dataset and choose
**Set Units…**.

### 4.2 Check or assign Q values

1. Right-click the dataset and choose **Assign Q…** (or **Edit Q…** if it
   already has Q values). You can also double-click the Q axis of the heatmap.

![Q editor](images/user_guide/t-02.png)

2. Choose how Q is given ①, for example **Q Center** with **Explicit values**.
3. Enter or check the values ②.
4. Click **Apply** ③.

Each dataset keeps its own unapplied edits until you apply or discard them.
**Save as Q Method…** stores a Q setup that you can reuse with **Use Method…**.

### 4.3 Exclude points with a Mask

1. Right-click the dataset and choose **Edit Mask…**, or choose
   **Analysis > Edit Mask…**.

![Mask editing](images/user_guide/t-01.png)

2. Choose a tool ①: **Boundary** (drag the dashed lines), **Rectangle** or
   **Lasso**. **Exclude** and **Restore** set what the tool does; hold Option
   (Alt on Windows) to restore temporarily.
3. Drag over the points to exclude ③. Excluded points are drawn as crosses.
4. **Apply to All Q** copies the current energy boundaries to every Q group.
5. Click **Save** ④ to keep the Mask, then **Close**.

**Run AutoMask** and **Disable AutoMask** ② switch the automatic exclusion of
empty edge regions on or off. **Undo** and **Redo** step through your Mask
edits.

> **Tip:** Exclude only points that are genuinely bad, such as detector edges.
> Excluding parts of the quasielastic signal changes your results.

### 4.4 Build a model by hand

1. In **Fitting Parameters**, click **+** next to **Model** and choose
   **Add Elastic**, **Add Lorentzian** or **Add Background**.

![Adding a Lorentzian](images/user_guide/t-03.png)

2. Follow the instruction at the top of the spectrum ①. For a Lorentzian,
   press at the peak centre and drag sideways to set its width. The preview ②
   shows the result.
3. Release the mouse to add the function.
4. Click **Run Fit**.

Press Esc while dragging to start again; press Esc again to leave Add mode.
To remove a function, use the **−** button of its section.

### 4.5 Fix a parameter, set bounds, or link parameters

![Parameter controls](images/user_guide/t-04.png)

Each parameter has a value field and three controls:

- **Fixed** ①: the lock keeps the value constant during fitting.
- **Bounds** ②: the lower and upper fields limit the fit; the button at the
  end switches the bounds on (✓) or off (×).
- **Chain** ③: links parameters so they share one value. Click it to start a
  new chain; right-click it to join or leave a chain. Linked parameters show
  the same colour. Chains link parameters within one Q group only.

Type a value and press Return, or simply move on: ezQENS keeps what you typed.

### 4.6 Fit all Q from one group

1. Fit one Q group until you are happy with it. This is the **anchor group**.
2. Click **Fit to All Q…**.
3. Under **Settings to Copy**, choose which bounds, Fixed states and chains are
   copied to the other groups. **Copy All** and **Copy None** set them all.
4. Click **Fit to All Q**.

Each group is fitted on its own, starting from the result of its nearest
fitted neighbour. Values are never shared between Q groups.

You can stop a run with **Cancel Run**. Groups already fitted are kept.

### 4.7 Use AutoFit

> **Important:** AutoFit is an early, experimental feature in ezQENS 1.0. Its
> recommendation is not yet stable and is for reference only. Use it to get
> started, then compare models and choose the best one yourself.

AutoFit fits a set of standard models, from δ alone up to δ+2L with a
background, to the current Q group. It lists them with their reduced χ²
(χ²/ν) and may mark one as **Most Recommended** and one as **Best Supported**.

- Check one model and click **Apply** to use it at the current Q.
- Check two or more models to compare them across Q.

#### Compare models across Q

![AutoFit comparing two models](images/user_guide/cmp-01.png)

1. Check the models you want to compare ①.
2. Click **Fit to All Q** ②. AutoFit fits each checked model at every Q group
   and shows how many groups are done.
3. Use **‹ ›** ③ to step through the Q groups. The fits and standardized
   residuals of the checked models appear side by side ④.
4. Click **FWHM** and **EISF** to plot these values across Q for each checked
   model. The shaded band marks the current Q group.

   ![FWHM and EISF across Q for two models](images/user_guide/cmp-02.png)

   If a few points stretch the FWHM axis, right-click the plot and choose
   **FWHM Y Scale > Log**, as in the image above.
5. Click **Save** ⑤ (first image) and name each Result. Each checked model is
   kept as its own Result.

#### Compare models and choose the Best

1. Save the models you want to compare, as above. You can also build a model
   by hand and use **Save As…**.
2. For each Result, look at the residuals at several Q groups, the
   uncertainties of the fitted values, and whether FWHM and EISF change
   smoothly and plausibly with Q in the **Parameter Viewer**.
3. Prefer the simplest model that describes the data at every Q.
4. Right-click your choice in the Workspace and choose **Mark as Best**.

### 4.8 Review results

- **Result · Success** or a failure status appears in Fitting Parameters.
  Open **Diagnostics** for warnings.
- The status dots above the heatmap show which Q groups are fitted.
- **Parameter Viewer** plots FWHM, τ, EISF and any added parameter against Q.
  Right-click a plot for **Linear / Log** and **Reset View**.

### 4.9 Keep and compare Results

- **Save** overwrites the open Result; **Save As…** stores a new one.
- Saved Results appear under their dataset in the Workspace. Click one to open
  it.
- A `*` after a Result name means it has unsaved changes.
- Right-click a Result for **Rename…**, **Mark as Best**, **Revert to Saved**
  and **Delete Result**. The Best Result opens first when you click the
  dataset.

### 4.10 Save and reopen a Project

- **File > Save Project** (Cmd+S; Ctrl+S on Windows) saves everything in one
  `.ezqens` file. You can move or share this file; the original data files are
  not needed to reopen it.
- **Edited** next to a Project name means it has unsaved changes. Browsing
  datasets and Results does not count as a change.
- **File > Open Recent** lists recently used Projects.

### 4.11 Export

1. Choose **File > Export…** or click **Export** in the Workspace.
2. Tick the Results to export, and choose **Data** and/or **Parameters**.
3. Click **Export…** and choose a folder.

### 4.12 Work with plots

- **Box Zoom** (default): drag a rectangle to zoom in.
- **Pan**: drag to move the view.
- **Reset View**: or double-click the spectrum.
- **Esc** cancels a drag.
- Right-click the spectrum for **Y Scale** (Linear, SymLog, Log) and
  **Lock Y Range**, which keeps the same intensity range when you change Q
  group.
- Right-click the heatmap for **Heatmap Scale**.
- Right-click a plot and choose **Save Figure…** to save it as an image.

---

## 5. Advanced example: two Lorentzians

The `c4` example contains two Lorentzians with FWHM 1 and 2 meV. Here you
compare a one-Lorentzian and a two-Lorentzian model across Q with AutoFit, and
then build the two-Lorentzian model by hand.

### Compare the models in AutoFit

1. Import and prepare the data as in the Quick Start, and choose
   **Group 20** (Q = 4.0 Å⁻¹).
2. Click **AutoFit…**. At this Q, **δ+1L+B0** is Most Recommended (χ²/ν 1.09)
   and **δ+2L** is Best Supported (χ²/ν 0.99).
3. Check both, click **Fit to All Q**, and turn on **FWHM** and **EISF**
   ([Compare models across Q](#compare-models-across-q)).

![δ+1L+B0 and δ+2L compared across Q](images/user_guide/cmp-02.png)

For `c4`, above 1 Å⁻¹:

- δ+1L+B0 has one Lorentzian, with FWHM between 1.10 and 1.35 meV.
- δ+2L has two: L1 between 0.86 and 1.07 meV and L2 between 1.49 and
  2.44 meV.

At Q = 0.2 and 0.4 Å⁻¹ the L2 width of δ+2L runs to very large values ②. These
points have no statistical uncertainty; do not interpret them.

Compare these values with the c4 README, save the models you want to keep, and
mark your choice as Best.

### Build the two-Lorentzian model by hand

1. Choose a high-Q group where both Lorentzians carry clear weight, for
   example **Q = 4.0 Å⁻¹ (Group 20)**.
2. Add an elastic line and two Lorentzians ([Build a model by hand](#44-build-a-model-by-hand))
   and click **Run Fit**.

   ![Two-Lorentzian fit at Q = 4.0 Å⁻¹](images/user_guide/adv-01.png)

   The model now reads **δ+2L** ②. L1 (narrow) and L2 (broad) are drawn as
   dashed curves ①, and their parameters appear in Fitting Parameters ③.
   Check that the residual ④ scatters evenly around zero.
3. Optionally fix both FWHM values at the anchor's fitted widths
   ([Fix a parameter](#45-fix-a-parameter-set-bounds-or-link-parameters)).
   Area and EISF errors are then conditional on those widths and are smaller
   than with free widths, and τ has no statistical uncertainty.
4. Click **Fit to All Q…** and keep the default settings.
5. Compare FWHM and EISF in the Parameter Viewer with the values in the c4
   README.

![FWHM of L1 and L2 against Q](images/user_guide/adv-02.png)

Above about 1 Å⁻¹, L1 stays near 1 meV and L2 near 2 meV ③.

At Q ≲ 1.0 Å⁻¹ the broad Lorentzian is very weak. Its free-fitted width there
is poorly determined, and the reported standard errors understate the real
scatter, so do not interpret it. EISF errors remain reliable. In the FWHM plot
this shows as very large L2 widths at the lowest Q ①; ezQENS marks some of
these points as **Flagged value** ②.

---

## 6. Reference

### Keyboard and mouse

| Action | macOS | Windows |
|---|---|---|
| New Project | Cmd+N | Ctrl+N |
| Open Project | Cmd+O | Ctrl+O |
| Save Project | Cmd+S | Ctrl+S |
| Save Project As | Shift+Cmd+S | Ctrl+Shift+S |
| Close Project | Cmd+W | Ctrl+W |
| Undo / Redo Mask edit | Cmd+Z / Shift+Cmd+Z | Ctrl+Z / Ctrl+Y |
| Quit | **ezQENS > Quit ezQENS** (Cmd+Q) | **File > Exit** |
| Cancel a drag or an Add mode | Esc | Esc |
| Delete selected Results | Delete or Backspace in the Workspace | Delete |
| Select several Results | Cmd-click, Shift-click | Ctrl-click, Shift-click |
| Reset the spectrum view | Double-click | Double-click |
| Restore while masking | Hold Option | Hold Alt |

**About ezQENS** is in the **ezQENS** menu on macOS and in the **Help** menu
on Windows.

### Status words

| Word | Where | Meaning |
|---|---|---|
| Edited | Project row | The Project has unsaved changes. |
| Unsaved | Fitting Parameters | The open Result has not been saved yet. |
| Saved | Fitting Parameters | The open Result matches its saved version. |
| `*` | Result row | A saved Result has unsaved changes. |
| 20/20 Q | Result row | Fitted Q groups out of all counted groups. |
| Success | Result | The fit at this Q converged. |
| Refit needed | Fit | Parameters or inputs changed after the last fit. |

### Glossary

| Term | Meaning |
|---|---|
| Project | One `.ezqens` file holding datasets, Masks and Results. |
| Dataset | One imported file: a Sample or a Resolution. |
| Q group | One spectrum at one Q value. |
| Anchor group | The Q group whose fit is used to start Fit to All Q. |
| δ | The elastic line, shaped like the resolution. |
| L1, L2 | Lorentzians in their model order at each Q. Fit to All Q keeps the anchor's numbering, and ezQENS never re-sorts them by width, so check that each FWHM series stays continuous. |
| B0, B1 | Constant background; linear background (constant plus slope). Neither is convolved with the resolution. |
| FWHM | Intrinsic full width at half maximum of a Lorentzian before broadening by the resolution, in meV (not HWHM). |
| τ | Relaxation time τ = 2ħ/FWHM (1.3164 ps·meV / FWHM). Model times such as jump residence times differ; for `c3` the residence time is 3ħ/Γ = 1.975 ps. |
| EISF | Experimental EISF: elastic area divided by the elastic plus all Lorentzian areas at that Q. The background is not included. |
| Mask | Points excluded from fitting. |
| Result | One set of per-Q fits for a Sample. Some Q groups may be unfitted, failed or excluded. |

---

## 7. Troubleshooting

**Run Fit, Fit to All Q or AutoFit is greyed out.**
Hover over the button to see why. A common reason is an unsaved Mask: save or
discard your Mask edits first.

![Run Fit unavailable](images/user_guide/ts-01.png)

**AutoFit… is not shown.**
Apply a Resolution to the Sample first (**Apply Resolution…**). The Project
must contain a dataset marked as Resolution.

**Import reports a problem.**
Check that the file has energy, intensity and uncertainty columns in one of the
supported formats. If Q or units are missing, use **Assign Q…** or
**Set Units…**.

**A Q group shows "Refit needed".**
You changed its parameters or inputs after fitting. Click **Run Fit** for that
group, or **Fit to All Q…** for all of them.

**AutoFit recommends different models at different Q, or none at all.**
This can happen with AutoFit in ezQENS 1.0. Compare the candidate models
yourself and use one model at every Q
([Compare models and choose the Best](#compare-models-and-choose-the-best)).

**An "Unexpected Error" window appears.**
ezQENS keeps running. Click **Copy Details** and send the text to the
developers, then save your Project under a new name.
