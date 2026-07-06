# How the pipeline works

The pipeline takes a CAD file (STL) and a scan (STL, PLY, or ASC) and
produces metrics, figures, an interactive HTML viewer, and optionally a
rotating GIF. This document explains what each step does and why.

## Inputs

- **CAD STL** — the reference geometry. The pipeline infers the target
  forming height from this CAD by default (`CAD max Z - CAD sheet Z`).
  For our current CAD files, the CAD describes the forming tool, so the
  bump in the file points in −Z (use `--flip-cad-z`).
- **Scan STL/PLY** — the cleaned scan from EXStar Hub.

## Steps

### 1. Load both files
Reads vertices and faces from STL/PLY/ASC. For PLY both ASCII and
binary formats are supported.

If the CAD mesh contains a large flat sheet/reference plane, the
pipeline removes that flat plane from the active CAD surface by default.
The sheet plane is still used as the Z reference. It is not used as a
formed-part surface for distance metrics or the viewer.

### 2. Detrend the sheet
Real specimens are never perfectly flat on the scanner. The pipeline
fits a plane to the outer ring of points (which is the sheet, not the
bump) and subtracts it. The first real test scan needed a 16.27° X /
5.08° Y correction — not optional.

### 3. Auto-detect bump direction
The bump might point in +Z or −Z depending on how the scan was exported.
The pipeline compares the median Z of the central 20% of points against
the outer 20% and flips if needed so the bump always points up.

### 4. Find the bump tip
The mean XY of the top 1% of points by Z. Used as the cropping center.

### 5. Crop the scan
- **Cylindrical crop**: keeps only points within `roi_radius_mm` of the
  bump tip in XY.
- **Z-floor crop**: drops sheet points sitting below the expected bump
  base, with a small margin to allow for springback.

### 6. Clean the cropped scan
- **Statistical outlier removal**: drops points whose nearest-neighbor
  distance is unusually large (these are scanner noise spikes).
- **Voxel downsampling**: keeps one point per `voxel_size_mm` cell.
  Speeds up the rest of the pipeline without losing geometric detail.

### 7. Initial alignment
Translates the scan so the bump-region centroid lines up in XY and the
local scan sheet lines up with the CAD sheet/reference plane in Z.

### 8. Yaw search
Tries 8 rotation angles (every 45°) around the vertical axis. Runs a
short ICP from each candidate and keeps the one with the lowest post-ICP
RMSE. This is more reliable than a pre-ICP nearest-neighbour heuristic
for near-symmetric shapes, and guards against ICP locking onto a
wrong local minimum.

### 9. ICP refinement
Iterative Closest Point alignment. Repeatedly: find each scan point's
nearest CAD point, solve for the best rigid transform, apply it, repeat
until the change is tiny or 80 iterations are reached.

Only points clearly above the local sheet are used for ICP. This keeps
the surrounding flat sheet from steering the alignment when the CAD
contains only the formed shape. After ICP, the scan sheet is anchored
back to the CAD sheet plane so the sheet does not float through the CAD.

### 10. Restrict to analysis scope
By default, the pipeline restricts the scan to **bump points only**
before computing signed distances. Two filters are applied in sequence:

1. **Z filter**: scan points whose Z is below
   `cad_sheet_z + bump_base_margin_mm` (default 0.15 mm) are excluded.
2. **XY filter**: of the remaining points, scan points whose XY position
   lies outside the projected CAD surface footprint (expanded by
   `bump_xy_footprint_margin_mm`, default 1.0 mm) are excluded. The
   footprint is built from dense CAD surface samples above the same Z
   threshold. This is safer than a convex hull for future concave,
   hollow, or elongated shapes.

The CAD sheet and the scan sheet are aligned before scope filtering.
The small positive margin removes flat sheet points but keeps most of
the wall transition near the sheet.

The XY filter catches sheet points that happen to sit slightly above
the Z threshold (residual tilt, noise, or proximity to the bump foot)
but lie outside the bump's XY footprint — they would otherwise leak
into the analysis and produce a thin "blue ring" around the bump in
the deviation heatmap.

Why this is the default: scan sheet points get matched to the nearest
CAD point on the bump base, producing an artifactual deviation band
around the bump that is not formed-part error. Excluding the sheet
gives metrics that represent the formed bump alone.

Pass `--scope bump_and_sheet` to disable the scope filter and reproduce
the v0.5.x behaviour. The point count excluded by this step is
reported in the JSON as `scope.n_sheet_points_excluded`, separate from
the outlier filter's `filter_summary.n_dropped`.

### 11. Signed distance computation
For each aligned scan point, find the nearest point on the CAD surface
and compute a signed distance (positive = scan is outside CAD, negative
= scan is inside CAD).

### 12. Outlier filter
When `assume_holes_filled=True` (off by default; enable with
`--assume-holes-filled`): drops any post-alignment
points whose signed distance exceeds `max_deviation_mm`. These are
mainly scanner-invented surfaces produced by EXStar Hub's Auto Hole
Filling that survive the geometric crop.

When `assume_holes_filled=False` (default): skips this filter entirely.
Without hole filling, dropout regions
simply have no points rather than invented surfaces, so there is
nothing principled to remove here. Spike noise was already handled
by statistical outlier removal in step 6.

### 12b. Alignment health check (v0.9.20)
The pipeline checks the ICP residual, which is the remaining average
alignment error after fitting the scan to the CAD. If it is above the
red band (> 2.5 mm), the console prints a warning, the JSON gets an
`alignment_warning` block, and the HTML viewer shows a red banner above
the Quick read. Typical causes are a wrong `--flip-cad-z`, a wrong yaw
winner, or severe sheet tilt. The old CAD-surface coverage and
missing/tear check was removed because it produced misleading warnings
on real scans.

### 13. Compute metrics
- **Distance metrics**: mean, median, std, RMSE, P95, and P99. These
  describe part-to-CAD deviation, not scan quality.
- **Forming depth** (`forming_depth_mm`): the maximum z value of the
  scan after alignment and scope filtering, measured above a local sheet
  estimate. The local sheet estimate uses points outside the projected
  CAD footprint and near the crop edge, so it scales with different
  shape sizes. The target is inferred from CAD by default; the delta is
  reported as `forming_depth_delta_mm`. This is the primary success
  metric used by the prior lab work, included so the two evaluations are
  directly comparable.
- **Wall angle**: local surface normals in a band along the wall, used
  to compare formed wall angle to designed wall angle.
- **Radial cross-sections** *(optional)*: enable with
  `--radial-cross-sections N` only for near-radial/frustum-like shapes
  where mean radius is physically meaningful. It is off by default.
- **Symmetry residual** *(optional)*: enable with
  `--symmetry-check fourfold` only for fourfold-symmetric CAD. It is off
  by default because asymmetric future shapes should not be judged by a
  symmetry metric.

### 14. Save outputs
- `<run_id>_results.json` with every metric, including a
  `filter_summary` block (n_total, n_kept, n_dropped, fraction_dropped,
  mean/median abs deviation of dropped points) and
  target-height metadata. Top-level `__version__` records the pipeline
  version that produced the file.
- Default research figures:
  - Filtered top-down heatmap and filtered 3D heatmap (both
    annotated with point count and filter stats). 3D heatmaps render
    at true physical proportions (`ax.set_box_aspect` with the data
    extents). Signed-deviation heatmaps use a blue/yellow/red scale:
    blue = negative, yellow = near zero, red = positive. Yellow makes
    well-aligned regions visible on a white background. These
    signed-deviation figures carry the SPIF sign
    convention in a small legend near the colorbar:
    *Red (+) = scan outside CAD wall (excess material);
    Blue (−) = scan inside CAD wall (springback)*.
  - `*_alignment_check.png`: 2×4 grid (scan scatter vs. CAD
    cross-section outline) at four Z-heights (25%, 45%, 65%, 85% of
    bump height above the base). Top row = pre-ICP state (after tip
    translation only, before yaw search and full ICP); bottom row =
    post-ICP (fully aligned). If alignment is correct, scan dots sit
    on or near the CAD outline in non-deviating regions. Residual yaw
    or tilt jumps out immediately as scatter that misses the outline.
    Saved when `save_diagnostics=True` (default).
  - `*_stats_card.png`: portrait summary card with run header,
    headline numbers, distance metrics, alignment quality, scope
    accounting, and optional radial cross-sections, each with a one-line
    plain-English description. Since v0.7.1 each targeted metric also
    gets a colored marker
    (green/amber/red against starting bands in `STATS_CARD_TARGETS`)
    and a **Target** column showing the band as plain text. A small
    color key in the header explains the markers.
  - `*_histogram.png` *(debug only)*: distribution of signed deviations,
    with mean, median and the scanner noise band. Useful for
    troubleshooting, but usually redundant with RMSE/P95 and the
    heatmaps in a normal research run.
  - Raw top-down (`*_heatmap_top_raw.png`) and raw 3D
    (`*_heatmap_3d_raw.png`) heatmaps showing every post-ICP point
    before the outlier filter. These are debug outputs generated only
    with `--debug-diagnostics`. All heatmaps share the same ±2 mm
    colour scale.
  - `*_z_tip_histogram.png` *(debug only)*: histogram of the top 5% of
    scoped bump points by Z, with vertical lines at the CAD target,
    P99 of all scoped points, and `max`. Standalone diagnostic for
    forming-depth investigations — distinguishes systematic apex
    overshoot from a handful of outlier points.
  - `*_scope_diagnostic.png` *(debug only)*: top-down XY scatter of every
    post-ICP point colored by which filter excluded it
    (`kept`, `z_excluded`, `xy_excluded`, `outlier_dropped`), with the
    CAD bump XY footprint outline overlaid. Tells at a glance whether
    XY-excluded points cluster on one side (alignment) or wrap the
    perimeter (scan genuinely wider than CAD). Pass
    `--debug-diagnostics` to generate the debug figures.
- `*_rotation.gif` *(only when `--gif` is passed)*: 360° rotating view
  of the 3D deviation heatmap. 36 frames at 12 fps (≈ 3 s loop); falls
  back to 24 frames if the file would exceed 8 MB. Same blue/yellow/red
  colorscale and ±2 mm limits as the static 3D PNG. Presentation aid —
  the static PNG is always saved regardless.
- `*_alignment_process.gif`: guided 3D animation of the evaluation
  process. It shows the oriented scan, cylindrical crop, pre-alignment
  translation, yaw/ICP alignment, sheet re-anchor, and final analysis
  scope with step labels, color chips, movement arrows, and grey
  height-shading that makes the scan shape visible. This is generated
  by default and embedded in the HTML viewer.
- `*_visualcompare_pair.npz`: aligned scan + CAD samples, used by the
  HTML viewer.
- `*_viewer.html`: self-contained interactive viewer (see section below).
  Opens in any browser; no install or internet required.

## Interactive viewer

Each pipeline run produces `<run_id>_viewer.html` alongside the other outputs.
Open it in any browser — no installation required, no internet connection needed.

The viewer shows three layers:
- **Scan (bump)** — in-scope points colored by signed deviation (red =
  outside CAD, yellow = near zero, blue = inside CAD, ±2 mm range).
- **CAD mesh** — semi-transparent active CAD surface. The flat CAD sheet
  plane is hidden by default.
- **Scan shape** — the same in-scope scan points in neutral grey,
  height-shaded so the scanned surface shape is easier to see.
- **Scan (sheet)** — surrounding sheet points, hidden by default.

Click either name in the legend to hide or show that layer. Drag to rotate,
scroll to zoom, right-click-drag to pan. Geometry is shown at true scale
with a locked manual aspect ratio so proportions are not distorted.
By default, visual output is mirrored in X and Y to match the
specimen-facing lab view, with the narrow side on the right. This does
not change metrics or stored aligned coordinates.

The viewer also has three mode buttons:
- **Deviation**: default view, scan colored by signed distance.
- **Scan shape**: neutral grey height-shaded scan, useful for seeing the
  real scanned surface without the deviation colors.
- **CAD overlay**: neutral scan plus semi-transparent CAD target, useful
  for visually checking where the surfaces do and do not overlap.

A metrics panel on the right (or below, on narrow screens) mirrors
`stats_card.png`: headline numbers, distance metrics, alignment quality,
scope accounting, and optional radial cross-sections, each with a one-line
plain-English description. Since v0.7.1 the panel also includes the
color key, colored markers next to targeted values, and a Target
column. Since v0.9.2 it also includes an A-F setup grade, a next-trial
viewer-space XY correction suggestion, and the crop/alignment process GIF when the
GIF exists beside the viewer. Since v0.9.4 it also adds a **Quick read**
section that summarizes the outcome, signed shape bias, setup hint, and
forming-depth error for non-software readers. Since v0.9.5 the Quick
read includes a "How this is decided" note. The recommendation is a
diagnostic: it searches for a small XY shift that would reduce
signed-distance RMSE. It does not change the official metrics.
Since v0.9.7 the viewer warns when that correction has not been
calibrated to CNC/workpiece X/Y. This matters because the SPIF specimen
is formed in the machine frame and then flipped for scanning.
Since v0.9.8 the crop/alignment animation can be viewed as the whole
sequence or as one stage at a time: Start, Crop, Move, Fine align, and
Measure.
Since v0.9.9 the viewer also includes a copyable **Summary Description**:
a short plain-language paragraph with the main result, bias, depth
error, and next-trial setup note.
Since v0.9.10 the viewer adds dark/light mode, camera presets, and
clickable 0.5 mm signed-deviation filters for isolating one color band
of the scan at a time.

To regenerate the viewer from an existing run (e.g. an older run that predates
v0.5.0, or to change the output path):

```bash
python3 pipeline/build_viewer.py results/<run_folder>/<run_id>_visualcompare_pair.npz \
    results/<run_folder>/<run_id>_results.json -o <run_id>_viewer.html
```

Note: NPZ files from before v0.5.0 do not contain per-point deviation data.
The viewer will load but the scan will appear flat grey instead of colored.
Re-run the pipeline to produce a colour-capable NPZ.

## Comparing many runs

`pipeline/build_runs_summary.py` aggregates any number of finished runs
into one CSV with one row per run:

```bash
python3 pipeline/build_runs_summary.py results/
python3 pipeline/build_runs_summary.py results/run_a results/run_b -o compare.csv
```

It accepts a results root, individual run folders, or explicit
`*_results.json` paths, and understands both the research and Product
JSON schemas. For research runs (which do not store within-±X-mm
fractions in the JSON) it computes those fractions from the run's
`*_visualcompare_pair.npz`. Use this for batch sweeps instead of
writing a per-batch script.

## Reproducibility

Metric values are deterministic per run since v0.7.1. `evaluate()` calls
`np.random.seed(cfg.random_seed)` once after the config is finalized, so
the CAD mesh is sampled the same way every time for a given seed. Two
runs with the same seed produce byte-identical `*_results.json` (apart
from `run_id`). Switching seeds perturbs metrics by ~0.001 mm RMSE — the
sampling-noise band that was unseeded drift before v0.7.1.

Override the seed with `--random-seed N` (CLI) or
`Config(random_seed=N)`. Default is `0`. The chosen seed is recorded in
`config.random_seed` in `*_results.json` and shown in both the stats
card header and the HTML viewer's metrics panel. The `__version__`
field records which pipeline version produced the file.

## Configuration

Defaults are in `Config` in `spif_evaluator.py`. Override per-run by
constructing a `Config` and passing it to `evaluate()`, or use the
command-line flags.

| Flag | Effect |
|---|---|
| `--flip-cad-z` | Flip the CAD Z-axis. **Required** for our mold-cavity STLs. |
| `--bump-height-mm H` | Override target bump height. Default infers CAD max Z minus CAD sheet Z. |
| `--scope` | `bump_only` (default) restricts deviation analysis to the bump; `bump_and_sheet` restores v0.5.x behaviour (includes sheet ring around bump). |
| `--no-assume-holes-filled` | Skip the post-alignment outlier filter for scans taken without EXStar Hub hole filling. |
| `--gif` | Generate `*_rotation.gif`. Off by default; adds ~20–40 s per run. |
| `--no-alignment-process-gif` | Skip the crop/alignment process GIF that is otherwise generated and embedded by default. |
| `--no-process-recommendation` | Skip the A-F setup grade and next-trial XY correction search. |
| `--setup-machine-x-sign ±1` | Optional marked-corner calibration sign from viewer X correction to CNC/workpiece X. Leave unset until verified. |
| `--setup-machine-y-sign ±1` | Optional marked-corner calibration sign from viewer Y correction to CNC/workpiece Y. Leave unset until verified. |
| `--radial-cross-sections N` | Enable legacy mean-radius cross-sections. Default `0` (off) because this metric is shape-specific. |
| `--symmetry-check fourfold` | Enable fourfold symmetry residual. Default `none`; use only for fourfold-symmetric CAD. |
| `--random-seed N` | Integer seed for `np.random` (default `0`). Same seed → byte-identical metrics across runs. |
| `--keep-cad-sheet` | Keep the flat CAD sheet plane in the active CAD mesh. Default removes it. |
| `--cad-sheet-z-mm Z` | Override the CAD sheet/reference Z. Default is CAD min Z after `--flip-cad-z`. |
| `--sheet-anchor-percentile P` | Percentile of the local scan sheet ring used for Z anchoring. Default `50`. |
| `--debug-diagnostics` | Also save scope and Z-tip debug PNGs. |
| `--no-visualization-mirror-x` | Do not mirror visual output in X. Default mirrors X so the narrow side appears on the right. |
| `--no-visualization-mirror-y` | Do not mirror visual output in Y. Default mirrors Y for the specimen-facing view. |
