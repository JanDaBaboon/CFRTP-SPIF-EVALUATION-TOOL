# Changelog

## [0.9.23] — 2026-08-05

Fix a sheet-anchor regression that silently split a specimen batch into
two differently-aligned groups.

### Fixed
- **Ring flatness is now measured about the ring's own best-fit plane**,
  not about horizontal. The v0.9.19 flatness gate was intended to reject a
  sloped formed wall mistaken for the surrounding sheet. But the spread it
  measured was dominated by *residual sheet tilt*: freeform sheets in our
  batches sit at 1.6-5.5 deg after detrending, which puts 1.3-4.5 mm of Z
  span across the 47 mm ring purely from tilt. Some specimens (ring
  0.92-1.21 mm) therefore tripped the 0.90 mm gate and lost their sheet
  anchor, while others (0.76-0.84 mm) kept theirs. Losing the anchor leaves
  the part floating where ICP put it — 1.3-2.2 mm off the CAD sheet plane —
  which moved their middle-wall metric by about 1.0-2.3 mm and produced a
  large, spurious difference between the two groups. The ring is provably
  not a formed wall in that geometry: it spans 19.0-23.5 mm while the CAD
  feature ends at 18.6 mm, and every ring is planar to 0.04-0.62 mm once
  its plane is removed. Measuring flatness about the fitted plane keeps the
  test aimed at non-planar walls (a cone wall still reads > 1 mm) while
  accepting a genuinely flat sheet at any small tilt. The 0.90 mm threshold
  is unchanged; no operator config value changes.

### Added
- `sheet_ring_flatness()` returns the plane-corrected flatness together
  with the legacy about-horizontal IQR, which is recorded as
  `post_icp_sheet_ring_raw_iqr_mm` for traceability.
- Regression test: a flat sheet at ~2.3 deg of tilt must stay anchorable,
  and a conical wall in the ring must still be rejected.

### Notes
- Frustum-style specimens are unaffected (every ring already measured
  <= 0.56 mm, well inside the gate either way).
- Mirrored into `Product/pipeline/spif_evaluator.py`; the sync test passes.

----------------------------------------------------------------------

## [0.9.22] — 2026-07-06

First public release of the evaluation tool (`pipeline/spif_evaluator.py`
version 0.9.22), extracted from the internal research repository.

Included:

- **Evaluator** (`pipeline/spif_evaluator.py`): loads a CAD STL and a
  scan STL/PLY/ASC/XYZ, auto-detects the forming axis, crops and aligns
  the scan to the CAD (yaw search + ICP), computes signed point-to-mesh
  distances, forming depth, and zone metrics, and flags likely alignment
  failures automatically (console warning, JSON block, viewer banner).
- **Interactive HTML viewer** generated for every run
  (`pipeline/build_viewer.py`), plus alignment-check, heatmap, and
  stats-card PNG figures.
- **CAD surface extraction** (`pipeline/extract_cad_target_surface.py`)
  for thick/solid CADs with two shells.
- **Cross-run summary** (`pipeline/build_runs_summary.py`): one-row-per-
  run CSV over any folder of results.
- **Synthetic test data generator** (`pipeline/generate_test_data.py`)
  and an automated test suite (`python3 -m pytest -q`).
- **Product desktop GUI** (`Product/`): drag-and-drop evaluation app
  with process-input fields, config-file target bands, per-run CSVs,
  and packaged macOS/Windows builds (`Product/build_app.py` or the
  Build Product App GitHub Actions workflow).
- **CI**: test suite + synthetic smoke run on macOS and Windows
  (`.github/workflows/tests.yml`).

Works on macOS, Windows, and Linux; Python 3.10+; dependencies are
numpy, scipy, matplotlib, plotly, and Pillow only.
