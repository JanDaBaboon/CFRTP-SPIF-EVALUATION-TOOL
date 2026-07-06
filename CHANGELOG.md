# Changelog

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
