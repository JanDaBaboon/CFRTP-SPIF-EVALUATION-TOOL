# CFRTP SPIF Evaluation Tool

Python pipeline for CAD-to-scan deviation analysis of single-point incremental
forming (SPIF) of carbon-fiber-reinforced thermoplastic (CFRTP) specimens.

Compares a 3D scan (from an Einstar Rockit or similar scanner) against a
reference CAD model, producing distance metrics, heatmaps, an interactive
HTML viewer, and feature-based metrics (forming depth, radial deviation,
wall angle).

## Quick start

```bash
# 1. Clone the repo and enter it (or use Code > Download ZIP on GitHub
#    and open a terminal in the unzipped folder)
git clone https://github.com/JanDaBaboon/CFRTP-SPIF-EVALUATION-TOOL.git
cd CFRTP-SPIF-EVALUATION-TOOL

# 2. Install dependencies (Python 3.10+)
python3 -m pip install -r requirements.txt      # macOS/Linux
py -3 -m pip install -r requirements.txt        # Windows

# 3. Run on a CAD + scan pair (py -3 instead of python3 on Windows)
python3 pipeline/spif_evaluator.py path/to/CAD.stl path/to/scan.stl \
    -o results/my_run --run-id my_run --flip-cad-z
```

See `docs/SETUP.md` for the full first-time setup (including a smoke test
with synthetic data) and `docs/OPERATION_MANUAL.md` for the step-by-step
run/check guide written for non-programmers.

`--flip-cad-z` is needed when the CAD describes the forming tool/cavity
(feature pointing in −Z) instead of the physical part. Most mold-side lab
CAD files need this flag; the synthetic test data in `pipeline/test_data/`
does not.

Each run produces a `<run_id>_viewer.html` in the output folder — open
it in any browser to inspect the scan and CAD interactively. This is the
primary inspection tool; the PNG figures are supplementary. The viewer
also embeds a guided crop/alignment process GIF, a plain-English quick
read, and a viewer-space next-trial setup grade/recommendation. Add
`--gif` to also generate a rotating GIF of the 3D heatmap for
presentations.

For a **thick or solid CAD** (a part drawn with material thickness, so it
has two nearly parallel shells), first extract the single target surface
with `pipeline/extract_cad_target_surface.py` and evaluate against that —
comparing against both shells makes the signed distance ambiguous.

## Product GUI

The `Product/` folder contains a user-facing desktop app, with fields for
feed rate, spindle speed, and temperature, file selectors/drop zones for
CAD and scan files, and a results folder picker.

**One pipeline, one temporary copy.** The pipeline in `pipeline/` is the
source of truth. `Product/pipeline/` is a copy of it with GUI-only
additions (config-file target bands, per-run CSVs); it exists because the
packaged app bundles its own files. `pipeline/test_product_pipeline_sync.py`
checks the two copies agree on version and measurement defaults.
TODO: make `Product/` import `pipeline/` directly instead of keeping a
copy, so a fix only ever has to be made once.

```bash
cd Product
python3 -m pip install -r requirements.txt   # py -3 on Windows
python3 gui.py                               # py -3 gui.py on Windows
```

Or double-click `Product/start_gui.command` (macOS) /
`Product/start_gui.bat` (Windows). See `Product/README.md` for details
and for building the packaged macOS/Windows apps.

## Comparing many runs

To compare a batch of runs (parameter sweeps, repeats), build
a one-row-per-run CSV from any folder of results:

```bash
python3 pipeline/build_runs_summary.py results/ -o results/runs_summary.csv
```

It reads every `<run_id>_results.json` it finds (research or Product
runs) and flattens the key metrics — RMSE, forming depth, within-±1 mm
share, yaw, ICP residual, process settings, and warnings — into one
table. Product GUI runs additionally maintain their own
`all_runs_summary.csv` automatically.

## Repo layout

```
CFRTP-SPIF-EVALUATION-TOOL/
├── pipeline/         Python source code (evaluator + tools + tests)
├── Product/          Desktop GUI app with its own pipeline copy
├── data/             Raw STL/PLY inputs (gitignored — too big for git)
├── results/          Created by runs; one folder per run (gitignored)
├── docs/             Setup guides and process notes
├── requirements.txt  Python dependencies
├── CHANGELOG.md      What changed in each version
└── README.md         You are here
```

## Documentation

- `docs/SETUP.md` — first-time setup on a new machine (macOS/Windows).
- `docs/OPERATION_MANUAL.md` — plain-language guide: run an evaluation,
  check whether the result is trustworthy, build the comparison table.
- `docs/SCAN_SETTINGS.md` — Einstar Rockit + EXStar Hub settings used.
- `docs/PIPELINE.md` — what each step of the pipeline does and why.
- `Product/README.md` — desktop app: run from source and build the
  downloadable macOS/Windows apps.
