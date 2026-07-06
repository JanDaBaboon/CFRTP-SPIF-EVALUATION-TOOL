# CFRTP SPIF Product GUI

This folder is the user-facing side of the project. It has its own copy
of the current pipeline plus a desktop GUI for repeated specimen runs.

## Run From Source

From this folder:

```bash
# macOS
python3 -m pip install -r requirements.txt
python3 gui.py

# Windows
py -3 -m pip install -r requirements.txt
py -3 gui.py
```

`tkinterdnd2` is included so CAD and scan files can be dragged into the
app. If drag-and-drop is not available on a machine, the Browse buttons
still work.

## Run

On macOS, you can also double-click `start_gui.command`. On Windows,
double-click `start_gui.bat` (install the dependencies once first, as
above).

Use the app to enter:

- feed rate in mm/min
- spindle speed in RPM
- temperature in degrees C
- results folder
- CAD STL file
- scan STL, PLY, ASC, or XYZ file

Click **Evaluate**. The app creates one dated run folder inside the
chosen results folder, runs the evaluator with the required CAD Z flip,
and saves the process inputs beside the normal pipeline outputs.

Use **Open Configuration** to edit `configure.txt` before a run. This
plain text file controls target bands, optional forming-height override,
scope/filter settings, alignment GIF output, and setup-suggestion search
settings. Use **Reset Configuration** to restore the default file.

The Product pipeline is set up for lab scans that may include extra
fixture or jig geometry. It first finds the dominant sheet plane, then
looks for a formed feature with a height similar to the CAD target before
cropping. If a run looks wrong, check the generated alignment PNG and
HTML viewer first.

The main browser viewer is:

```text
<run_folder>/<run_id>_viewer.html
```

In the viewer, click the embedded distribution or process-zone graph to
open it larger. Click outside it, press Escape, or click **Close** to
return to the normal view. The 3D deviation colors are blue for points
below CAD, green for points near CAD, and orange/red for points above
CAD. Hover a scan point to see the signed deviation and whether it is
above, below, or near the target. Turn on **Multi select** in the
deviation filter to combine several deviation bands at once.

The setup hint is written for the next forming setup direction. The
default `configure.txt` convention reverses viewer X/Y because the part
is flipped for scanning. If a fixture uses the opposite convention, set
`setup_machine_x_sign` and `setup_machine_y_sign` to `-1` or `1`.

For comparing many specimens, also check:

```text
<run_folder>/<run_id>_stats_card.png
<run_folder>/<run_id>_deviation_distribution.png
<run_folder>/<run_id>_process_zones.png
<run_folder>/<run_id>_alignment_process.gif
<run_folder>/<run_id>_run_summary.csv
<results_folder>/all_runs_summary.csv
```

The CSV files keep the process settings, forming depth, RMSE, P95,
within-tolerance percentages, surface-zone process signals, alignment
checks, and result status in a table that can be opened in Excel.

## Build Downloadable Apps

Build on the same operating system you want to distribute. A Mac build
creates a Mac app zip. A Windows build creates a Windows app zip.
A build made on an Apple Silicon Mac runs on Apple Silicon Macs; for an
Intel Mac, build on an Intel Mac (or run from source there).

```bash
# macOS
python3 -m pip install -r requirements-build.txt
python3 build_app.py

# Windows
py -3 -m pip install -r requirements-build.txt
py -3 build_app.py
```

These commands work from this `Product/` folder; from the repo root,
use `Product/requirements-build.txt` and `Product/build_app.py` instead
— both resolve their own paths.

The downloadable zip is written to:

```text
Product/release/
```

For GitHub releases, use the **Build Product App** workflow. It builds
both macOS and Windows artifacts and uploads them as downloadable zip
files. Download those zip files from the workflow run, then attach them
to a release.

Users do not need to install Python when they use the built app. They
only unzip the download and open the app.

This first build is not code-signed. On macOS, the user may need to
right-click the app and choose **Open** the first time.

## Development Note

The research pipeline in the repository root (`pipeline/`) is the source
of truth. `Product/pipeline/` is a copy with GUI-only additions, kept
because the packaged app bundles its own files. Two copies is not the
ideal setup (TODO: make the GUI import `pipeline/` directly so a fix
only has to be made once), so until then:

- Make pipeline changes in the root `pipeline/` first.
- Port them here, then run `python3 -m pytest
  pipeline/test_product_pipeline_sync.py -q` from the repo root — it
  fails if the two copies disagree on version or measurement defaults.
- Test the GUI with a real CAD and scan pair before release.
