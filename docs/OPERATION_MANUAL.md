# Operation Manual — Running a Final Scan Evaluation

This is the short, practical guide for collecting and checking final data.
It is written for the person running the scans, not for a programmer. Each
technical word is explained the first time it is used.

The goal of the pipeline is simple: it takes a **3D scan** of a formed part
and compares it to the **CAD model** (the digital design), then reports how
far the real part is from the design, in millimetres.

There are two ways to run it. They use the same math and give the same
numbers. Pick whichever is easier for you.

---

## Option A — The desktop app (easiest)

Use the app in the `Product/` folder.

1. Open the app:
   - **macOS**: double-click `Product/start_gui.command`, or in a
     terminal: `cd Product` then `python3 gui.py`.
   - **Windows**: double-click `Product/start_gui.bat`, or in a
     terminal: `cd Product` then `py -3 gui.py`.
   - (First time on a machine? Install the dependencies first — see
     `docs/SETUP.md` and `Product/README.md`.)
2. Drag in the **CAD file** (`.stl`) and the **scan file** (`.ply`/`.stl`).
3. Fill in the forming settings (feed rate, spindle speed, temperature).
4. Click **Evaluate**.
5. When it finishes, click **Open viewer** to inspect the result.

The app reads its settings from `Product/configure.txt`. The defaults are
already correct for our parts — you do not need to change anything for a
normal run.

> **One-time check before a final batch:** if you have an old
> `configure.txt` from before June 2026, delete it (or click **Reset
> settings** in the app) so it picks up the corrected defaults. The
> important lines should now read:
> ```
> post_icp_sheet_snap_max_ring_flatness_mm = 0.90
> post_icp_sheet_snap_max_abs_mm = 6.0
> ```
> If you still see `post_icp_sheet_snap_max_abs_mm = 1.25`, the file is
> the old one — reset it.

---

## Option B — The research command line

Use this for batches or when scripting. Run from the project root.
(On Windows, write `py -3` instead of `python3`. Quote any file path
that contains spaces.)

```
python3 pipeline/spif_evaluator.py CAD.stl SCAN.ply --flip-cad-z \
    -o results/2026-06-21_my_run
```

- **Always pass `--flip-cad-z` for our real lab CAD files.** Our CAD
  describes the mold cavity, not the physical part, so its up/down
  direction is reversed. (The synthetic test files in
  `pipeline/test_data/` are the exception — do *not* pass the flag there.)
- For a thick or solid CAD (a part drawn with material thickness, so it
  has two nearly parallel shells), first make a single comparison surface
  with `pipeline/extract_cad_target_surface.py` and evaluate against that.

Every run writes its own dated folder under `results/`.

---

## What to check first, in order

After a run, look at these in this order. The first one catches most
problems in a few seconds.

1. **`*_alignment_check.png`** — this shows the scan dots laid over the
   CAD outline after alignment. If the dots sit neatly on the outline,
   alignment worked. If they are clearly off to one side or floating
   away from the shape, alignment **failed** — do not trust the numbers.
   Common cause: the CAD up/down direction is wrong (the `--flip-cad-z`
   point above) or the part was scanned at a strong tilt.

2. **The red banner / warning.** The pipeline checks its own work. If
   alignment looks unreliable it prints a warning in the console, adds an
   `alignment_warning` block to the results file, and shows a **red
   banner** at the top of the viewer. A red banner means: re-check the
   alignment image before using the result.

3. **The HTML viewer (`*_viewer.html`).** Open it in any web browser.
   Rotate the part. The colors are the deviation from CAD: near zero
   (good) through to large (bad). Look for obvious shape mismatches.

4. **Forming depth.** The viewer's "Quick read" states the forming
   depth (how deep the part was actually formed) and its error against
   the target. This is usually the headline number for the report.

---

## Warning signs and what they mean

| What you see | What it means | What to do |
|---|---|---|
| Scan dots off the CAD outline in `*_alignment_check.png` | Alignment failed | Confirm `--flip-cad-z` was used; re-scan if the part was badly tilted |
| Red banner in the viewer | The pipeline thinks alignment is unreliable | Re-check the alignment image; do not report the numbers yet |
| Forming depth is several mm too high on an under-formed part | The sheet reference may not have snapped to the real sheet | See the sheet-snap note below |
| One side of a symmetric part scans noisier than the other | Uneven room lighting during scanning | Standardise the lighting and re-scan |

### The sheet-snap note (why depth used to be wrong)

The pipeline lines the part's flat surrounding sheet up with the CAD's
sheet, so depth is measured from the right zero. It only does this when
the ring it found is genuinely **flat** (a real sheet), and it ignores a
sloped ring (which would be a formed wall by mistake). This is the
ring-flatness check. Older versions instead rejected any large
correction, which made shallow / under-formed parts read too deep. The
current version fixes this in both the research pipeline and the
desktop app, so they now agree.

To confirm the sheet reference was applied on a batch, run the summary
(next section) and look at the `post_icp_sheet_snap_accepted` column.

---

## Building the cross-run comparison table

After a batch (for example a set of repeated specimens), make one table
with a row per run:

```
python3 pipeline/build_runs_summary.py results/ -o results/runs_summary.csv
```

Useful columns to scan for trust:

- `alignment_warning` — `True` means re-check that run before using it.
- `post_icp_sheet_snap_accepted` and `post_icp_sheet_snap_reject_reason`
  — whether the sheet-Z reference was applied, and if not, why.
- `forming_depth_mm` / `forming_depth_delta_mm` — the headline result.

The `surface_coverage_fraction` column is blank for current runs; the
coverage/"tear" audit was removed because it gave misleading results.

---

## If something looks wrong

Two more checks help with harder cases: `symmetry_residual_mm` in the
JSON (a value above ~0.3 mm on a symmetric part means either
misalignment or a systematic scan bias, such as uneven room lighting on
one side), and `*_heatmap_3d_raw.png` (all points before the outlier
filter — useful to see whether the filter removed real data).
`docs/PIPELINE.md` explains what each pipeline step does and why.
