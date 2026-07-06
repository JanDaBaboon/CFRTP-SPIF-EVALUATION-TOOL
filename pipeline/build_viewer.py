"""
build_viewer.py — self-contained interactive 3D viewer for one pipeline run.

Reads a *_visualcompare_pair.npz and the corresponding *_results.json and
produces a single HTML file using Plotly:
  - CAD as solid Mesh3d, with an opacity slider
  - Scan as Scatter3d, colored by signed deviation (blue/yellow/red, ±2 mm)
  - Both layers individually toggle-able via the Plotly legend
  - Camera at a useful isometric angle; fixed manual scene aspect
  - Inline HTML/CSS metrics panel mirroring stats_card.png
  - Embedded crop/alignment process GIF when the run produced one

The HTML is self-contained (Plotly.js and optional GIF embedded inline).
It opens in any browser with no install and no internet connection required.

Usage:
    python pipeline/build_viewer.py <run_id>_visualcompare_pair.npz \\
        <run_id>_results.json [-o output.html]

If -o is omitted the file is written to the same folder as the inputs,
named <run_id>_viewer.html.
"""
from __future__ import annotations

import argparse
import base64
import html as _html
import json
import warnings
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


SIGN_LEGEND_HTML = (
    "<strong>Sign convention:</strong><br>"
    "Red (+) = scan outside CAD wall (excess material)<br>"
    "Blue (−) = scan inside CAD wall (springback)"
)

# Re-use STATS_CARD_TARGETS / classifier from the pipeline module so the HTML
# viewer and the PNG card always agree on what's green/amber/red.
import sys as _sys
_sys.path.insert(0, str(Path(__file__).parent))
from spif_evaluator import (                  # noqa: E402
    STATS_CARD_TARGETS as _TARGETS,
    STATS_CARD_COLORS as _TARGET_COLORS,
    DEVIATION_PLOTLY_COLORSCALE as _DEVIATION_COLORSCALE,
    _classify_metric as _classify,
)


CAD_MESH_TRACE = 0
SCAN_DEVIATION_TRACE = 1
SCAN_SHAPE_TRACE = 2
SCAN_SHEET_TRACE = 3


def _esc(text) -> str:
    return _html.escape(str(text))


def _cad_mesh_for_viewer(
    cad_verts: np.ndarray,
    cad_faces: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return a continuous CAD mesh for Plotly.

    Earlier viewer versions downsampled by keeping every Nth triangle.
    That kept file size low, but STL meshes then looked like disconnected
    dots. For the current CAD size, welding duplicate STL vertices and
    keeping all faces gives a solid surface while staying practical.
    """
    if cad_faces is not None and len(cad_faces):
        faces = cad_faces.astype(np.int64, copy=False)
        verts = cad_verts
    else:
        faces = np.arange((len(cad_verts) // 3) * 3, dtype=np.int64).reshape(-1, 3)
        verts = cad_verts[:len(faces) * 3]

    used_verts, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    verts_used = verts[used_verts]
    faces_used = inverse.reshape(-1, 3)

    # Weld exact duplicate STL vertices so adjacent faces share vertices.
    verts_welded, inverse_weld = np.unique(verts_used, axis=0, return_inverse=True)
    faces_welded = inverse_weld[faces_used].astype(np.int32)
    return (
        verts_welded,
        faces_welded[:, 0],
        faces_welded[:, 1],
        faces_welded[:, 2],
    )


def _mirror_for_display(points: np.ndarray, mirror_x: bool = False,
                        mirror_y: bool = False) -> np.ndarray:
    mirrored = points.copy()
    if mirror_x:
        mirrored[:, 0] *= -1.0
    if mirror_y:
        mirrored[:, 1] *= -1.0
    return mirrored


def _sample_cad_points_for_viewer(
    cad_verts: np.ndarray,
    cad_faces: np.ndarray | None,
    n_samples: int = 12000,
) -> np.ndarray:
    """Sample a thin CAD target layer for the default viewer state."""
    if cad_faces is None or len(cad_faces) == 0:
        if len(cad_verts) <= n_samples:
            return cad_verts
        idx = np.linspace(0, len(cad_verts) - 1, n_samples).astype(int)
        return cad_verts[idx]

    faces = cad_faces.astype(np.int64, copy=False)
    v0 = cad_verts[faces[:, 0]]
    v1 = cad_verts[faces[:, 1]]
    v2 = cad_verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    if float(areas.sum()) <= 0:
        return cad_verts[:min(len(cad_verts), n_samples)]
    rng = np.random.default_rng(13)
    n = min(int(n_samples), max(1, len(faces) * 3))
    fi = rng.choice(len(faces), size=n, p=areas / areas.sum())
    u = rng.random(n)
    v = rng.random(n)
    over = u + v > 1.0
    u[over] = 1.0 - u[over]
    v[over] = 1.0 - v[over]
    w = 1.0 - u - v
    return w[:, None] * v0[fi] + u[:, None] * v1[fi] + v[:, None] * v2[fi]


def _fmt_mm(value, digits: int = 3, signed: bool = False) -> str:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(val):
        return "n/a"
    sign = "+" if signed else ""
    return f"{val:{sign}.{digits}f} mm"


def _finite_float(value) -> tuple[bool, float]:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return False, float("nan")
    return bool(np.isfinite(val)), val


def _viewer_interpretation_html(results: dict) -> str:
    dm = results.get("distance_metrics", {}) or {}
    pa = results.get("process_alignment") or {}
    rmse = dm.get("rmse_mm", float("nan"))
    mean = dm.get("mean_signed_mm", float("nan"))
    fd_delta = results.get("forming_depth_delta_mm", float("nan"))
    grade = pa.get("grade", "?") if pa.get("enabled") else "?"
    improvement = pa.get("predicted_rmse_improvement_mm", float("nan"))
    mean_ok, mean_val = _finite_float(mean)
    improvement_ok, improvement_val = _finite_float(improvement)
    fd_ok, _fd_val = _finite_float(fd_delta)

    rmse_cls = _classify(rmse, "rmse")
    if grade in ("A", "B") or rmse_cls == "green":
        result_line = "Good research specimen. The scan and CAD are aligned well enough to study the forming result."
    elif grade == "C" or rmse_cls == "amber":
        result_line = "Usable specimen, but the deviation pattern should be checked before comparing runs."
    else:
        result_line = "Review this run carefully. The shape or setup may be far enough from CAD to affect conclusions."

    if mean_ok:
        if mean_val < -0.25:
            sign_line = "Most points sit inside the CAD wall, which is the expected springback direction for SPIF parts."
        elif mean_val > 0.25:
            sign_line = "Most points sit outside the CAD wall, which suggests excess material or a setup offset."
        else:
            sign_line = "Positive and negative deviations are balanced, so there is little global signed bias."
    else:
        sign_line = "Signed deviation bias could not be summarized for this run."

    if pa.get("enabled") and improvement_ok:
        if abs(improvement_val) < 0.05:
            setup_line = "The lateral setup search found only a tiny RMSE change, so process springback is probably more important than XY setup for this scan."
        else:
            setup_line = "The lateral setup search found a visible improvement; use the recommendation below for the next trial."
    else:
        setup_line = "No lateral setup recommendation is available for this run."

    fd_line = (
        f"Forming depth error is {_fmt_mm(fd_delta, signed=True)} versus the CAD target."
        if fd_ok else
        "Forming depth error is not available for this run."
    )

    warning = results.get("alignment_warning") or {}
    warning_html = ""
    if warning.get("triggered"):
        warning_html = (
            '<div class="alignment-warning" style="margin:0 0 10px 0;'
            'padding:10px 12px;border-radius:8px;background:#fdecea;'
            'border:1px solid #c43a3a;color:#7a1f1f;font-size:13px;">'
            f'<b>Check alignment first.</b> {_esc(warning.get("message", ""))}'
            '</div>'
        )

    return f"""
  <section class="interpretation-card">
    <h2>Quick read</h2>
    {warning_html}
    <div class="read-grid">
      <div><b>Outcome</b><span>{_esc(result_line)}</span></div>
      <div><b>Shape bias</b><span>{_esc(sign_line)}</span></div>
      <div><b>Setup</b><span>{_esc(setup_line)}</span></div>
      <div><b>Depth</b><span>{_esc(fd_line)}</span></div>
    </div>
    <details class="rule-note">
      <summary>How this is decided</summary>
      <p>Outcome uses the A-F setup grade and RMSE target band. Shape bias uses mean signed deviation. Setup compares the best small XY shift against the current RMSE. Depth uses measured forming depth minus the CAD target.</p>
    </details>
</section>
"""


def _summary_description_html(results: dict) -> str:
    dm = results.get("distance_metrics", {}) or {}
    pa = results.get("process_alignment") or {}
    run_id = results.get("run_id", "?")
    cad_file = Path(results.get("cad_file", "?")).name
    scan_file = Path(results.get("scan_file", "?")).name
    grade = pa.get("grade", "n/a") if pa.get("enabled") else "n/a"
    rec = pa.get("recommendation", "No setup recommendation was generated.")
    mean = dm.get("mean_signed_mm", float("nan"))
    bias = "balanced"
    if np.isfinite(mean):
        if mean < -0.25:
            bias = "mostly inside the CAD wall, which is expected springback"
        elif mean > 0.25:
            bias = "mostly outside the CAD wall, which may indicate excess material or setup bias"
    summary = (
        f"{run_id}: {scan_file} was compared with {cad_file}. "
        f"The setup grade is {grade}. RMSE is {_fmt_mm(dm.get('rmse_mm', float('nan')))} "
        f"and P95 absolute deviation is {_fmt_mm(dm.get('p95_abs_mm', float('nan')))}. "
        f"The mean signed deviation is {_fmt_mm(mean, signed=True)}, so the scan is {bias}. "
        f"Forming depth error is {_fmt_mm(results.get('forming_depth_delta_mm', float('nan')), signed=True)} "
        f"relative to the CAD target. Next trial note: {rec}"
    )
    return f"""
  <section class="professor-card">
    <div class="professor-head">
      <h2>Summary Description</h2>
      <button type="button" class="copy-btn" data-copy-target="professor-summary">Copy</button>
    </div>
    <p id="professor-summary">{_esc(summary)}</p>
  </section>
"""


def _process_alignment_html(results: dict) -> str:
    pa = results.get("process_alignment") or {}
    if not pa or not pa.get("enabled"):
        return ""
    grade = pa.get("grade", "?")
    rec = pa.get("recommendation", "")
    shift = pa.get("display_shift_xy_mm", [float("nan"), float("nan")])
    improvement = pa.get("predicted_rmse_improvement_mm", float("nan"))
    best_rmse = pa.get("best_rmse_after_xy_shift_mm", float("nan"))
    machine = pa.get("machine_setup") or {}
    if machine.get("machine_direction_confirmed"):
        mshift = machine.get("machine_shift_xy_mm", [float("nan"), float("nan")])
        machine_html = (
            f'<div class="setup-machine ok">Machine-calibrated move: '
            f'CNC X {float(mshift[0]):+.2f} mm, CNC Y {float(mshift[1]):+.2f} mm.</div>'
        )
    else:
        machine_html = (
            '<div class="setup-machine warn"><b>Machine direction not confirmed.</b> '
            'This correction is in the viewer after the part was flipped for scanning. '
            'Use a marked corner or fiducial before treating it as CNC X/Y.</div>'
        )
    grade_cls = f"grade-{str(grade).lower()}"
    return f"""
  <section class="setup-card {grade_cls}">
    <div class="setup-grade">
      <span class="grade-label">Setup grade</span>
      <span class="grade-value">{_esc(grade)}</span>
    </div>
    <div class="setup-copy">
      <div class="setup-eyebrow">Next-trial setup hint</div>
      <strong>{_esc(rec)}</strong>
      <div class="setup-detail">
        Display shift: X {float(shift[0]):+.2f} mm, Y {float(shift[1]):+.2f} mm.
        Best predicted RMSE: {float(best_rmse):.3f} mm
        ({float(improvement):+.3f} mm change).
      </div>
      {machine_html}
    </div>
  </section>
"""


def _alignment_animation_html(results: dict, asset_dir: Path | None) -> str:
    info = results.get("alignment_process_animation") or {}
    filename = info.get("file")
    if not info.get("enabled") or not filename or asset_dir is None:
        return ""
    fallback = {
        "key": "all",
        "label": "Whole process",
        "description": "Full crop, coarse move, ICP, and measurement sequence.",
        "file": filename,
    }
    variants = info.get("variants") or [fallback]
    assets = []
    seen = set()
    for variant in variants:
        key = str(variant.get("key", "") or "").strip() or "all"
        if key in seen:
            continue
        seen.add(key)
        path = asset_dir / str(variant.get("file", filename))
        if not path.exists():
            continue
        assets.append({
            "key": key,
            "label": str(variant.get("label", key)),
            "description": str(variant.get("description", "")),
            "src": "data:image/gif;base64," + base64.b64encode(path.read_bytes()).decode("ascii"),
        })
    if not assets:
        return ""
    buttons = "".join(
        f'<button type="button" class="process-btn{" active" if i == 0 else ""}" '
        f'data-process="{_esc(item["key"])}">{_esc(item["label"])}</button>'
        for i, item in enumerate(assets)
    )
    asset_json = json.dumps(assets)
    return f"""
  <section class="process-animation">
    <h2>Crop and alignment process</h2>
    <div class="process-selector" aria-label="Process animation stage">
      {buttons}
    </div>
    <img id="process-gif" src="{assets[0]["src"]}"
         alt="Animated 3D view of scan cropping and alignment">
    <p id="process-caption">{_esc(assets[0]["description"])}</p>
    <script>
    (function () {{
      var assets = {asset_json};
      var img = document.getElementById('process-gif');
      var caption = document.getElementById('process-caption');
      var buttons = Array.prototype.slice.call(document.querySelectorAll('.process-btn'));
      if (!img || !buttons.length) return;
      function showProcess(key) {{
        var item = assets.find(function (a) {{ return a.key === key; }}) || assets[0];
        img.src = item.src;
        if (caption) caption.textContent = item.description || '';
        buttons.forEach(function (btn) {{
          btn.classList.toggle('active', btn.getAttribute('data-process') === item.key);
        }});
      }}
      buttons.forEach(function (btn) {{
        btn.addEventListener('click', function () {{ showProcess(btn.getAttribute('data-process')); }});
      }});
    }})();
    </script>
  </section>
"""


def _deviation_filter_html() -> str:
    bands = []
    edges = np.arange(-2.0, 2.0, 0.5)
    # Approximate the viewer colorscale for button swatches.
    swatches = ["#123f73", "#2d6fa9", "#6faed0", "#b6d6d2",
                "#eadb4f", "#e1a044", "#ca593f", "#a50026"]
    for i, lo in enumerate(edges):
        hi = lo + 0.5
        label = f"{lo:+.1f} to {hi:+.1f}"
        bands.append(
            f'<button type="button" class="dev-band" '
            f'data-lo="{lo:.1f}" data-hi="{hi:.1f}" '
            f'style="--band-color:{swatches[i]}">{label}</button>'
        )
    return f"""
  <div class="deviation-filter" aria-label="Deviation range filter">
    <div class="dev-filter-title">Deviation filter</div>
    <button type="button" class="dev-band clear active" data-clear="true">All</button>
    {"".join(bands)}
  </div>
"""


def _camera_presets_html() -> str:
    presets = [
        ("Iso", "iso"),
        ("Top", "top"),
        ("Front", "front"),
        ("Back", "back"),
        ("Left", "left"),
        ("Right", "right"),
    ]
    buttons = "".join(
        f'<button type="button" class="camera-btn{" active" if i == 0 else ""}" '
        f'data-camera="{key}">{label}</button>'
        for i, (label, key) in enumerate(presets)
    )
    return f"""
  <div class="camera-presets" aria-label="Camera presets">
    {buttons}
  </div>
"""


def _format_metrics_panel(results: dict, asset_dir: Path | None = None) -> str:
    """Build the inline metrics panel HTML. Same six blocks as stats_card.png."""
    dm    = results.get("distance_metrics", {})
    icp   = results.get("alignment", {}).get("icp", {})
    yaw   = results.get("alignment", {}).get("yaw", {})
    scope = results.get("scope", {})
    fs    = results.get("filter_summary", {})
    sym   = results.get("symmetry_residual_mm", float("nan"))
    radii = results.get("radius_cross_sections", []) or []
    fd_val    = results.get("forming_depth_mm", float("nan"))
    fd_target = results.get("forming_depth_target_mm", float("nan"))
    fd_delta  = results.get("forming_depth_delta_mm", float("nan"))
    run_id    = results.get("run_id", "?")
    cad_file  = Path(results.get("cad_file", "?")).name
    scan_file = Path(results.get("scan_file", "?")).name
    seed  = results.get("config", {}).get("random_seed", 0)
    version = results.get("__version__", "")

    def row(q, v, target, desc, key=None, num=None, mono_q=False):
        """One table row with optional classification (green/amber/red)."""
        cls = _classify(num, key) if key else "neutral"
        dot_color = _TARGET_COLORS[cls]
        dot = (f"<span class='dot' style='background:{dot_color}'></span>"
               if key or cls != "neutral"
               else "<span class='dot' style='background:#d8d8d8'></span>")
        q_cls = "q mono" if mono_q else "q"
        return (f"<tr>"
                f"<td class='{q_cls}'>{_esc(q)}</td>"
                f"<td class='v'>{dot}{_esc(v)}</td>"
                f"<td class='t'>{_esc(target) if target else ''}</td>"
                f"<td class='d'>{_esc(desc)}</td>"
                f"</tr>")

    def headline(val, unit, label, key, num):
        cls = _classify(num, key) if key else "neutral"
        return (f"<div class='hl {cls}'>"
                f"<div class='hl-val'>{_esc(val)}</div>"
                f"<div class='hl-unit'>{_esc(unit)}</div>"
                f"<div class='hl-lbl'>{_esc(label)}</div></div>")

    # (key, q, v, target_text, desc) — key drives the colored marker.
    distance_rows = [
        (None,            "Number of points",     f"{dm.get('n_points', 0):,}", "",
         "Measured points used for the metrics."),
        ("mean_signed",   "Mean signed (mm)",     f"{dm.get('mean_signed_mm', float('nan')):+.3f}",
         _TARGETS["mean_signed"]["text"],
         "Average signed deviation. Positive = scan biased outside CAD."),
        ("median_signed", "Median signed (mm)",   f"{dm.get('median_signed_mm', float('nan')):+.3f}",
         _TARGETS["median_signed"]["text"],
         "Middle deviation; robust to outliers."),
        ("std",           "Std (mm)",             f"{dm.get('std_mm', float('nan')):.3f}",
         _TARGETS["std"]["text"],
         "Spread of deviations around the mean."),
        ("rmse",          "RMSE (mm)",            f"{dm.get('rmse_mm', float('nan')):.3f}",
         _TARGETS["rmse"]["text"],
         "Typical deviation magnitude. Lower = closer to CAD."),
        ("mad",           "MAD (mm)",             f"{dm.get('mad_mm', float('nan')):.3f}",
         _TARGETS["mad"]["text"],
         "Median absolute deviation; robust spread."),
        ("p95",           "P95 |dev| (mm)",       f"{dm.get('p95_abs_mm', float('nan')):.3f}",
         _TARGETS["p95"]["text"],
         "95% of points lie within this distance of the target CAD surface."),
        ("p99",           "P99 |dev| (mm)",       f"{dm.get('p99_abs_mm', float('nan')):.3f}",
         _TARGETS["p99"]["text"],
         "99% of points lie within this distance of the target CAD surface."),
    ]

    sym_enabled = bool((results.get("symmetry") or {}).get("enabled"))
    sym_ok, sym_val = _finite_float(sym)
    sym_value = f"{sym_val:.3f}" if sym_enabled and sym_ok else "n/a"
    sym_target = _TARGETS["symmetry"]["text"] if sym_enabled and sym_ok else ""
    sym_desc = (
        "RMS of (deviation - deviation rotated 90 deg). Near zero = symmetric, well-aligned."
        if sym_enabled else
        "Optional shape-specific check. Enable only for fourfold-symmetric CAD."
    )
    sym_num = sym_val if sym_enabled and sym_ok else None

    align_rows = [
        ("icp_rmse", "ICP RMSE (mm)",          f"{icp.get('rmse', float('nan')):.3f}",
         _TARGETS["icp_rmse"]["text"],
         "Best-fit alignment residual; lower = closer overlap.",
         icp.get("rmse")),
        (None,       "ICP iterations",         f"{icp.get('iters', 0)}", "",
         "Refinement steps until alignment converged.", None),
        (None,       "Best yaw angle (deg)",   f"{yaw.get('best_angle_deg', float('nan')):.0f}", "",
         "Rotation around bump axis with lowest alignment error.", None),
        ("symmetry" if sym_enabled else None, "Symmetry residual (mm)", sym_value,
         sym_target, sym_desc, sym_num),
    ]

    scope_rows = [
        ("n_before_scope",     f"{scope.get('n_before_scope', 0):,}",
         "Aligned scan points before any scope filter."),
        ("n_z_excluded",       f"{scope.get('n_z_excluded', 0):,}",
         "Sheet points removed for sitting below the bump base (Z filter)."),
        ("n_xy_excluded",      f"{scope.get('n_xy_excluded', 0):,}",
         "Points removed for lying outside the bump XY footprint."),
        ("n_outliers_dropped", f"{fs.get('n_dropped', 0):,}",
         "Points removed by the post-alignment ±max-deviation filter."),
        ("n_kept",             f"{fs.get('n_kept', 0):,}",
         "Points retained for the final metrics."),
    ]
    def cs_row(r):
        cls = _classify(r["delta_r_mm"], "delta_r")
        dot_color = _TARGET_COLORS[cls]
        return ("<tr>"
                f"<td class='mono'>{r['z_level_mm']:.2f}</td>"
                f"<td class='mono'>{r['scan_radius_mm']:.3f}</td>"
                f"<td class='mono'>{r['cad_radius_mm']:.3f}</td>"
                f"<td class='mono'>"
                f"<span class='dot' style='background:{dot_color}'></span>"
                f"{r['delta_r_mm']:+.3f}"
                f"</td></tr>")

    cs_rows = "\n".join(cs_row(r) for r in radii)
    cross_section_html = ""
    if radii:
        cross_section_html = f"""
  <section>
    <h2>Springback cross-sections</h2>
    <div class='cs-target'>Δr target: {_esc(_TARGETS['delta_r']['text'])}</div>
    <table class="cs">
      <thead><tr><th>Z (mm)</th><th>Scan radius (mm)</th>
                 <th>CAD radius (mm)</th><th>Δr (mm)</th></tr></thead>
      <tbody>{cs_rows}</tbody>
    </table>
  </section>
"""

    rmse_v   = dm.get("rmse_mm")
    mean_v   = dm.get("mean_signed_mm")
    median_v = dm.get("median_signed_mm")
    headlines_html = "".join([
        headline(f"{dm.get('rmse_mm', float('nan')):.3f}",          "mm", "RMSE",
                 "rmse",          rmse_v),
        headline(f"{dm.get('p95_abs_mm', float('nan')):.3f}",       "mm", "P95 |dev|",
                 "p95",           dm.get("p95_abs_mm")),
        headline(f"{dm.get('mean_signed_mm', float('nan')):+.3f}",  "mm", "Mean signed",
                 "mean_signed",   mean_v),
        headline(f"{dm.get('median_signed_mm', float('nan')):+.3f}", "mm", "Median signed",
                 "median_signed", median_v),
    ])

    distance_html = "\n".join(
        row(q, v, t, d, key=k,
            num=dm.get({"rmse":"rmse_mm","mean_signed":"mean_signed_mm",
                        "median_signed":"median_signed_mm","std":"std_mm",
                        "mad":"mad_mm","p95":"p95_abs_mm","p99":"p99_abs_mm"
                       }.get(k, k)) if k else None)
        for k, q, v, t, d in distance_rows
    )
    align_html = "\n".join(
        row(q, v, t, d, key=k, num=n) for k, q, v, t, d, n in align_rows
    )
    scope_html = "\n".join(
        row(q, v, "", d, mono_q=True) for q, v, d in scope_rows
    )

    if np.isfinite(fd_val):
        fd_value_str = f"{fd_val:.3f}"
    else:
        fd_value_str = "n/a"
    forming_depth_html = row(
        "Forming depth (mm)", fd_value_str,
        _TARGETS["forming_depth"]["text"],
        "Maximum height the bump reached above the sheet plane, "
        "compared to the CAD target (bump_height_mm).",
        key="forming_depth", num=fd_delta,
    )

    color_key_html = (
        "<div class='color-key'>"
        "<b>Color key:</b>"
        f"<span><span class='dot' style='background:{_TARGET_COLORS['green']}'></span>within target</span>"
        f"<span><span class='dot' style='background:{_TARGET_COLORS['amber']}'></span>acceptable, watch</span>"
        f"<span><span class='dot' style='background:{_TARGET_COLORS['red']}'></span>outside target</span>"
        "</div>"
    )

    version_line = (f"<span class='ver'>v{_esc(version)}</span>"
                    if version else "")
    interpretation_html = _viewer_interpretation_html(results)
    professor_html = _summary_description_html(results)
    process_html = _process_alignment_html(results)
    animation_html = _alignment_animation_html(results, asset_dir)

    return f"""
<aside class="metrics-panel">
  <header class="card-header">
    <h1>Run summary — {_esc(run_id)} {version_line}</h1>
    <div class="meta">
      <div><span class="lbl">Scan:</span> <span class="mono">{_esc(scan_file)}</span></div>
      <div><span class="lbl">CAD:</span>  <span class="mono">{_esc(cad_file)}</span></div>
      <div><span class="lbl">Seed:</span> <span class="mono">{_esc(seed)}</span></div>
    </div>
    {color_key_html}
  </header>

  <section class="headlines">{headlines_html}</section>
  {interpretation_html}
  {professor_html}
  {process_html}
  {animation_html}

  <section>
    <h2>Forming depth</h2>
    <table>
      <thead><tr><th>Quantity (unit)</th><th>Value</th>
                 <th>Target</th><th>What it means</th></tr></thead>
      <tbody>{forming_depth_html}</tbody>
    </table>
  </section>

  <section>
    <h2>Distance metrics</h2>
    <table>
      <thead><tr><th>Quantity (unit)</th><th>Value</th>
                 <th>Target</th><th>What it means</th></tr></thead>
      <tbody>{distance_html}</tbody>
    </table>
  </section>

  <section>
    <h2>Alignment quality</h2>
    <table>
      <thead><tr><th>Quantity (unit)</th><th>Value</th>
                 <th>Target</th><th>What it means</th></tr></thead>
      <tbody>{align_html}</tbody>
    </table>
  </section>

  <section>
    <h2>Scope accounting</h2>
    <table>
      <thead><tr><th>Quantity</th><th>Value</th>
                 <th></th><th>What it means</th></tr></thead>
      <tbody>{scope_html}</tbody>
    </table>
  </section>

  {cross_section_html}

  <footer class="sign-legend">{SIGN_LEGEND_HTML}</footer>
</aside>
"""


_VIEWER_CSS = """
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; height: 100%; overflow: hidden;
             font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
                          Roboto, "Helvetica Neue", Arial, sans-serif;
             color: #222; background: #eef3f7; }
.viewer-container { display: flex; flex-direction: row;
                    align-items: stretch; height: 100vh; overflow: hidden; }
.plot-area { flex: 1 1 auto; min-width: 0; height: 100vh;
             background: #fbfcfd; display: flex; flex-direction: column;
             overflow: hidden; }
.viewer-controls { flex: 0 0 auto; display: flex; align-items: center;
                   gap: 10px; min-height: 58px; padding: 8px 16px 8px 18px;
                   border-bottom: 1px solid #dfe6ef;
                   background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
                   color: #1f3556; font-size: 13px; flex-wrap: wrap; }
.viewer-title { margin-right: auto; min-width: 220px; padding-left: 10px;
                border-left: 4px solid #55b8a5; }
.viewer-title strong { display: block; font-size: 14px; line-height: 1.15; }
.viewer-title span { display: block; color: #68758a; font-size: 11px;
                     margin-top: 2px; }
.viewer-controls input[type="range"] { width: 150px; accent-color: #55b8a5;
                                       vertical-align: middle; }
.viewer-controls output { min-width: 36px; text-align: right;
                          font-variant-numeric: tabular-nums; }
.mode-group { display: inline-flex; gap: 2px; padding: 2px;
              background: #eef2f6; border: 1px solid #d8e0ea;
              border-radius: 6px; }
.mode-btn { border: 0; border-radius: 5px; padding: 5px 8px;
            background: transparent; color: #25364f; font-size: 12px;
            cursor: pointer; }
.mode-btn:hover { background: #dfe7f1; }
.mode-btn.active { background: #1f3556; color: white;
                   box-shadow: 0 1px 2px rgba(22, 36, 55, 0.24); }
.theme-toggle { border: 1px solid #cbd5e1; background: #ffffff;
                color: #25364f; border-radius: 6px; padding: 5px 8px;
                font-size: 12px; font-weight: 650; cursor: pointer; }
.theme-toggle:hover { background: #eef2f6; }
.opacity-control { display: inline-flex; align-items: center; gap: 10px;
                   white-space: nowrap; flex: 0 0 auto; }
.plot-holder { position: relative; flex: 1 1 auto; min-height: 0; overflow: hidden; }
.plot-holder .plotly-graph-div { width: 100%; height: 100%; }
.camera-presets { position: absolute; left: 18px; bottom: 16px;
                  display: flex; gap: 5px; flex-wrap: wrap;
                  max-width: 420px; z-index: 5; }
.camera-btn { border: 1px solid #d7dee7; background: rgba(255,255,255,0.92);
              color: #25364f; border-radius: 5px; padding: 4px 7px;
              font-size: 11px; font-weight: 650; cursor: pointer; }
.camera-btn.active { background: #1f3556; border-color: #1f3556; color: white; }
.deviation-filter { flex: 0 0 auto; display: flex; align-items: center;
                    gap: 6px; min-height: 38px;
                    padding: 6px 16px 7px 18px;
                    background: linear-gradient(180deg, #f9fbfd 0%, #f2f6fa 100%);
                    border-bottom: 1px solid #dfe6ef;
                    overflow-x: auto; scrollbar-width: thin; }
.dev-filter-title { flex: 0 0 auto; color: #1f3556;
                    font-size: 11px; font-weight: 800;
                    letter-spacing: 0.02em; margin-right: 4px; }
.dev-band { flex: 0 0 auto; display: inline-flex; align-items: center;
            min-height: 24px; margin: 0; padding: 4px 10px 4px 20px;
            border: 1px solid #d5dee9; border-radius: 999px;
            background: #ffffff; color: #26364f; text-align: left;
            font-size: 10.5px; font-weight: 700; cursor: pointer;
            position: relative; font-variant-numeric: tabular-nums;
            box-shadow: 0 1px 2px rgba(31, 53, 86, 0.06); }
.dev-band::before { content: ""; position: absolute; left: 5px; top: 50%;
                    width: 8px; height: 8px; border-radius: 999px;
                    transform: translateY(-50%);
                    background: var(--band-color, #9aa3ad); }
.dev-band.clear { padding-left: 12px; padding-right: 12px; text-align: center; }
.dev-band.clear::before { display: none; }
.dev-band:hover { border-color: #9fb0c4; background: #f8fafc; }
.dev-band.active { background: #1f3556; border-color: #1f3556; color: #ffffff;
                   box-shadow: 0 2px 5px rgba(31, 53, 86, 0.18); }
.metrics-panel { flex: 0 0 500px; max-width: 500px;
                 padding: 18px 22px 22px; overflow-y: auto; height: 100vh;
                 border-left: 1px solid #d6dee9; background: #fcfcfb;
                 font-size: 13px; line-height: 1.4; }
@media (max-width: 1100px) {
  html, body { overflow: auto; }
  .viewer-container { flex-direction: column; height: auto;
                      overflow: visible; }
  .plot-area { height: 65vh; min-height: 480px; }
  .metrics-panel { flex: 0 0 auto; max-width: none; height: auto;
                   border-left: none; border-top: 1px solid #e5e5e5; }
}
.card-header h1 { font-size: 18px; margin: 0 0 6px 0; color: #1f2937;
                  letter-spacing: 0; }
.card-header .ver { color: #888; font-weight: 400; font-size: 13px; }
.card-header .meta { color: #555; font-size: 12px; margin-bottom: 8px; }
.card-header .meta .lbl { color: #888; }
.color-key { display: flex; gap: 12px; flex-wrap: wrap;
             font-size: 11.5px; color: #444; margin: 6px 0 10px 0;
             padding: 6px 8px; background: #fafafa;
             border: 1px solid #eee; border-radius: 4px; }
.color-key b { color: #333; margin-right: 4px; }
.color-key .dot { display: inline-block; width: 9px; height: 9px;
                  border-radius: 50%; vertical-align: middle;
                  margin-right: 5px; }
.metrics-panel h2 { font-size: 13px; margin: 14px 0 4px 0;
                    border-bottom: 1px solid #ddd; padding-bottom: 2px; }
.metrics-panel section { margin-top: 8px; }
.headlines { display: grid; grid-template-columns: repeat(2, 1fr);
             gap: 6px; margin: 8px 0 4px 0; }
.hl { background: #f4f6f8; border-radius: 6px;
      padding: 8px 10px; text-align: center;
      border-left: 4px solid #b0b0b0;
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.72); }
.hl.green  { border-left-color: #4a9d4a; }
.hl.amber  { border-left-color: #d49a30; }
.hl.red    { border-left-color: #c43a3a; }
.hl-val  { font-size: 22px; font-weight: 700; line-height: 1.1; }
.hl-unit { font-size: 11px; color: #666; }
.hl-lbl  { font-size: 11px; color: #444; margin-top: 2px; }
.interpretation-card { margin: 10px 0 8px 0; padding: 10px 11px;
                       background: #fbfcfe; border: 1px solid #dfe6ef;
                       border-radius: 6px; }
.interpretation-card h2 { margin-top: 0; }
.read-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px 12px; }
.read-grid div { min-width: 0; }
.read-grid b { display: block; color: #1f3556; font-size: 11px;
                text-transform: uppercase; letter-spacing: 0.02em;
                margin-bottom: 2px; }
.read-grid span { display: block; color: #3d4654; font-size: 11.5px;
                  line-height: 1.35; }
.rule-note { margin-top: 8px; padding-top: 7px;
             border-top: 1px solid #e2e7ef; color: #536071;
             font-size: 11.5px; }
.rule-note summary { cursor: pointer; font-weight: 650; color: #1f3556; }
.rule-note p { margin: 5px 0 0; line-height: 1.35; }
.professor-card { margin: 10px 0 8px; padding: 10px 11px;
                  background: #f7fbfa; border: 1px solid #d7e7e2;
                  border-left: 4px solid #55b8a5; border-radius: 7px; }
.professor-head { display: flex; align-items: center; gap: 8px;
                  border-bottom: 1px solid #dfe9e6; padding-bottom: 4px;
                  margin-bottom: 6px; }
.professor-head h2 { margin: 0; border-bottom: 0; padding-bottom: 0; }
.copy-btn { margin-left: auto; border: 1px solid #c8d9d5;
            background: #ffffff; color: #1f3556; border-radius: 5px;
            padding: 4px 8px; font-size: 10.5px; font-weight: 700;
            cursor: pointer; }
.copy-btn:hover { background: #edf6f3; }
.copy-btn.copied { background: #1f3556; border-color: #1f3556;
                   color: #ffffff; }
.professor-card p { margin: 0; color: #334155; font-size: 11.5px;
                    line-height: 1.42; }
.setup-card { display: flex; gap: 10px; align-items: stretch;
              margin: 10px 0 8px 0; padding: 10px;
              background: #f8fbf8; border: 1px solid #dfe7df;
              border-left: 5px solid #9aa3ad; border-radius: 6px; }
.setup-card.grade-a { border-left-color: #2f8f4e; }
.setup-card.grade-b { border-left-color: #5ba85a; }
.setup-card.grade-c { border-left-color: #d49a30; }
.setup-card.grade-d { border-left-color: #d06f2f; }
.setup-card.grade-f { border-left-color: #c43a3a; }
.setup-grade { flex: 0 0 76px; display: flex; flex-direction: column;
               justify-content: center; align-items: center;
               border-right: 1px solid #e2e2e2; padding-right: 8px; }
.grade-label { font-size: 10px; color: #666; text-transform: uppercase;
               letter-spacing: 0.02em; }
.grade-value { font-size: 38px; line-height: 1; font-weight: 800; }
.setup-copy { flex: 1 1 auto; font-size: 12px; line-height: 1.35; }
.setup-eyebrow { color: #52705a; font-size: 10.5px; font-weight: 700;
                 text-transform: uppercase; letter-spacing: 0.03em;
                 margin-bottom: 2px; }
.setup-detail { margin-top: 5px; color: #666; font-size: 11px;
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas,
                             "DejaVu Sans Mono", monospace; }
.setup-machine { margin-top: 7px; padding: 6px 7px; border-radius: 5px;
                 font-size: 11px; line-height: 1.32; }
.setup-machine.warn { background: #fff8e8; border: 1px solid #ead59c;
                      color: #5a4720; }
.setup-machine.ok { background: #eef8ef; border: 1px solid #bad9bf;
                    color: #294f30; }
.process-animation { padding: 10px 0 2px; }
.process-animation h2 { margin-top: 0; }
.process-selector { display: grid; grid-template-columns: repeat(3, 1fr);
                    gap: 5px; margin: 2px 0 8px; }
.process-btn { text-align: center; padding: 5px 6px;
               background: #eef2f6; color: #24364f;
               border: 1px solid #d8e0ea; border-radius: 5px;
               font-size: 10.5px; font-weight: 650; cursor: pointer; }
.process-btn:hover { background: #e2e9f2; }
.process-btn.active { color: #ffffff; background: #1f3556;
                      border-color: #1f3556;
                      box-shadow: 0 1px 2px rgba(22, 36, 55, 0.24); }
.process-animation img { display: block; width: 100%; height: auto;
                         border: 1px solid #dce3ec; border-radius: 6px;
                         background: #fafafa;
                         box-shadow: 0 1px 3px rgba(31, 53, 86, 0.10); }
.process-animation p { margin: 6px 1px 2px; color: #5d6878;
                       font-size: 11.5px; line-height: 1.35; }
table { width: 100%; border-collapse: collapse; font-size: 12px;
        table-layout: fixed; }
th, td { text-align: left; padding: 3px 6px;
         vertical-align: top; border-bottom: 1px solid #f0f0f0;
         word-break: normal; overflow-wrap: anywhere; }
th { color: #555; font-weight: 600; border-bottom: 1px solid #ccc;
     font-size: 11.5px; }
td.q { white-space: normal; width: 28%; }
td.v { white-space: normal; text-align: right; width: 18%;
       padding-right: 8px; }
td.v .dot { float: left; margin-top: 4px; margin-right: 4px; }
td.t { white-space: normal; color: #555; width: 18%;
       font-size: 11.5px; }
td.d { color: #555; font-style: italic; width: 36%; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas,
                     "DejaVu Sans Mono", monospace; }
table.cs th, table.cs td { text-align: right; }
table.cs th:first-child, table.cs td:first-child { text-align: left; }
table.cs td { width: 25%; padding: 3px 6px; }
table.cs td .dot { float: none; vertical-align: middle;
                   margin-right: 4px; margin-top: 0; }
.cs-target { font-size: 11.5px; color: #666; font-style: italic;
             margin: 4px 0; }
td.empty { color: #999; font-style: italic; text-align: left; }
.sign-legend { margin-top: 14px; padding: 8px 10px;
               background: #f4f4f4; border: 1px solid #ddd;
               border-radius: 6px; font-size: 11.5px; line-height: 1.45;
               color: #333; }
@media (max-width: 520px) {
  .read-grid { grid-template-columns: 1fr; }
  .headlines { grid-template-columns: 1fr; }
  .process-selector { grid-template-columns: 1fr 1fr; }
  .deviation-filter { padding-left: 12px; padding-right: 12px; }
}
body.theme-dark { color: #e8edf5; background: #111827; }
body.theme-dark .plot-area { background: #111827; }
body.theme-dark .viewer-controls {
  background: linear-gradient(180deg, #172033 0%, #111827 100%);
  border-bottom-color: #273449; color: #e8edf5;
}
body.theme-dark .deviation-filter {
  background: linear-gradient(180deg, #111827 0%, #0f172a 100%);
  border-bottom-color: #273449;
}
body.theme-dark .viewer-title span,
body.theme-dark .card-header .meta,
body.theme-dark .hl-unit,
body.theme-dark .hl-lbl,
body.theme-dark .setup-detail,
body.theme-dark .process-animation p,
body.theme-dark td.d,
body.theme-dark td.t { color: #aab7ca; }
body.theme-dark .mode-group,
body.theme-dark .color-key,
body.theme-dark .hl,
body.theme-dark .interpretation-card,
body.theme-dark .professor-card,
body.theme-dark .setup-card,
body.theme-dark .process-btn,
body.theme-dark .sign-legend,
body.theme-dark .camera-btn,
body.theme-dark .theme-toggle {
  background: #172033; border-color: #2d3a50; color: #e8edf5;
}
body.theme-dark .mode-btn,
body.theme-dark .copy-btn { color: #e8edf5; }
body.theme-dark .mode-btn:hover,
body.theme-dark .process-btn:hover,
body.theme-dark .theme-toggle:hover,
body.theme-dark .dev-band:hover { background: #22304a; }
body.theme-dark .mode-btn.active,
body.theme-dark .process-btn.active,
body.theme-dark .camera-btn.active,
body.theme-dark .dev-band.active { background: #55b8a5; border-color: #55b8a5; color: #0f172a; }
body.theme-dark .metrics-panel { background: #0f172a; border-left-color: #273449; }
body.theme-dark .card-header h1,
body.theme-dark .metrics-panel h2,
body.theme-dark .read-grid b,
body.theme-dark .professor-card p,
body.theme-dark .dev-filter-title { color: #e8edf5; }
body.theme-dark .read-grid span,
body.theme-dark .rule-note,
body.theme-dark .rule-note p,
body.theme-dark .color-key,
body.theme-dark .color-key b,
body.theme-dark .hl-val,
body.theme-dark .setup-copy,
body.theme-dark .setup-eyebrow,
body.theme-dark .setup-detail,
body.theme-dark .card-header .meta .lbl { color: #dbe5f2; }
body.theme-dark .rule-note summary { color: #8ee0d0; }
body.theme-dark .hl { box-shadow: inset 0 1px 0 rgba(255,255,255,0.08); }
body.theme-dark .dev-band { background: #0f172a; border-color: #2d3a50; color: #e8edf5; }
body.theme-dark th, body.theme-dark td { border-bottom-color: #273449; }
"""


def build_viewer_html(
    npz_path: str | Path,
    json_path: str | Path,
    output_html: str | Path,
) -> None:
    """Write a self-contained interactive HTML viewer for one pipeline run."""
    npz_path = Path(npz_path)
    json_path = Path(json_path)
    output_html = Path(output_html)

    # ---- load JSON metadata ---------------------------------------------
    with open(json_path) as f:
        results = json.load(f)
    run_id = results.get("run_id", npz_path.stem)
    rmse_mm = results.get("distance_metrics", {}).get("rmse_mm", float("nan"))
    mirror_x = results.get("config", {}).get("visualization_mirror_x", True)
    mirror_y = results.get("config", {}).get("visualization_mirror_y", True)

    # ---- load NPZ -------------------------------------------------------
    npz = np.load(npz_path)
    scan = npz["scan_aligned"].astype(np.float64)       # (N, 3)
    cad_verts = npz["cad_vertices"].astype(np.float64)
    cad_faces = (npz["cad_faces"].astype(np.int32)
                 if "cad_faces" in npz else None)
    if mirror_x or mirror_y:
        scan = _mirror_for_display(scan, mirror_x, mirror_y)
        cad_verts = _mirror_for_display(cad_verts, mirror_x, mirror_y)
        if (mirror_x ^ mirror_y) and cad_faces is not None and len(cad_faces):
            cad_faces = cad_faces[:, [0, 2, 1]]

    # v0.8.7: when an in_scope mask is present, split the scan into two
    # traces: bump (colored by signed deviation) and sheet (flat grey).
    # The previous single-trace render colored every scan point — including
    # sheet points outside the CAD bump's XY footprint — by their nearest-
    # CAD distance, which is meaningless for sheet points and produced a
    # saturated-red ring around the bump.
    if "in_scope" in npz and len(npz["in_scope"]) == len(scan):
        in_scope = npz["in_scope"].astype(bool)
    else:
        in_scope = np.ones(len(scan), dtype=bool)

    if "d_signed" in npz and len(npz["d_signed"]) == len(scan):
        d_signed = npz["d_signed"].astype(np.float64)
        bump_color_arg = d_signed[in_scope]
        colorbar = dict(
            title=dict(text="Signed deviation (mm)", side="right"),
            x=0.955,
            xanchor="left",
            thickness=15,
            len=0.7,
        )
        bump_marker_extra = dict(
            colorscale=_DEVIATION_COLORSCALE,
            cmin=-2.0,
            cmax=2.0,
            colorbar=colorbar,
        )
    else:
        warnings.warn(
            f"{npz_path.name}: no 'd_signed' field — scan shown in flat grey. "
            "Re-run the pipeline (v0.5.0+) to get deviation colours."
        )
        bump_color_arg = "grey"
        bump_marker_extra = {}

    scan_bump = scan[in_scope]
    scan_sheet = scan[~in_scope]

    # ---- prepare continuous CAD mesh ------------------------------------
    cad_ds, i_idx, j_idx, k_idx = _cad_mesh_for_viewer(cad_verts, cad_faces)

    # ---- compute combined scene bounds ---------------------------------
    # Locking xaxis/yaxis/zaxis range to the union of scan + CAD bounds
    # keeps the camera framing identical across {Scan only, CAD only,
    # both, neither} toggle states. Without this, deselecting the Scan
    # trace lets Plotly re-derive ranges from the lone Mesh3d, shifting
    # the eye and making the scene appear empty.
    # v0.8.7: derive bounds from bump + CAD only (sheet is hidden by
    # default so including it makes the camera over-zoomed out and the
    # bump look small). User can still toggle the sheet on via the legend.
    pad = 1.0  # mm of margin around the data
    bounds_parts = [scan_bump if len(scan_bump) else scan, cad_ds]
    all_pts = np.vstack(bounds_parts)
    x_lo, y_lo, z_lo = all_pts.min(axis=0) - pad
    x_hi, y_hi, z_hi = all_pts.max(axis=0) + pad
    dx = float(x_hi - x_lo)
    dy = float(y_hi - y_lo)
    dz = float(z_hi - z_lo)
    aspect_base = max(dx, dy, dz)
    aspect_ratio = dict(
        x=dx / aspect_base,
        y=dy / aspect_base,
        z=max(dz / aspect_base, 0.42),
    )
    scene_lock = {
        "scene.xaxis.range": [float(x_lo), float(x_hi)],
        "scene.yaxis.range": [float(y_lo), float(y_hi)],
        "scene.zaxis.range": [float(z_lo), float(z_hi)],
        "scene.xaxis.autorange": False,
        "scene.yaxis.autorange": False,
        "scene.zaxis.autorange": False,
        "scene.aspectmode": "manual",
        "scene.aspectratio": aspect_ratio,
        "scene.domain.x": [0.0, 0.88],
        "scene.domain.y": [0.0, 1.0],
    }

    # ---- build figure ---------------------------------------------------
    fig = go.Figure()

    fig.add_trace(go.Mesh3d(
        x=cad_ds[:, 0], y=cad_ds[:, 1], z=cad_ds[:, 2],
        i=i_idx, j=j_idx, k=k_idx,
        color="#55b8a5",
        opacity=0.16,
        flatshading=False,
        name="CAD mesh (context)",
        legendrank=2,
        visible="legendonly",
        showlegend=True,
        hoverinfo="skip",
        lighting=dict(ambient=0.45, diffuse=0.85, specular=0.12, roughness=0.65),
        lightposition=dict(x=100, y=200, z=150),
    ))

    fig.add_trace(go.Scatter3d(
        x=scan_bump[:, 0], y=scan_bump[:, 1], z=scan_bump[:, 2],
        mode="markers",
        name="Scan (bump)",
        legendrank=1,
        customdata=(bump_color_arg if isinstance(bump_color_arg, np.ndarray) else None),
        marker=dict(
            size=2,
            color=bump_color_arg,
            opacity=0.85,
            **bump_marker_extra,
        ),
    ))

    fig.add_trace(go.Scatter3d(
        x=scan_bump[:, 0], y=scan_bump[:, 1], z=scan_bump[:, 2],
        mode="markers",
        name="Scan shape",
        legendrank=4,
        visible=False,
        customdata=(bump_color_arg if isinstance(bump_color_arg, np.ndarray) else None),
        marker=dict(
            size=2.2,
            color=scan_bump[:, 2] if len(scan_bump) else [],
            colorscale="Greys",
            opacity=0.92,
            showscale=False,
        ),
        hoverinfo="skip",
    ))

    if len(scan_sheet):
        fig.add_trace(go.Scatter3d(
            x=scan_sheet[:, 0], y=scan_sheet[:, 1], z=scan_sheet[:, 2],
            mode="markers",
            name="Scan (sheet)",
            legendrank=3,
            visible="legendonly",
            marker=dict(
                size=1.5,
                color="#b8b8b8",
                opacity=0.55,
            ),
            hoverinfo="skip",
        ))

    deviation_filter_data = None
    if isinstance(bump_color_arg, np.ndarray) and len(scan_bump):
        # Plotly may encode NumPy arrays internally. Keep a small plain-JSON
        # copy for the interactive 0.5 mm deviation-band filter.
        deviation_filter_data = {
            "x": np.round(scan_bump[:, 0], 5).tolist(),
            "y": np.round(scan_bump[:, 1], 5).tolist(),
            "z": np.round(scan_bump[:, 2], 5).tolist(),
            "d": np.round(bump_color_arg, 5).tolist(),
        }

    fig.update_layout(
        # Title removed: it collided with the modebar at top-right and the
        # metrics-panel header already shows run_id, file names, and RMSE.
        uirevision=f"{run_id}-viewer-state",
        legend=dict(itemsizing="constant", x=0.01, y=0.99),
        scene=dict(
            aspectmode="manual",
            aspectratio=aspect_ratio,
            domain=dict(x=[0.0, 0.88], y=[0.0, 1.0]),
            uirevision=f"{run_id}-camera",
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
            xaxis=dict(title="X (mm)", range=[x_lo, x_hi], autorange=False),
            yaxis=dict(title="Y (mm)", range=[y_lo, y_hi], autorange=False),
            zaxis=dict(title="Z (mm)", range=[z_lo, z_hi], autorange=False),
        ),
        margin=dict(l=0, r=0, t=10, b=0),
        autosize=True,
    )

    plot_div = fig.to_html(
        include_plotlyjs=True,
        full_html=False,
        default_height="100%",
        default_width="100%",
        config={"responsive": True, "displaylogo": False},
    )
    metrics_html = _format_metrics_panel(results, json_path.parent)

    deviation_filter_html = _deviation_filter_html()
    camera_presets_html = _camera_presets_html()

    controls_html = """
<div class="viewer-controls">
  <div class="viewer-title">
    <strong>Interactive alignment viewer</strong>
    <span>Drag to rotate, filter deviation bands, or jump to a preset view.</span>
  </div>
  <div class="mode-group" aria-label="Viewer mode">
    <button type="button" class="mode-btn active" data-mode="deviation">Deviation</button>
    <button type="button" class="mode-btn" data-mode="shape">Scan shape</button>
    <button type="button" class="mode-btn" data-mode="overlay">CAD overlay</button>
  </div>
  <button type="button" class="theme-toggle" id="theme-toggle">Dark mode</button>
  <div class="opacity-control">
    <label for="cad-opacity">CAD mesh opacity</label>
    <input id="cad-opacity" type="range" min="0" max="100" value="16" step="4">
    <output id="cad-opacity-value" for="cad-opacity">16%</output>
  </div>
</div>
"""

    # Plotly's autosize fires before flex layout settles, so the WebGL
    # canvas captures the wrong width on first render and overlaps the
    # metrics panel. Resize once layout is stable, and on window resize.
    resize_shim = """
<script>
(function () {
  var cadTrace = __CAD_MESH_TRACE__;
  var scanDeviationTrace = __SCAN_DEVIATION_TRACE__;
  var scanShapeTrace = __SCAN_SHAPE_TRACE__;
  var scanSheetTrace = __SCAN_SHEET_TRACE__;
  var sceneLock = __SCENE_LOCK__;
  var deviationFilterData = __DEVIATION_FILTER_DATA__;
  var activeDeviationBand = null;
  var savedDeviationTrace = null;
  var cameraPresets = {
    iso:   {eye: {x: 1.5, y: 1.5, z: 1.2}},
    top:   {eye: {x: 0.0, y: 0.0, z: 2.5}, up: {x: 0, y: 1, z: 0}},
    front: {eye: {x: 0.0, y: 2.4, z: 0.45}},
    back:  {eye: {x: 0.0, y: -2.4, z: 0.45}},
    left:  {eye: {x: -2.4, y: 0.0, z: 0.45}},
    right: {eye: {x: 2.4, y: 0.0, z: 0.45}}
  };
  function lockScene(gd) {
    if (window.Plotly) Plotly.relayout(gd, sceneLock);
  }
  function captureDeviationTrace(gd) {
    if (savedDeviationTrace || !gd || !gd.data || !gd.data[scanDeviationTrace]) return;
    if (deviationFilterData && deviationFilterData.x && deviationFilterData.x.length) {
      savedDeviationTrace = {
        x: deviationFilterData.x.slice(),
        y: deviationFilterData.y.slice(),
        z: deviationFilterData.z.slice(),
        c: deviationFilterData.d.slice(),
        d: deviationFilterData.d.slice()
      };
      return;
    }
    var tr = gd.data[scanDeviationTrace];
    var deviationValues = (tr.customdata && tr.customdata.length) ?
      tr.customdata : ((tr.marker && tr.marker.color) || []);
    savedDeviationTrace = {
      x: Array.prototype.slice.call(tr.x || []),
      y: Array.prototype.slice.call(tr.y || []),
      z: Array.prototype.slice.call(tr.z || []),
      c: Array.prototype.slice.call((tr.marker && tr.marker.color) || []),
      d: Array.prototype.slice.call(deviationValues)
    };
  }
  function applyDeviationBand(gd) {
    if (!gd || !window.Plotly) return Promise.resolve();
    captureDeviationTrace(gd);
    if (!savedDeviationTrace) return Promise.resolve();
    if (!activeDeviationBand) {
      return Plotly.restyle(gd, {
        x: [savedDeviationTrace.x],
        y: [savedDeviationTrace.y],
        z: [savedDeviationTrace.z],
        'marker.color': [savedDeviationTrace.c],
        customdata: [savedDeviationTrace.d]
      }, [scanDeviationTrace]);
    }
    var lo = activeDeviationBand.lo;
    var hi = activeDeviationBand.hi;
    var xs = [], ys = [], zs = [], cs = [], ds = [];
    for (var i = 0; i < savedDeviationTrace.d.length; i++) {
      var d = Number(savedDeviationTrace.d[i]);
      var keep = (hi >= 2.0) ? (d >= lo && d <= hi) : (d >= lo && d < hi);
      if (keep) {
        xs.push(savedDeviationTrace.x[i]);
        ys.push(savedDeviationTrace.y[i]);
        zs.push(savedDeviationTrace.z[i]);
        cs.push(savedDeviationTrace.c[i]);
        ds.push(savedDeviationTrace.d[i]);
      }
    }
    return Plotly.restyle(gd, {
      x: [xs], y: [ys], z: [zs], 'marker.color': [cs], customdata: [ds]
    }, [scanDeviationTrace]);
  }
  function updateDeviationButtons() {
    document.querySelectorAll('.dev-band').forEach(function (btn) {
      if (btn.hasAttribute('data-clear')) {
        btn.classList.toggle('active', !activeDeviationBand);
      } else {
        var lo = Number(btn.getAttribute('data-lo'));
        var hi = Number(btn.getAttribute('data-hi'));
        btn.classList.toggle('active', !!activeDeviationBand &&
          activeDeviationBand.lo === lo && activeDeviationBand.hi === hi);
      }
    });
  }
  function resizePlots() {
    document.querySelectorAll('.plotly-graph-div').forEach(function (gd) {
      if (!window.Plotly) return;
      var holder = gd.closest('.plot-holder') || gd.parentElement;
      if (holder && holder.clientWidth && holder.clientHeight) {
        Plotly.relayout(gd, {
          width: holder.clientWidth,
          height: holder.clientHeight
        });
      }
      lockScene(gd);
      if (Plotly.Plots) Plotly.Plots.resize(gd);
    });
  }
  if (document.readyState === 'complete') {
    setTimeout(resizePlots, 0);
  } else {
    window.addEventListener('load', function () { setTimeout(resizePlots, 0); });
  }
  window.addEventListener('resize', resizePlots);
  function bindOpacitySlider() {
    var slider = document.getElementById('cad-opacity');
    var output = document.getElementById('cad-opacity-value');
    var gd = document.querySelector('.plotly-graph-div');
    if (!slider || !output || !gd || !window.Plotly) return;
    function updateOpacity() {
      var opacity = Number(slider.value) / 100;
      output.textContent = slider.value + '%';
      Plotly.restyle(gd, {opacity: [opacity]}, [cadTrace]).then(function () {
        lockScene(gd);
      });
    }
    slider.addEventListener('input', updateOpacity);
    if (gd.on) {
      gd.on('plotly_restyle', function () {
        window.setTimeout(function () { lockScene(gd); }, 0);
      });
    }
  }
  function bindModeButtons() {
    var gd = document.querySelector('.plotly-graph-div');
    var buttons = Array.prototype.slice.call(document.querySelectorAll('.mode-btn'));
    if (!gd || !buttons.length || !window.Plotly) return;
    function setMode(mode) {
      buttons.forEach(function (btn) {
        btn.classList.toggle('active', btn.getAttribute('data-mode') === mode);
      });
      var traces = [cadTrace, scanDeviationTrace, scanShapeTrace];
      var visible = ['legendonly', true, false];
      var opacities = [Number(document.getElementById('cad-opacity').value) / 100, 0.85, 0.92];
      if (mode === 'shape') {
        visible = ['legendonly', false, true];
        opacities = [Number(document.getElementById('cad-opacity').value) / 100, 0.0, 0.95];
      } else if (mode === 'overlay') {
        visible = [true, false, true];
        opacities = [Number(document.getElementById('cad-opacity').value) / 100, 0.0, 0.82];
      }
      if (scanSheetTrace >= 0) {
        traces.push(scanSheetTrace);
        visible.push('legendonly');
        opacities.push(0.55);
      }
      Plotly.restyle(gd, {visible: visible, opacity: opacities}, traces).then(function () {
        if (mode === 'deviation') return applyDeviationBand(gd);
        return Promise.resolve();
      }).then(function () {
        lockScene(gd);
      });
    }
    buttons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        setMode(btn.getAttribute('data-mode'));
      });
    });
  }
  function bindDeviationBands() {
    var gd = document.querySelector('.plotly-graph-div');
    var buttons = Array.prototype.slice.call(document.querySelectorAll('.dev-band'));
    if (!gd || !buttons.length || !window.Plotly) return;
    captureDeviationTrace(gd);
    buttons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        if (btn.hasAttribute('data-clear')) {
          activeDeviationBand = null;
        } else {
          var lo = Number(btn.getAttribute('data-lo'));
          var hi = Number(btn.getAttribute('data-hi'));
          if (activeDeviationBand && activeDeviationBand.lo === lo && activeDeviationBand.hi === hi) {
            activeDeviationBand = null;
          } else {
            activeDeviationBand = {lo: lo, hi: hi};
          }
        }
        updateDeviationButtons();
        var deviationBtn = document.querySelector('.mode-btn[data-mode="deviation"]');
        if (deviationBtn) deviationBtn.click();
        applyDeviationBand(gd).then(function () { lockScene(gd); });
      });
    });
    updateDeviationButtons();
  }
  function bindCameraPresets() {
    var gd = document.querySelector('.plotly-graph-div');
    var buttons = Array.prototype.slice.call(document.querySelectorAll('.camera-btn'));
    if (!gd || !buttons.length || !window.Plotly) return;
    buttons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        var key = btn.getAttribute('data-camera');
        var camera = cameraPresets[key] || cameraPresets.iso;
        buttons.forEach(function (b) { b.classList.toggle('active', b === btn); });
        Plotly.relayout(gd, {'scene.camera': camera});
      });
    });
  }
  function bindThemeToggle() {
    var btn = document.getElementById('theme-toggle');
    var gd = document.querySelector('.plotly-graph-div');
    if (!btn) return;
    function applyTheme(theme) {
      document.body.classList.toggle('theme-dark', theme === 'dark');
      btn.textContent = theme === 'dark' ? 'Light mode' : 'Dark mode';
      try { window.localStorage.setItem('spif-viewer-theme', theme); } catch (err) {}
      if (gd && window.Plotly) {
        var dark = theme === 'dark';
        Plotly.relayout(gd, {
          paper_bgcolor: dark ? '#111827' : '#ffffff',
          plot_bgcolor: dark ? '#111827' : '#ffffff',
          'scene.bgcolor': dark ? '#111827' : '#ffffff',
          'scene.xaxis.backgroundcolor': dark ? '#172033' : '#e8eef7',
          'scene.yaxis.backgroundcolor': dark ? '#172033' : '#e8eef7',
          'scene.zaxis.backgroundcolor': dark ? '#172033' : '#e8eef7',
          'scene.xaxis.gridcolor': dark ? '#334155' : '#ffffff',
          'scene.yaxis.gridcolor': dark ? '#334155' : '#ffffff',
          'scene.zaxis.gridcolor': dark ? '#334155' : '#ffffff',
          'scene.xaxis.color': dark ? '#e8edf5' : '#1f3556',
          'scene.yaxis.color': dark ? '#e8edf5' : '#1f3556',
          'scene.zaxis.color': dark ? '#e8edf5' : '#1f3556',
          'legend.font.color': dark ? '#e8edf5' : '#1f3556',
          'legend.bgcolor': dark ? 'rgba(17,24,39,0.70)' : 'rgba(255,255,255,0.70)'
        });
      }
    }
    var initial = 'light';
    try { initial = window.localStorage.getItem('spif-viewer-theme') || 'light'; } catch (err) {}
    applyTheme(initial);
    btn.addEventListener('click', function () {
      applyTheme(document.body.classList.contains('theme-dark') ? 'light' : 'dark');
    });
  }
  function bindCopyButtons() {
    var buttons = Array.prototype.slice.call(document.querySelectorAll('[data-copy-target]'));
    buttons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        var target = document.getElementById(btn.getAttribute('data-copy-target'));
        if (!target) return;
        var text = target.innerText || target.textContent || '';
        function markCopied() {
          var old = btn.textContent;
          btn.textContent = 'Copied';
          btn.classList.add('copied');
          window.setTimeout(function () {
            btn.textContent = old;
            btn.classList.remove('copied');
          }, 1400);
        }
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(markCopied).catch(function () {});
        } else {
          var area = document.createElement('textarea');
          area.value = text;
          document.body.appendChild(area);
          area.select();
          try { document.execCommand('copy'); markCopied(); } catch (err) {}
          document.body.removeChild(area);
        }
      });
    });
  }
  if (document.readyState === 'complete') {
    setTimeout(bindOpacitySlider, 0);
    setTimeout(bindModeButtons, 0);
    setTimeout(bindCopyButtons, 0);
    setTimeout(bindDeviationBands, 0);
    setTimeout(bindCameraPresets, 0);
    setTimeout(bindThemeToggle, 0);
  } else {
    window.addEventListener('load', function () { setTimeout(bindOpacitySlider, 0); });
    window.addEventListener('load', function () { setTimeout(bindModeButtons, 0); });
    window.addEventListener('load', function () { setTimeout(bindCopyButtons, 0); });
    window.addEventListener('load', function () { setTimeout(bindDeviationBands, 0); });
    window.addEventListener('load', function () { setTimeout(bindCameraPresets, 0); });
    window.addEventListener('load', function () { setTimeout(bindThemeToggle, 0); });
  }
})();
</script>
""".replace("__CAD_MESH_TRACE__", str(CAD_MESH_TRACE)).replace(
        "__SCAN_DEVIATION_TRACE__", str(SCAN_DEVIATION_TRACE)
    ).replace(
        "__SCAN_SHAPE_TRACE__", str(SCAN_SHAPE_TRACE)
    ).replace(
        "__SCAN_SHEET_TRACE__", str(SCAN_SHEET_TRACE if len(scan_sheet) else -1)
    ).replace(
        "__SCENE_LOCK__", json.dumps(scene_lock)
    ).replace(
        "__DEVIATION_FILTER_DATA__",
        json.dumps(deviation_filter_data, separators=(",", ":"))
    )

    page = (
        "<!DOCTYPE html>\n"
        "<html lang='en'>\n<head>\n"
        "<meta charset='utf-8'>\n"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
        f"<title>{_esc(run_id)} — viewer</title>\n"
        f"<style>{_VIEWER_CSS}</style>\n"
        "</head>\n<body>\n"
        "<div class='viewer-container'>\n"
        f"<div class='plot-area'>{controls_html}{deviation_filter_html}<div class='plot-holder'>{plot_div}{camera_presets_html}</div></div>\n"
        f"{metrics_html}\n"
        "</div>\n"
        f"{resize_shim}\n"
        "</body>\n</html>\n"
    )

    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Build a self-contained interactive HTML viewer for a pipeline run."
    )
    ap.add_argument("npz", help="Path to *_visualcompare_pair.npz")
    ap.add_argument("json", help="Path to *_results.json")
    ap.add_argument("-o", "--output", default=None,
                    help="Output HTML path (default: <run_id>_viewer.html beside inputs)")
    args = ap.parse_args()

    npz_p = Path(args.npz)
    json_p = Path(args.json)

    if args.output:
        out_html = Path(args.output)
    else:
        with open(json_p) as f:
            _run_id = json.load(f).get("run_id", npz_p.stem)
        out_html = npz_p.parent / f"{_run_id}_viewer.html"

    build_viewer_html(npz_p, json_p, out_html)
    size_mb = out_html.stat().st_size / 1024 / 1024
    print(f"Viewer: {out_html.resolve()}  ({size_mb:.1f} MB)")
