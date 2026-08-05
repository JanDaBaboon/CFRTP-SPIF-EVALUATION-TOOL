"""
SPIF CFRTP Evaluation Pipeline — v3

CAD-to-scan deviation analysis for Single-Point Incremental Forming of CFRTP.
Reads a CAD STL and a scan (PLY/STL/ASC), aligns them, and computes
distance + feature-based metrics with publication-ready visualisations.

v2 changes (after first real Rockit scan testing):
  * Automatic sheet tilt correction (plane-fit detrending)
  * Automatic bump-direction detection (handles bump-up and bump-down exports)
  * `flip_cad_z` flag for mold-cavity vs physical-part CAD conventions
  * Yaw search to break ICP rotational symmetry (8 angles, 45° spacing)
  * Post-alignment outlier filter for residual sheet/noise points
  * `record_pre_align_pair()` hook for the future visual-comparison feature

Dependencies: numpy, scipy, matplotlib (no commercial software required).
"""
from __future__ import annotations

import json
import struct
import sys
import textwrap
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy.spatial import ConvexHull, cKDTree

# On Windows, redirected stdout/stderr use the locale code page (cp1252,
# cp932, ...), which cannot encode the ✓/± characters printed below.
# Degrade those characters instead of crashing the run.
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(errors="replace")
            except (ValueError, OSError):
                pass

__version__ = "0.9.23"


def _bounds(pts: np.ndarray) -> dict:
    """Return {x:[min,max], y:[min,max], z:[min,max]} for a point cloud."""
    if pts is None or len(pts) == 0:
        return {"x": [None, None], "y": [None, None], "z": [None, None]}
    mn = pts.min(axis=0); mx = pts.max(axis=0)
    return {"x": [float(mn[0]), float(mx[0])],
            "y": [float(mn[1]), float(mx[1])],
            "z": [float(mn[2]), float(mx[2])]}


# ============================================================
# Configuration
# ============================================================
@dataclass
class Config:
    # Geometry priors
    roi_radius_mm: float = 22.0
    # v0.8.7: tip-detection safety margin added to the CAD bump's max
    # radius when auto-enlarging the cylindrical crop. The crop circle is
    # centered on the scan-detected tip, which can be a few mm off from
    # the true bump center when the bump apex is noisy or asymmetric, so
    # the radius needs headroom beyond just the CAD bump half-diagonal.
    crop_safety_margin_mm: float = 5.0
    # Target formed height. When None, infer from CAD max Z minus CAD sheet Z.
    # Override only when the desired target height is different from the CAD.
    bump_height_mm: Optional[float] = None
    z_floor_margin: float = 1.15
    # CAD files often include a flat sheet/reference plane. That plane is
    # useful for Z anchoring but should not be treated as the formed surface.
    exclude_cad_sheet: bool = True
    cad_sheet_tol_mm: float = 0.05
    cad_sheet_z_mm: Optional[float] = None
    # Deprecated since v0.9.20. Hidden CAD target-surface isolation is no
    # longer used by default. Use an explicitly prepared CAD file when a
    # thick/solid model needs one comparison side.
    cad_target_surface: str = "all"  # 'all' | legacy: 'auto', 'normal_up', 'normal_down', 'radial_outer', 'radial_inner'
    cad_target_min_normal_z: float = 0.03
    # v0.8.8: build the ICP alignment cloud from points clearly above the
    # local sheet, so a clean scan's large flat sheet cannot pull the bump
    # into a wrong local fit. The sheet reference is the percentile of the
    # outer ring around the detected bump tip; clearance is added above it.
    alignment_sheet_percentile: float = 95.0
    alignment_sheet_clearance_mm: float = 0.20
    sheet_anchor_percentile: float = 50.0
    # Post-ICP Z anchoring is useful when a real flat sheet ring is visible.
    # On cup/frustum/no-jig scans, the outer ring can be formed wall instead.
    # v0.9.19: gate the snap on the *flatness* of the candidate ring, which is
    # what actually separates a genuine surrounding sheet (flat, low Z spread)
    # from a formed wall (sloped, large Z spread). The earlier magnitude /
    # ICP-RMSE-increase gate (v0.9.17) wrongly rejected legitimate large
    # anchors: any under-formed shape (a no-jig or no-crush specimen, a shallow
    # cup) has its base genuinely floated several mm up by ICP, so the correct
    # anchor is large AND increases point-to-surface RMSE. Flatness is shape
    # agnostic: it works for bumps, frustums, pyramids, and cups alike.
    # Threshold basis (revised v0.9.23): flatness is now measured about the
    # ring's own best-fit plane, so residual sheet tilt no longer inflates it.
    # On that basis every genuine sheet seen in our batches sits at <= 0.62 mm
    # (frustum specimens <= 0.56; the freeform sheets 0.04-0.62), while a
    # formed wall caught in the ring is non-planar and stays well above 1 mm.
    # 0.90 sits between with margin for scan noise.
    post_icp_sheet_snap_max_ring_flatness_mm: float = 0.90
    post_icp_sheet_snap_max_abs_mm: float = 6.0
    # Retained for diagnostics/back-compat; no longer gates acceptance.
    post_icp_sheet_snap_max_rmse_increase_mm: float = 0.25

    # Orientation handling
    detrend_sheet: bool = True
    detrend_outer_fraction: float = 0.30
    bump_direction: str = "auto"   # 'auto' | 'up' | 'down'
    flip_cad_z: bool = False        # set True if CAD describes mold cavity
    # v0.9.14: axis-convention normalization (ported from the Product
    # pipeline, simplified). Real CAD/scan files do not always use Z as the
    # forming axis: a frustum CAD may be Y-up, and Einstar scans arrive in an
    # arbitrary scanner frame. In 'auto' mode the CAD is rotated so its thin
    # (forming) axis becomes +Z with the sheet plane at Z=0, and the scan's
    # dominant sheet plane is detected with RANSAC and rotated onto Z=0 when
    # its normal is clearly not Z. 'legacy_z' disables both (pre-v0.9.14
    # behavior); 'sheet_plane' forces the scan plane normalization.
    geometry_axis_mode: str = "auto"  # 'auto' | 'legacy_z' | 'sheet_plane'
    sheet_plane_inlier_tol_mm: float = 0.35
    sheet_plane_ransac_samples: int = 220
    # Scan sheet-plane normalization only engages in 'auto' when the detected
    # sheet normal's |Z| is below this (i.e. the scan is clearly not Z-up).
    scan_sheet_normal_z_threshold: float = 0.85

    # Outlier / downsampling
    # v0.8.5: relaxed outlier_std_ratio 2.0 -> 3.5 and voxel_size_mm 0.2 -> 0.1.
    # The old defaults were tuned for the first noisy scan (2026-04-27). On
    # clean AESUB-sprayed scans the 2.0σ outlier cut was dropping ~110 K
    # legitimate edge/corner points (where surface angle is steep so XY
    # density is naturally low), creating phantom holes in the rendered
    # heatmaps and viewer. 3.5σ keeps the edge/corner points but still
    # cuts genuine scanner spikes. The 0.2 mm voxel was also too coarse
    # for steep walls — the resulting ~34 K-point cloud looked sparse in
    # the HTML viewer. 0.1 mm gives ~125 K points and renders solid.
    outlier_k: int = 16
    outlier_std_ratio: float = 3.5
    voxel_size_mm: float = 0.1

    # Alignment
    # Candidate yaw angles tried before full ICP. Use the CLI override for
    # marked specimens where the physical orientation is known.
    yaw_search_angles_deg: tuple = (0, 45, 90, 135, 180, 225, 270, 315)
    icp_max_iterations: int = 80
    icp_max_distance_mm: float = 5.0
    icp_tolerance: float = 1e-5
    # v0.8.3: when True, ICP zeros XY translation each iteration so the
    # scan stays at the centroid pre-align XY position. Fixes the wrong-
    # local-minimum XY drift on near-symmetric pyramidal bumps.
    icp_lock_xy: bool = True
    # v0.8.3.1: hard post-ICP snap of the bump centroid to the CAD bump
    # centroid. Last-resort guarantee that the scan bump is centered on
    # the CAD bump regardless of ICP's chosen local minimum.
    post_icp_centroid_snap: bool = True

    # Filters
    scanner_noise_mm: float = 0.25
    max_deviation_mm: float = 2.5
    # Deprecated/no-op since v0.9.20. The CAD-coverage and missing/tear audit
    # produced misleading results on real scans, so it is no longer used for
    # metrics, warnings, PNGs, JSON scoring, or the HTML viewer. Keep these
    # fields only so older scripts/CLI calls do not break.
    hole_detection_radius_mm: float = 2.0
    hole_detection_cad_samples: int = 30000
    hole_marker_max_points: int = 3000
    tear_enclosure_radius_mm: float = 3.0
    tear_max_gap_deg: float = 120.0
    tear_min_enclosure_neighbors: int = 6
    # v0.8.3.2: default flipped to False. Clean AESUB-sprayed scans rarely
    # have hole-fill artifacts; the filter was dropping legitimate scan
    # points with large legitimate deviations and rendering them as
    # phantom holes. Set True for scans known to have hole-fill artifacts.
    assume_holes_filled: bool = False

    # Analysis scope (v0.6.0)
    analysis_scope: str = "bump_only"     # 'bump_only' (default) | 'bump_and_sheet'
    bump_base_margin_mm: float = 0.15     # min Z above CAD sheet for bump_only (mm)
    bump_xy_footprint_margin_mm: float = 1.0  # XY margin around CAD footprint (mm), v0.6.1

    # Feature metrics
    wall_band: tuple = (0.30, 0.75)
    # Shape-specific legacy metric. Use >0 only for near-radial/frustum-like
    # shapes where "mean radius by Z" is physically meaningful.
    n_cross_sections: int = 0
    # Fourfold symmetry residual is useful only for fourfold-symmetric shapes.
    # Keep off by default so future asymmetric targets do not get misleading
    # quality warnings.
    symmetry_check: str = "none"  # 'none' | 'fourfold'

    # Diagnostics
    save_diagnostics: bool = True
    save_debug_diagnostics: bool = False
    save_pre_align_pair: bool = True   # for the future visual comparator
    make_gif: bool = False              # generate a rotating GIF of the 3D heatmap
    # Generate a compact 3D animation of preprocessing, cropping,
    # alignment, and final analysis scope. It is embedded in the HTML viewer.
    make_alignment_process_gif: bool = True
    # Mirror visual outputs in X/Y to match the photographed/specimen-facing
    # lab view. Metrics and stored aligned coordinates remain unchanged.
    visualization_mirror_x: bool = True
    visualization_mirror_y: bool = True
    # Next-trial setup recommendation. This does not change metrics; it
    # searches for the small XY shift that would reduce signed deviation.
    make_process_recommendation: bool = True
    process_shift_search_mm: float = 3.0
    process_shift_step_mm: float = 0.25
    process_shift_sample_points: int = 20000
    process_shift_min_recommend_mm: float = 0.10
    # Optional lab calibration for converting the viewer-space setup hint
    # into CNC/workpiece axes. Leave unset until a marked specimen corner has
    # confirmed the sign after the formed part is flipped for scanning.
    setup_machine_x_sign: Optional[int] = None
    setup_machine_y_sign: Optional[int] = None

    # Reproducibility (v0.7.1)
    random_seed: int = 0   # seeds np.random globally at the start of evaluate()


# ============================================================
# File loaders (PLY, STL, ASC, XYZ — self-contained)
# ============================================================
def load_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (vertices, faces). faces is empty for point-cloud PLYs."""
    path = Path(path)
    with open(path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            header_lines.append(line)
            if line == "end_header":
                break
        body_offset = f.tell()

    fmt = next(l for l in header_lines if l.startswith("format")).split()[1]
    n_verts = int(next(l for l in header_lines if l.startswith("element vertex")).split()[-1])
    n_faces_line = next((l for l in header_lines if l.startswith("element face")), None)
    n_faces = int(n_faces_line.split()[-1]) if n_faces_line else 0

    # Determine vertex property layout
    props = []
    in_vertex = False
    for l in header_lines:
        if l.startswith("element vertex"): in_vertex = True; continue
        if l.startswith("element face"): in_vertex = False
        if in_vertex and l.startswith("property"):
            tokens = l.split()
            props.append((tokens[1], tokens[2]))  # (type, name)

    if fmt.startswith("ascii"):
        with open(path) as f:
            for _ in range(len(header_lines)): f.readline()
            verts = np.zeros((n_verts, 3))
            for i in range(n_verts):
                vals = f.readline().split()
                verts[i] = [float(vals[0]), float(vals[1]), float(vals[2])]
            faces = []
            for _ in range(n_faces):
                vals = f.readline().split()
                k = int(vals[0])
                faces.append([int(x) for x in vals[1:1+k]])
            faces = np.array(faces, dtype=np.int64) if faces else np.zeros((0,3), dtype=np.int64)
        return verts, faces

    # binary
    little = "little" in fmt
    endian = "<" if little else ">"
    type_map = {"float":"f","float32":"f","double":"d","float64":"d",
                "uchar":"B","uint8":"B","char":"b","int8":"b",
                "ushort":"H","uint16":"H","short":"h","int16":"h",
                "uint":"I","uint32":"I","int":"i","int32":"i"}
    fmt_str = endian + "".join(type_map[t] for t,_ in props)
    rec_size = struct.calcsize(fmt_str)
    xyz_idx = [i for i,(_,n) in enumerate(props) if n in ("x","y","z")]
    with open(path, "rb") as f:
        f.seek(body_offset)
        raw = f.read(rec_size * n_verts)
    verts = np.zeros((n_verts, 3))
    for i in range(n_verts):
        rec = struct.unpack_from(fmt_str, raw, i*rec_size)
        verts[i] = [rec[xyz_idx[0]], rec[xyz_idx[1]], rec[xyz_idx[2]]]
    # Skip face parsing for binary PLY (rare for our pipeline)
    return verts, np.zeros((0,3), dtype=np.int64)


def load_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (vertices, faces) from an STL (ASCII or binary)."""
    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(80)
        # Detect ASCII
        try:
            text_head = head.decode("ascii", errors="strict").strip()
            is_ascii = text_head.lower().startswith("solid")
            # Peek to confirm
            with open(path) as ft:
                line = ft.readline()
                line2 = ft.readline().strip().lower()
                if not line2.startswith(("facet","endsolid")):
                    is_ascii = False
        except Exception:
            is_ascii = False

    tris = []
    if is_ascii:
        with open(path) as f:
            verts = []
            for line in f:
                line = line.strip()
                if line.startswith("vertex"):
                    verts.append([float(x) for x in line.split()[1:4]])
                    if len(verts) == 3:
                        tris.append(verts); verts = []
    else:
        with open(path, "rb") as f:
            f.seek(80)
            n = struct.unpack("<I", f.read(4))[0]
            for _ in range(n):
                f.read(12)  # normal
                v = struct.unpack("<9f", f.read(36))
                tris.append([list(v[0:3]), list(v[3:6]), list(v[6:9])])
                f.read(2)
    tris = np.array(tris)  # (n,3,3)
    verts = tris.reshape(-1, 3)
    faces = np.arange(len(verts)).reshape(-1, 3)
    return verts, faces


def load_asc(path: Path) -> tuple[np.ndarray, np.ndarray]:
    pts = np.loadtxt(path, comments=("#", "//"))
    if pts.shape[1] > 3:
        pts = pts[:, :3]
    return pts, np.zeros((0,3), dtype=np.int64)


def load_any(path: Path) -> tuple[np.ndarray, np.ndarray]:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".ply": return load_ply(p)
    if ext == ".stl": return load_stl(p)
    if ext in (".asc", ".xyz", ".txt"): return load_asc(p)
    raise ValueError(f"Unsupported file format: {ext}")


# ============================================================
# Mesh transforms
# ============================================================
def flip_mesh_z(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a mold-cavity CAD into a bump-up CAD via a 180° rotation about
    the Y axis: (x, y, z) -> (-x, y, -z). Proper rotation (det = +1), so
    face normals stay outward without any winding swap. Replaces the
    v0.7.x/v0.8.x Z-negation + winding-reversal, which produced an
    X-mirrored CAD and caused off-center ICP convergence on real scans."""
    verts_f = verts.copy()
    verts_f[:, 0] = -verts_f[:, 0]
    verts_f[:, 2] = -verts_f[:, 2]
    return verts_f, faces.copy()


def extract_active_cad_surface(verts: np.ndarray, faces: np.ndarray,
                               sheet_z: float, tol: float = 0.05
                               ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Remove the flat CAD sheet/reference plane from the analysis mesh.

    Side-wall faces that touch the sheet edge are kept. Only faces whose
    three vertices all lie on the sheet plane are removed. This keeps the
    formed surface and its footprint while hiding the large flat CAD plane
    that otherwise makes the scan look buried in the viewer.
    """
    info = {
        "sheet_z_mm": float(sheet_z),
        "sheet_tol_mm": float(tol),
        "sheet_faces_removed": 0,
        "active_faces": int(len(faces)),
        "active_vertices": int(len(verts)),
    }
    if len(faces) == 0:
        active = np.abs(verts[:, 2] - sheet_z) > tol
        if active.sum() < 3:
            return verts, faces, info
        info["sheet_faces_removed"] = int(len(verts) - active.sum())
        info["active_vertices"] = int(active.sum())
        return verts[active], faces, info

    face_z = verts[faces, 2]
    keep_faces = np.max(np.abs(face_z - sheet_z), axis=1) > tol
    if keep_faces.sum() < 3:
        return verts, faces, info

    kept_faces = faces[keep_faces]
    used, inverse = np.unique(kept_faces.reshape(-1), return_inverse=True)
    active_verts = verts[used]
    active_faces = inverse.reshape(-1, 3).astype(np.int64)
    info["sheet_faces_removed"] = int((~keep_faces).sum())
    info["active_faces"] = int(len(active_faces))
    info["active_vertices"] = int(len(active_verts))
    return active_verts, active_faces, info


def face_unit_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return unit face normals from triangle winding."""
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=float)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths[lengths == 0] = 1.0
    return normals / lengths


def _compact_mesh(verts: np.ndarray, faces: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Drop unused vertices after face filtering."""
    if len(faces) == 0:
        return verts, faces
    used, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    return verts[used], inverse.reshape(-1, 3).astype(np.int64)


def _orient_faces_positive_z(verts: np.ndarray, faces: np.ndarray
                             ) -> tuple[np.ndarray, bool]:
    """Flip winding when the kept surface mostly points toward -Z."""
    if len(faces) == 0:
        return faces, False
    normals = face_unit_normals(verts, faces)
    nz = normals[:, 2]
    valid = np.abs(nz) > 1e-6
    if valid.sum() < 1 or float(np.median(nz[valid])) >= 0.0:
        return faces, False
    return faces[:, [0, 2, 1]], True


def isolate_cad_target_surface(
    verts: np.ndarray,
    faces: np.ndarray,
    sheet_z: float,
    tol: float = 0.05,
    mode: str = "auto",
    min_normal_z: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Keep the one CAD skin that represents the formed SPIF side.

    The evaluator compares a scan of one side of the sheet to the target
    model. If the CAD is a solid/thick part, the backside skin must not be
    included in ICP, distance metrics, coverage, or the viewer. Auto mode is
    conservative: it only removes a side when the two face-normal groups are
    separated in height, which is the typical signature of material thickness.
    """
    valid_modes = {
        "auto", "all", "normal_up", "normal_down",
        "radial_outer", "radial_inner",
    }
    if mode not in valid_modes:
        raise ValueError(
            f"Unknown cad_target_surface {mode!r}; expected one of "
            f"{sorted(valid_modes)}")

    info = {
        "target_surface_mode": mode,
        "target_min_normal_z": float(min_normal_z),
        "single_surface_only": False,
        "target_faces_removed": 0,
        "backside_faces_removed": 0,
        "target_active_faces": int(len(faces)),
        "target_active_vertices": int(len(verts)),
    }
    if mode == "all" or len(faces) == 0:
        info["surface_selection_fallback"] = (
            "disabled" if mode == "all" else "no_mesh_faces")
        return verts, faces, info

    face_z = verts[faces, 2]
    above_sheet = np.max(face_z, axis=1) > (float(sheet_z) + float(tol))
    normals = face_unit_normals(verts, faces)
    normal_z = normals[:, 2]
    centroids = verts[faces].mean(axis=1)
    cent_z = centroids[:, 2]
    candidates = above_sheet & (np.abs(normal_z) >= float(min_normal_z))

    keep = None
    chosen = None
    if mode == "normal_up":
        keep = candidates & (normal_z > 0)
        chosen = "normal_up"
    elif mode == "normal_down":
        keep = candidates & (normal_z < 0)
        chosen = "normal_down"
    elif mode in ("radial_outer", "radial_inner"):
        reference = centroids[above_sheet, :2] if above_sheet.sum() >= 3 else centroids[:, :2]
        centre_xy = np.median(reference, axis=0)
        radial = centroids[:, :2] - centre_xy
        radial_len = np.linalg.norm(radial, axis=1, keepdims=True)
        radial_unit = np.divide(
            radial, radial_len, out=np.zeros_like(radial),
            where=radial_len > 1e-9)
        radial_dot = np.einsum("ij,ij->i", normals[:, :2], radial_unit)
        if mode == "radial_outer":
            keep = above_sheet & (radial_dot > 0.05)
            chosen = "radial_outer"
        else:
            keep = above_sheet & (radial_dot < -0.05)
            chosen = "radial_inner"
        info["target_radial_dot_threshold"] = 0.05
    else:
        pos = candidates & (normal_z > 0)
        neg = candidates & (normal_z < 0)
        min_group = max(2, int(0.05 * max(1, candidates.sum())))
        if pos.sum() >= min_group and neg.sum() >= min_group:
            pos_q95 = float(np.percentile(cent_z[pos], 95.0))
            neg_q95 = float(np.percentile(cent_z[neg], 95.0))
            gap = abs(pos_q95 - neg_q95)
            info["surface_positive_q95_z_mm"] = pos_q95
            info["surface_negative_q95_z_mm"] = neg_q95
            info["surface_q95_gap_mm"] = float(gap)
            if gap >= max(0.15, 3.0 * float(tol)):
                if pos_q95 <= neg_q95:
                    keep = pos
                    chosen = "normal_up_auto_tool_side"
                else:
                    keep = neg
                    chosen = "normal_down_auto_tool_side"
            else:
                info["surface_selection_fallback"] = "normal_sides_not_height_separated"
        else:
            info["surface_selection_fallback"] = "no_two_sided_thick_shell_detected"

    if keep is None:
        return verts, faces, info
    if int(keep.sum()) < 1:
        info["surface_selection_fallback"] = "selected_no_faces"
        return verts, faces, info

    kept_faces = faces[keep]
    out_verts, out_faces = _compact_mesh(verts, kept_faces)
    out_faces, flipped = _orient_faces_positive_z(out_verts, out_faces)
    info.update({
        "single_surface_only": True,
        "surface_selection": chosen,
        "surface_winding_flipped_to_positive_z": bool(flipped),
        "target_faces_removed": int(len(faces) - len(out_faces)),
        "backside_faces_removed": int((above_sheet & ~keep).sum()),
        "target_active_faces": int(len(out_faces)),
        "target_active_vertices": int(len(out_verts)),
    })
    return out_verts, out_faces, info


# ============================================================
# Preprocessing
# ============================================================
def detrend_plane(points: np.ndarray, outer_fraction: float = 0.30) -> tuple[np.ndarray, dict]:
    """
    Fit a plane to the outermost (sheet) points and remove it. The bump tip
    sits in the centre, so we use the outer ring of points as the plane proxy.
    Returns (detrended_points, info).
    """
    centre = points[:, :2].mean(axis=0)
    r = np.linalg.norm(points[:, :2] - centre, axis=1)
    cutoff = np.quantile(r, 1.0 - outer_fraction)
    sheet_mask = r >= cutoff
    sheet_pts = points[sheet_mask]
    # Plane: z = a*x + b*y + c
    A = np.column_stack([sheet_pts[:, 0], sheet_pts[:, 1], np.ones(len(sheet_pts))])
    coef, *_ = np.linalg.lstsq(A, sheet_pts[:, 2], rcond=None)
    a, b, c = coef
    z_pred = a * points[:, 0] + b * points[:, 1] + c
    detrended = points.copy()
    detrended[:, 2] = points[:, 2] - z_pred
    info = {
        "tilt_x_deg": float(np.degrees(np.arctan(a))),
        "tilt_y_deg": float(np.degrees(np.arctan(b))),
        "z_offset_mm": float(c),
        "n_sheet_points": int(sheet_mask.sum()),
    }
    return detrended, info


def auto_orient_bump(points: np.ndarray) -> tuple[np.ndarray, str]:
    """
    Decide whether the bump points up (+Z) or down (-Z). Compares median Z
    of the central 20% of points against the median Z of the outer 20%.
    The side with the larger absolute deviation from the sheet median is
    interpreted as the bump tip; flip if needed so it points up.
    """
    centre = points[:, :2].mean(axis=0)
    r = np.linalg.norm(points[:, :2] - centre, axis=1)
    inner = points[r <= np.quantile(r, 0.20)]
    outer = points[r >= np.quantile(r, 0.80)]
    inner_z = np.median(inner[:, 2])
    outer_z = np.median(outer[:, 2])
    if inner_z >= outer_z:
        return points, "up"
    flipped = points.copy()
    flipped[:, 2] = -flipped[:, 2]
    return flipped, "down"


# ============================================================
# v0.9.14: axis-convention normalization (ported from Product pipeline)
# ============================================================
def _rotation_matrix_from_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return a 3x3 rotation matrix that maps unit vector src to dst."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    src = src / np.linalg.norm(src)
    dst = dst / np.linalg.norm(dst)
    v = np.cross(src, dst)
    c = float(np.dot(src, dst))
    if np.linalg.norm(v) < 1e-12:
        if c > 0:
            return np.eye(3)
        # 180 degree rotation around any axis perpendicular to src.
        axis = np.array([1.0, 0.0, 0.0])
        if abs(src[0]) > 0.9:
            axis = np.array([0.0, 1.0, 0.0])
        v = np.cross(src, axis)
        v /= np.linalg.norm(v)
        return -np.eye(3) + 2.0 * np.outer(v, v)
    vx = np.array([[0.0, -v[2], v[1]],
                   [v[2], 0.0, -v[0]],
                   [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx * ((1.0 - c) / (np.linalg.norm(v) ** 2))


def robust_dominant_plane(points: np.ndarray, inlier_tol_mm: float = 0.35,
                          ransac_samples: int = 220,
                          max_points: int = 35000) -> Optional[dict]:
    """Find the largest planar point set, allowing any sheet orientation."""
    if len(points) < 50:
        return None
    if len(points) > max_points:
        sample = points[np.random.choice(len(points), size=max_points, replace=False)]
    else:
        sample = points
    n = len(sample)
    best_normal = None
    best_d = 0.0
    best_count = 0
    for _ in range(max(30, int(ransac_samples))):
        tri = sample[np.random.choice(n, size=3, replace=False)]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal = normal / norm
        d = -float(np.dot(normal, tri[0]))
        residual = np.abs(sample @ normal + d)
        count = int((residual <= inlier_tol_mm).sum())
        if count > best_count:
            best_count = count
            best_normal = normal
            best_d = d
    if best_normal is None:
        return None

    full_residual = np.abs(points @ best_normal + best_d)
    inliers = full_residual <= inlier_tol_mm
    min_support = max(80, int(0.02 * min(len(points), max_points)))
    if int(inliers.sum()) < min_support:
        return None
    inlier_pts = points[inliers]
    centroid = inlier_pts.mean(axis=0)
    centred = inlier_pts - centroid
    try:
        _, _, vh = np.linalg.svd(centred, full_matrices=False)
        normal = vh[-1]
    except np.linalg.LinAlgError:
        normal = best_normal
    normal = normal / np.linalg.norm(normal)
    if np.dot(normal, best_normal) < 0:
        normal = -normal
    point = np.median(inlier_pts, axis=0)
    return {
        "normal": normal,
        "point": point,
        "inlier_mask": inliers,
        "inlier_count": int(inliers.sum()),
        "inlier_fraction": float(inliers.mean()),
        "inlier_tol_mm": float(inlier_tol_mm),
    }


def align_points_to_sheet_plane(points: np.ndarray, plane: dict) -> tuple[np.ndarray, dict]:
    """Rigidly rotate/translate a detected sheet plane onto Z=0."""
    normal = np.asarray(plane["normal"], dtype=float)
    point = np.asarray(plane["point"], dtype=float)
    if normal[2] < 0:
        normal = -normal
    R = _rotation_matrix_from_vectors(normal, np.array([0.0, 0.0, 1.0]))
    aligned = (points - point) @ R.T
    # The component-wise median used as the plane point is not exactly on
    # the fitted plane, so re-zero the sheet with the inlier median along
    # the (now vertical) normal. Improvement over the Product-pipeline port.
    residual_dz = 0.0
    inlier_mask = plane.get("inlier_mask")
    if inlier_mask is not None and int(np.sum(inlier_mask)) >= 3:
        residual_dz = float(np.median(aligned[inlier_mask, 2]))
        aligned[:, 2] -= residual_dz
    info = {
        "method": "dominant_sheet_plane_axis_normalization",
        "residual_z_correction_mm": residual_dz,
        "sheet_normal_xyz": [float(x) for x in normal],
        "sheet_point_xyz": [float(x) for x in point],
        "sheet_inlier_count": int(plane["inlier_count"]),
        "sheet_inlier_fraction": float(plane["inlier_fraction"]),
        "sheet_inlier_tol_mm": float(plane["inlier_tol_mm"]),
        "rotation_matrix": R.tolist(),
    }
    return aligned, info


def normalize_cad_axes(verts: np.ndarray, faces: np.ndarray,
                       sheet_tol_mm: float = 0.10
                       ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rotate a CAD whose forming axis is X or Y into the Z-up convention.

    Detection: the forming axis is the axis with the clearly smallest
    p01-p99 span (the sheet plane spans the other two). The sheet plane is
    then the flat Z level with the largest XY bounding-box area, the formed
    feature is flipped to +Z if needed, and the sheet is translated to Z=0.
    Z-up CADs and CADs without a clear thin axis are returned unchanged, so
    all pre-v0.9.14 inputs behave exactly as before. Only proper rotations
    are used, so face winding and outward normals stay consistent.
    """
    p01 = np.percentile(verts, 1.0, axis=0)
    p99 = np.percentile(verts, 99.0, axis=0)
    spans = p99 - p01
    thin = int(np.argmin(spans))
    sorted_spans = np.sort(spans)
    info = {
        "enabled": False,
        "thin_axis": "xyz"[thin],
        "p01_p99_spans_mm": [float(x) for x in spans],
    }
    if thin == 2 or not (sorted_spans[0] < 0.70 * sorted_spans[1]):
        info["reason"] = ("already_z_up" if thin == 2 else "no_clear_thin_axis")
        return verts, faces, info

    if thin == 1:   # Y-up/down CAD: rotate -90 deg about X: (x,y,z)->(x,z,-y)
        R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    else:           # X-up/down CAD: rotate +90 deg about Y: (x,y,z)->(-z,y,x)
        R = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    v = verts @ R.T

    # Sheet plane = flat Z level with the largest XY bounding-box area.
    z = v[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    bin_w = 0.25
    nbins = max(8, int(np.ceil((z_max - z_min) / bin_w)))
    hist, edges = np.histogram(z, bins=nbins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    band_tol = max(sheet_tol_mm, float(edges[1] - edges[0]))
    best_area = -1.0
    sheet_z = float(centers[np.argmax(hist)])
    for bi in np.argsort(hist)[::-1][:6]:
        if hist[bi] < max(100, int(0.01 * len(v))):
            continue
        band = np.abs(z - centers[bi]) <= band_tol
        xy = v[band, :2]
        area = float((xy[:, 0].max() - xy[:, 0].min()) *
                     (xy[:, 1].max() - xy[:, 1].min()))
        if area > best_area:
            best_area = area
            sheet_z = float(np.median(z[band]))

    # Point the formed feature up: bulk of off-sheet material above the sheet.
    off_sheet = np.abs(z - sheet_z) > max(band_tol, 0.25)
    flipped = False
    if off_sheet.sum() >= 3 and float(np.median(z[off_sheet])) < sheet_z:
        v, faces = flip_mesh_z(v, faces)
        sheet_z = -sheet_z
        flipped = True
    v = v.copy()
    v[:, 2] -= sheet_z

    info.update({
        "enabled": True,
        "rotation_matrix": R.tolist(),
        "sheet_z_before_shift_mm": float(sheet_z),
        "sheet_plane_xy_bbox_area_mm2": float(best_area),
        "flipped_feature_to_positive_z": flipped,
    })
    return v, faces, info


def find_bump_tip(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Tip = mean XY of the top 1% by Z. Robust to small outliers."""
    z_thresh = np.quantile(points[:, 2], 0.99)
    top = points[points[:, 2] >= z_thresh]
    return top[:, :2].mean(axis=0), float(np.median(top[:, 2]))


def infer_cad_feature_height(cad_verts: np.ndarray, cad_sheet_z: float) -> float:
    """Infer target forming height from CAD after orientation/sheet handling."""
    return float(np.max(cad_verts[:, 2]) - cad_sheet_z)


def cylindrical_crop(points: np.ndarray, centre_xy: np.ndarray,
                     radius_mm: float) -> np.ndarray:
    r = np.linalg.norm(points[:, :2] - centre_xy, axis=1)
    return points[r <= radius_mm]


def z_floor_crop(points: np.ndarray, tip_z: float, bump_height: float,
                 margin: float = 1.15) -> np.ndarray:
    """Drop sheet points sitting under the bump footprint. Springback-tolerant."""
    z_floor = tip_z - bump_height * margin
    return points[points[:, 2] >= z_floor]


def statistical_outlier_removal(points: np.ndarray, k: int = 16,
                                std_ratio: float = 2.0) -> np.ndarray:
    if len(points) < k + 1:
        return points
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=k + 1)
    mean_d = dists[:, 1:].mean(axis=1)
    cutoff = mean_d.mean() + std_ratio * mean_d.std()
    return points[mean_d <= cutoff]


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    if voxel <= 0:
        return points
    keys = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(idx)]


def points_in_expanded_hull(points_xy: np.ndarray, hull_verts_xy: np.ndarray,
                            margin_mm: float) -> np.ndarray:
    """Test if XY points lie inside a CCW convex hull expanded outward by
    margin_mm. Returns a boolean mask of shape (len(points_xy),).

    A point is inside iff its signed distance to every edge (positive =
    outside) is <= margin_mm. Vectorised; no per-point loop.
    """
    a = hull_verts_xy
    b = np.roll(hull_verts_xy, -1, axis=0)
    edges = b - a
    normals = np.column_stack([edges[:, 1], -edges[:, 0]])      # CCW outward
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    signed = points_xy @ normals.T - np.einsum("ij,ij->i", a, normals)
    return np.all(signed <= margin_mm, axis=1)


def points_near_projected_footprint(points_xy: np.ndarray,
                                    cad_surface_xy: np.ndarray,
                                    margin_mm: float) -> np.ndarray:
    """Return points inside the projected CAD surface footprint.

    This is more general than a convex hull. A convex hull fills concave
    notches and holes, which can let sheet points leak into future
    non-convex shapes. Here the CAD surface is sampled densely and points
    are kept when their XY projection is close to that projected CAD
    surface. It works for convex, concave, and hollow footprints as long
    as the CAD surface samples cover the formed area.
    """
    if len(points_xy) == 0:
        return np.zeros(0, dtype=bool)
    if len(cad_surface_xy) < 3:
        return np.ones(len(points_xy), dtype=bool)
    tree = cKDTree(cad_surface_xy)
    d, _ = tree.query(points_xy)
    return d <= margin_mm


# ============================================================
# Mesh sampling and ICP
# ============================================================
def sample_mesh_surface(verts: np.ndarray, faces: np.ndarray,
                         n_samples: int = 30000,
                         return_normals: bool = False):
    """Sample points on the mesh surface. If return_normals=True, returns
    (samples, unit_normals); otherwise returns just samples."""
    if len(faces) == 0:
        if return_normals:
            return verts, np.zeros_like(verts)
        return verts
    v0 = verts[faces[:, 0]]; v1 = verts[faces[:, 1]]; v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    if areas.sum() <= 0:
        if return_normals:
            return verts, np.zeros_like(verts)
        return verts
    probs = areas / areas.sum()
    fi = np.random.choice(len(faces), size=n_samples, p=probs)
    u = np.random.random(n_samples); v = np.random.random(n_samples)
    over = u + v > 1.0
    u[over] = 1.0 - u[over]; v[over] = 1.0 - v[over]
    w = 1.0 - u - v
    pts = (w[:, None] * v0[fi] + u[:, None] * v1[fi] + v[:, None] * v2[fi])
    if not return_normals:
        return pts
    norms = cross[fi]
    lengths = np.linalg.norm(norms, axis=1, keepdims=True)
    lengths[lengths == 0] = 1.0
    return pts, norms / lengths


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best rigid R, t mapping P -> Q (paired). Returns (R, t)."""
    cp = P.mean(axis=0); cq = Q.mean(axis=0)
    H = (P - cp).T @ (Q - cq)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = cq - R @ cp
    return R, t


def apply_transform(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform using this module's row-vector convention."""
    return points @ T[:3, :3].T + T[:3, 3]


def compose_transforms(T2: np.ndarray, T1: np.ndarray) -> np.ndarray:
    """Return the transform for applying T1 first, then T2."""
    R1, t1 = T1[:3, :3], T1[:3, 3]
    R2, t2 = T2[:3, :3], T2[:3, 3]
    T = np.eye(4)
    T[:3, :3] = R2 @ R1
    T[:3, 3] = t1 @ R2.T + t2
    return T


def translation_transform(t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = t
    return T


def yaw_rotation_transform(centre_xy: np.ndarray, angle_deg: float) -> np.ndarray:
    """4x4 transform for yaw rotation around centre_xy in the Z axis."""
    rad = np.radians(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    pivot = np.array([centre_xy[0], centre_xy[1], 0.0])
    T = np.eye(4)
    T[:3, :3] = Rz
    T[:3, 3] = pivot - pivot @ Rz.T
    return T


def icp_point_to_point(src: np.ndarray, dst: np.ndarray,
                        max_distance: float = 5.0,
                        max_iters: int = 80, tol: float = 1e-5,
                        lock_xy: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """ICP with optional XY translation lock (v0.8.3).

    When `lock_xy=True`, the per-iteration translation's XY components are
    zeroed before being applied, so the scan can rotate freely and slide in
    Z but cannot drift in XY from its pre-ICP position. Used when the
    centroid pre-align is trusted and ICP is otherwise picking a wrong
    local minimum (near-symmetric parts where XY sliding has near-zero
    cost in residual)."""
    tree = cKDTree(dst)
    cur = src.copy()
    R_total = np.eye(3); t_total = np.zeros(3)
    last_rmse = np.inf
    if lock_xy:
        # Pre-compute the XY position the bump centroid must return to after
        # every iteration. Use only top-Z points so we're anchoring the bump
        # tip region (which is what we care about staying centered).
        z_cut = np.quantile(src[:, 2], 0.80)
        anchor_mask = src[:, 2] >= z_cut
        anchor_xy = src[anchor_mask, :2].mean(axis=0)
    for it in range(max_iters):
        d, idx = tree.query(cur)
        mask = d <= max_distance
        if mask.sum() < 50:
            break
        R, t = kabsch(cur[mask], dst[idx[mask]])
        cur = cur @ R.T + t
        R_total = R @ R_total
        t_total = R @ t_total + t
        if lock_xy:
            # After applying R and t, force the bump-tip-region XY centroid
            # back to its starting XY position. Pure XY translation; Z is
            # left alone so ICP can still slide vertically. Use the same
            # ORIGINAL points (indexed by anchor_mask) tracked through the
            # transform, so the anchor follows physical material.
            cur_anchor = cur[anchor_mask, :2].mean(axis=0)
            dxy = anchor_xy - cur_anchor
            cur[:, 0] += dxy[0]; cur[:, 1] += dxy[1]
            t_total[0] += dxy[0]; t_total[1] += dxy[1]
        rmse = float(np.sqrt(np.mean(d[mask]**2)))
        if abs(last_rmse - rmse) < tol:
            break
        last_rmse = rmse
    info = {"rmse": float(last_rmse), "iters": it + 1, "inliers": int(mask.sum())}
    T = np.eye(4); T[:3, :3] = R_total; T[:3, 3] = t_total
    return cur, T, info


def yaw_search(scan_pts: np.ndarray, cad_samples: np.ndarray,
               centre_xy: np.ndarray, angles_deg: tuple,
               icp_max_distance: float = 5.0,
               lock_xy: bool = False) -> tuple[float, np.ndarray, dict]:
    """Try yaw rotations around the bump axis. Runs a short ICP from each
    candidate and ranks by post-ICP RMSE — more reliable than pre-ICP
    NN-median for near-symmetric shapes. Returns (best_angle, scan_at_winner,
    info_dict); the caller should run the full ICP from scan_at_winner.

    v0.8.3: `lock_xy` propagates to the internal short ICPs so the candidate
    scoring is consistent with how the main ICP will subsequently run."""
    pivot = np.array([centre_xy[0], centre_xy[1], 0.0])
    scores = {}
    candidates: dict[float, np.ndarray] = {}
    for ang in angles_deg:
        rad = np.radians(ang)
        c, s = np.cos(rad), np.sin(rad)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        rotated = (scan_pts - pivot) @ Rz.T + pivot
        aligned, _, icp_info = icp_point_to_point(
            rotated, cad_samples,
            max_distance=icp_max_distance,
            max_iters=20,
            tol=1e-4,
            lock_xy=lock_xy,
        )
        scores[float(ang)] = icp_info["rmse"]
        candidates[float(ang)] = aligned
    best = min(scores, key=scores.get)
    return best, candidates[best], {"icp_rmse_by_angle": scores, "best_angle_deg": best}


def yaw_search_transform(scan_pts: np.ndarray, cad_samples: np.ndarray,
                         centre_xy: np.ndarray, angles_deg: tuple,
                         icp_max_distance: float = 5.0,
                         lock_xy: bool = False) -> tuple[float, np.ndarray, dict]:
    """Yaw search that returns the winning transform.

    Used when ICP is scored on a bump-only alignment cloud but the same
    transform must later be applied to the full cropped scan for diagnostics
    and the HTML viewer.
    """
    scores = {}
    transforms: dict[float, np.ndarray] = {}
    for ang in angles_deg:
        T_yaw = yaw_rotation_transform(centre_xy, float(ang))
        rotated = apply_transform(scan_pts, T_yaw)
        _, T_icp_short, icp_info = icp_point_to_point(
            rotated, cad_samples,
            max_distance=icp_max_distance,
            max_iters=20,
            tol=1e-4,
            lock_xy=lock_xy,
        )
        scores[float(ang)] = icp_info["rmse"]
        transforms[float(ang)] = compose_transforms(T_icp_short, T_yaw)
    best = min(scores, key=scores.get)
    return best, transforms[best], {"icp_rmse_by_angle": scores, "best_angle_deg": best}


def sheet_ring_flatness(ring_xyz: np.ndarray) -> tuple[float, float]:
    """Return (flatness_mm, raw_iqr_mm) for a candidate sheet ring.

    Flatness is the robust Z spread *about the ring's own best-fit plane*, not
    about horizontal. A real surrounding sheet is planar even when it sits at a
    small residual tilt, and detrending never removes that tilt completely: the
    freeform sheets in our batches sit at 1.6-5.5 deg, which puts 1.3-4.5 mm
    of Z span across the 47 mm ring purely from tilt. Measuring the spread about
    horizontal therefore reads a perfectly flat but slightly tilted sheet as
    "not flat" and throws away a valid anchor. Removing the plane first keeps
    the test aimed at what it is meant to catch -- a curved/sloped formed wall
    mistaken for the sheet, which stays large after a plane fit because a cone
    or bump wall is not planar.

    The raw (about-horizontal) IQR is returned alongside for diagnostics.
    """
    z = np.asarray(ring_xyz[:, 2], float)
    raw = float(np.percentile(z, 75) - np.percentile(z, 25))
    if len(ring_xyz) < 3:
        return raw, raw
    A = np.column_stack([ring_xyz[:, 0], ring_xyz[:, 1], np.ones(len(ring_xyz))])
    try:
        coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    except np.linalg.LinAlgError:
        return raw, raw
    residual = z - A @ coef
    flat = float(np.percentile(residual, 75) - np.percentile(residual, 25))
    if not np.isfinite(flat):
        return raw, raw
    return flat, raw


def should_accept_sheet_snap(candidate_dz: float,
                             ring_flatness_mm: float,
                             max_abs_dz: float,
                             max_ring_flatness_mm: float) -> tuple[bool, str]:
    """Return whether a post-ICP sheet-Z snap is plausible enough to apply.

    The decision hinges on whether the candidate ring is a genuine flat sheet.
    A real surrounding sheet has a small robust Z spread, so anchoring to it is
    trustworthy no matter how far ICP floated the part. A formed wall that was
    mistaken for the sheet has a large Z spread (it is sloped), so its "sheet"
    Z is meaningless and the snap is rejected. The shift magnitude is only a
    sanity guard against gross misalignment; it is not the primary test,
    because any under-formed shape legitimately needs a multi-mm anchor.
    """
    if not np.isfinite(candidate_dz):
        return False, "nonfinite_candidate"
    if not np.isfinite(ring_flatness_mm):
        return False, "nonfinite_ring_flatness"
    if float(ring_flatness_mm) > float(max_ring_flatness_mm):
        return False, "sheet_ring_not_flat"
    if abs(float(candidate_dz)) > float(max_abs_dz):
        return False, "candidate_shift_too_large"
    return True, "accepted"


# ============================================================
# Distance + feature metrics
# ============================================================
@dataclass
class DistanceMetrics:
    n_points: int
    mean_signed_mm: float
    median_signed_mm: float
    std_mm: float
    rmse_mm: float
    mad_mm: float
    p95_abs_mm: float
    p99_abs_mm: float
    fraction_within_noise: float
    fraction_above_noise: float
    fraction_measured_within_noise: float


def compute_signed_distances(points: np.ndarray, verts: np.ndarray,
                             faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed C2M distance via nearest mesh-sample. Sign is determined by the
    outward face normal at the closest sample, which is correct for both the
    vertical wall region and the tip — unlike a centroid-based radial proxy."""
    if len(points) == 0:
        return np.zeros(0, dtype=float), np.zeros((0, 3), dtype=float)
    samples, normals = sample_mesh_surface(
        verts, faces, n_samples=max(40000, len(points) * 2), return_normals=True
    )
    tree = cKDTree(samples)
    d, idx = tree.query(points)
    closest = samples[idx]
    n_vec = points - closest
    sign = np.sign(np.einsum("ij,ij->i", n_vec, normals[idx]))
    sign[sign == 0] = 1
    return d * sign, closest


def signed_distances_to_samples(points: np.ndarray, samples: np.ndarray,
                                normals: np.ndarray,
                                tree: cKDTree) -> np.ndarray:
    """Signed distance to a pre-sampled CAD surface."""
    if len(points) == 0:
        return np.zeros(0, dtype=float)
    d, idx = tree.query(points)
    closest = samples[idx]
    n_vec = points - closest
    sign = np.sign(np.einsum("ij,ij->i", n_vec, normals[idx]))
    sign[sign == 0] = 1
    return d * sign


def distance_metrics(d_signed: np.ndarray, noise: float,
                     coverage_fraction: float = 1.0) -> DistanceMetrics:
    coverage_fraction = float(np.clip(coverage_fraction, 0.0, 1.0))
    if len(d_signed) == 0:
        # A bad crop/scope can leave zero measured points. Return a readable
        # all-NaN result instead of crashing (matches the Product pipeline).
        nan = float("nan")
        return DistanceMetrics(
            n_points=0,
            mean_signed_mm=nan,
            median_signed_mm=nan,
            std_mm=nan,
            rmse_mm=nan,
            mad_mm=nan,
            p95_abs_mm=nan,
            p99_abs_mm=nan,
            fraction_within_noise=0.0,
            fraction_above_noise=0.0,
            fraction_measured_within_noise=0.0,
        )
    abs_d = np.abs(d_signed)
    within_noise = float((abs_d <= noise).mean())
    return DistanceMetrics(
        n_points=int(len(d_signed)),
        mean_signed_mm=float(d_signed.mean()),
        median_signed_mm=float(np.median(d_signed)),
        std_mm=float(d_signed.std()),
        rmse_mm=float(np.sqrt(np.mean(d_signed**2))),
        mad_mm=float(np.median(np.abs(d_signed - np.median(d_signed)))),
        p95_abs_mm=float(np.quantile(abs_d, 0.95)),
        p99_abs_mm=float(np.quantile(abs_d, 0.99)),
        fraction_within_noise=float(within_noise * coverage_fraction),
        fraction_above_noise=float(1.0 - within_noise * coverage_fraction),
        fraction_measured_within_noise=within_noise,
    )


def _classify_uncovered_cad(cad_samples: np.ndarray, missing_mask: np.ndarray,
                            enclosure_radius_mm: float, max_gap_deg: float,
                            min_neighbors: int) -> np.ndarray:
    """Split uncovered CAD target samples into interior holes vs not-reached.

    A CAD target sample with no nearby scan support is a genuine *tear* only
    if the surrounding *covered* CAD surface encloses it — good surface exists
    all the way around it in its local tangent plane. If covered surface is
    only on one side (or absent), the sample sits at the scan's outer/upper
    boundary or in a region the part never formed to; that is under-forming,
    not a measurement tear.

    The test runs in CAD-surface space (covered-vs-missing labels), not against
    the scan cloud, so it is independent of scan density and immune to the
    XY-projection overlap that makes a scan-based enclosure test mislabel the
    un-formed cone of a shallow part as a ring of holes.
    """
    is_tear = np.zeros(len(cad_samples), dtype=bool)
    miss_idx = np.where(missing_mask)[0]
    covered = cad_samples[~missing_mask]
    if len(miss_idx) == 0 or len(covered) < int(min_neighbors):
        return is_tear
    max_gap_rad = np.radians(float(max_gap_deg))
    neighbor_lists = cKDTree(covered).query_ball_point(
        cad_samples[miss_idx], r=float(enclosure_radius_mm))
    for k, nb in zip(miss_idx, neighbor_lists):
        if len(nb) < int(min_neighbors):
            continue
        offs = covered[nb] - cad_samples[k]
        # local tangent plane = two largest-variance PCA axes of the offsets
        basis = np.linalg.svd(offs - offs.mean(axis=0), full_matrices=False)[2]
        ang = np.sort(np.arctan2(offs @ basis[1], offs @ basis[0]))
        gaps = np.diff(np.concatenate([ang, [ang[0] + 2.0 * np.pi]]))
        is_tear[k] = float(gaps.max()) <= max_gap_rad
    return is_tear


def compute_surface_coverage(scan_pts: np.ndarray, cad_verts: np.ndarray,
                             cad_faces: np.ndarray,
                             z_threshold: Optional[float],
                             support_radius_mm: float,
                             n_cad_samples: int,
                             max_marker_points: int,
                             tear_enclosure_radius_mm: float = 3.0,
                             tear_max_gap_deg: float = 120.0,
                             tear_min_enclosure_neighbors: int = 6,
                             seed: int = 0) -> tuple[dict, np.ndarray, np.ndarray]:
    """Detect CAD target areas with no nearby scan support.

    The coverage percentage is still computed by sampling the CAD target.
    Viewer/PNG red markers, however, are placed on the nearest measured scan
    points so "missing / tear" annotations sit on the observed surface instead
    of floating on the unmeasured CAD target.
    """
    support_radius_mm = float(max(support_radius_mm, 1e-6))
    n_cad_samples = int(max(n_cad_samples, 0))
    max_marker_points = int(max(max_marker_points, 0))
    empty_markers = np.zeros((0, 3), dtype=np.float32)
    if cad_faces is None or len(cad_faces) == 0 or n_cad_samples == 0:
        return {
            "enabled": False,
            "reason": "no_cad_faces_or_samples",
            "coverage_fraction": 1.0,
            "missing_fraction": 0.0,
            "tear_fraction": 0.0,
            "not_reached_fraction": 0.0,
            "support_radius_mm": support_radius_mm,
        }, empty_markers, empty_markers

    cad_samples = sample_mesh_surface(cad_verts, cad_faces, n_samples=n_cad_samples)
    if z_threshold is not None:
        cad_samples = cad_samples[cad_samples[:, 2] >= float(z_threshold)]
    if len(cad_samples) == 0:
        return {
            "enabled": False,
            "reason": "no_cad_samples_in_scope",
            "coverage_fraction": 1.0,
            "missing_fraction": 0.0,
            "tear_fraction": 0.0,
            "not_reached_fraction": 0.0,
            "support_radius_mm": support_radius_mm,
        }, empty_markers, empty_markers

    if len(scan_pts) == 0:
        nearest = np.full(len(cad_samples), np.inf)
        nearest_idx = np.full(len(cad_samples), -1, dtype=np.int64)
    else:
        nearest, nearest_idx = cKDTree(scan_pts).query(cad_samples)
    missing = nearest > support_radius_mm
    missing_count = int(missing.sum())
    missing_fraction = float(missing_count / len(cad_samples))

    # v0.9.18: a CAD target sample is only a true tear if covered surface
    # encloses it; the rest of the uncovered area is the part's un-formed cone
    # or the scan's outer/upper boundary, which is under-forming, not a tear.
    is_tear = _classify_uncovered_cad(
        cad_samples, missing,
        enclosure_radius_mm=tear_enclosure_radius_mm,
        max_gap_deg=tear_max_gap_deg,
        min_neighbors=tear_min_enclosure_neighbors)
    tear_count = int(is_tear.sum())
    tear_fraction = float(tear_count / len(cad_samples))
    not_reached_fraction = float(missing_fraction - tear_fraction)
    tear_cad_pts = cad_samples[is_tear]

    # Red markers are reserved for genuine interior holes and placed on the
    # nearest measured scan point so they sit on the observed surface.
    if len(scan_pts) and tear_count:
        marker_scan_idx = nearest_idx[is_tear]
        marker_scan_idx = marker_scan_idx[marker_scan_idx >= 0]
        marker_scan_idx = np.unique(marker_scan_idx)
        marker_pts_all = scan_pts[marker_scan_idx]
    else:
        marker_pts_all = empty_markers

    if len(marker_pts_all) > max_marker_points > 0:
        idx = _sample_indices(len(marker_pts_all), max_marker_points, seed=seed)
        marker_pts = marker_pts_all[idx]
    elif max_marker_points == 0:
        marker_pts = empty_markers
    else:
        marker_pts = marker_pts_all

    if len(tear_cad_pts) > max_marker_points > 0:
        idx = _sample_indices(len(tear_cad_pts), max_marker_points, seed=seed)
        cad_marker_pts = tear_cad_pts[idx]
    elif max_marker_points == 0:
        cad_marker_pts = empty_markers
    else:
        cad_marker_pts = tear_cad_pts
    finite_nearest = nearest[np.isfinite(nearest)]
    return {
        "enabled": True,
        "method": "cad_surface_support_radius",
        "marker_location": "nearest_measured_scan_surface",
        "marker_scope": "interior_holes_only",
        "support_radius_mm": support_radius_mm,
        "cad_samples": int(len(cad_samples)),
        "missing_surface_samples": missing_count,
        "missing_fraction": missing_fraction,
        "coverage_fraction": float(1.0 - missing_fraction),
        "interior_hole_samples": tear_count,
        "tear_fraction": tear_fraction,
        "not_reached_fraction": not_reached_fraction,
        "tear_enclosure_radius_mm": float(tear_enclosure_radius_mm),
        "penalty_applied_to_within_percentages": True,
        "mean_cad_to_scan_support_mm": (
            float(finite_nearest.mean()) if len(finite_nearest) else None
        ),
        "p95_cad_to_scan_support_mm": (
            float(np.quantile(finite_nearest, 0.95)) if len(finite_nearest) else None
        ),
        "marker_points_saved": int(len(marker_pts)),
        "cad_marker_points_saved": int(len(cad_marker_pts)),
    }, marker_pts.astype(np.float32, copy=False), cad_marker_pts.astype(np.float32, copy=False)


def build_alignment_warning(icp_info: dict, coverage_info: dict | None = None,
                            missing_fraction_threshold: float = 0.30) -> dict:
    """Cross-check alignment health so a silently wrong run gets flagged.

    A wrong --flip-cad-z, a wrong yaw winner, or a failed ICP still lets the
    pipeline finish and write plausible-looking figures. This turns the ICP
    residual into an explicit warning for the console, the results JSON, and
    the HTML viewer quick-read. The old CAD-coverage warning was removed in
    v0.9.20 because that audit produced false missing/tear signals.
    """
    reasons = []
    icp_rmse = icp_info.get("rmse")
    red_rmse = float(STATS_CARD_TARGETS["icp_rmse"]["amber_max"])
    if icp_rmse is not None and np.isfinite(icp_rmse) and icp_rmse > red_rmse:
        reasons.append(f"ICP residual {icp_rmse:.2f} mm is above the red band "
                       f"({red_rmse:g} mm)")
    triggered = bool(reasons)
    message = ""
    if triggered:
        message = (
            "Possible alignment failure: " + "; ".join(reasons) + ". "
            "Inspect the alignment-check figure and the HTML viewer before "
            "trusting these metrics. Common causes: --flip-cad-z wrong for "
            "this CAD, a wrong yaw winner (rerun with --yaw-candidates-deg), "
            "or severe sheet tilt."
        )
    return {
        "triggered": triggered,
        "reasons": reasons,
        "message": message,
        "missing_fraction_threshold": float(missing_fraction_threshold),
        "icp_rmse_red_threshold_mm": red_rmse,
    }


def grade_process_alignment(best_rmse: float, shift_mag: float) -> str:
    """Simple A-F setup grade for the next-trial recommendation.

    The grade is intentionally based on the best achievable RMSE after a
    small XY setup correction, not only on the current RMSE. This separates
    "move the workpiece/tool origin" from shape errors that a lateral move
    cannot fix.
    """
    if not np.isfinite(best_rmse) or not np.isfinite(shift_mag):
        return "F"
    if best_rmse <= 1.00 and shift_mag <= 0.35:
        return "A"
    if best_rmse <= 1.50 and shift_mag <= 0.75:
        return "B"
    if best_rmse <= 2.00 and shift_mag <= 1.25:
        return "C"
    if best_rmse <= 2.75 and shift_mag <= 2.50:
        return "D"
    return "F"


def format_setup_shift_instruction(display_shift_xy: np.ndarray,
                                   improvement_mm: float,
                                   min_recommend_mm: float) -> str:
    """Plain-English next-trial setup instruction in viewer coordinates."""
    dx, dy = float(display_shift_xy[0]), float(display_shift_xy[1])
    mag = float(np.linalg.norm(display_shift_xy))
    if mag < min_recommend_mm:
        return "No lateral setup move is recommended; the best XY correction is below the reporting threshold."
    horiz = ("right" if dx > 0 else "left", abs(dx))
    vert = ("up" if dy > 0 else "down", abs(dy))
    parts = []
    if horiz[1] >= min_recommend_mm:
        parts.append(f"{horiz[1]:.2f} mm to the {horiz[0]}")
    if vert[1] >= min_recommend_mm:
        parts.append(f"{vert[1]:.2f} mm {vert[0]}")
    if not parts:
        parts.append(f"{mag:.2f} mm in the displayed correction direction")
    if improvement_mm < 0.05:
        return ("Best viewer-space lateral test move: " + " and ".join(parts) +
                ". Predicted improvement is small, so springback/process variables likely dominate this run.")
    return "Viewer-space next-trial correction: move " + " and ".join(parts) + "."


def _setup_machine_frame_note(display_shift_xy: np.ndarray, cfg: Config) -> dict:
    """Describe whether the viewer correction is calibrated to machine X/Y."""
    base = {
        "coordinate_frame": "viewer_display_after_scan_flip",
        "machine_direction_confirmed": False,
        "reason": (
            "The SPIF specimen is formed in the machine frame, then flipped for scanning. "
            "Without a marked-corner or fiducial calibration, viewer left/right/up/down "
            "must not be treated as CNC X/Y direction."
        ),
        "recommended_calibration": (
            "Mark one sheet corner before forming, keep that corner visible during scanning, "
            "and set setup_machine_x_sign/setup_machine_y_sign only after confirming how "
            "viewer X/Y map to machine X/Y."
        ),
    }
    sx = cfg.setup_machine_x_sign
    sy = cfg.setup_machine_y_sign
    if sx in (-1, 1) and sy in (-1, 1):
        machine_shift = np.array([float(sx) * display_shift_xy[0],
                                  float(sy) * display_shift_xy[1]])
        base.update({
            "coordinate_frame": "machine_xy_from_calibrated_viewer_signs",
            "machine_direction_confirmed": True,
            "machine_shift_xy_mm": [float(machine_shift[0]), float(machine_shift[1])],
            "calibration_signs": {"x": int(sx), "y": int(sy)},
        })
    return base


def compute_process_alignment_recommendation(
    scan_pts: np.ndarray,
    cad_verts: np.ndarray,
    cad_faces: np.ndarray,
    current_rmse_mm: float,
    cfg: Config,
) -> dict:
    """Estimate whether a small XY setup shift would improve the next trial.

    The scan is already aligned for measurement. This diagnostic asks a
    different practical question: if the same formed shape were shifted
    slightly in XY, would the signed-deviation field get better? Prior    thesis notes that the CAM toolpath is generated from the same CAD while
    origin setup is manual, so this gives a useful next-trial fixture/tool
    origin hint without changing the official metrics.
    """
    if len(scan_pts) < 10 or len(cad_faces) == 0:
        return {
            "enabled": False,
            "grade": "F",
            "recommendation": "Not enough data to estimate a setup correction.",
        }

    n_sample = min(int(cfg.process_shift_sample_points), len(scan_pts))
    idx = _sample_indices(len(scan_pts), n_sample, int(cfg.random_seed) + 101)
    pts = scan_pts[idx]
    samples, normals = sample_mesh_surface(
        cad_verts, cad_faces,
        n_samples=max(40000, min(90000, len(pts) * 3)),
        return_normals=True,
    )
    tree = cKDTree(samples)

    def score(dx: float, dy: float) -> tuple[float, float, float]:
        shifted = pts.copy()
        shifted[:, 0] += dx
        shifted[:, 1] += dy
        d = signed_distances_to_samples(shifted, samples, normals, tree)
        return (
            float(np.sqrt(np.mean(d ** 2))),
            float(np.median(d)),
            float(np.quantile(np.abs(d), 0.95)),
        )

    search = float(cfg.process_shift_search_mm)
    step = float(cfg.process_shift_step_mm)
    values = np.arange(-search, search + step * 0.5, step)
    best = (float("inf"), 0.0, 0.0, float("nan"), float("nan"))
    for dx in values:
        for dy in values:
            rmse, med, p95 = score(float(dx), float(dy))
            if rmse < best[0]:
                best = (rmse, float(dx), float(dy), med, p95)

    fine_step = max(step / 5.0, 0.025)
    fine_span = step
    fine_x = np.arange(best[1] - fine_span, best[1] + fine_span + fine_step * 0.5, fine_step)
    fine_y = np.arange(best[2] - fine_span, best[2] + fine_span + fine_step * 0.5, fine_step)
    for dx in fine_x:
        for dy in fine_y:
            if abs(dx) > search or abs(dy) > search:
                continue
            rmse, med, p95 = score(float(dx), float(dy))
            if rmse < best[0]:
                best = (rmse, float(dx), float(dy), med, p95)

    best_rmse, best_dx, best_dy, best_med, best_p95 = best
    shift = np.array([best_dx, best_dy])
    display_shift = np.array([
        -best_dx if cfg.visualization_mirror_x else best_dx,
        -best_dy if cfg.visualization_mirror_y else best_dy,
    ])
    shift_mag = float(np.linalg.norm(shift))
    improvement = float(current_rmse_mm - best_rmse)
    grade = grade_process_alignment(best_rmse, shift_mag)
    recommendation = format_setup_shift_instruction(
        display_shift, improvement, cfg.process_shift_min_recommend_mm)
    machine_setup = _setup_machine_frame_note(display_shift, cfg)
    return {
        "enabled": True,
        "method": "small_xy_shift_search_minimizing_signed_distance_rmse",
        "grade": grade,
        "recommendation": recommendation,
        "current_rmse_mm": float(current_rmse_mm),
        "best_rmse_after_xy_shift_mm": float(best_rmse),
        "predicted_rmse_improvement_mm": improvement,
        "best_shift_xy_mm": [float(best_dx), float(best_dy)],
        "display_shift_xy_mm": [float(display_shift[0]), float(display_shift[1])],
        "shift_magnitude_mm": shift_mag,
        "best_median_signed_mm": float(best_med),
        "best_p95_abs_mm": float(best_p95),
        "search_radius_mm": search,
        "coarse_step_mm": step,
        "sample_points": int(n_sample),
        "machine_setup": machine_setup,
        "note": ("Display shift uses the mirrored viewer coordinate system when enabled. "
                 "Because SPIF specimens are flipped for scanning, CNC X/Y directions "
                 "remain unconfirmed until a marked-corner calibration is recorded."),
    }


def wall_angle_metric(points: np.ndarray, tip_z: float, bump_h: float,
                      band: tuple, k: int = 30) -> dict:
    z0 = tip_z - bump_h * band[1]
    z1 = tip_z - bump_h * band[0]
    band_mask = (points[:, 2] >= z0) & (points[:, 2] <= z1)
    band_pts = points[band_mask]
    if len(band_pts) < 30:
        return {"mean_delta_theta_deg": float("nan"), "n_points_in_band": 0}
    tree = cKDTree(band_pts)
    _, idx = tree.query(band_pts, k=min(k, len(band_pts)))
    angles = []
    for i, neigh in enumerate(idx):
        nbrs = band_pts[neigh] - band_pts[i]
        if len(nbrs) < 5: continue
        cov = nbrs.T @ nbrs
        _, vecs = np.linalg.eigh(cov)
        normal = vecs[:, 0]
        theta = np.degrees(np.arccos(np.clip(abs(normal[2]), 0, 1)))
        angles.append(theta)
    angles = np.array(angles)
    return {
        "mean_delta_theta_deg": float(angles.mean()),
        "median_delta_theta_deg": float(np.median(angles)),
        "std_delta_theta_deg": float(angles.std()),
        "n_points_in_band": int(len(angles)),
    }


def radius_cross_sections(scan_pts: np.ndarray, cad_pts: np.ndarray,
                          tip_xy: np.ndarray, tip_z: float, bump_h: float,
                          n_levels: int) -> list[dict]:
    levels = np.linspace(tip_z - bump_h * 0.85, tip_z - bump_h * 0.15, n_levels)
    out = []
    for z in levels:
        m_s = np.abs(scan_pts[:, 2] - z) < 0.5
        m_c = np.abs(cad_pts[:, 2] - z) < 0.5
        if m_s.sum() < 20 or m_c.sum() < 20:
            continue
        rs = np.linalg.norm(scan_pts[m_s, :2] - tip_xy, axis=1).mean()
        rc = np.linalg.norm(cad_pts[m_c, :2] - tip_xy, axis=1).mean()
        out.append({
            "z_level_mm": float(z),
            "scan_radius_mm": float(rs),
            "cad_radius_mm": float(rc),
            "delta_r_mm": float(rs - rc),
        })
    return out


# ============================================================
# Visualisations
# ============================================================
SIGN_LEGEND_TEXT = (
    "Sign convention:\n"
    "Red (+) = scan outside CAD wall (excess material)\n"
    "Blue (−) = scan inside CAD wall (springback)"
)

DEVIATION_COLORS = ("#0b3c78", "#f0cf4f", "#9b0832")
DEVIATION_PLOTLY_COLORSCALE = [
    [0.0, DEVIATION_COLORS[0]],
    [0.5, DEVIATION_COLORS[1]],
    [1.0, DEVIATION_COLORS[2]],
]


def _deviation_cmap():
    """Blue -> yellow -> red deviation scale.

    Zero deviation is intentionally yellow, not white, so aligned regions
    remain visible on the white report/viewer background.
    """
    return LinearSegmentedColormap.from_list(
        "spif_deviation_blue_yellow_red", DEVIATION_COLORS, N=256)


def _visual_points(points: np.ndarray, mirror_x: bool = False,
                   mirror_y: bool = False) -> np.ndarray:
    """Return points transformed for display only."""
    if not mirror_x and not mirror_y:
        return points
    pts = points.copy()
    if mirror_x:
        pts[:, 0] *= -1.0
    if mirror_y:
        pts[:, 1] *= -1.0
    return pts


def _sample_indices(n: int, max_points: int, seed: int = 0) -> np.ndarray:
    if n <= max_points:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_points, replace=False))


def _cad_footprint_outline(cad_verts: np.ndarray, z_threshold: float) -> Optional[np.ndarray]:
    """Return a closed XY hull for the active CAD bump footprint."""
    pts = cad_verts[cad_verts[:, 2] >= z_threshold, :2]
    if len(pts) < 3:
        pts = cad_verts[:, :2]
    if len(pts) < 3:
        return None
    hull = ConvexHull(pts)
    outline = pts[hull.vertices]
    return np.vstack([outline, outline[0]])


def save_alignment_process_gif(
    scan_pre_crop: np.ndarray,
    crop_keep_mask: np.ndarray,
    scan_cropped: np.ndarray,
    scan_pre_aligned: np.ndarray,
    scan_final_full: np.ndarray,
    full_scope_mask: np.ndarray,
    cad_verts: np.ndarray,
    cad_z_threshold: float,
    crop_center_xy: np.ndarray,
    crop_radius_mm: float,
    out: Path,
    run_id: str,
    mirror_x: bool = False,
    mirror_y: bool = False,
    seed: int = 0,
) -> tuple[Path, float, int, list[dict]]:
    """Save a guided 3D GIF of crop + alignment stages."""
    import io
    from PIL import Image

    if len(scan_cropped) == 0 or len(scan_final_full) == 0:
        raise ValueError("alignment-process GIF needs non-empty scan clouds")

    raw_idx = _sample_indices(len(scan_pre_crop), 14000, seed)
    crop_idx = _sample_indices(len(scan_cropped), 14000, seed + 1)
    final_idx = _sample_indices(len(scan_final_full), 14000, seed + 2)

    raw_pts = scan_pre_crop[raw_idx]
    raw_keep = crop_keep_mask[raw_idx] if len(crop_keep_mask) == len(scan_pre_crop) else np.ones(len(raw_idx), dtype=bool)
    cropped_pts = scan_cropped[crop_idx]
    pre_pts = scan_pre_aligned[crop_idx]
    final_for_cropped = scan_final_full[crop_idx]
    final_pts = scan_final_full[final_idx]
    final_scope = full_scope_mask[final_idx] if len(full_scope_mask) == len(scan_final_full) else np.ones(len(final_idx), dtype=bool)

    cad_idx = _sample_indices(len(cad_verts), 9000, seed + 3)
    cad_vis = cad_verts[cad_idx]

    crop_theta = np.linspace(0, 2 * np.pi, 160)
    crop_circle = np.column_stack([
        crop_center_xy[0] + crop_radius_mm * np.cos(crop_theta),
        crop_center_xy[1] + crop_radius_mm * np.sin(crop_theta),
        np.zeros(len(crop_theta)),
    ])

    def vis(points: np.ndarray) -> np.ndarray:
        return _visual_points(points, mirror_x, mirror_y)

    def frame_bounds(point_sets: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        visible = [vis(p) for p in point_sets if p is not None and len(p)]
        if not visible:
            visible = [vis(cad_vis)]
        b = np.vstack(visible)
        mn = b.min(axis=0)
        mx = b.max(axis=0)
        span = np.maximum(mx - mn, np.array([1.0, 1.0, 1.0]))
        pad = np.array([
            max(1.2, 0.08 * span[0]),
            max(1.2, 0.08 * span[1]),
            max(0.7, 0.16 * span[2]),
        ])
        return mn - pad, mx + pad, b

    stage_names = ("Start", "Crop", "Move", "Fine align", "Measure")

    def draw_stage_strip(fig, active_stage: int):
        x0 = 0.075
        step_w = 0.165
        for i, name in enumerate(stage_names):
            is_active = (i + 1) == active_stage
            fig.text(
                x0 + i * step_w, 0.965, f"{i + 1}. {name}",
                ha="left", va="center", fontsize=8.5,
                color="white" if is_active else "#33445c",
                bbox=dict(boxstyle="round,pad=0.32",
                          facecolor="#1f3556" if is_active else "#eef2f6",
                          edgecolor="#1f3556" if is_active else "#d7dee7",
                          linewidth=0.9),
            )

    def draw_chip(fig, x: float, y: float, label: str, color: str):
        fig.text(x, y, "●", ha="left", va="center", fontsize=12, color=color)
        fig.text(x + 0.018, y, label, ha="left", va="center",
                 fontsize=9.0, color="#24364f", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.20",
                           facecolor="#ffffff",
                           edgecolor="#d7dee7",
                           alpha=0.96))

    def draw_frame(stage: int, title: str, subtitle: str, active_pts: np.ndarray,
                   sheet_pts: Optional[np.ndarray] = None,
                   crop: bool = False, scope_mask: Optional[np.ndarray] = None,
                   target_pts: Optional[np.ndarray] = None,
                   arrow_label: str = "",
                   show_cad: bool = True,
                   active_label: str = "scan surface",
                   callout: str = "",
                   height_cmap: str = "Greys"):
        fig = plt.figure(figsize=(7.6, 6.6), dpi=110)
        fig.patch.set_facecolor("#f8fafc")
        draw_stage_strip(fig, stage)
        fig.text(0.5, 0.93, title, ha="center", va="center",
                 fontsize=13.5, fontweight="bold", color="#1f2937")
        if show_cad:
            draw_chip(fig, 0.075, 0.885, "CAD target", "#55b8a5")
            draw_chip(fig, 0.255, 0.885, active_label, "#6f7680")
            draw_chip(fig, 0.075, 0.852, "discarded sheet/noise", "#b7bcc3")
        else:
            draw_chip(fig, 0.075, 0.885, active_label, "#6f7680")
            draw_chip(fig, 0.255, 0.885, "discarded sheet/noise", "#b7bcc3")
        if crop:
            fig.text(0.61, 0.885, "--", ha="left", va="center",
                     fontsize=10, color="#1f2937")
            fig.text(0.648, 0.885, "crop boundary", ha="left", va="center",
                     fontsize=9.0, color="#24364f", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.20",
                               facecolor="#ffffff",
                               edgecolor="#d7dee7",
                               alpha=0.96))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor("#ffffff")
        ax.grid(True, color="#d0d7e2", alpha=0.38, lw=0.8)
        bound_sets = [active_pts]
        if sheet_pts is not None:
            bound_sets.append(sheet_pts)
        if target_pts is not None:
            bound_sets.append(target_pts)
        if crop:
            bound_sets.append(crop_circle)
        if show_cad:
            bound_sets.append(cad_vis)
        lim_lo, lim_hi, frame_pts = frame_bounds(bound_sets)
        fz_lo, fz_hi = lim_lo[2], lim_hi[2]
        if show_cad:
            c3 = vis(cad_vis)
            ax.scatter(c3[:, 0], c3[:, 1], c3[:, 2], s=3, c="#55b8a5",
                       alpha=0.26, linewidths=0, label="CAD target")
        if crop:
            cxy = vis(crop_circle)
            ax.plot(cxy[:, 0], cxy[:, 1], cxy[:, 2], color="#333333", lw=1.8,
                    ls="--", label="crop boundary")
        if sheet_pts is not None and len(sheet_pts):
            sxy = vis(sheet_pts)
            discard_color = "#b9bdc5" if stage != 2 else "#b86b5d"
            discard_alpha = 0.28 if stage != 2 else 0.48
            ax.scatter(sxy[:, 0], sxy[:, 1], sxy[:, 2], s=4, c=discard_color,
                       alpha=discard_alpha, linewidths=0, label="discarded sheet/noise")
        axy = vis(active_pts)
        if scope_mask is not None and len(scope_mask) == len(active_pts):
            ax.scatter(axy[~scope_mask, 0], axy[~scope_mask, 1], axy[~scope_mask, 2],
                       s=4, c="#bdbdbd", alpha=0.24, linewidths=0,
                       label="excluded from metrics")
            ax.scatter(axy[scope_mask, 0], axy[scope_mask, 1], axy[scope_mask, 2],
                       s=7, c="#3f6fae", alpha=0.82, linewidths=0,
                       label="points used for results")
        else:
            ax.scatter(axy[:, 0], axy[:, 1], axy[:, 2], s=4, c=axy[:, 2],
                       cmap=height_cmap, vmin=fz_lo, vmax=fz_hi, alpha=0.86,
                       linewidths=0, depthshade=True,
                       label=active_label)
        if target_pts is not None and len(target_pts):
            tgt = vis(target_pts)
            ghost_idx = _sample_indices(len(tgt), min(2500, len(tgt)), seed + 20 + stage)
            ax.scatter(tgt[ghost_idx, 0], tgt[ghost_idx, 1], tgt[ghost_idx, 2],
                       s=8, c="#d49a30", alpha=0.16, linewidths=0,
                       label="target position")
            start = np.nanmean(axy, axis=0)
            end = np.nanmean(tgt, axis=0)
            delta = end - start
            if np.linalg.norm(delta[:2]) > 0.05:
                ax.quiver(start[0], start[1], start[2],
                          delta[0], delta[1], delta[2],
                          color="#d49a30", linewidth=2.4,
                          arrow_length_ratio=0.18)
                label_pos = start + 0.55 * delta
                ax.text(label_pos[0], label_pos[1], label_pos[2] + 0.7,
                        arrow_label or "move scan toward CAD",
                        color="#8a5b12", fontsize=8.5,
                        bbox=dict(boxstyle="round,pad=0.25",
                                  facecolor="#fff7e6",
                                  edgecolor="#d49a30",
                                  alpha=0.9))
        ax.set_xlim(lim_lo[0], lim_hi[0]); ax.set_ylim(lim_lo[1], lim_hi[1]); ax.set_zlim(lim_lo[2], lim_hi[2])
        _set_3d_box_aspect(ax, frame_pts)
        ax.view_init(elev=34, azim=-52)
        ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)"); ax.set_zlabel("Z (mm)")
        wrapped_subtitle = "\n".join(textwrap.wrap(subtitle, width=82))
        ax.text2D(0.02, 0.985, wrapped_subtitle, transform=ax.transAxes,
                  ha="left", va="top", fontsize=9.5,
                  bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                            edgecolor="#ccd4df", alpha=0.95))
        if callout:
            callout_y = -0.075 if stage == 4 else 0.035
            ax.text2D(0.02, callout_y, "\n".join(textwrap.wrap(callout, width=62)),
                      transform=ax.transAxes, ha="left", va="bottom",
                      fontsize=9.2, color="#1f3556", clip_on=False,
                      bbox=dict(boxstyle="round,pad=0.35", facecolor="#eef6ff",
                                edgecolor="#b9cde8", alpha=0.95))
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.12, top=0.78)
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE)

    frames = []
    stage_frames = {
        "start": [],
        "crop": [],
        "move": [],
        "fine_align": [],
        "measure": [],
    }
    raw_removed = raw_pts[~raw_keep]
    if len(raw_removed):
        removed_dist = np.linalg.norm(raw_removed[:, :2] - crop_center_xy[None, :], axis=1)
        raw_removed_near = raw_removed[removed_dist <= crop_radius_mm * 1.35]
    else:
        raw_removed_near = raw_removed
    stage_frames["start"] = [draw_frame(
        1,
        "Start with the raw scan",
        "This is the sheet-leveled scanner cloud before CAD matching. Height shading makes the formed surface visible.",
        raw_pts, sheet_pts=raw_removed, crop=True, show_cad=False,
        active_label="raw scan",
        callout="First, show the scan by itself so the real measured bump and surrounding sheet are easy to see.",
        height_cmap="Greys",
    )] * 3
    frames.extend(stage_frames["start"])
    stage_frames["crop"] = [
        stage_frames["start"][0],
        draw_frame(
        2,
        "Crop to the formed part",
        "The dashed boundary keeps the formed region. Grey points outside it are real scan data, but not useful for the CAD comparison.",
        cropped_pts, sheet_pts=raw_removed_near, crop=True, show_cad=False,
        active_label="kept scan",
        callout="This removes the sheet and scanner fringe that would otherwise pull ICP away from the formed surface.",
        height_cmap="cividis",
        ),
    ] * 2
    frames.extend(stage_frames["crop"])

    move_frames = []
    for t in np.linspace(0.15, 1.0, 8):
        interp = cropped_pts * (1.0 - t) + pre_pts * t
        move_frames.append(draw_frame(
            3,
            "Move the scan into the CAD coordinate frame",
            "This first move lines up the sheet height and the rough bump center before fine alignment.",
            interp, target_pts=pre_pts,
            arrow_label="rough move",
            active_label="moving scan",
            callout="This is the coarse transform: put the scan in the same coordinate frame as the CAD.",
            height_cmap="Greys",
        ))
    stage_frames["move"] = move_frames
    frames.extend(move_frames)

    fine_frames = []
    for t in np.linspace(0.0, 1.0, 9):
        interp = pre_pts * (1.0 - t) + final_for_cropped * t
        fine_frames.append(draw_frame(
            4,
            "Fine-align the scan to the active CAD surface",
            "ICP repeats three actions: find nearby CAD points, estimate the rigid correction, then rotate/slide the scan.",
            interp, target_pts=final_for_cropped,
            arrow_label="fine alignment",
            active_label="ICP scan",
            callout="Fine align should change the scan only a little. Big movement here is a warning that crop, yaw, or sheet reference may be wrong.",
            height_cmap="Blues",
        ))
    stage_frames["fine_align"] = fine_frames
    frames.extend(fine_frames)

    stage_frames["measure"] = [draw_frame(
        5,
        "Measure only the useful surface",
        "Blue points become the RMSE, grade, and heatmap. Grey points stay visible but do not affect results.",
        final_pts, scope_mask=final_scope,
        active_label="measured scan",
        callout="Only the retained formed-surface points are used for the reported statistics and viewer heatmap.",
    )] * 5
    frames.extend(stage_frames["measure"])

    def save_gif(path: Path, these_frames: list, duration: int = 420) -> None:
        these_frames[0].save(path, save_all=True, append_images=these_frames[1:],
                             duration=duration, loop=0, optimize=True)

    variant_defs = [
        ("all", "Whole process", "Full crop, coarse move, ICP, and measurement sequence.", frames),
        ("start", "1 Start", "Raw sheet-leveled scan before CAD matching.", stage_frames["start"]),
        ("crop", "2 Crop", "Keep the formed region and remove unrelated sheet/noise.", stage_frames["crop"]),
        ("move", "3 Move", "Coarse transform into the CAD coordinate frame.", stage_frames["move"]),
        ("fine_align", "4 Fine align", "Yaw search and ICP fine alignment.", stage_frames["fine_align"]),
        ("measure", "5 Measure", "Final points used for deviation statistics.", stage_frames["measure"]),
    ]
    gif_path = out / f"{run_id}_alignment_process.gif"
    variants = []
    for key, label, description, variant_frames in variant_defs:
        if key == "all":
            path = gif_path
        else:
            path = out / f"{run_id}_alignment_process_{key}.gif"
        save_gif(path, variant_frames)
        variants.append({
            "key": key,
            "label": label,
            "description": description,
            "file": path.name,
            "n_frames": int(len(variant_frames)),
            "size_mb": float(path.stat().st_size / 1024 / 1024),
        })
    return gif_path, gif_path.stat().st_size / 1024 / 1024, len(frames), variants


# ============================================================
# v0.7.1: Stats-card target bands and accessible colors.
# ----
# These are starting bands chosen to make the card readable now —
# they are NOT validated tolerances. Tune as controlled batch data accumulates and
# the professor weighs in on what counts as "good" for our specimens.
# ============================================================
STATS_CARD_TARGETS = {
    # "abs": True means the band applies to |value|.
    # Otherwise it is a "≥" band where higher is better.
    "rmse":          {"abs": True,  "green_max": 1.5,  "amber_max": 2.5,  "text": "≤ 1.5 mm"},
    "mean_signed":   {"abs": True,  "green_max": 1.0,  "amber_max": 1.75, "text": "|x| ≤ 1.0 mm"},
    "median_signed": {"abs": True,  "green_max": 1.0,  "amber_max": 1.75, "text": "|x| ≤ 1.0 mm"},
    "within_noise":  {"abs": False, "green_min": 50.0, "amber_min": 20.0, "text": "≥ 50%"},
    "std":           {"abs": True,  "green_max": 1.0,  "amber_max": 2.0,  "text": "≤ 1.0 mm"},
    "mad":           {"abs": True,  "green_max": 1.0,  "amber_max": 2.0,  "text": "≤ 1.0 mm"},
    "p95":           {"abs": True,  "green_max": 2.5,  "amber_max": 3.5,  "text": "≤ 2.5 mm"},
    "p99":           {"abs": True,  "green_max": 3.0,  "amber_max": 4.0,  "text": "≤ 3.0 mm"},
    "icp_rmse":      {"abs": True,  "green_max": 1.5,  "amber_max": 2.5,  "text": "≤ 1.5 mm"},
    "symmetry":      {"abs": True,  "green_max": 1.5,  "amber_max": 2.5,  "text": "≤ 1.5 mm"},
    "delta_r":       {"abs": True,  "green_max": 1.5,  "amber_max": 2.5,  "text": "|x| ≤ 1.5 mm"},
    # forming_depth band is classified against the *delta* from bump_height_mm.
    "forming_depth": {"abs": True,  "green_max": 0.5,  "amber_max": 1.5,  "text": "|Δ| ≤ 0.5 mm"},
}

STATS_CARD_COLORS = {
    "green":   "#4a9d4a",
    "amber":   "#d49a30",
    "red":     "#c43a3a",
    "neutral": "#b0b0b0",
}


def _classify_metric(value, key: str) -> str:
    """Return 'green'/'amber'/'red'/'neutral' for a numeric metric.
    Uses STATS_CARD_TARGETS bands. Unknown keys or NaN values → neutral."""
    if key not in STATS_CARD_TARGETS or value is None:
        return "neutral"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "neutral"
    if not np.isfinite(v):
        return "neutral"
    spec = STATS_CARD_TARGETS[key]
    if spec.get("abs", False):
        v = abs(v)
        if v <= spec["green_max"]:
            return "green"
        if v <= spec["amber_max"]:
            return "amber"
        return "red"
    # "higher-is-better" band
    if v >= spec["green_min"]:
        return "green"
    if v >= spec["amber_min"]:
        return "amber"
    return "red"


def _marker_color(value, key: str) -> str:
    return STATS_CARD_COLORS[_classify_metric(value, key)]


def _add_sign_legend(fig) -> None:
    """Annotate any signed-deviation figure with the SPIF sign convention.
    Same wording and same lower-right placement on every figure so a reader
    learns the convention once. Skip on alignment_check (no signed colormap)."""
    fig.text(
        0.99, 0.01, SIGN_LEGEND_TEXT,
        ha="right", va="bottom", fontsize=8, family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f4f4f4",
                  edgecolor="#bbbbbb", linewidth=0.6),
    )


def plot_heatmap_top(points: np.ndarray, d: np.ndarray, out: Path, run_id: str,
                     subtitle: str = "", filename_suffix: str = "",
                     mirror_x: bool = False, mirror_y: bool = False):
    points = _visual_points(points, mirror_x, mirror_y)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sc = ax.scatter(points[:, 0], points[:, 1], c=d, cmap=_deviation_cmap(),
                    s=2, vmin=-2.0, vmax=2.0)
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)")
    title = f"Top-down deviation map  [{run_id}]"
    if subtitle:
        title += f"\n{subtitle}"
    fig.suptitle(title, fontsize=13, y=0.985)
    cbar = plt.colorbar(sc, ax=ax, pad=0.025)
    cbar.set_label("Signed deviation (mm)", labelpad=10)
    fig.subplots_adjust(left=0.11, right=0.86, bottom=0.16, top=0.84)
    _add_sign_legend(fig)
    fig.savefig(out / f"{run_id}_heatmap_top{filename_suffix}.png", dpi=150)
    plt.close(fig)


def _set_3d_box_aspect(ax, points: np.ndarray) -> None:
    """Set the 3D box aspect ratio to the physical extents of the data so the
    bump renders at true proportions (a 30×30 mm flat platform with a ~9.9 mm
    bump), not stretched into matplotlib's default unit cube."""
    if len(points) == 0:
        return
    dx = float(points[:, 0].max() - points[:, 0].min())
    dy = float(points[:, 1].max() - points[:, 1].min())
    dz = float(points[:, 2].max() - points[:, 2].min())
    if dx <= 0 or dy <= 0 or dz <= 0:
        return
    ax.set_box_aspect((dx, dy, dz))


def plot_heatmap_3d(points: np.ndarray, d: np.ndarray, out: Path, run_id: str,
                    subtitle: str = "", filename_suffix: str = "",
                    mirror_x: bool = False, mirror_y: bool = False):
    points = _visual_points(points, mirror_x, mirror_y)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                    c=d, cmap=_deviation_cmap(), s=3, vmin=-2.0, vmax=2.0)
    ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)"); ax.set_zlabel("Z (mm)")
    _set_3d_box_aspect(ax, points)
    title = f"3D deviation heatmap  [{run_id}]"
    if subtitle:
        title += f"\n{subtitle}"
    ax.set_title(title)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.62, pad=0.14)
    cbar.set_label("Signed deviation (mm)", labelpad=14)
    fig.tight_layout(rect=(0, 0.10, 0.94, 1))
    _add_sign_legend(fig)
    fig.savefig(out / f"{run_id}_heatmap_3d{filename_suffix}.png", dpi=150)
    plt.close(fig)


def save_rotation_gif(points: np.ndarray, d: np.ndarray, out: Path, run_id: str,
                      vmin: float = -2.0, vmax: float = 2.0,
                      mirror_x: bool = False, mirror_y: bool = False):
    """Render a 360° rotating GIF of the 3D deviation heatmap.

    Tries 36 frames (3 s at 12 fps) first. If the file exceeds 8 MB,
    re-renders at 24 frames (2 s at 12 fps). Pillow is the only added
    dependency. Returns (gif_path, size_mb, n_frames_used).
    """
    import io
    from PIL import Image

    fps = 12
    duration_ms = int(1000 / fps)
    size_limit_mb = 8.0
    gif_path = out / f"{run_id}_rotation.gif"
    points = _visual_points(points, mirror_x, mirror_y)

    for n_frames in (36, 24):
        azim_step = 360.0 / n_frames
        frames = []
        for i in range(n_frames):
            fig = plt.figure(figsize=(6, 5), dpi=80)
            ax = fig.add_subplot(111, projection="3d")
            sc = ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                            c=d, cmap=_deviation_cmap(), s=3, vmin=vmin, vmax=vmax)
            ax.view_init(elev=25, azim=i * azim_step)
            ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)"); ax.set_zlabel("Z (mm)")
            _set_3d_box_aspect(ax, points)
            ax.set_title(f"3D deviation heatmap  [{run_id}]")
            cbar = fig.colorbar(sc, ax=ax, shrink=0.62, pad=0.14)
            cbar.set_label("Signed deviation (mm)", labelpad=12)
            fig.tight_layout(rect=(0, 0, 0.94, 1))
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=80)
            plt.close(fig)
            buf.seek(0)
            frames.append(Image.open(buf).copy())

        frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                       loop=0, duration=duration_ms, optimize=True)
        size_mb = gif_path.stat().st_size / 1024 / 1024
        if size_mb <= size_limit_mb or n_frames == 24:
            break
        gif_path.unlink()   # too large — retry at 24 frames

    return gif_path, size_mb, n_frames


def plot_histogram(d: np.ndarray, noise: float, out: Path, run_id: str,
                   subtitle: str = ""):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(d, bins=80, color="#4C72B0", edgecolor="white", alpha=0.85)
    ax.axvline(np.mean(d), color="black", lw=1.4, label=f"Mean = {d.mean():+.3f} mm")
    ax.axvline(np.median(d), color="orange", lw=1.4, ls="--",
               label=f"Median = {np.median(d):+.3f} mm")
    ax.axvspan(-noise, noise, color="grey", alpha=0.18,
               label=f"Scanner noise (±{noise:.2f} mm)")
    ax.set_xlabel("Signed deviation (mm)"); ax.set_ylabel("Point count")
    title = f"Deviation distribution  [{run_id}]"
    if subtitle:
        title += f"\n{subtitle}"
    ax.set_title(title); ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    _add_sign_legend(fig)
    fig.savefig(out / f"{run_id}_histogram.png", dpi=150)
    plt.close(fig)


def plot_z_tip_histogram(z_scoped: np.ndarray, bump_height_mm: float,
                          out: Path, run_id: str) -> None:
    """v0.8.1 diagnostic: Z distribution of the top 5% of scoped bump points.
    The x-axis stays focused on measured points. If the CAD target is outside
    that range, an edge callout shows its direction without collapsing the
    histogram. Not added to the stats card or HTML viewer."""
    if len(z_scoped) == 0:
        return
    p99_all = float(np.percentile(z_scoped, 99.0))
    z_max   = float(z_scoped.max())
    cutoff  = float(np.percentile(z_scoped, 95.0))
    z_top   = z_scoped[z_scoped >= cutoff]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(z_top, bins=50, color="#4C72B0", edgecolor="white", alpha=0.85)

    data_min = float(z_top.min())
    data_max = float(z_top.max())
    data_span = max(data_max - data_min, 0.1)
    focus_lo = data_min - 0.06 * data_span
    focus_hi = data_max + 0.06 * data_span
    target_in_view = focus_lo <= bump_height_mm <= focus_hi
    if target_in_view:
        ax.axvline(bump_height_mm, color="#4a9d4a", lw=1.6,
                   label=f"CAD target = {bump_height_mm:.3f} mm")
    else:
        target_is_left = bump_height_mm < focus_lo
        edge_x = focus_lo if target_is_left else focus_hi
        direction = "left" if target_is_left else "right"
        ha = "left" if target_is_left else "right"
        x_offset = 8 if target_is_left else -8
        ax.annotate(
            f"CAD target = {bump_height_mm:.3f} mm\n(off-scale to the {direction})",
            xy=(edge_x, 0.96), xycoords=("data", "axes fraction"),
            xytext=(x_offset, 0), textcoords="offset points",
            ha=ha, va="top", color="#287d28", fontsize=9,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color="#4a9d4a", lw=1.6),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="#4a9d4a", alpha=0.92),
        )
    ax.axvline(p99_all, color="#d49a30", lw=1.4, ls="--",
               label=f"P99 (all scoped) = {p99_all:.3f} mm")
    ax.axvline(z_max, color="#c43a3a", lw=1.6,
               label=f"Max = {z_max:.3f} mm")
    ax.set_xlim(focus_lo, focus_hi)
    ax.set_xlabel("Z (mm)"); ax.set_ylabel("Point count")
    ax.set_title(f"Z-tip distribution  [{run_id}]\nTop 5% of scoped bump points",
                 pad=9)
    legend_loc = "upper right" if not target_in_view and bump_height_mm < focus_lo else "upper left"
    ax.legend(loc=legend_loc, framealpha=0.92)
    ax.grid(True, alpha=0.3)
    fig.tight_layout(pad=1.2)
    fig.savefig(out / f"{run_id}_z_tip_histogram.png", dpi=150)
    plt.close(fig)


def plot_scope_diagnostic(scan_post_icp: np.ndarray,
                            full_z_mask: np.ndarray,
                            full_xy_mask: np.ndarray,
                            full_keep_mask: np.ndarray,
                            hull_verts_xy: Optional[np.ndarray],
                            out: Path, run_id: str,
                            mirror_x: bool = False,
                            mirror_y: bool = False) -> None:
    """v0.8.1 diagnostic: per-point top-down scatter of the full post-ICP cloud
    colored by which filter (if any) excluded each point. Helps tell whether
    XY-excluded points cluster on one side (alignment) or spread around the
    perimeter (scan bump genuinely wider than CAD)."""
    z_excluded   = ~full_z_mask
    xy_excluded  = full_z_mask & ~full_xy_mask
    scoped_mask  = full_z_mask & full_xy_mask
    kept         = scoped_mask & full_keep_mask
    outlier_drop = scoped_mask & ~full_keep_mask
    scan_vis = _visual_points(scan_post_icp, mirror_x, mirror_y)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(scan_vis[z_excluded, 0], scan_vis[z_excluded, 1],
               s=2, c="#bcbcbc", alpha=0.3, label=f"z_excluded ({z_excluded.sum():,})")
    ax.scatter(scan_vis[xy_excluded, 0], scan_vis[xy_excluded, 1],
               s=3, c="#ec8a3a", label=f"xy_excluded ({xy_excluded.sum():,})")
    ax.scatter(scan_vis[outlier_drop, 0], scan_vis[outlier_drop, 1],
               s=3, c="#c43a3a", label=f"outlier_dropped ({outlier_drop.sum():,})")
    ax.scatter(scan_vis[kept, 0], scan_vis[kept, 1],
               s=2, c="#3b67b2", label=f"kept ({kept.sum():,})")

    if hull_verts_xy is not None and len(hull_verts_xy) >= 3:
        loop = np.vstack([hull_verts_xy, hull_verts_xy[:1]])
        loop3 = np.column_stack([loop, np.zeros(len(loop))])
        loop = _visual_points(loop3, mirror_x, mirror_y)[:, :2]
        ax.plot(loop[:, 0], loop[:, 1], color="black", lw=1.0,
                label="CAD bump XY footprint")
    else:
        ax.text(0.02, 0.98,
                "No CAD footprint available (scope = bump_and_sheet)",
                transform=ax.transAxes, va="top", fontsize=8.5,
                color="#666666", style="italic")

    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)")
    title = f"Scope filter diagnostic  [{run_id}]"
    subtitle = (f"kept={int(kept.sum()):,}, "
                f"z_excluded={int(z_excluded.sum()):,}, "
                f"xy_excluded={int(xy_excluded.sum()):,}, "
                f"outlier_dropped={int(outlier_drop.sum()):,}")
    ax.set_title(f"{title}\n{subtitle}", fontsize=11)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out / f"{run_id}_scope_diagnostic.png", dpi=150)
    plt.close(fig)


def plot_stats_card(results: dict, out: Path, run_id: str,
                    date_str: str = "") -> None:
    """Stats summary card — single portrait PNG with every key metric in plain
    English. No plots; tables only. Six blocks (header, headline numbers,
    distance metrics, alignment, scope, cross-sections) plus the SPIF sign
    legend at the bottom.

    v0.7.1: small colored circle marker per metric (green/amber/red against
    STATS_CARD_TARGETS bands), Target column showing the band as plain text,
    description column wrapped so it never overflows."""
    import textwrap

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
    cad_file  = results.get("cad_file", "?")
    scan_file = results.get("scan_file", "?")
    seed  = results.get("config", {}).get("random_seed", 0)

    fig = plt.figure(figsize=(8.5, 11), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")

    # Column geometry — adds a Target column between Value and Description.
    LM, RM = 0.06, 0.94
    QX = LM            # Quantity
    MX = LM + 0.265    # marker (just left of value)
    VX = LM + 0.28     # Value
    TX = LM + 0.40     # Target  (wider — fits "|x| ≤ 0.25 mm")
    DX = LM + 0.55     # Description
    DESC_WRAP = 44     # chars before wrap; tuned to the description column width
    BASE_DY = 0.0135
    EXTRA_DY = 0.0115  # per extra wrapped line

    def hr(yv, color="#cccccc"):
        ax.plot([LM, RM], [yv, yv], color=color, lw=0.8)

    def section(yv, label):
        ax.text(LM, yv, label, ha="left", va="top",
                fontsize=12, fontweight="bold")

    def marker(yv, xv, color):
        ax.scatter([xv], [yv - 0.005], s=55, c=color,
                   edgecolors="none", zorder=3)

    def header_row(yv, with_target=True):
        ax.text(QX, yv, "Quantity (unit)", fontsize=9,
                fontweight="bold", va="top")
        ax.text(VX, yv, "Value", fontsize=9, fontweight="bold", va="top")
        if with_target:
            ax.text(TX, yv, "Target", fontsize=9, fontweight="bold", va="top")
        ax.text(DX, yv, "What it means", fontsize=9,
                fontweight="bold", va="top")

    def data_row(yv, q, v, target, desc, color, q_mono=False):
        """Draw a row. Returns the y-advance consumed (≥ 0.0155, more if wrapped)."""
        marker(yv, MX, color)
        ax.text(QX, yv, q, fontsize=8.5, va="top",
                family="DejaVu Sans Mono" if q_mono else "DejaVu Sans")
        ax.text(VX, yv, v, fontsize=8.5, va="top",
                family="DejaVu Sans Mono")
        if target:
            ax.text(TX, yv, target, fontsize=8.5, va="top", color="#555555")
        wrapped = textwrap.fill(desc, width=DESC_WRAP) if desc else ""
        ax.text(DX, yv, wrapped, fontsize=8.5, va="top",
                color="#444444", style="italic")
        n_lines = (wrapped.count("\n") + 1) if wrapped else 1
        return BASE_DY + max(0, n_lines - 1) * EXTRA_DY

    # === 1. Header ======================================================
    y = 0.97
    ax.text(0.5, y, f"Run summary — {run_id}",
            ha="center", va="top", fontsize=18, fontweight="bold")
    y -= 0.040
    meta_top = y
    for line in (f"Scan: {Path(scan_file).name}",
                 f"CAD:  {Path(cad_file).name}",
                 f"Date: {date_str}",
                 f"Seed: {seed}"):
        ax.text(LM, y, line, ha="left", va="top",
                fontsize=9, family="DejaVu Sans Mono")
        y -= 0.018
    # --- Color key (right-aligned in the header's empty space) ---
    KEY_X_DOT  = 0.66
    KEY_X_TEXT = 0.685
    ky = meta_top + 0.004
    ax.text(KEY_X_DOT, ky, "Color key",
            ha="left", va="top", fontsize=9, fontweight="bold",
            color="#333333")
    ky -= 0.018
    for color_name, label in (("green",  "within target"),
                              ("amber",  "acceptable, watch"),
                              ("red",    "outside target")):
        ax.scatter([KEY_X_DOT], [ky - 0.005], s=55,
                   c=STATS_CARD_COLORS[color_name],
                   edgecolors="none", zorder=3)
        ax.text(KEY_X_TEXT, ky, label,
                ha="left", va="top", fontsize=8.5, color="#444444")
        ky -= 0.018
    # ---
    y -= 0.004
    hr(y)

    # === 2. Headline numbers (markered) =================================
    headlines = [
        ("rmse",          dm.get("rmse_mm", float("nan")),
         f"{dm.get('rmse_mm', float('nan')):.3f}",         "mm", "RMSE"),
        ("mean_signed",   dm.get("mean_signed_mm", float("nan")),
         f"{dm.get('mean_signed_mm', float('nan')):+.3f}",  "mm", "Mean signed"),
        ("median_signed", dm.get("median_signed_mm", float("nan")),
         f"{dm.get('median_signed_mm', float('nan')):+.3f}", "mm", "Median signed"),
        ("p95",           dm.get("p95_abs_mm", float("nan")),
         f"{dm.get('p95_abs_mm', float('nan')):.3f}", "mm", "P95 |dev|"),
    ]
    y -= 0.040
    n = len(headlines)
    span = (RM - LM) / n
    for i, (key, num, val_str, unit, label) in enumerate(headlines):
        cx = LM + span * (i + 0.5)
        color = _marker_color(num, key)
        ax.scatter([cx - 0.075], [y - 0.014], s=110, c=color,
                   edgecolors="none", zorder=3)
        ax.text(cx, y, val_str, ha="center", va="top",
                fontsize=22, fontweight="bold")
        if unit:
            ax.text(cx, y - 0.030, unit, ha="center", va="top",
                    fontsize=10, color="#555555")
        ax.text(cx, y - 0.052, label, ha="center", va="top",
                fontsize=9, color="#333333")
    y -= 0.080
    hr(y)

    NEUTRAL = STATS_CARD_COLORS["neutral"]

    # === 2b. Forming depth =============================================
    y -= 0.020; section(y, "Forming depth")
    y -= 0.018; header_row(y)
    y -= 0.014
    fd_color = _marker_color(fd_delta, "forming_depth")
    fd_value_str = (f"{fd_val:.3f}"
                    if np.isfinite(fd_val) else "n/a")
    y -= data_row(
        y, "Forming depth (mm)", fd_value_str,
        STATS_CARD_TARGETS["forming_depth"]["text"],
        "Maximum height the bump reached above the sheet plane, "
        "compared to the CAD target (bump_height_mm).",
        fd_color,
    )

    # === 3. Distance metrics ============================================
    y -= 0.010; section(y, "Distance metrics")
    y -= 0.018; header_row(y)
    y -= 0.014
    distance_rows = [
        # (key, q, v, target, desc)
        (None,            "Number of points",     f"{dm.get('n_points', 0):,}", "",
         "Measured points used for the metrics."),
        ("mean_signed",   "Mean signed (mm)",     f"{dm.get('mean_signed_mm', float('nan')):+.3f}",
         STATS_CARD_TARGETS["mean_signed"]["text"],
         "Average signed deviation. Positive = scan biased outside CAD."),
        ("median_signed", "Median signed (mm)",   f"{dm.get('median_signed_mm', float('nan')):+.3f}",
         STATS_CARD_TARGETS["median_signed"]["text"],
         "Middle deviation; robust to outliers."),
        ("std",           "Std (mm)",             f"{dm.get('std_mm', float('nan')):.3f}",
         STATS_CARD_TARGETS["std"]["text"],
         "Spread of deviations around the mean."),
        ("rmse",          "RMSE (mm)",            f"{dm.get('rmse_mm', float('nan')):.3f}",
         STATS_CARD_TARGETS["rmse"]["text"],
         "Typical deviation magnitude. Lower = closer to CAD."),
        ("mad",           "MAD (mm)",             f"{dm.get('mad_mm', float('nan')):.3f}",
         STATS_CARD_TARGETS["mad"]["text"],
         "Median absolute deviation; robust spread."),
        ("p95",           "P95 |dev| (mm)",       f"{dm.get('p95_abs_mm', float('nan')):.3f}",
         STATS_CARD_TARGETS["p95"]["text"],
         "95% of points lie within this distance of the target CAD surface."),
        ("p99",           "P99 |dev| (mm)",       f"{dm.get('p99_abs_mm', float('nan')):.3f}",
         STATS_CARD_TARGETS["p99"]["text"],
         "99% of points lie within this distance of the target CAD surface."),
    ]
    for key, q, v, target, desc in distance_rows:
        if key:
            num = dm.get(_dist_key_to_json(key), float("nan"))
            color = _marker_color(num, key)
        else:
            color = NEUTRAL
        y -= data_row(y, q, v, target, desc, color)

    # === 4. Alignment quality ===========================================
    y -= 0.010; section(y, "Alignment quality")
    y -= 0.018; header_row(y)
    y -= 0.014
    sym_enabled = bool((results.get("symmetry") or {}).get("enabled"))
    sym_finite = np.isfinite(sym)
    sym_value = f"{sym:.3f}" if sym_enabled and sym_finite else "n/a"
    sym_target = STATS_CARD_TARGETS["symmetry"]["text"] if sym_enabled and sym_finite else ""
    sym_desc = (
        "RMS of (deviation rotated 90 deg). Near zero = symmetric, well-aligned."
        if sym_enabled else
        "Optional shape-specific check. Enable only for fourfold-symmetric CAD."
    )
    align_rows = [
        ("icp_rmse", "ICP RMSE (mm)",          f"{icp.get('rmse', float('nan')):.3f}",
         STATS_CARD_TARGETS["icp_rmse"]["text"],
         "Best-fit alignment residual; lower = closer overlap.",
         icp.get("rmse", float("nan"))),
        (None,       "ICP iterations",         f"{icp.get('iters', 0)}", "",
         "Refinement steps until alignment converged.", None),
        (None,       "Best yaw angle (deg)",   f"{yaw.get('best_angle_deg', float('nan')):.0f}", "",
         "Rotation around bump axis with lowest alignment error.", None),
        ("symmetry" if sym_enabled else None, "Symmetry residual (mm)", sym_value,
         sym_target, sym_desc, sym if sym_enabled and sym_finite else None),
    ]
    for key, q, v, target, desc, num in align_rows:
        color = _marker_color(num, key) if key else NEUTRAL
        y -= data_row(y, q, v, target, desc, color)

    # === 5. Scope accounting (no targets — pure counts) =================
    y -= 0.010; section(y, "Scope accounting")
    y -= 0.018; header_row(y, with_target=False)
    y -= 0.014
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
    for q, v, desc in scope_rows:
        y -= data_row(y, q, v, "", desc, NEUTRAL, q_mono=True)

    # === 6. Optional radial cross-sections ===============================
    if radii:
        y -= 0.010; section(y, "Springback cross-sections")
        y -= 0.016
        ax.text(LM, y, f"Δr target: {STATS_CARD_TARGETS['delta_r']['text']}",
                ha="left", va="top", fontsize=8.5,
                color="#555555", style="italic")
        y -= 0.016
        Z_X, SR_X, CR_X, DR_MX, DR_VX = LM, LM + 0.18, LM + 0.40, LM + 0.61, LM + 0.625
        ax.text(Z_X,   y, "Z (mm)",           fontsize=9, fontweight="bold", va="top")
        ax.text(SR_X,  y, "Scan radius (mm)", fontsize=9, fontweight="bold", va="top")
        ax.text(CR_X,  y, "CAD radius (mm)",  fontsize=9, fontweight="bold", va="top")
        ax.text(DR_VX, y, "Δr (mm)",          fontsize=9, fontweight="bold", va="top")
        y -= 0.014
        for r in radii:
            color = _marker_color(r["delta_r_mm"], "delta_r")
            ax.text(Z_X,  y, f"{r['z_level_mm']:.2f}",
                    fontsize=8.5, va="top", family="DejaVu Sans Mono")
            ax.text(SR_X, y, f"{r['scan_radius_mm']:.3f}",
                    fontsize=8.5, va="top", family="DejaVu Sans Mono")
            ax.text(CR_X, y, f"{r['cad_radius_mm']:.3f}",
                    fontsize=8.5, va="top", family="DejaVu Sans Mono")
            marker(y, DR_MX, color)
            ax.text(DR_VX, y, f"{r['delta_r_mm']:+.3f}",
                    fontsize=8.5, va="top", family="DejaVu Sans Mono")
            y -= 0.0135

    # Fill the open lower area with the sign convention so poster/report
    # readers do not need to remember the red/blue meaning from another
    # figure. Keep it anchored low enough to avoid table overlap.
    legend_y = max(0.055, min(y - 0.020, 0.170))
    ax.text(
        LM, legend_y, SIGN_LEGEND_TEXT,
        ha="left", va="top", fontsize=10, color="#333333",
        bbox=dict(boxstyle="round,pad=0.45",
                  facecolor="#f4f4f4",
                  edgecolor="#dddddd",
                  linewidth=0.9),
    )

    fig.savefig(out / f"{run_id}_stats_card.png", dpi=150)
    plt.close(fig)


# Map STATS_CARD_TARGETS keys → JSON keys in distance_metrics for color lookup.
def _dist_key_to_json(key: str) -> str:
    return {
        "rmse":          "rmse_mm",
        "mean_signed":   "mean_signed_mm",
        "median_signed": "median_signed_mm",
        "std":           "std_mm",
        "mad":           "mad_mm",
        "p95":           "p95_abs_mm",
        "p99":           "p99_abs_mm",
    }.get(key, key)


def plot_diagnostic_detrend(raw: np.ndarray, detrended: np.ndarray,
                             info: dict, out: Path, run_id: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(raw[:, 0], raw[:, 2], c=raw[:, 2], cmap="viridis", s=1)
    axes[0].set_title(f"Before detrend (tilt X={info['tilt_x_deg']:.1f}°)")
    axes[0].set_xlabel("X (mm)"); axes[0].set_ylabel("Z (mm)")
    axes[1].scatter(detrended[:, 0], detrended[:, 2], c=detrended[:, 2],
                    cmap="viridis", s=1)
    axes[1].set_title("After detrend"); axes[1].set_xlabel("X (mm)"); axes[1].set_ylabel("Z (mm)")
    fig.suptitle(f"Sheet tilt correction  [{run_id}]")
    fig.tight_layout()
    fig.savefig(out / f"{run_id}_diagnostic_detrend.png", dpi=150)
    plt.close(fig)


# ============================================================
# Alignment diagnostics
# ============================================================
def plot_alignment_check(scan_pre_icp: np.ndarray, scan_post_icp: np.ndarray,
                         cad_samples: np.ndarray, cad_tip_xy: np.ndarray,
                         cad_tip_z: float, bump_h: float,
                         out: Path, run_id: str,
                         mirror_x: bool = False,
                         mirror_y: bool = False):
    """2×4 cross-section overlay: scan scatter vs. CAD outline at four Z-levels.
    Top row = pre-ICP (tip-translated only); bottom row = post-ICP (full ICP).
    Residual yaw or tilt shows as scatter missing the CAD outline."""
    height_fracs = np.linspace(0.25, 0.85, 4)
    z_levels = cad_tip_z - bump_h * (1.0 - height_fracs)
    half_band = 0.75  # mm — 3× voxel size, ensures enough points at every level

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(f"Alignment check  [{run_id}]", fontsize=12)
    cad_samples_vis = _visual_points(cad_samples, mirror_x, mirror_y)
    scan_pre_vis = _visual_points(scan_pre_icp, mirror_x, mirror_y)
    scan_post_vis = _visual_points(scan_post_icp, mirror_x, mirror_y)
    cad_tip_vis = _visual_points(
        np.array([[cad_tip_xy[0], cad_tip_xy[1], 0.0]]), mirror_x, mirror_y
    )[0, :2]

    for col, (z, frac) in enumerate(zip(z_levels, height_fracs)):
        cad_sl = cad_samples_vis[np.abs(cad_samples_vis[:, 2] - z) < half_band]
        if len(cad_sl) > 3:
            angles = np.arctan2(cad_sl[:, 1] - cad_tip_vis[1],
                                cad_sl[:, 0] - cad_tip_vis[0])
            order = np.argsort(angles)
            cad_x = np.append(cad_sl[order, 0], cad_sl[order[0], 0])
            cad_y = np.append(cad_sl[order, 1], cad_sl[order[0], 1])
        else:
            cad_x = cad_y = np.array([])

        for row, (scan, label) in enumerate([(scan_pre_vis, "Pre-ICP"),
                                              (scan_post_vis, "Post-ICP")]):
            ax = axes[row, col]
            scan_sl = scan[np.abs(scan[:, 2] - z) < half_band]
            if len(cad_x):
                ax.plot(cad_x, cad_y, "k-", lw=1.0)
            if len(scan_sl):
                ax.scatter(scan_sl[:, 0], scan_sl[:, 1], s=1, c="#4C72B0", alpha=0.5)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=7)
            if col == 0:
                ax.set_ylabel(f"{label}\nY (mm)", fontsize=8)
            if row == 0:
                ax.set_title(f"Z = {z:.1f} mm  ({frac:.0%} height)", fontsize=8)

    fig.tight_layout()
    fig.savefig(out / f"{run_id}_alignment_check.png", dpi=150)
    plt.close(fig)


def compute_symmetry_residual(scan_pts: np.ndarray, d_signed: np.ndarray,
                               tip_xy: np.ndarray, grid_res_mm: float = 1.0) -> float:
    """RMS of (deviation_grid − deviation_grid_rotated_90°) centred on bump tip.

    Assumes 4-fold rotational symmetry (truncated-square pyramid). Do not use
    for asymmetric geometries — the metric would be misleading.
    Near zero for a correctly aligned symmetric bump; elevated when misaligned
    or when one slope is systematically biased (e.g. uneven scanner lighting).
    """
    xy = scan_pts[:, :2] - tip_xy
    bins = np.arange(-20.0, 20.0 + grid_res_mm, grid_res_mm)
    H_sum, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=bins, weights=d_signed)
    H_cnt, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=bins)
    with np.errstate(invalid="ignore"):
        grid = np.where(H_cnt > 0, H_sum / H_cnt, np.nan)
    grid_rot = np.rot90(grid, 1)
    diff = grid_rot - grid
    valid = np.isfinite(diff)
    if valid.sum() < 10:
        return float("nan")
    return float(np.sqrt(np.mean(diff[valid] ** 2)))


# ============================================================
# Scan-vs-CAD visual comparator payload
# ============================================================
def record_pre_align_pair(scan_pts: np.ndarray, cad_verts: np.ndarray,
                          cad_faces: np.ndarray, out: Path, run_id: str,
                          d_signed: Optional[np.ndarray] = None,
                          in_scope: Optional[np.ndarray] = None,
                          missing_surface_points: Optional[np.ndarray] = None,
                          missing_cad_surface_points: Optional[np.ndarray] = None):
    """Save aligned scan + CAD mesh data for the interactive HTML viewer.

    v0.8.7: `in_scope` (bool mask, length N) marks scan points that lie
    inside the CAD bump's analysis scope (above z threshold and inside
    the XY footprint hull). The viewer uses this to color sheet/out-of-
    scope points neutrally instead of coloring them by their nearest-CAD
    signed distance, which is meaningless once the scan extends past the
    CAD model's XY extent (the previous "deep-red ring" artifact).
    """
    arrays = dict(
        scan_aligned=scan_pts.astype(np.float32),
        cad_vertices=cad_verts.astype(np.float32),
    )
    if cad_faces is not None and len(cad_faces):
        arrays["cad_faces"] = cad_faces.astype(np.int32)
    if d_signed is not None:
        arrays["d_signed"] = d_signed.astype(np.float32)
    if in_scope is not None:
        arrays["in_scope"] = in_scope.astype(np.bool_)
    np.savez_compressed(out / f"{run_id}_visualcompare_pair.npz", **arrays)


# ============================================================
# Main pipeline
# ============================================================
def evaluate(cad_path: str, scan_path: str, output_dir: str,
             run_id: Optional[str] = None, config: Optional[Config] = None) -> dict:
    cfg = config or Config()
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    run_id = run_id or Path(scan_path).stem
    np.random.seed(int(cfg.random_seed))   # v0.7.1: deterministic mesh sampling

    print(f"\n=== SPIF Evaluation: {run_id} ===")
    print(f"  Random seed: {cfg.random_seed}")
    print(f"[1/7] Loading CAD: {cad_path}")
    cad_verts, cad_faces = load_any(cad_path)
    if cfg.flip_cad_z:
        cad_verts, cad_faces = flip_mesh_z(cad_verts, cad_faces)
        print("  CAD Z flipped (mold-cavity convention; face normals preserved)")
    if cfg.geometry_axis_mode in ("auto", "sheet_plane"):
        cad_verts, cad_faces, cad_axis_info = normalize_cad_axes(cad_verts, cad_faces)
        if cad_axis_info.get("enabled"):
            print(f"  CAD axes normalized: thin axis '{cad_axis_info['thin_axis']}' "
                  f"rotated to Z, sheet anchored at Z=0"
                  + (" (feature flipped to +Z)"
                     if cad_axis_info["flipped_feature_to_positive_z"] else ""))
    elif cfg.geometry_axis_mode == "legacy_z":
        cad_axis_info = {"enabled": False, "reason": "legacy_z_mode"}
    else:
        raise ValueError(f"Unknown geometry_axis_mode: {cfg.geometry_axis_mode!r}")
    cad_sheet_z = (float(cfg.cad_sheet_z_mm)
                   if cfg.cad_sheet_z_mm is not None
                   else float(np.min(cad_verts[:, 2])))
    cad_surface_info = {
        "sheet_z_mm": cad_sheet_z,
        "sheet_tol_mm": float(cfg.cad_sheet_tol_mm),
        "sheet_faces_removed": 0,
        "active_faces": int(len(cad_faces)),
        "active_vertices": int(len(cad_verts)),
    }
    if cfg.exclude_cad_sheet:
        cad_verts, cad_faces, cad_surface_info = extract_active_cad_surface(
            cad_verts, cad_faces, cad_sheet_z, cfg.cad_sheet_tol_mm)
        print(f"  CAD sheet plane excluded from active surface "
              f"(removed {cad_surface_info['sheet_faces_removed']:,} faces "
              f"at Z={cad_sheet_z:+.3f} mm)")
    target_verts, target_faces, target_info = isolate_cad_target_surface(
        cad_verts, cad_faces, cad_sheet_z,
        tol=cfg.cad_sheet_tol_mm,
        mode=cfg.cad_target_surface,
        min_normal_z=cfg.cad_target_min_normal_z,
    )
    cad_verts, cad_faces = target_verts, target_faces
    cad_surface_info.update(target_info)
    if target_info.get("single_surface_only"):
        print(f"  CAD target surface isolated "
              f"({target_info['surface_selection']}; "
              f"removed {target_info['target_faces_removed']:,} backside/thickness faces)")
    elif cfg.cad_target_surface != "all":
        print(f"  CAD target surface kept as-is "
              f"({target_info.get('surface_selection_fallback', 'no selection')})")
    cad_surface_info["geometry_axis"] = cad_axis_info
    inferred_bump_height_mm = infer_cad_feature_height(cad_verts, cad_sheet_z)
    bump_height_mm = (float(cfg.bump_height_mm)
                      if cfg.bump_height_mm is not None
                      else inferred_bump_height_mm)
    bump_height_source = ("config_override"
                          if cfg.bump_height_mm is not None
                          else "cad_max_z_minus_sheet_z")
    cad_surface_info["inferred_bump_height_mm"] = float(inferred_bump_height_mm)
    print(f"  Target forming height: {bump_height_mm:.3f} mm "
          f"({bump_height_source})")

    print(f"     Loading scan: {scan_path}")
    scan_pts, _ = load_any(scan_path)
    print(f"  CAD: {len(cad_verts):,} verts / {len(cad_faces):,} faces")
    print(f"  Scan: {len(scan_pts):,} points")

    stage_bounds: dict = {"scan_raw": _bounds(scan_pts),
                          "cad_after_flip": _bounds(cad_verts)}

    print("\n[2/7] Preprocessing scan...")
    scan_axis_normalized = False
    if cfg.geometry_axis_mode in ("auto", "sheet_plane"):
        scan_plane = robust_dominant_plane(
            scan_pts,
            inlier_tol_mm=cfg.sheet_plane_inlier_tol_mm,
            ransac_samples=cfg.sheet_plane_ransac_samples,
        )
        plane_normal_abs_z = (abs(float(scan_plane["normal"][2]))
                              if scan_plane is not None else 1.0)
        if scan_plane is not None and (
                cfg.geometry_axis_mode == "sheet_plane"
                or plane_normal_abs_z < cfg.scan_sheet_normal_z_threshold):
            scan_pts, detrend_info = align_points_to_sheet_plane(scan_pts, scan_plane)
            detrend_info["method"] = "scan_" + detrend_info["method"]
            scan_axis_normalized = True
            print(f"  Scan axes normalized from dominant sheet plane "
                  f"(normal |Z|={plane_normal_abs_z:.3f}, "
                  f"{detrend_info['sheet_inlier_count']:,} inlier pts)")
    if not scan_axis_normalized:
        if cfg.detrend_sheet:
            scan_pts, detrend_info = detrend_plane(scan_pts, cfg.detrend_outer_fraction)
            print(f"  Detrended: tilt X={detrend_info['tilt_x_deg']:+.2f}°, "
                  f"Y={detrend_info['tilt_y_deg']:+.2f}°")
        else:
            detrend_info = {}
    stage_bounds["scan_detrended"] = _bounds(scan_pts)

    if cfg.bump_direction == "auto":
        scan_pts, original_dir = auto_orient_bump(scan_pts)
        print(f"  Bump direction detected: {original_dir} (auto-flipped to up)")
    else:
        original_dir = cfg.bump_direction
    stage_bounds["scan_flipped"] = _bounds(scan_pts)

    tip_xy, tip_z = find_bump_tip(scan_pts)
    print(f"  Tip XY=({tip_xy[0]:+.2f}, {tip_xy[1]:+.2f}), Z={tip_z:.2f}")
    # v0.8.7: auto-enlarge the cylindrical crop so the full CAD bump
    # footprint always fits, plus a safety pad for tip-detection error.
    # The fixed roi_radius_mm=22 was just barely larger than the bump's
    # corner-to-center distance (~21.2 mm for a 30x30 mm pyramidal bump),
    # so any tip mis-detection > 1 mm clipped a chunk of the bump corner.
    # The auto-size uses CAD bump XY extent (known up front, before scan
    # preprocessing) as the lower bound.
    cad_tip_xy_pre, cad_tip_z_pre = find_bump_tip(cad_verts)
    cad_bump_mask_pre = cad_verts[:, 2] >= (cad_tip_z_pre - bump_height_mm
                                              + cfg.bump_base_margin_mm)
    if cad_bump_mask_pre.sum() >= 3:
        cad_bump_xy_pre = cad_verts[cad_bump_mask_pre, :2]
        cad_bump_max_r = float(np.linalg.norm(
            cad_bump_xy_pre - cad_tip_xy_pre, axis=1).max())
        required_radius = cad_bump_max_r + cfg.crop_safety_margin_mm
        effective_roi = max(cfg.roi_radius_mm, required_radius)
        if effective_roi > cfg.roi_radius_mm + 1e-6:
            print(f"  Auto-enlarging crop radius {cfg.roi_radius_mm:.1f} -> "
                  f"{effective_roi:.1f} mm "
                  f"(CAD bump max r {cad_bump_max_r:.2f} + safety "
                  f"{cfg.crop_safety_margin_mm:.1f})")
    else:
        effective_roi = cfg.roi_radius_mm
        cad_bump_max_r = None
    scan_pre_crop = scan_pts
    _crop_r = np.linalg.norm(scan_pre_crop[:, :2] - tip_xy, axis=1)
    _z_floor = tip_z - bump_height_mm * cfg.z_floor_margin
    crop_keep_mask = (_crop_r <= effective_roi) & (scan_pre_crop[:, 2] >= _z_floor)
    scan_pts = cylindrical_crop(scan_pts, tip_xy, effective_roi)
    scan_pts = z_floor_crop(scan_pts, tip_z, bump_height_mm, cfg.z_floor_margin)
    scan_pts = statistical_outlier_removal(scan_pts, cfg.outlier_k, cfg.outlier_std_ratio)
    scan_pts = voxel_downsample(scan_pts, cfg.voxel_size_mm)
    print(f"  After preprocess: {len(scan_pts):,} points")

    print("\n[3/7] Aligning scan to CAD...")
    cad_tip_xy, cad_tip_z = find_bump_tip(cad_verts)

    # v0.8.3: bump-region centroid pre-alignment. Use thousands of
    # bump-region points (z above bump_base + margin) instead of the
    # tip mean of the top 1%.
    #
    # v0.8.8: use a separate bump-only alignment cloud. The clean
    # AESUB-sprayed scan contains a large, well-sampled flat sheet. If those
    # sheet points are allowed into ICP, they dominate the nearest-neighbour
    # cost even though the CAD only contains the formed bump. The full cropped
    # scan is still transformed and saved for diagnostics/viewer output.
    cad_bump_base_z_pre = cad_tip_z - bump_height_mm
    z_thr_pre = cad_bump_base_z_pre + cfg.bump_base_margin_mm
    cad_bump_mask = cad_verts[:, 2] >= z_thr_pre
    cad_centroid_xy = (cad_verts[cad_bump_mask, :2].mean(axis=0)
                       if cad_bump_mask.sum() >= 3 else cad_tip_xy)

    crop_r = np.linalg.norm(scan_pts[:, :2] - tip_xy, axis=1)
    ring_inner = min(18.0, max(0.0, effective_roi - 5.0))
    # v0.9.14: keep the sheet ring outside the CAD bump footprint. On wide
    # formed shapes (e.g. a 40 mm frustum) the legacy 18 mm inner radius
    # sat ON the formed wall, so wall points polluted the sheet percentiles
    # and biased the Z anchor and forming depth.
    if cad_bump_max_r is not None:
        ring_inner = max(ring_inner,
                         min(cad_bump_max_r + 0.5, effective_roi - 2.0))
    sheet_ring = (crop_r >= ring_inner) & (crop_r <= effective_roi)
    if sheet_ring.sum() >= 50:
        sheet_ref_z = float(np.percentile(
            scan_pts[sheet_ring, 2], cfg.alignment_sheet_percentile))
        sheet_anchor_z = float(np.percentile(
            scan_pts[sheet_ring, 2], cfg.sheet_anchor_percentile))
        sheet_ref_method = (f"outer_ring_p{cfg.alignment_sheet_percentile:g}"
                            f"_{ring_inner:.1f}-{effective_roi:.1f}mm")
        sheet_anchor_method = (f"outer_ring_p{cfg.sheet_anchor_percentile:g}"
                               f"_{ring_inner:.1f}-{effective_roi:.1f}mm")
    else:
        sheet_ref_z = float(np.percentile(scan_pts[:, 2], 25.0))
        sheet_anchor_z = float(np.percentile(scan_pts[:, 2], 25.0))
        sheet_ref_method = "global_p25_fallback"
        sheet_anchor_method = "global_p25_fallback"
    scan_base_threshold = tip_z - bump_height_mm + cfg.bump_base_margin_mm
    alignment_z_threshold = max(
        scan_base_threshold,
        sheet_ref_z + cfg.alignment_sheet_clearance_mm,
    )
    scan_bump_mask = scan_pts[:, 2] >= alignment_z_threshold
    if scan_bump_mask.sum() < 500 and len(scan_pts) >= 500:
        alignment_z_threshold = float(np.percentile(scan_pts[:, 2], 70.0))
        scan_bump_mask = scan_pts[:, 2] >= alignment_z_threshold
        sheet_ref_method += "_relaxed_to_global_p70"
    scan_align_pts = scan_pts[scan_bump_mask]
    print(f"  Alignment cloud: {len(scan_align_pts):,}/{len(scan_pts):,} pts "
          f"(Z >= {alignment_z_threshold:+.2f} mm, sheet ref {sheet_ref_z:+.2f} mm)")

    if cad_bump_mask.sum() >= 3 and len(scan_align_pts) >= 3:
        scan_centroid_xy = scan_align_pts[:, :2].mean(axis=0)
        translation = np.array([cad_centroid_xy[0] - scan_centroid_xy[0],
                                cad_centroid_xy[1] - scan_centroid_xy[1],
                                cad_sheet_z - sheet_anchor_z])
        pre_align_method = "sheet-gated_bump_centroid_xy_+_sheet_z_anchor"
        print(f"  Pre-align: centroid XY=({scan_centroid_xy[0]:+.2f},{scan_centroid_xy[1]:+.2f}) "
              f"-> CAD centroid=({cad_centroid_xy[0]:+.2f},{cad_centroid_xy[1]:+.2f})")
        print(f"  Z anchor: scan sheet {sheet_anchor_z:+.3f} mm -> "
              f"CAD sheet {cad_sheet_z:+.3f} mm")
    else:
        # Fallback for degenerate cases (very few bump-region points).
        translation = np.array([cad_tip_xy[0] - tip_xy[0],
                                cad_tip_xy[1] - tip_xy[1],
                                cad_sheet_z - sheet_anchor_z])
        pre_align_method = "tip_mean_fallback"
        print("  Pre-align: <3 bump-region points; falling back to tip-mean translation")
    T_pre = translation_transform(translation)
    scan_init = apply_transform(scan_pts, T_pre)
    scan_align_init = apply_transform(scan_align_pts, T_pre)

    # Pre-ICP bump centroid in CAD frame, for the post-ICP XY-drift check.
    scan_init_bump_xy = scan_align_init[:, :2].mean(axis=0) \
        if len(scan_align_init) >= 3 else (scan_init[:, :2].mean(axis=0))

    cad_samples = sample_mesh_surface(cad_verts, cad_faces,
                                       n_samples=max(20000, len(scan_align_init)*2))
    best_yaw, T_yaw_short, yaw_info = yaw_search_transform(
        scan_align_init, cad_samples, cad_tip_xy, cfg.yaw_search_angles_deg,
        icp_max_distance=cfg.icp_max_distance_mm,
        lock_xy=cfg.icp_lock_xy,
    )
    print(f"  Best yaw: {best_yaw:.0f}°  (post-ICP RMSE {yaw_info['icp_rmse_by_angle'][best_yaw]:.3f} mm)")
    scan_align_yawed = apply_transform(scan_align_init, T_yaw_short)
    scan_align_aligned, T_icp, icp_info = icp_point_to_point(
        scan_align_yawed, cad_samples,
        max_distance=cfg.icp_max_distance_mm,
        max_iters=cfg.icp_max_iterations,
        tol=cfg.icp_tolerance,
        lock_xy=cfg.icp_lock_xy,
    )
    T_alignment = compose_transforms(T_icp, compose_transforms(T_yaw_short, T_pre))
    scan_aligned = apply_transform(scan_pts, T_alignment)
    if cfg.icp_lock_xy:
        print("  ICP XY translation locked (v0.8.3 mode)")
    print(f"  ICP: {icp_info['iters']} iters, RMSE {icp_info['rmse']:.3f} mm, "
          f"{icp_info['inliers']:,} inliers")

    # v0.8.3: post-ICP XY-drift diagnostic. Compares the bump centroid
    # before ICP (scan_init, in CAD frame) and after ICP (scan_aligned).
    # A drift > 1 mm in XY means ICP slid the scan sideways from its
    # already-centered pre-align position; usually a wrong local minimum.
    if len(scan_align_aligned) >= 3 and cad_bump_mask.sum() >= 3:
        post_centroid = scan_align_aligned[:, :2].mean(axis=0)
        icp_xy_drift = float(np.linalg.norm(post_centroid - scan_init_bump_xy))
        icp_xy_drift_xy = (float(post_centroid[0] - scan_init_bump_xy[0]),
                           float(post_centroid[1] - scan_init_bump_xy[1]))
    else:
        icp_xy_drift = float("nan")
        icp_xy_drift_xy = (float("nan"), float("nan"))
    icp_info["xy_drift_mm"] = icp_xy_drift
    icp_info["xy_drift_xy_mm"] = list(icp_xy_drift_xy)
    icp_info["pre_align_method"] = pre_align_method
    icp_info["alignment_cloud_points"] = int(len(scan_align_pts))
    icp_info["alignment_z_threshold_mm"] = float(alignment_z_threshold)
    icp_info["alignment_sheet_reference_z_mm"] = float(sheet_ref_z)
    icp_info["alignment_sheet_reference_method"] = sheet_ref_method
    if np.isfinite(icp_xy_drift) and icp_xy_drift > 1.0:
        print(f"  WARNING: ICP XY drift = {icp_xy_drift:.2f} mm "
              f"(dx={icp_xy_drift_xy[0]:+.2f}, dy={icp_xy_drift_xy[1]:+.2f}). "
              f"Wrong local minimum likely.")
    else:
        print(f"  ICP XY drift: {icp_xy_drift:.2f} mm")

    # v0.8.3.1: hard post-ICP centroid snap. After ICP converges, translate
    # the scan in XY so its bump-region centroid lands exactly on the CAD
    # bump centroid. Pure rigid translation; preserves the rotation ICP
    # found and the Z position. This is the last-resort guarantee that
    # the scan bump is centered on the CAD bump regardless of ICP's local
    # minima. Disabled with --no-centroid-snap.
    if cfg.post_icp_centroid_snap and len(scan_align_aligned) >= 3:
        snap_dxy = cad_centroid_xy - scan_align_aligned[:, :2].mean(axis=0)
        scan_aligned = scan_aligned.copy()
        scan_aligned[:, 0] += snap_dxy[0]
        scan_aligned[:, 1] += snap_dxy[1]
        scan_align_aligned = scan_align_aligned.copy()
        scan_align_aligned[:, 0] += snap_dxy[0]
        scan_align_aligned[:, 1] += snap_dxy[1]
        icp_info["post_icp_centroid_snap_dxy_mm"] = [float(snap_dxy[0]),
                                                      float(snap_dxy[1])]
        print(f"  Post-ICP centroid snap: ({snap_dxy[0]:+.2f}, {snap_dxy[1]:+.2f}) mm")

    # v0.9.0: the sheet plane is the Z reference. ICP is useful for yaw and
    # shape overlap, but it should not be allowed to leave the scan sheet
    # floating through the CAD. Re-anchor Z after ICP using a local sheet
    # ring.
    # v0.9.14: build that ring in the CAD frame around the CAD bump centroid
    # instead of reusing the scan-frame ring. The scan-frame ring is centered
    # on the top-1% tip estimate, which can sit a few mm off the true feature
    # axis (e.g. on a tilted flat apex plateau); the eccentric ring then
    # catches formed-wall points and the snap drags the sheet away from Z=0.
    post_r = np.linalg.norm(scan_aligned[:, :2] - cad_centroid_xy, axis=1)
    post_ring = (post_r >= ring_inner) & (post_r <= effective_roi)
    sheet_snap_candidate_dz = 0.0
    post_sheet_snap_accepted = False
    post_sheet_snap_reject_reason = "no_candidate"
    post_sheet_candidate_rmse = float("nan")
    sheet_ring_flatness_mm = float("nan")
    sheet_ring_raw_iqr_mm = float("nan")
    if post_ring.sum() >= 50:
        _ring_xyz = scan_aligned[post_ring]
        _ring_z = _ring_xyz[:, 2]
        post_sheet_z = float(np.percentile(_ring_z, cfg.sheet_anchor_percentile))
        # Robust Z spread of the ring about its own best-fit plane: small for a
        # genuine flat sheet (tilted or not), large for a sloped/curved formed
        # wall mistaken for the sheet. See sheet_ring_flatness().
        sheet_ring_flatness_mm, sheet_ring_raw_iqr_mm = sheet_ring_flatness(_ring_xyz)
        post_sheet_method = (f"cad_frame_ring_p{cfg.sheet_anchor_percentile:g}"
                             f"_{ring_inner:.1f}-{effective_roi:.1f}mm"
                             f"_n{int(post_ring.sum())}")
        sheet_snap_candidate_dz = cad_sheet_z - post_sheet_z
        if len(scan_align_aligned):
            _candidate_align = scan_align_aligned.copy()
            _candidate_align[:, 2] += sheet_snap_candidate_dz
            _d_candidate, _ = cKDTree(cad_samples).query(_candidate_align)
            _m_candidate = _d_candidate <= cfg.icp_max_distance_mm
            if _m_candidate.sum() >= 50:
                post_sheet_candidate_rmse = float(
                    np.sqrt(np.mean(_d_candidate[_m_candidate] ** 2)))
        post_sheet_snap_accepted, post_sheet_snap_reject_reason = (
            should_accept_sheet_snap(
                sheet_snap_candidate_dz,
                sheet_ring_flatness_mm,
                cfg.post_icp_sheet_snap_max_abs_mm,
                cfg.post_icp_sheet_snap_max_ring_flatness_mm,
            )
        )
        if post_sheet_snap_accepted:
            sheet_snap_dz = sheet_snap_candidate_dz
        else:
            sheet_snap_dz = 0.0
            post_sheet_method += f"_rejected_{post_sheet_snap_reject_reason}"
    else:
        # No genuine sheet outside the CAD footprint (e.g. the scan covers
        # only the formed feature). Any other "sheet" estimate would be
        # formed-surface points in disguise and would drag the scan off the
        # good ICP Z fit, so trust ICP's Z and skip the snap.
        post_sheet_z = float("nan")
        post_sheet_method = "skipped_no_sheet_ring_support_trusting_icp_z"
        sheet_snap_dz = 0.0
        post_sheet_snap_reject_reason = "no_sheet_ring_support"
    scan_aligned = scan_aligned.copy()
    scan_aligned[:, 2] += sheet_snap_dz
    if len(scan_align_aligned):
        scan_align_aligned = scan_align_aligned.copy()
        scan_align_aligned[:, 2] += sheet_snap_dz
    icp_info["rmse_before_sheet_z_anchor"] = icp_info.get("rmse")
    if len(scan_align_aligned):
        _d_align, _ = cKDTree(cad_samples).query(scan_align_aligned)
        _m_align = _d_align <= cfg.icp_max_distance_mm
        if _m_align.sum() >= 50:
            icp_info["rmse"] = float(np.sqrt(np.mean(_d_align[_m_align] ** 2)))
            icp_info["inliers"] = int(_m_align.sum())
    icp_info["sheet_anchor_z_before_align_mm"] = float(sheet_anchor_z)
    icp_info["sheet_anchor_method"] = sheet_anchor_method
    icp_info["post_icp_sheet_method"] = post_sheet_method
    icp_info["post_icp_sheet_z_before_snap_mm"] = float(post_sheet_z)
    icp_info["post_icp_sheet_candidate_snap_dz_mm"] = float(sheet_snap_candidate_dz)
    icp_info["post_icp_sheet_candidate_rmse"] = float(post_sheet_candidate_rmse)
    icp_info["post_icp_sheet_ring_flatness_mm"] = float(sheet_ring_flatness_mm)
    icp_info["post_icp_sheet_ring_raw_iqr_mm"] = float(sheet_ring_raw_iqr_mm)
    icp_info["post_icp_sheet_snap_accepted"] = bool(post_sheet_snap_accepted)
    icp_info["post_icp_sheet_snap_reject_reason"] = post_sheet_snap_reject_reason
    icp_info["post_icp_sheet_snap_dz_mm"] = float(sheet_snap_dz)
    icp_info["cad_sheet_z_mm"] = float(cad_sheet_z)
    if post_sheet_snap_accepted:
        print(f"  Post-ICP sheet Z snap: {sheet_snap_dz:+.3f} mm "
              f"(sheet {post_sheet_z:+.3f} -> {cad_sheet_z:+.3f})")
    elif post_ring.sum() >= 50:
        print(f"  Post-ICP sheet Z snap rejected: "
              f"{sheet_snap_candidate_dz:+.3f} mm "
              f"({post_sheet_snap_reject_reason}; "
              f"candidate RMSE {post_sheet_candidate_rmse:.3f})")
    else:
        print(f"  Post-ICP sheet Z snap: +0.000 mm "
              f"(no sheet ring support; trusting ICP Z)")

    stage_bounds["scan_post_icp"] = _bounds(scan_aligned)
    scan_post_icp_full = scan_aligned.copy()   # v0.8.1: preserve for scope diag

    print("\n[4/7] Applying analysis scope filter...")
    n_before_scope = len(scan_aligned)
    cad_bump_base_z = cad_sheet_z
    hull_verts_xy = None
    # v0.8.1: per-point category masks in the full post-ICP index space
    full_z_mask  = np.ones(n_before_scope, dtype=bool)
    full_xy_mask = np.ones(n_before_scope, dtype=bool)
    if cfg.analysis_scope == "bump_only":
        # --- Z filter ---
        z_threshold = cad_sheet_z + cfg.bump_base_margin_mm
        z_mask = scan_aligned[:, 2] >= z_threshold
        full_z_mask = z_mask
        n_z_excluded = int(n_before_scope - z_mask.sum())
        scan_after_z = scan_aligned[z_mask]

        # --- XY filter: projected CAD surface footprint, expanded by margin ---
        cad_bump_xy = cad_verts[cad_verts[:, 2] >= z_threshold, :2]
        cad_sample_xy = cad_samples[cad_samples[:, 2] >= z_threshold, :2]
        cad_footprint_xy = (np.vstack([cad_bump_xy, cad_sample_xy])
                            if len(cad_sample_xy) else cad_bump_xy)
        if len(cad_footprint_xy) >= 3:
            xy_mask = points_near_projected_footprint(
                scan_after_z[:, :2], cad_footprint_xy,
                cfg.bump_xy_footprint_margin_mm)
            full_xy_mask = np.zeros(n_before_scope, dtype=bool)
            full_xy_mask[z_mask] = xy_mask
            scan_aligned = scan_after_z[xy_mask]
            n_xy_excluded = int(len(scan_after_z) - len(scan_aligned))
            if len(cad_bump_xy) >= 3:
                hull = ConvexHull(cad_bump_xy)
                hull_verts_xy = cad_bump_xy[hull.vertices]   # diagnostic outline only
            xy_footprint_method = "projected_cad_surface_nearest_xy"
        else:
            scan_aligned = scan_after_z
            n_xy_excluded = 0
            xy_footprint_method = "skipped_<3_cad_footprint_points"
            print("  WARNING: <3 CAD footprint points above Z threshold; XY filter skipped")

        n_sheet_excluded = n_z_excluded + n_xy_excluded
        print(f"  bump_only:")
        print(f"    Z filter:  Z >= {z_threshold:+.2f} mm   "
              f"(excluded {n_z_excluded:,})")
        print(f"    XY filter: projected CAD footprint + {cfg.bump_xy_footprint_margin_mm:.2f} mm  "
              f"(excluded {n_xy_excluded:,})")
        print(f"    Kept {len(scan_aligned):,}/{n_before_scope:,}")
    elif cfg.analysis_scope == "bump_and_sheet":
        z_threshold = None
        n_z_excluded = 0
        n_xy_excluded = 0
        n_sheet_excluded = 0
        xy_footprint_method = "disabled_bump_and_sheet"
        print("  bump_and_sheet: keeping all aligned points (legacy v0.5.x behaviour)")
    else:
        raise ValueError(f"Unknown analysis_scope: {cfg.analysis_scope!r}")
    scope_info = {
        "analysis_scope":              cfg.analysis_scope,
        "z_threshold_mm":              z_threshold,
        "bump_base_margin_mm":         cfg.bump_base_margin_mm,
        "bump_xy_footprint_margin_mm": cfg.bump_xy_footprint_margin_mm,
        "cad_bump_base_z_mm":          float(cad_bump_base_z),
        "cad_sheet_z_mm":              float(cad_sheet_z),
        "n_before_scope":              int(n_before_scope),
        "n_z_excluded":                n_z_excluded,
        "n_xy_excluded":               n_xy_excluded,
        "n_sheet_points_excluded":     n_sheet_excluded,
        "xy_footprint_method":         xy_footprint_method,
    }

    print("\n[5/7] Computing C2M signed distances...")
    d_signed, _ = compute_signed_distances(scan_aligned, cad_verts, cad_faces)
    n_total = len(d_signed)
    # v0.8.6: also compute signed distances on the FULL post-ICP cloud
    # (before scope filter) so the HTML viewer can render the entire scan
    # including the bump wall meeting the sheet (the 0 to 0.5 mm Z band
    # that the scope filter excludes for metrics) and the surrounding
    # sheet inside the cylindrical crop. Metrics still use the scoped
    # subset; this is a viewer-only enrichment.
    d_signed_full, _ = compute_signed_distances(
        scan_post_icp_full, cad_verts, cad_faces)
    if cfg.assume_holes_filled:
        keep = np.abs(d_signed) <= cfg.max_deviation_mm
        filter_applied = True
        print(f"  Filtered {(~keep).sum():,} points beyond ±{cfg.max_deviation_mm:.2f} mm")
    else:
        keep = np.ones(n_total, dtype=bool)
        filter_applied = False
        print("  Post-align filter skipped (assume_holes_filled=False)")
    n_dropped = int((~keep).sum())
    n_kept = n_total - n_dropped
    frac_dropped = n_dropped / n_total if n_total > 0 else 0.0
    scan_aligned_f = scan_aligned[keep]; d_signed_f = d_signed[keep]
    # v0.8.1: lift the outlier mask into the full post-ICP index space
    full_keep_mask = np.zeros(n_before_scope, dtype=bool)
    _scoped_idx = np.where(full_z_mask & full_xy_mask)[0]
    full_keep_mask[_scoped_idx] = keep
    if cfg.symmetry_check == "fourfold":
        sym_residual = compute_symmetry_residual(scan_aligned_f, d_signed_f, cad_tip_xy)
        symmetry_info = {
            "enabled": True,
            "method": "fourfold_rotation_residual",
            "warning": "Only meaningful for fourfold-symmetric targets.",
        }
    else:
        sym_residual = float("nan")
        symmetry_info = {
            "enabled": False,
            "method": "disabled",
            "reason": "Symmetry is shape-specific; enable --symmetry-check fourfold only for fourfold-symmetric CAD.",
        }
    coverage_info = {
        "enabled": False,
        "reason": "disabled_removed_v0.9.20",
        "coverage_fraction": 1.0,
        "missing_fraction": 0.0,
        "tear_fraction": 0.0,
        "not_reached_fraction": 0.0,
        "penalty_applied_to_within_percentages": False,
    }
    print("  Surface coverage / missing-tear audit disabled (v0.9.20)")
    alignment_warning = build_alignment_warning(icp_info, coverage_info)
    if alignment_warning["triggered"]:
        print(f"\n  *** WARNING: {alignment_warning['message']}\n")
    metrics = distance_metrics(
        d_signed_f, cfg.scanner_noise_mm,
    )
    # Measure forming depth against a local sheet reference, not against a
    # hard-coded 12-22 mm radial band. Use a size-adaptive ring around the
    # detected feature, matching the old behavior on the current specimen
    # while scaling with future CAD sizes.
    if len(scan_aligned_f) and len(scan_post_icp_full):
        # v0.9.14: robust apex (p99.5 of scoped Z) instead of the raw max,
        # so a single scanner spike cannot inflate the reported depth. The
        # raw max stays available in forming_depth_components_mm.
        bump_apex_z_max = float(scan_aligned_f[:, 2].max())
        bump_apex_z = float(np.percentile(scan_aligned_f[:, 2], 99.5))
        r_from_tip = np.linalg.norm(
            scan_post_icp_full[:, :2] - cad_tip_xy, axis=1)
        sheet_ring_inner = max(0.0, effective_roi * 0.50)
        # v0.9.14: the sheet ring must lie outside the CAD bump footprint;
        # on wide shapes the 0.5*roi inner radius sat on the formed wall and
        # the wall points pulled the ring median above the true sheet.
        if cad_bump_max_r is not None:
            sheet_ring_inner = max(sheet_ring_inner,
                                   min(cad_bump_max_r + 1.0,
                                       effective_roi - 3.0))
        sheet_ring_outer = max(sheet_ring_inner + 1.0, effective_roi - 1.5)
        sheet_candidate_mask = ((r_from_tip >= sheet_ring_inner) &
                                (r_from_tip <= sheet_ring_outer))
        sheet_candidates = scan_post_icp_full[sheet_candidate_mask]
        if len(sheet_candidates) >= 50:
            local_sheet_z = float(np.median(sheet_candidates[:, 2]))
            forming_depth_mm = bump_apex_z - local_sheet_z
            forming_depth_method = "bump_apex_p995_minus_local_sheet_footprint_excluded_ring_median"
            n_sheet_ring = int(len(sheet_candidates))
        else:
            # v0.9.14: when the scan has no sheet outside the CAD footprint,
            # measure depth against the CAD sheet plane. The scan is Z-anchored
            # to the CAD by ICP, and the old global-p25 fallback returned a
            # formed-surface Z, not a sheet reference.
            local_sheet_z = float(cad_sheet_z)
            forming_depth_mm = bump_apex_z - local_sheet_z
            forming_depth_method = "bump_apex_p995_minus_cad_sheet_plane_no_scan_sheet_ring"
            n_sheet_ring = int(len(sheet_candidates))
    else:
        bump_apex_z_max = float("nan")
        bump_apex_z = float("nan")
        local_sheet_z = float("nan")
        forming_depth_mm = float("nan")
        forming_depth_method = "no_scoped_points"
        n_sheet_ring = 0
    forming_depth_target_mm = float(bump_height_mm)
    forming_depth_delta_mm = forming_depth_mm - forming_depth_target_mm
    stage_bounds["scan_scoped"] = _bounds(scan_aligned_f)

    # --- v0.8.1: robust forming-depth statistics ---
    if len(scan_aligned_f):
        z_scoped = scan_aligned_f[:, 2]
        n_above = int((z_scoped > bump_height_mm).sum())
        forming_depth_diag = {
            "p99_mm":               float(np.percentile(z_scoped, 99.0)),
            "p99_5_mm":             float(np.percentile(z_scoped, 99.5)),
            "p99_9_mm":             float(np.percentile(z_scoped, 99.9)),
            "max_mm":               forming_depth_mm,
            "n_above_target":       n_above,
            "fraction_above_target": float(n_above / len(z_scoped)),
        }
    else:
        forming_depth_diag = {
            "p99_mm": float("nan"), "p99_5_mm": float("nan"),
            "p99_9_mm": float("nan"), "max_mm": float("nan"),
            "n_above_target": 0, "fraction_above_target": 0.0,
        }
    dropped_abs = np.abs(d_signed[~keep])
    filter_summary = {
        "n_total":               n_total,
        "n_kept":                n_kept,
        "n_dropped":             n_dropped,
        "fraction_dropped":      float(frac_dropped),
        "threshold_mm":          float(cfg.max_deviation_mm) if filter_applied else None,
        "filter_applied":        filter_applied,
        "dropped_mean_abs_mm":   float(dropped_abs.mean())      if len(dropped_abs) else None,
        "dropped_median_abs_mm": float(np.median(dropped_abs))  if len(dropped_abs) else None,
    }
    if filter_applied:
        _sub_filtered = (
            f"n={n_kept:,} pts shown  ({n_dropped:,} filtered, {frac_dropped:.0%})"
        )
    else:
        _sub_filtered = f"n={n_total:,} pts  (filter skipped — assume_holes_filled=False)"
    _sub_raw = f"n={n_total:,} pts  (no filter applied)"

    print("\n[6/7] Computing feature metrics...")
    wall = wall_angle_metric(scan_aligned_f, cad_tip_z,
                              bump_height_mm, cfg.wall_band)
    radii = radius_cross_sections(scan_aligned_f, cad_verts, cad_tip_xy,
                                   cad_tip_z, bump_height_mm,
                                   cfg.n_cross_sections)
    if cfg.make_process_recommendation:
        process_alignment = compute_process_alignment_recommendation(
            scan_aligned_f, cad_verts, cad_faces, metrics.rmse_mm, cfg)
        print(f"  Setup grade: {process_alignment.get('grade', '?')} — "
              f"{process_alignment.get('recommendation', '')}")
    else:
        process_alignment = {
            "enabled": False,
            "grade": None,
            "recommendation": "Process setup recommendation disabled.",
        }

    print("\n[7/7] Saving outputs...")
    if len(scan_aligned_f):
        plot_heatmap_top(scan_aligned_f, d_signed_f, out, run_id,
                         subtitle=_sub_filtered,
                         mirror_x=cfg.visualization_mirror_x,
                         mirror_y=cfg.visualization_mirror_y)
        plot_heatmap_3d(scan_aligned_f, d_signed_f, out, run_id,
                        subtitle=_sub_filtered,
                        mirror_x=cfg.visualization_mirror_x,
                        mirror_y=cfg.visualization_mirror_y)
    else:
        print("  [plots] skipped deviation heatmaps: no scoped scan points remain")
    if cfg.make_gif and len(scan_aligned_f):
        _gif_path, _gif_mb, _gif_n = save_rotation_gif(
            scan_aligned_f, d_signed_f, out, run_id,
            mirror_x=cfg.visualization_mirror_x,
            mirror_y=cfg.visualization_mirror_y)
        print(f"  ✓ {_gif_path.name}  ({_gif_mb:.1f} MB, {_gif_n} frames)")
    if cfg.save_pre_align_pair:
        # v0.8.6: save the FULL post-ICP cloud (not just the scoped subset)
        # so the viewer renders the complete scan — bump wall base + the
        # adjacent sheet — instead of the scope-filtered subset that made
        # the bump look artificially narrow.
        # v0.8.7: pass the in_scope mask so the viewer can color sheet
        # points neutrally (their d_signed-to-CAD-bump is meaningless).
        in_scope_full = full_z_mask & full_xy_mask
        record_pre_align_pair(scan_post_icp_full, cad_verts, cad_faces,
                              out, run_id, d_signed=d_signed_full,
                              in_scope=in_scope_full)
    if cfg.save_debug_diagnostics and len(scan_aligned_f):
        plot_histogram(d_signed_f, cfg.scanner_noise_mm, out, run_id, subtitle=_sub_filtered)
        print(f"  ✓ {run_id}_histogram.png")
        plot_heatmap_top(scan_aligned, d_signed, out, run_id,
                         subtitle=_sub_raw, filename_suffix="_raw",
                         mirror_x=cfg.visualization_mirror_x,
                         mirror_y=cfg.visualization_mirror_y)
        plot_heatmap_3d(scan_aligned, d_signed, out, run_id,
                        subtitle=_sub_raw, filename_suffix="_raw",
                        mirror_x=cfg.visualization_mirror_x,
                        mirror_y=cfg.visualization_mirror_y)
        print(f"  ✓ {run_id}_heatmap_top_raw.png")
        print(f"  ✓ {run_id}_heatmap_3d_raw.png")
        plot_z_tip_histogram(scan_aligned_f[:, 2], bump_height_mm,
                              out, run_id)
        print(f"  ✓ {run_id}_z_tip_histogram.png")
    if cfg.save_debug_diagnostics:
        plot_scope_diagnostic(scan_post_icp_full, full_z_mask, full_xy_mask,
                                full_keep_mask, hull_verts_xy, out, run_id,
                                mirror_x=cfg.visualization_mirror_x,
                                mirror_y=cfg.visualization_mirror_y)
        print(f"  ✓ {run_id}_scope_diagnostic.png")
    if cfg.save_diagnostics:
        if cfg.analysis_scope == "bump_only":
            scan_init_scoped = scan_init[scan_init[:, 2] >= z_threshold]
            if hull_verts_xy is not None:
                xy_mask_init = points_in_expanded_hull(
                    scan_init_scoped[:, :2], hull_verts_xy,
                    cfg.bump_xy_footprint_margin_mm)
                scan_init_scoped = scan_init_scoped[xy_mask_init]
        else:
            scan_init_scoped = scan_init
        plot_alignment_check(scan_init_scoped, scan_aligned, cad_samples,
                             cad_tip_xy, cad_tip_z, bump_height_mm, out, run_id,
                             mirror_x=cfg.visualization_mirror_x,
                             mirror_y=cfg.visualization_mirror_y)
    alignment_animation_info = {"enabled": False}
    if cfg.make_alignment_process_gif:
        try:
            full_scope_mask = full_z_mask & full_xy_mask
            _gif_path, _gif_mb, _gif_n, _gif_variants = save_alignment_process_gif(
                scan_pre_crop, crop_keep_mask,
                scan_pts, scan_init, scan_post_icp_full,
                full_scope_mask, cad_verts,
                cad_sheet_z + cfg.bump_base_margin_mm,
                tip_xy, effective_roi, out, run_id,
                mirror_x=cfg.visualization_mirror_x,
                mirror_y=cfg.visualization_mirror_y,
                seed=int(cfg.random_seed),
            )
            alignment_animation_info = {
                "enabled": True,
                "file": _gif_path.name,
                "size_mb": float(_gif_mb),
                "n_frames": int(_gif_n),
                "view": "guided_oblique_3d",
                "variants": _gif_variants,
            }
            print(f"  ✓ {_gif_path.name}  ({_gif_mb:.1f} MB, {_gif_n} frames)")
        except Exception as _e:
            alignment_animation_info = {
                "enabled": False,
                "error": str(_e),
            }
            print(f"  [alignment GIF] skipped: {_e}")

    config_out = asdict(cfg)
    config_out["effective_bump_height_mm"] = float(bump_height_mm)
    config_out["bump_height_source"] = bump_height_source

    results = {
        "__version__": __version__,
        "run_id": run_id,
        "cad_file": str(cad_path),
        "scan_file": str(scan_path),
        "config": config_out,
        "cad_surface": cad_surface_info,
        "preprocessing": {
            "detrend": detrend_info,
            "scan_original_bump_direction": original_dir,
        },
        "alignment": {"yaw": yaw_info, "icp": icp_info,
                      "points_dropped_post_align": n_dropped},
        "alignment_warning": alignment_warning,
        "scope": scope_info,
        "alignment_process_animation": alignment_animation_info,
        "process_alignment": process_alignment,
        "n_sheet_points_excluded": n_sheet_excluded,
        "filter_summary": filter_summary,
        "surface_coverage": coverage_info,
        "distance_metrics": asdict(metrics),
        "forming_depth_mm": forming_depth_mm,
        "forming_depth_target_mm": forming_depth_target_mm,
        "forming_depth_delta_mm": forming_depth_delta_mm,
        "forming_depth_method": forming_depth_method,
        "forming_depth_components_mm": {
            "bump_apex_z":      bump_apex_z,
            "bump_apex_z_max":  bump_apex_z_max,
            "local_sheet_z":    local_sheet_z,
            "n_sheet_ring_pts": n_sheet_ring,
        },
        "forming_depth_diagnostics": forming_depth_diag,
        "stage_bounds_mm": stage_bounds,
        "symmetry_residual_mm": sym_residual,
        "symmetry": symmetry_info,
        "wall_angle_metrics": wall,
        "radius_cross_sections": radii,
    }
    with open(out / f"{run_id}_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"  ✓ {run_id}_results.json")
    plot_stats_card(results, out, run_id,
                    date_str=datetime.now().strftime("%Y-%m-%d"))
    print(f"  ✓ {run_id}_stats_card.png")
    try:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).parent))
        from build_viewer import build_viewer_html as _build_viewer_html
        _build_viewer_html(
            out / f"{run_id}_visualcompare_pair.npz",
            out / f"{run_id}_results.json",
            out / f"{run_id}_viewer.html",
        )
        print(f"  ✓ {run_id}_viewer.html")
    except Exception as _e:
        print(f"  [viewer] skipped: {_e}")
    print(f"\nDone — outputs in {out.resolve()}")

    # --- v0.8.1 diagnostic: ICP-induced Z shift ---
    sf_z = stage_bounds["scan_flipped"]["z"][1]
    si_z = stage_bounds["scan_post_icp"]["z"][1]
    cf_z = stage_bounds["cad_after_flip"]["z"][1]
    if sf_z is not None and si_z is not None and cf_z is not None:
        print("\nICP Z shift diagnostic:")
        print(f"  scan_flipped Z max:   {sf_z:6.3f}   (raw bump tip)")
        print(f"  scan_post_icp Z max:  {si_z:6.3f}   (after ICP alignment)")
        print(f"  cad_after_flip Z max: {cf_z:6.3f}   (CAD target)")
        print(f"  ICP induced Z shift:  {si_z - sf_z:+.3f} mm")

    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="SPIF CFRTP evaluation pipeline (v4)")
    ap.add_argument("cad", help="CAD .stl path")
    ap.add_argument("scan", help="Scan .ply / .stl / .asc path")
    ap.add_argument("-o", "--output", default="results")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--flip-cad-z", action="store_true")
    ap.add_argument("--bump-height-mm", type=float, default=None,
                    help="Target bump height used for forming depth, scope bands, "
                         "and optional cross-sections. Default infers CAD max Z "
                         "minus CAD sheet Z.")
    # v0.8.3.2: default flipped. Pass --assume-holes-filled to enable the
    # post-align outlier filter (only useful when scanner hole-filling is
    # producing flat invented surfaces). --no-assume-holes-filled is kept
    # as a no-op alias for back-compat with old scripts.
    ap.add_argument("--assume-holes-filled", dest="assume_holes_filled",
                    action="store_true",
                    help="Enable the post-align ±max-deviation outlier filter. "
                         "Use only for scans where EXStar Hub Auto Hole Filling "
                         "produced invented flat surfaces that need removing.")
    ap.add_argument("--no-assume-holes-filled", dest="assume_holes_filled",
                    action="store_false",
                    help="(default) Skip the post-align outlier filter.")
    ap.add_argument("--hole-detection-radius-mm", type=float, default=2.0,
                    help="Deprecated no-op since v0.9.20. Kept only so older "
                         "commands still run.")
    ap.add_argument("--hole-detection-cad-samples", type=int, default=30000,
                    help="Deprecated no-op since v0.9.20. Kept only so older "
                         "commands still run.")
    ap.add_argument("--hole-marker-max-points", type=int, default=3000,
                    help="Deprecated no-op since v0.9.20. No missing/tear "
                         "markers are written.")
    ap.add_argument("--gif", dest="make_gif", action="store_true",
                    help="Save a rotating 360° GIF of the 3D deviation heatmap")
    ap.add_argument("--no-alignment-process-gif", dest="make_alignment_process_gif",
                    action="store_false",
                    help="Skip the 3D crop/alignment process GIF. Default saves it.")
    ap.add_argument("--no-process-recommendation", dest="make_process_recommendation",
                    action="store_false",
                    help="Skip the A-F setup grade and next-trial XY correction.")
    ap.add_argument("--setup-machine-x-sign", type=int, choices=(-1, 1), default=None,
                    help="Optional calibrated sign from viewer X correction to CNC/workpiece X. "
                         "Use only after a marked-corner scan confirms the flip convention.")
    ap.add_argument("--setup-machine-y-sign", type=int, choices=(-1, 1), default=None,
                    help="Optional calibrated sign from viewer Y correction to CNC/workpiece Y. "
                         "Use only after a marked-corner scan confirms the flip convention.")
    ap.add_argument("--radial-cross-sections", dest="n_cross_sections",
                    type=int, default=0,
                    help="Save radial springback cross-sections. Default 0/off "
                         "because mean radius is shape-specific.")
    ap.add_argument("--symmetry-check", dest="symmetry_check",
                    choices=("none", "fourfold"), default="none",
                    help="Optional symmetry residual. Use 'fourfold' only for "
                         "fourfold-symmetric CAD. Default none.")
    ap.add_argument("--scope", dest="analysis_scope",
                    choices=("bump_only", "bump_and_sheet"),
                    default="bump_only",
                    help="Analysis scope. 'bump_only' (default) excludes sheet "
                         "points; 'bump_and_sheet' restores legacy v0.5.x behaviour.")
    ap.add_argument("--random-seed", dest="random_seed", type=int, default=0,
                    help="Integer seed for np.random. Default 0; deterministic "
                         "across runs with the same seed (v0.7.1+).")
    ap.add_argument("--no-icp-lock-xy", dest="icp_lock_xy",
                    action="store_false",
                    help="Disable v0.8.3 ICP XY-lock. Default ON. With XY lock, "
                         "ICP can rotate and slide in Z but cannot translate the "
                         "scan in XY from the centroid pre-align position.")
    ap.add_argument("--no-centroid-snap", dest="post_icp_centroid_snap",
                    action="store_false",
                    help="Disable v0.8.3.1 post-ICP centroid snap. Default ON. "
                         "After ICP converges, translate the scan in XY so its "
                         "bump centroid lands exactly on the CAD bump centroid.")
    ap.add_argument("--geometry-axis-mode", dest="geometry_axis_mode",
                    choices=("auto", "legacy_z", "sheet_plane"),
                    default="auto",
                    help="Axis-convention handling (v0.9.14). 'auto' rotates a "
                         "non-Z-up CAD to Z-up and normalizes the scan's sheet "
                         "plane onto Z=0 when it is clearly not Z-up. "
                         "'legacy_z' restores pre-v0.9.14 behavior. "
                         "'sheet_plane' forces scan plane normalization.")
    ap.add_argument("--yaw-candidates-deg", default=None,
                    help="Comma-separated yaw angles to test before ICP. "
                         "Default tests 0,45,...,315. Use one angle when a "
                         "marked scan proves the physical orientation.")
    ap.add_argument("--alignment-sheet-percentile", type=float, default=95.0,
                    help="Outer-ring sheet Z percentile used to gate the bump-only "
                         "alignment cloud. Default 95.")
    ap.add_argument("--alignment-sheet-clearance-mm", type=float, default=0.20,
                    help="Extra Z clearance above the sheet reference for the "
                         "bump-only alignment cloud. Default 0.20 mm.")
    ap.add_argument("--sheet-anchor-percentile", type=float, default=50.0,
                    help="Outer-ring sheet percentile used as the final Z anchor. "
                         "Default 50 (median).")
    ap.add_argument("--post-icp-sheet-snap-max-abs-mm", type=float, default=6.0,
                    help="Reject a post-ICP sheet Z snap larger than this. "
                         "Gross-error guard after the flatness check. "
                         "Default 6.0 mm.")
    ap.add_argument("--post-icp-sheet-snap-max-ring-flatness-mm",
                    type=float, default=0.90,
                    help="Reject a post-ICP sheet Z snap when the candidate "
                         "ring's robust Z spread is larger than this. "
                         "Default 0.90 mm.")
    ap.add_argument("--post-icp-sheet-snap-max-rmse-increase-mm", type=float, default=0.25,
                    help="Reject a post-ICP sheet Z snap when it worsens the "
                         "alignment-cloud RMSE by more than this. Default 0.25 mm.")
    ap.add_argument("--keep-cad-sheet", dest="exclude_cad_sheet",
                    action="store_false",
                    help="Keep the flat CAD sheet/reference plane in the active "
                         "CAD mesh. Default removes it from metrics/viewer.")
    ap.add_argument("--cad-sheet-tol-mm", type=float, default=0.05,
                    help="Tolerance for removing flat CAD sheet faces. Default 0.05 mm.")
    ap.add_argument("--cad-sheet-z-mm", type=float, default=None,
                    help="Override CAD sheet/reference Z. Default = CAD min Z after flip.")
    ap.add_argument("--cad-target-surface",
                    choices=("auto", "all", "normal_up", "normal_down",
                             "radial_outer", "radial_inner"),
                    default="all",
                    help="Deprecated legacy CAD side selector. Default all keeps "
                         "the active CAD mesh. Prefer an explicitly prepared CAD "
                         "file instead of hidden auto target-surface isolation.")
    ap.add_argument("--cad-target-min-normal-z", type=float, default=0.03,
                    help="Minimum |normal Z| used by CAD target-surface "
                         "selection. Default 0.03.")
    ap.add_argument("--debug-diagnostics", dest="save_debug_diagnostics",
                    action="store_true",
                    help="Also save detailed scope and Z-tip diagnostic PNGs.")
    ap.add_argument("--no-visualization-mirror-x", dest="visualization_mirror_x",
                    action="store_false",
                    help="Do not mirror viewer/heatmap output in X. Default mirrors "
                         "X so the narrow side appears on the right in the lab view.")
    ap.add_argument("--no-visualization-mirror-y", dest="visualization_mirror_y",
                    action="store_false",
                    help="Do not mirror viewer/heatmap output in Y. Default mirrors "
                         "the visual output to match the specimen-facing lab view.")
    args = ap.parse_args()
    yaw_candidates = Config.yaw_search_angles_deg
    if args.yaw_candidates_deg:
        try:
            yaw_candidates = tuple(
                float(item.strip())
                for item in args.yaw_candidates_deg.split(",")
                if item.strip()
            )
        except ValueError as exc:
            raise SystemExit("--yaw-candidates-deg must be comma-separated numbers") from exc
        if not yaw_candidates:
            raise SystemExit("--yaw-candidates-deg must include at least one angle")
    cfg = Config(flip_cad_z=args.flip_cad_z,
                 geometry_axis_mode=args.geometry_axis_mode,
                 bump_height_mm=args.bump_height_mm,
                 assume_holes_filled=args.assume_holes_filled,
                 hole_detection_radius_mm=args.hole_detection_radius_mm,
                 hole_detection_cad_samples=args.hole_detection_cad_samples,
                 hole_marker_max_points=args.hole_marker_max_points,
                 yaw_search_angles_deg=yaw_candidates,
                 make_gif=args.make_gif,
                 make_alignment_process_gif=args.make_alignment_process_gif,
                 make_process_recommendation=args.make_process_recommendation,
                 n_cross_sections=args.n_cross_sections,
                 symmetry_check=args.symmetry_check,
                 analysis_scope=args.analysis_scope,
                 random_seed=args.random_seed,
                 icp_lock_xy=args.icp_lock_xy,
                 post_icp_centroid_snap=args.post_icp_centroid_snap,
                 alignment_sheet_percentile=args.alignment_sheet_percentile,
                 alignment_sheet_clearance_mm=args.alignment_sheet_clearance_mm,
                 sheet_anchor_percentile=args.sheet_anchor_percentile,
                 post_icp_sheet_snap_max_abs_mm=args.post_icp_sheet_snap_max_abs_mm,
                 post_icp_sheet_snap_max_ring_flatness_mm=args.post_icp_sheet_snap_max_ring_flatness_mm,
                 post_icp_sheet_snap_max_rmse_increase_mm=args.post_icp_sheet_snap_max_rmse_increase_mm,
                 exclude_cad_sheet=args.exclude_cad_sheet,
                 cad_sheet_tol_mm=args.cad_sheet_tol_mm,
                 cad_sheet_z_mm=args.cad_sheet_z_mm,
                 cad_target_surface=args.cad_target_surface,
                 cad_target_min_normal_z=args.cad_target_min_normal_z,
                 save_debug_diagnostics=args.save_debug_diagnostics,
                 visualization_mirror_x=args.visualization_mirror_x,
                 visualization_mirror_y=args.visualization_mirror_y,
                 setup_machine_x_sign=args.setup_machine_x_sign,
                 setup_machine_y_sign=args.setup_machine_y_sign)
    evaluate(args.cad, args.scan, args.output, args.run_id, cfg)
