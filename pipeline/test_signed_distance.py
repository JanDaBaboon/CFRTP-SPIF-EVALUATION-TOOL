"""
Sign-correctness test for compute_signed_distances().

Build a synthetic CAD bump (truncated rounded-square pyramid, same geometry
as the real part). Construct a scan by offsetting each CAD surface point
1.0 mm along its inward surface normal — every scan point sits exactly
1.0 mm inside the CAD surface. Run the pipeline's signed-distance
computation and assert:
  - median signed distance is negative  (scan inside CAD)
  - median signed distance is within ±0.2 mm of -1.0

Note on the "radial" vs. "normal" direction: a 1 mm radial inset (toward
the Z axis) does NOT give a 1 mm perpendicular distance for a sloped wall.
For a ~45° pyramid wall the perpendicular gap would be ~0.71 mm, so the
assertion would fail with radial offsets. Moving along the inward surface
normal is geometrically exact and makes the ±0.2 mm tolerance meaningful.

Run with: python3 pipeline/test_signed_distance.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from generate_test_data import build_bump_mesh
from spif_evaluator import compute_signed_distances, flip_mesh_z, sample_mesh_surface


def test_sign_shrunk_scan() -> None:
    # CAD: tip at z=0, base at z=-9.9, centred at XY origin
    cad_verts, cad_faces = build_bump_mesh()

    # Sample the CAD surface with outward unit normals.
    scan_pts, normals = sample_mesh_surface(
        cad_verts, cad_faces, n_samples=8000, return_normals=True
    )
    # Move each point 1.0 mm inward (opposite to outward normal).
    # This places the entire synthetic scan exactly 1 mm inside the CAD.
    scan_inset = scan_pts - 1.0 * normals

    d_signed, _ = compute_signed_distances(scan_inset, cad_verts, cad_faces)

    med = float(np.median(d_signed))
    assert med < 0, (
        f"FAIL: expected negative median (scan inside CAD), got {med:+.4f} mm"
    )
    assert abs(med - (-1.0)) < 0.2, (
        f"FAIL: expected median near -1.0 mm, got {med:+.4f} mm "
        f"(off by {abs(med + 1.0):.4f} mm, tolerance 0.2 mm)"
    )
    print(f"PASS: median signed distance = {med:+.4f} mm  (expected ~-1.0 mm)")


def test_sign_after_cad_z_flip() -> None:
    # Mirroring the CAD through Z=0 must also preserve the face normals used
    # for signed distance. Otherwise --flip-cad-z inverts red/blue.
    cad_verts, cad_faces = build_bump_mesh()
    cad_verts, cad_faces = flip_mesh_z(cad_verts, cad_faces)

    scan_pts, normals = sample_mesh_surface(
        cad_verts, cad_faces, n_samples=8000, return_normals=True
    )
    scan_outside = scan_pts + 1.0 * normals

    d_signed, _ = compute_signed_distances(scan_outside, cad_verts, cad_faces)

    med = float(np.median(d_signed))
    assert med > 0, (
        f"FAIL: expected positive median after CAD Z flip, got {med:+.4f} mm"
    )
    assert abs(med - 1.0) < 0.2, (
        f"FAIL: expected median near +1.0 mm after CAD Z flip, got {med:+.4f} mm "
        f"(off by {abs(med - 1.0):.4f} mm, tolerance 0.2 mm)"
    )
    print(f"PASS: flipped-CAD median signed distance = {med:+.4f} mm  (expected ~+1.0 mm)")


if __name__ == "__main__":
    test_sign_shrunk_scan()
    test_sign_after_cad_z_flip()
