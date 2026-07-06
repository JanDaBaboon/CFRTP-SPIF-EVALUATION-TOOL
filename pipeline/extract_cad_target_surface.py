"""
Extract a single comparison surface from a thick/solid formed-part CAD.

Some reference CADs model the formed part as a solid with material
thickness (e.g. a frustum CAD drawn as a 1 mm-thick cup). Such a CAD has two
nearly parallel shells. Point-to-mesh signed distances against both shells
are ambiguous: a scan point between the shells snaps to whichever is
nearer and the sign convention breaks. This tool keeps only the faces of
one shell so the evaluator compares against the intended target surface.

Method
------
1. Normalize axes with `spif_evaluator.normalize_cad_axes` (sheet plane to
   Z=0, formed feature to +Z). Z-up CADs pass through unchanged.
2. Compute per-face unit normals from the winding order.
3. Keep faces whose normal Z component is on the requested side
   (`--normal-side down` keeps faces pointing below the XY plane).
4. Optionally reverse the winding (`--flip-winding`) so the kept surface's
   normals point up, matching the evaluator's bump-up scan convention.
5. Write a binary STL.

Example: if the target (inside) surface faces -Z after normalization, use:
    python pipeline/extract_cad_target_surface.py CAD.stl out.stl \
        --normal-side down --flip-winding
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

from spif_evaluator import load_any, normalize_cad_axes


def face_unit_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(n, axis=1, keepdims=True)
    lengths[lengths == 0] = 1.0
    return n / lengths


def write_binary_stl(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    normals = face_unit_normals(verts, faces)
    tris = verts[faces]  # (n, 3, 3)
    with open(path, "wb") as f:
        f.write(b"extracted CAD target surface".ljust(80, b"\0"))
        f.write(struct.pack("<I", len(faces)))
        rec = np.zeros(len(faces), dtype=np.dtype([
            ("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]))
        rec["normal"] = normals.astype(np.float32)
        rec["v"] = tris.astype(np.float32)
        f.write(rec.tobytes())


def extract_target_surface(verts: np.ndarray, faces: np.ndarray,
                           normal_side: str = "down",
                           min_abs_nz: float = 0.05,
                           flip_winding: bool = True
                           ) -> tuple[np.ndarray, np.ndarray, dict]:
    verts, faces, axis_info = normalize_cad_axes(verts, faces)
    normals = face_unit_normals(verts, faces)
    if normal_side == "down":
        keep = normals[:, 2] <= -min_abs_nz
    elif normal_side == "up":
        keep = normals[:, 2] >= min_abs_nz
    else:
        raise ValueError(f"normal_side must be 'up' or 'down', got {normal_side!r}")
    kept_faces = faces[keep]
    if flip_winding:
        kept_faces = kept_faces[:, [0, 2, 1]]
    used, inverse = np.unique(kept_faces.reshape(-1), return_inverse=True)
    out_verts = verts[used]
    out_faces = inverse.reshape(-1, 3).astype(np.int64)
    info = {
        "axis_normalization": axis_info,
        "normal_side": normal_side,
        "min_abs_nz": float(min_abs_nz),
        "flip_winding": bool(flip_winding),
        "faces_in": int(len(faces)),
        "faces_kept": int(len(out_faces)),
        "z_range_mm": [float(out_verts[:, 2].min()), float(out_verts[:, 2].max())],
    }
    return out_verts, out_faces, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cad", help="Input CAD mesh (.stl/.ply)")
    ap.add_argument("output", help="Output binary STL path")
    ap.add_argument("--normal-side", choices=("up", "down"), default="down",
                    help="Which face-normal side to keep after axis "
                         "normalization. Default 'down' (the inside surface "
                         "of a solid cup CAD).")
    ap.add_argument("--min-abs-nz", type=float, default=0.05,
                    help="Minimum |normal Z| for a face to count as facing "
                         "up/down; near-vertical rim faces are dropped. "
                         "Default 0.05.")
    ap.add_argument("--no-flip-winding", dest="flip_winding",
                    action="store_false",
                    help="Keep the original winding. Default flips it so the "
                         "kept surface's normals point up (+Z).")
    args = ap.parse_args()

    verts, faces = load_any(args.cad)
    if len(faces) == 0:
        raise SystemExit("Input has no faces; a mesh is required.")
    out_verts, out_faces, info = extract_target_surface(
        verts, faces, args.normal_side, args.min_abs_nz, args.flip_winding)
    write_binary_stl(Path(args.output), out_verts, out_faces)
    print(f"Axis normalization: {info['axis_normalization']}")
    print(f"Kept {info['faces_kept']:,}/{info['faces_in']:,} faces "
          f"({args.normal_side}-facing, |nz| >= {args.min_abs_nz})")
    print(f"Z range: {info['z_range_mm'][0]:.3f} .. {info['z_range_mm'][1]:.3f} mm")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
