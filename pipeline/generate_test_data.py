"""
Generate synthetic CAD + simulated scan for pipeline validation.

Mimics the first real CFRTP test scan (unsprayed) so we can produce the
kind of numerical baseline a sprayed scan should improve on:
  * Truncated rounded-square pyramid bump (30x30 base, 9.9 mm tall)
  * Springback (reduced height, slight inward lean)
  * High scanner noise ~0.4 mm (unsprayed CFRTP, dark surface)
  * Asymmetric dropout (one side has fewer points)
  * Flat sheet around bump with mild warping
  * Rigid misalignment + 3° yaw offset
"""
from __future__ import annotations
from pathlib import Path
import struct
import numpy as np


def build_bump_mesh(base_xy: float = 15.0, top_xy: float = 5.0,
                    height: float = 9.9, n_seg: int = 36):
    """Rounded-square truncated-pyramid bump centred at origin, top at z=0."""
    z_levels = np.linspace(-height, 0.0, 18)
    rings = []
    for z in z_levels:
        t = (z + height) / height
        r = base_xy + (top_xy - base_xy) * t
        # Rounded-square ring
        thetas = np.linspace(0, 2*np.pi, n_seg, endpoint=False)
        ring = np.zeros((n_seg, 3))
        corner_r = r * 0.35
        for i, th in enumerate(thetas):
            cx = (r - corner_r) * np.sign(np.cos(th)) if abs(np.cos(th)) > 0.5 else 0
            cy = (r - corner_r) * np.sign(np.sin(th)) if abs(np.sin(th)) > 0.5 else 0
            ring[i] = [cx + corner_r * np.cos(th), cy + corner_r * np.sin(th), z]
        rings.append(ring)
    rings = np.array(rings)  # (n_z, n_seg, 3)

    verts = rings.reshape(-1, 3)
    n_z, n_s = rings.shape[:2]
    faces = []
    for i in range(n_z - 1):
        for j in range(n_s):
            a = i * n_s + j
            b = i * n_s + (j + 1) % n_s
            c = (i + 1) * n_s + j
            d = (i + 1) * n_s + (j + 1) % n_s
            faces.append([a, b, c]); faces.append([b, d, c])
    # Top cap
    top_centre_idx = len(verts)
    verts = np.vstack([verts, [0, 0, 0]])
    for j in range(n_s):
        a = (n_z - 1) * n_s + j
        b = (n_z - 1) * n_s + (j + 1) % n_s
        faces.append([a, b, top_centre_idx])
    return verts, np.array(faces, dtype=np.int64)


def write_stl_binary(verts: np.ndarray, faces: np.ndarray, path: Path):
    with open(path, "wb") as f:
        f.write(b"\0" * 80)
        f.write(struct.pack("<I", len(faces)))
        for tri in faces:
            v0, v1, v2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            n = np.cross(v1 - v0, v2 - v0); nn = np.linalg.norm(n)
            n = n / nn if nn > 0 else np.zeros(3)
            f.write(struct.pack("<3f", *n))
            f.write(struct.pack("<3f", *v0))
            f.write(struct.pack("<3f", *v1))
            f.write(struct.pack("<3f", *v2))
            f.write(struct.pack("<H", 0))


def write_ply_ascii(pts: np.ndarray, path: Path):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        for p in pts:
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")


def simulate_scan(cad_verts: np.ndarray, cad_faces: np.ndarray,
                  noise_mm: float = 0.4, springback_frac: float = 0.07,
                  rng: np.random.Generator = None) -> np.ndarray:
    """Sample CAD surface, apply springback, scanner noise, and add flat sheet."""
    rng = rng or np.random.default_rng(42)
    # Sample bump surface
    v0 = cad_verts[cad_faces[:, 0]]; v1 = cad_verts[cad_faces[:, 1]]; v2 = cad_verts[cad_faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    probs = areas / areas.sum()
    n_bump = 35000
    fi = rng.choice(len(cad_faces), size=n_bump, p=probs)
    u = rng.random(n_bump); v = rng.random(n_bump)
    over = u + v > 1.0; u[over] = 1.0 - u[over]; v[over] = 1.0 - v[over]
    w = 1 - u - v
    bump_pts = w[:, None]*v0[fi] + u[:, None]*v1[fi] + v[:, None]*v2[fi]

    # Springback: reduce height + slight inward lean
    z_min = bump_pts[:, 2].min()
    bump_pts[:, 2] = z_min + (bump_pts[:, 2] - z_min) * (1 - springback_frac)
    r_xy = np.linalg.norm(bump_pts[:, :2], axis=1)
    lean_factor = 1 - 0.025 * (bump_pts[:, 2] - z_min) / abs(z_min)
    bump_pts[:, 0] *= lean_factor
    bump_pts[:, 1] *= lean_factor

    # Asymmetric dropout: drop 25% of points where x > 0
    drop_mask = (bump_pts[:, 0] > 4) & (rng.random(len(bump_pts)) < 0.25)
    bump_pts = bump_pts[~drop_mask]

    # High noise (unsprayed CFRTP)
    bump_pts += rng.normal(0, noise_mm, bump_pts.shape)

    # Add flat sheet around bump (with mild warping)
    n_sheet = 22000
    sheet_xy = (rng.random((n_sheet, 2)) - 0.5) * 70.0
    out_of_bump = np.linalg.norm(sheet_xy, axis=1) > 17.0
    sheet_xy = sheet_xy[out_of_bump]
    sheet_z = z_min - 0.3 * np.cos(sheet_xy[:, 0] / 10) + rng.normal(0, noise_mm*0.7, len(sheet_xy))
    sheet = np.column_stack([sheet_xy, sheet_z])
    pts = np.vstack([bump_pts, sheet])

    # Apply tilt + yaw offset to mimic real scanner orientation
    tilt_x = np.radians(8.0); tilt_y = np.radians(3.0); yaw = np.radians(3.0)
    Rx = np.array([[1,0,0],[0,np.cos(tilt_x),-np.sin(tilt_x)],[0,np.sin(tilt_x),np.cos(tilt_x)]])
    Ry = np.array([[np.cos(tilt_y),0,np.sin(tilt_y)],[0,1,0],[-np.sin(tilt_y),0,np.cos(tilt_y)]])
    Rz = np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
    pts = pts @ (Rz @ Ry @ Rx).T

    return pts


if __name__ == "__main__":
    out = Path(__file__).parent / "test_data"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(2026)
    cad_v, cad_f = build_bump_mesh()
    write_stl_binary(cad_v, cad_f, out / "cad_bump.stl")
    print(f"CAD: {len(cad_v):,} verts, {len(cad_f):,} faces -> {out/'cad_bump.stl'}")
    scan = simulate_scan(cad_v, cad_f, noise_mm=0.4, springback_frac=0.07, rng=rng)
    write_ply_ascii(scan, out / "scan_simulated.ply")
    print(f"Scan: {len(scan):,} pts -> {out/'scan_simulated.ply'}")
