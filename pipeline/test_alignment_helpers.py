import numpy as np

from spif_evaluator import (
    _rotation_matrix_from_vectors,
    align_points_to_sheet_plane,
    apply_transform,
    build_alignment_warning,
    compose_transforms,
    distance_metrics,
    extract_active_cad_surface,
    format_setup_shift_instruction,
    grade_process_alignment,
    infer_cad_feature_height,
    isolate_cad_target_surface,
    face_unit_normals,
    normalize_cad_axes,
    points_near_projected_footprint,
    robust_dominant_plane,
    should_accept_sheet_snap,
    sheet_ring_flatness,
    translation_transform,
    yaw_rotation_transform,
)


def test_compose_transforms_matches_sequential_application():
    pts = np.array([
        [1.0, 2.0, 3.0],
        [-2.0, 0.5, 4.0],
        [0.0, -1.0, 0.0],
    ])
    t1 = translation_transform(np.array([2.0, -3.0, 0.5]))
    t2 = yaw_rotation_transform(np.array([1.0, 1.0]), 90.0)

    sequential = apply_transform(apply_transform(pts, t1), t2)
    composed = apply_transform(pts, compose_transforms(t2, t1))

    assert np.allclose(composed, sequential)


def test_extract_active_cad_surface_removes_only_flat_sheet_faces():
    verts = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 1.0],
    ])
    faces = np.array([
        [0, 1, 2],
        [0, 2, 3],
        [0, 1, 4],
        [1, 2, 4],
        [2, 3, 4],
        [3, 0, 4],
    ], dtype=np.int64)

    active_verts, active_faces, info = extract_active_cad_surface(
        verts, faces, sheet_z=0.0, tol=0.01)

    assert info["sheet_faces_removed"] == 2
    assert info["active_faces"] == 4
    assert len(active_faces) == 4
    assert np.isclose(active_verts[:, 2].max(), 1.0)
    assert np.isclose(active_verts[:, 2].min(), 0.0)


def test_isolate_cad_target_surface_auto_removes_backside_skin():
    verts = np.array([
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 0.7],
        [1.0, 0.0, 0.7],
        [1.0, 1.0, 0.7],
        [0.0, 1.0, 0.7],
    ])
    faces = np.array([
        [0, 1, 2], [0, 2, 3],  # upper target skin, normals +Z
        [4, 6, 5], [4, 7, 6],  # backside skin, normals -Z
    ], dtype=np.int64)

    target_verts, target_faces, info = isolate_cad_target_surface(
        verts, faces, sheet_z=0.0, mode="auto")

    assert info["single_surface_only"]
    assert info["surface_selection"] == "normal_down_auto_tool_side"
    assert len(target_faces) == 2
    assert info["target_faces_removed"] == 2
    normals = face_unit_normals(target_verts, target_faces)
    assert np.all(normals[:, 2] > 0.99)


def test_process_alignment_grade_and_instruction():
    assert grade_process_alignment(0.40, 0.10) == "A"
    assert grade_process_alignment(1.40, 1.20) == "C"
    text = format_setup_shift_instruction(
        np.array([0.45, -0.20]), improvement_mm=0.2, min_recommend_mm=0.1)
    assert "right" in text
    assert "down" in text


def test_infer_cad_feature_height_from_sheet_reference():
    verts = np.array([
        [0.0, 0.0, -0.2],
        [1.0, 0.0, 0.0],
        [0.5, 0.5, 12.3],
    ])
    assert np.isclose(infer_cad_feature_height(verts, cad_sheet_z=0.0), 12.3)


def test_projected_footprint_keeps_concave_like_samples_without_convex_fill():
    cad_xy = np.array([
        [0.0, 0.0], [0.0, 1.0], [0.0, 2.0],
        [1.0, 0.0],
        [2.0, 0.0], [2.0, 1.0], [2.0, 2.0],
    ])
    pts = np.array([
        [0.05, 1.0],   # near sampled left leg
        [1.0, 1.0],    # middle of concavity; convex hull would keep this
    ])
    mask = points_near_projected_footprint(pts, cad_xy, margin_mm=0.2)
    assert mask.tolist() == [True, False]


def test_alignment_warning_triggers_on_bad_alignment():
    warn = build_alignment_warning(
        {"rmse": 3.2}, {"enabled": True, "missing_fraction": 0.55})
    assert warn["triggered"]
    assert len(warn["reasons"]) == 1
    assert "flip-cad-z" in warn["message"]


def test_alignment_warning_quiet_on_good_alignment():
    warn = build_alignment_warning(
        {"rmse": 0.6}, {"enabled": True, "missing_fraction": 0.02})
    assert not warn["triggered"]
    assert warn["message"] == ""


def test_sheet_snap_guard_rejects_wall_like_ring():
    # A sloped formed wall mistaken for the sheet has a large Z spread, so the
    # snap is rejected no matter how reasonable the shift magnitude is.
    accepted, reason = should_accept_sheet_snap(
        candidate_dz=-1.0,
        ring_flatness_mm=1.6,
        max_abs_dz=6.0,
        max_ring_flatness_mm=0.80,
    )
    assert not accepted
    assert reason == "sheet_ring_not_flat"


def test_sheet_snap_guard_accepts_large_shift_on_flat_sheet():
    # A genuine flat sheet (small Z spread) is trustworthy even when ICP
    # floated an under-formed part several mm up, so a large anchor is applied.
    accepted, reason = should_accept_sheet_snap(
        candidate_dz=-3.87,
        ring_flatness_mm=0.05,
        max_abs_dz=6.0,
        max_ring_flatness_mm=0.80,
    )
    assert accepted
    assert reason == "accepted"


def test_sheet_snap_guard_rejects_gross_shift_even_if_flat():
    # Even a flat ring is rejected if the shift is absurd (gross misalignment).
    accepted, reason = should_accept_sheet_snap(
        candidate_dz=-9.0,
        ring_flatness_mm=0.05,
        max_abs_dz=6.0,
        max_ring_flatness_mm=0.80,
    )
    assert not accepted
    assert reason == "candidate_shift_too_large"


def test_sheet_snap_guard_accepts_small_stable_shift():
    accepted, reason = should_accept_sheet_snap(
        candidate_dz=-0.4,
        ring_flatness_mm=0.30,
        max_abs_dz=6.0,
        max_ring_flatness_mm=0.80,
    )
    assert accepted
    assert reason == "accepted"


def test_distance_metrics_handles_empty_input():
    m = distance_metrics(np.zeros(0), noise=0.25)
    assert m.n_points == 0
    assert np.isnan(m.rmse_mm)
    assert m.fraction_within_noise == 0.0


def test_rotation_matrix_maps_src_to_dst():
    rng = np.random.default_rng(3)
    for _ in range(10):
        src = rng.normal(size=3)
        dst = rng.normal(size=3)
        R = _rotation_matrix_from_vectors(src, dst)
        mapped = R @ (src / np.linalg.norm(src))
        assert np.allclose(mapped, dst / np.linalg.norm(dst), atol=1e-9)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-9)
    # Antiparallel special case
    R = _rotation_matrix_from_vectors(np.array([0.0, 0.0, 1.0]),
                                      np.array([0.0, 0.0, -1.0]))
    assert np.allclose(R @ np.array([0.0, 0.0, 1.0]),
                       np.array([0.0, 0.0, -1.0]), atol=1e-9)


def test_dominant_plane_detection_and_normalization():
    rng = np.random.default_rng(7)
    np.random.seed(0)
    # Tilted sheet (normal far from Z) with a bump sticking out of it.
    n = np.array([0.80, 0.10, 0.59])
    n = n / np.linalg.norm(n)
    R = _rotation_matrix_from_vectors(np.array([0.0, 0.0, 1.0]), n)
    sheet_local = np.column_stack([
        rng.uniform(-15, 15, 4000),
        rng.uniform(-15, 15, 4000),
        rng.normal(0.0, 0.02, 4000),
    ])
    bump_local = np.column_stack([
        rng.uniform(-4, 4, 800),
        rng.uniform(-4, 4, 800),
        rng.uniform(3.0, 5.0, 800),
    ])
    pts = np.vstack([sheet_local, bump_local]) @ R.T + np.array([3.0, -2.0, 40.0])

    plane = robust_dominant_plane(pts, inlier_tol_mm=0.2, ransac_samples=200)
    assert plane is not None
    assert abs(abs(float(np.dot(plane["normal"], n))) - 1.0) < 1e-3

    aligned, info = align_points_to_sheet_plane(pts, plane)
    sheet_z = aligned[: len(sheet_local), 2]
    assert abs(float(np.median(sheet_z))) < 0.05
    assert float(np.std(sheet_z)) < 0.1


def test_normalize_cad_axes_handles_y_up_and_keeps_z_up_unchanged():
    rng = np.random.default_rng(11)
    # Y-up frustum-like CAD: sheet plane in XZ at Y=6.83, feature down to Y=0.
    sheet = np.column_stack([
        rng.uniform(-20, 20, 5000),
        np.full(5000, 6.83),
        rng.uniform(-20, 20, 5000),
    ])
    t = rng.uniform(0.0, 1.0, 3000)
    ang = rng.uniform(0, 2 * np.pi, 3000)
    r = 8.0 + 12.0 * t
    wall = np.column_stack([r * np.cos(ang), 6.83 * t, r * np.sin(ang)])
    verts = np.vstack([sheet, wall])
    faces = np.zeros((0, 3), dtype=np.int64)

    out, _, info = normalize_cad_axes(verts, faces)
    assert info["enabled"]
    assert info["thin_axis"] == "y"
    # Sheet should be at Z=0 and the feature should rise to about +6.83.
    assert abs(float(np.median(out[: len(sheet), 2]))) < 0.05
    assert 6.5 < float(out[:, 2].max()) < 7.2

    # Z-up CAD is returned untouched.
    zup = np.column_stack([verts[:, 0], verts[:, 2], verts[:, 1]])
    out2, _, info2 = normalize_cad_axes(zup, faces)
    assert not info2["enabled"]
    assert out2 is zup


def test_sheet_ring_flatness_ignores_tilt_but_catches_a_formed_wall():
    """A flat sheet that merely sits tilted must stay anchorable (v0.9.23).

    Before v0.9.23 flatness was the Z spread about horizontal, so a genuinely
    flat sheet at a couple of degrees of residual tilt measured ~1 mm and the
    snap was rejected as "sheet_ring_not_flat". That silently removed the sheet
    anchor from part of a specimen batch while keeping it on the rest, which
    made their wall metrics differ by ~1 mm for a reason that had nothing to do
    with forming.
    """
    rng = np.random.default_rng(0)
    x = rng.uniform(-24.0, 24.0, 4000)
    y = rng.uniform(-24.0, 24.0, 4000)

    # Flat sheet at ~2.3 deg of tilt plus scan noise.
    tilted = 0.04 * x + 0.01 * y + rng.normal(0.0, 0.05, 4000)
    flat, raw = sheet_ring_flatness(np.column_stack([x, y, tilted]))
    assert raw > 0.90, f"tilt should inflate the raw spread, got {raw:.3f}"
    assert flat < 0.30, f"a tilted flat sheet must read flat, got {flat:.3f}"
    accepted, reason = should_accept_sheet_snap(-2.0, flat, 6.0, 0.90)
    assert accepted, reason

    # A conical formed wall caught in the ring is not planar and must be caught.
    wall = 0.6 * np.hypot(x, y) + rng.normal(0.0, 0.05, 4000)
    flat_w, _ = sheet_ring_flatness(np.column_stack([x, y, wall]))
    assert flat_w > 1.0, f"a formed wall must not read flat, got {flat_w:.3f}"
    accepted_w, reason_w = should_accept_sheet_snap(-2.0, flat_w, 6.0, 0.90)
    assert not accepted_w and reason_w == "sheet_ring_not_flat"


if __name__ == "__main__":
    test_compose_transforms_matches_sequential_application()
    test_extract_active_cad_surface_removes_only_flat_sheet_faces()
    test_isolate_cad_target_surface_auto_removes_backside_skin()
    test_process_alignment_grade_and_instruction()
    test_infer_cad_feature_height_from_sheet_reference()
    test_projected_footprint_keeps_concave_like_samples_without_convex_fill()
    test_alignment_warning_triggers_on_bad_alignment()
    test_alignment_warning_quiet_on_good_alignment()
    test_distance_metrics_handles_empty_input()
    test_rotation_matrix_maps_src_to_dst()
    test_dominant_plane_detection_and_normalization()
    test_normalize_cad_axes_handles_y_up_and_keeps_z_up_unchanged()
    test_sheet_ring_flatness_ignores_tilt_but_catches_a_formed_wall()
    print("PASS: alignment helper tests")
