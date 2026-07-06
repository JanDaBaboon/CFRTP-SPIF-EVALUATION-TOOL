#!/usr/bin/env python3
"""Aggregate many pipeline runs into one CSV — one row per run.

This is the generic cross-run summary for batch comparisons. It walks a
results root, finds every ``*_results.json`` the evaluator wrote (research or
Product schema), and flattens the key numbers into a single table:

    python pipeline/build_runs_summary.py results/
    python pipeline/build_runs_summary.py results/ -o results/runs_summary.csv
    python pipeline/build_runs_summary.py results/run_a \
        results/run_b -o repeat_compare.csv

Research-schema runs do not store the within-±X-mm fractions in the JSON, so
when the matching ``*_visualcompare_pair.npz`` is present those fractions are
computed from the stored in-scope signed deviations. Product-schema runs
already have them in the JSON.

This script needs no per-run editing and works on any batch of runs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np


SUMMARY_FIELDS = [
    "run_id", "results_folder", "version", "created_at", "status", "warnings",
    "alignment_warning",
    "feed_rate_mm_min", "spindle_speed_rpm", "temperature_c",
    "cad_file", "scan_file",
    "forming_depth_mm", "forming_depth_target_mm", "forming_depth_delta_mm",
    "rmse_mm", "mean_signed_mm", "median_signed_mm", "std_mm",
    "p95_abs_mm", "p99_abs_mm",
    "fraction_within_noise", "fraction_within_0_5mm", "fraction_within_1_0mm",
    "fraction_within_1_5mm", "fraction_within_2_0mm",
    "fraction_positive", "fraction_negative",
    "n_points", "surface_coverage_fraction",
    "best_yaw_deg", "icp_rmse_mm", "icp_iterations", "icp_xy_drift_mm",
    "post_icp_sheet_snap_dz_mm", "post_icp_sheet_ring_flatness_mm",
    "post_icp_sheet_snap_accepted", "post_icp_sheet_snap_reject_reason",
    "setup_grade", "setup_recommendation",
    "viewer_file",
]
# Note: surface_coverage_fraction is the deprecated CAD-coverage audit, disabled
# since v0.9.20. It stays in the table only so old runs still flatten; for runs
# from v0.9.20+ it is blank. The post_icp_sheet_* columns are the trust signal
# to scan in a final batch — they show whether the Z anchor was applied and why.


def _get(d: Optional[dict], *keys: str, default: Any = "") -> Any:
    """Nested dict lookup that tolerates missing levels."""
    cur: Any = d or {}
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return default if cur is None else cur


def _npz_fractions(npz_path: Path) -> dict[str, Any]:
    """Within-±X-mm fractions from the stored in-scope signed deviations."""
    try:
        npz = np.load(npz_path)
    except Exception:
        return {}
    if "d_signed" not in npz:
        return {}
    d = npz["d_signed"]
    if "in_scope" in npz and len(npz["in_scope"]) == len(d):
        d = d[npz["in_scope"].astype(bool)]
    if len(d) == 0:
        return {}
    abs_d = np.abs(d)
    return {
        "fraction_within_0_5mm": float(np.mean(abs_d <= 0.5)),
        "fraction_within_1_0mm": float(np.mean(abs_d <= 1.0)),
        "fraction_within_1_5mm": float(np.mean(abs_d <= 1.5)),
        "fraction_within_2_0mm": float(np.mean(abs_d <= 2.0)),
        "fraction_positive": float(np.mean(d > 0)),
        "fraction_negative": float(np.mean(d < 0)),
    }


def summarize_run(json_path: Path) -> dict[str, Any]:
    """Flatten one *_results.json (plus its NPZ when needed) into a CSV row."""
    with open(json_path, encoding="utf-8") as f:
        results = json.load(f)
    folder = json_path.parent
    run_id = results.get("run_id", json_path.stem.replace("_results", ""))
    dm = results.get("distance_metrics") or {}
    icp = _get(results, "alignment", "icp", default={}) or {}
    yaw = _get(results, "alignment", "yaw", default={}) or {}
    process = results.get("process_inputs") or {}
    assessment = results.get("research_assessment") or {}
    setup = results.get("process_alignment") or {}

    row: dict[str, Any] = {
        "run_id": run_id,
        "results_folder": str(folder),
        "version": results.get("__version__", ""),
        "created_at": results.get("created_at", ""),
        "status": assessment.get("status", ""),
        "warnings": "; ".join(assessment.get("warnings") or []),
        "alignment_warning": bool(
            _get(results, "alignment_warning", "triggered", default=False)),
        "feed_rate_mm_min": process.get("feed_rate_mm_min", ""),
        "spindle_speed_rpm": process.get("spindle_speed_rpm", ""),
        "temperature_c": process.get("temperature_c", ""),
        "cad_file": results.get("cad_file", ""),
        "scan_file": results.get("scan_file", ""),
        "forming_depth_mm": results.get("forming_depth_mm", ""),
        "forming_depth_target_mm": results.get("forming_depth_target_mm", ""),
        "forming_depth_delta_mm": results.get("forming_depth_delta_mm", ""),
        "rmse_mm": dm.get("rmse_mm", ""),
        "mean_signed_mm": dm.get("mean_signed_mm", ""),
        "median_signed_mm": dm.get("median_signed_mm", ""),
        "std_mm": dm.get("std_mm", ""),
        "p95_abs_mm": dm.get("p95_abs_mm", ""),
        "p99_abs_mm": dm.get("p99_abs_mm", ""),
        "fraction_within_noise": dm.get("fraction_within_noise", ""),
        "fraction_within_0_5mm": dm.get("fraction_within_0_5mm", ""),
        "fraction_within_1_0mm": dm.get("fraction_within_1_0mm", ""),
        "fraction_within_1_5mm": dm.get("fraction_within_1_5mm", ""),
        "fraction_within_2_0mm": dm.get("fraction_within_2_0mm", ""),
        "fraction_positive": dm.get("fraction_positive", ""),
        "fraction_negative": dm.get("fraction_negative", ""),
        "n_points": dm.get("n_points", ""),
        "surface_coverage_fraction": (
            _get(results, "surface_coverage", "coverage_fraction")
            if _get(results, "surface_coverage", "enabled", default=False)
            else ""),
        "best_yaw_deg": yaw.get("best_angle_deg", ""),
        "icp_rmse_mm": icp.get("rmse", ""),
        "icp_iterations": icp.get("iters", ""),
        "icp_xy_drift_mm": icp.get("xy_drift_mm", ""),
        "post_icp_sheet_snap_dz_mm": icp.get("post_icp_sheet_snap_dz_mm", ""),
        "post_icp_sheet_ring_flatness_mm": icp.get(
            "post_icp_sheet_ring_flatness_mm", ""),
        "post_icp_sheet_snap_accepted": icp.get(
            "post_icp_sheet_snap_accepted", ""),
        "post_icp_sheet_snap_reject_reason": icp.get(
            "post_icp_sheet_snap_reject_reason", ""),
        "setup_grade": setup.get("grade", ""),
        "setup_recommendation": setup.get("recommendation", ""),
        "viewer_file": str(folder / f"{run_id}_viewer.html"),
    }

    # Research-schema runs: fill the within-fractions from the NPZ.
    if row["fraction_within_1_0mm"] == "":
        npz_path = folder / f"{run_id}_visualcompare_pair.npz"
        if npz_path.exists():
            row.update(_npz_fractions(npz_path))
    return row


def find_result_jsons(paths: list[Path]) -> list[Path]:
    """Collect *_results.json files from run folders and/or a results root."""
    found: list[Path] = []
    for path in paths:
        if path.is_file() and path.name.endswith("_results.json"):
            found.append(path)
        elif path.is_dir():
            direct = sorted(path.glob("*_results.json"))
            nested = sorted(path.glob("*/*_results.json"))
            found.extend(direct)
            found.extend(nested)
    # De-duplicate while preserving order.
    seen: set[Path] = set()
    unique = []
    for p in found:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Aggregate pipeline run JSONs into one CSV (one row per run).")
    ap.add_argument("paths", nargs="+", type=Path,
                    help="Results root folder, individual run folders, or "
                         "*_results.json files.")
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="Output CSV path. Default: <first folder>/runs_summary.csv")
    args = ap.parse_args()

    json_paths = find_result_jsons(args.paths)
    if not json_paths:
        raise SystemExit("No *_results.json files found under the given paths.")

    rows = []
    for json_path in json_paths:
        try:
            rows.append(summarize_run(json_path))
        except Exception as exc:
            print(f"  ! skipping {json_path}: {exc}")
    rows.sort(key=lambda r: (str(r.get("created_at", "")),
                             str(r.get("results_folder", ""))))

    first_dir = next((p for p in args.paths if p.is_dir()), json_paths[0].parent)
    out_csv = args.output or (first_dir / "runs_summary.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in SUMMARY_FIELDS})
    print(f"Wrote {len(rows)} run(s) to {out_csv}")


if __name__ == "__main__":
    main()
