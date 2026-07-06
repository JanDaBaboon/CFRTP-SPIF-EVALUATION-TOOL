from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import traceback
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox
import tkinter as tk
from tkinter import ttk

import matplotlib

matplotlib.use("Agg")

PRODUCT_IMPORT_DIR = Path(__file__).resolve().parent
if str(PRODUCT_IMPORT_DIR) not in sys.path:
    sys.path.insert(0, str(PRODUCT_IMPORT_DIR))

from pipeline.spif_evaluator import Config, DEFAULT_STATS_CARD_TARGETS, evaluate

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD

    TkBase = TkinterDnD.Tk
    DRAG_DROP_AVAILABLE = True
except Exception:
    DND_FILES = None
    TkBase = tk.Tk
    DRAG_DROP_AVAILABLE = False


APP_DIR = Path(__file__).resolve().parent
IS_BUNDLED_APP = bool(getattr(sys, "frozen", False))
DEFAULT_RESULTS_DIR = (
    Path.home() / "Documents" / "CFRTP_SPIF_Results"
    if IS_BUNDLED_APP
    else APP_DIR / "results"
)
CONFIG_FILE = (
    DEFAULT_RESULTS_DIR / "configure.txt"
    if IS_BUNDLED_APP
    else APP_DIR / "configure.txt"
)

DEFAULT_CONFIGURATION_TEXT = """# CFRTP SPIF Evaluator configuration
# Edit the values after "=" and save this file before clicking Evaluate.
# Lines starting with "#" are comments. They do not affect the run.
# Use "auto" for optional values that should be inferred from the CAD/scan.
# True/false values accept true/false, yes/no, on/off, or 1/0.
# Choice comments list the exact words that are allowed.

[geometry]
# Target forming height. Choices: auto or a number in mm.
# Use auto unless the CAD height is known to be wrong.
bump_height_mm = auto

# Choices: bump_only or bump_and_sheet.
# bump_only is recommended for CFRTP forming quality.
# bump_and_sheet also measures the flat sheet area and is mainly for debugging.
analysis_scope = bump_only

# Extra crop space around the detected forming region, in mm.
crop_safety_margin_mm = 5.0

# Extra XY margin around the CAD formed-region footprint, in mm.
bump_xy_footprint_margin_mm = 1.0

# Point spacing after downsampling, in mm. Smaller = more detail but slower.
# Suggested: 0.1 for final runs, 0.25 for quick checks.
voxel_size_mm = 0.1

[filtering]
# Choices: true or false.
# Use false for normal one-sided scans. Use true only when the scan mesh is
# watertight and hole filling should not be treated as missing data.
assume_holes_filled = false

# Expected scanner noise, in mm. This affects interpretation text, not CAD fit.
scanner_noise_mm = 0.25

# Points farther than this signed distance from CAD are treated as outliers.
max_deviation_mm = 2.5

[sheet_and_alignment]
# Choices: auto, sheet_plane, or legacy_z.
# auto is recommended. sheet_plane forces sheet-plane leveling. legacy_z uses
# the old assumption that CAD and scan already use Z as the forming axis.
geometry_axis_mode = auto

# Choices: outer_ring or robust.
# outer_ring is recommended when the scan includes jig/fixture geometry.
# robust can work for cleaner cropped scans with little extra geometry.
sheet_plane_fit = outer_ring

# Percentile used to choose high formed-region points for alignment.
# Suggested range: 90 to 98. Higher focuses more on the crown/apex.
alignment_sheet_percentile = 95.0

# Extra clearance above the sheet reference for alignment points, in mm.
alignment_sheet_clearance_mm = 0.20

# Percentile used for sheet Z anchoring. 50 = median.
sheet_anchor_percentile = 50.0

# Reject a post-ICP sheet Z snap when the candidate ring is not flat enough,
# in mm. This is the main check. A genuine flat sheet has a small Z spread; a
# sloped formed wall mistaken for the sheet has a large Z spread and is
# rejected. This protects cup/frustum scans while still letting an
# under-formed part snap down to its true sheet level.
post_icp_sheet_snap_max_ring_flatness_mm = 0.90

# Reject post-ICP sheet Z snaps larger than this, in mm. This is only a
# gross-error guard after the flatness check above; keep it generous.
post_icp_sheet_snap_max_abs_mm = 6.0

# Legacy setting. Kept for older runs/diagnostics only; it no longer affects
# whether a sheet Z snap is accepted.
post_icp_sheet_snap_max_rmse_increase_mm = 0.25

# Choices: true or false. true prevents ICP from drifting the part sideways.
icp_lock_xy = true

# Choices: true or false. true recenters the final formed region after ICP.
post_icp_centroid_snap = true

[outputs]
# Choices: true or false. Recommended true; shows the whole alignment process.
make_alignment_process_gif = true

# Choices: true or false. Optional rotating heatmap GIF; usually not needed.
make_rotation_gif = false

# Choices: true or false. Recommended true; gives next forming setup hint.
make_setup_suggestion = true

# Choices: true or false. true saves extra debugging files and can be slower.
save_debug_diagnostics = false

# Choices: true or false. These only change visual orientation in the outputs.
visualization_mirror_x = true
visualization_mirror_y = true

[setup_suggestion]
# Search radius for possible X/Y forming setup correction, in mm.
process_shift_search_mm = 3.0

# Step size for the setup search, in mm. Smaller = slower but finer.
process_shift_step_mm = 0.25

# Number of scan points sampled for setup search. Larger = slower.
process_shift_sample_points = 20000

# Do not report setup moves smaller than this, in mm.
process_shift_min_recommend_mm = 0.10

# Choices: auto, -1, or 1.
# auto uses the scan-flip forming direction. Use -1 or 1 if your fixture axes
# are reversed from the default forming setup hint.
setup_machine_x_sign = auto
setup_machine_y_sign = auto

[display_targets]
# These target bands only change green/amber/red display colors and target text.
# They do not change the measured geometry.

# For mm targets, green_max is the good limit and amber_max is the warning
# limit. Values above amber_max are red.
target_rmse_green_max_mm = 1.5
target_rmse_amber_max_mm = 2.5
target_p95_green_max_mm = 2.5
target_p95_amber_max_mm = 3.5
target_mean_abs_green_max_mm = 1.0
target_mean_abs_amber_max_mm = 1.75
target_mean_signed_green_max_abs_mm = 1.0
target_mean_signed_amber_max_abs_mm = 1.75
target_forming_depth_green_max_abs_mm = 0.5
target_forming_depth_amber_max_abs_mm = 1.5
target_icp_rmse_green_max_mm = 1.5
target_icp_rmse_amber_max_mm = 2.5

# For percent targets, green_min is the good minimum and amber_min is the
# warning minimum. Values below amber_min are red. Write 70 for 70 percent.
target_within_0_5mm_green_min_percent = 70
target_within_0_5mm_amber_min_percent = 45
target_within_1mm_green_min_percent = 85
target_within_1mm_amber_min_percent = 65
"""


class ConfigurationError(ValueError):
    pass


CONFIG_FIELD_SPECS = {
    "bump_height_mm": ("bump_height_mm", "optional_float", None),
    "analysis_scope": ("analysis_scope", "choice", {"bump_only", "bump_and_sheet"}),
    "crop_safety_margin_mm": ("crop_safety_margin_mm", "float", None),
    "bump_xy_footprint_margin_mm": ("bump_xy_footprint_margin_mm", "float", None),
    "voxel_size_mm": ("voxel_size_mm", "float", None),
    "assume_holes_filled": ("assume_holes_filled", "bool", None),
    "scanner_noise_mm": ("scanner_noise_mm", "float", None),
    "max_deviation_mm": ("max_deviation_mm", "float", None),
    "geometry_axis_mode": ("geometry_axis_mode", "choice", {"auto", "legacy_z", "sheet_plane"}),
    "sheet_plane_fit": ("sheet_plane_fit", "choice", {"robust", "outer_ring"}),
    "alignment_sheet_percentile": ("alignment_sheet_percentile", "float", None),
    "alignment_sheet_clearance_mm": ("alignment_sheet_clearance_mm", "float", None),
    "sheet_anchor_percentile": ("sheet_anchor_percentile", "float", None),
    "post_icp_sheet_snap_max_ring_flatness_mm": (
        "post_icp_sheet_snap_max_ring_flatness_mm", "float", None),
    "post_icp_sheet_snap_max_abs_mm": ("post_icp_sheet_snap_max_abs_mm", "float", None),
    "post_icp_sheet_snap_max_rmse_increase_mm": (
        "post_icp_sheet_snap_max_rmse_increase_mm", "float", None),
    "icp_lock_xy": ("icp_lock_xy", "bool", None),
    "post_icp_centroid_snap": ("post_icp_centroid_snap", "bool", None),
    "make_alignment_process_gif": ("make_alignment_process_gif", "bool", None),
    "make_rotation_gif": ("make_gif", "bool", None),
    "make_setup_suggestion": ("make_process_recommendation", "bool", None),
    "save_debug_diagnostics": ("save_debug_diagnostics", "bool", None),
    "visualization_mirror_x": ("visualization_mirror_x", "bool", None),
    "visualization_mirror_y": ("visualization_mirror_y", "bool", None),
    "process_shift_search_mm": ("process_shift_search_mm", "float", None),
    "process_shift_step_mm": ("process_shift_step_mm", "float", None),
    "process_shift_sample_points": ("process_shift_sample_points", "int", None),
    "process_shift_min_recommend_mm": ("process_shift_min_recommend_mm", "float", None),
    "setup_machine_x_sign": ("setup_machine_x_sign", "optional_sign", None),
    "setup_machine_y_sign": ("setup_machine_y_sign", "optional_sign", None),
}

TARGET_FIELD_SPECS = {
    "target_rmse_green_max_mm": ("rmse", "green_max", "float"),
    "target_rmse_amber_max_mm": ("rmse", "amber_max", "float"),
    "target_p95_green_max_mm": ("p95", "green_max", "float"),
    "target_p95_amber_max_mm": ("p95", "amber_max", "float"),
    "target_mean_abs_green_max_mm": ("mean_abs", "green_max", "float"),
    "target_mean_abs_amber_max_mm": ("mean_abs", "amber_max", "float"),
    "target_mean_signed_green_max_abs_mm": ("mean_signed", "green_max", "float"),
    "target_mean_signed_amber_max_abs_mm": ("mean_signed", "amber_max", "float"),
    "target_forming_depth_green_max_abs_mm": ("forming_depth", "green_max", "float"),
    "target_forming_depth_amber_max_abs_mm": ("forming_depth", "amber_max", "float"),
    "target_icp_rmse_green_max_mm": ("icp_rmse", "green_max", "float"),
    "target_icp_rmse_amber_max_mm": ("icp_rmse", "amber_max", "float"),
    "target_within_0_5mm_green_min_percent": ("within_0_5", "green_min", "percent"),
    "target_within_0_5mm_amber_min_percent": ("within_0_5", "amber_min", "percent"),
    "target_within_1mm_green_min_percent": ("within_1_0", "green_min", "percent"),
    "target_within_1mm_amber_min_percent": ("within_1_0", "amber_min", "percent"),
}


class QueueWriter:
    """Small stdout target that forwards pipeline prints to the GUI log."""

    def __init__(self, log_queue: queue.Queue[tuple[str, str]]) -> None:
        self.log_queue = log_queue

    def write(self, text: str) -> int:
        if text:
            self.log_queue.put(("log", text))
        return len(text)

    def flush(self) -> None:
        pass


def clean_number(value: str) -> str:
    """Return a compact number string safe for folder names."""
    value = value.strip()
    if not value:
        return ""
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return str(number).replace(".", "p")


def slugify(text: str) -> str:
    text = text.strip().replace(" ", "_")
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_.-") or "run"


def unique_run_folder(base_dir: Path, stem: str) -> Path:
    candidate = base_dir / stem
    if not candidate.exists():
        return candidate
    for index in range(2, 1000):
        candidate = base_dir / f"{stem}_{index:02d}"
        if not candidate.exists():
            return candidate
    raise RuntimeError("Could not create a unique run folder name.")


def ensure_configuration_file(reset: bool = False) -> Path:
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    if reset or not CONFIG_FILE.exists():
        CONFIG_FILE.write_text(DEFAULT_CONFIGURATION_TEXT, encoding="utf-8")
    return CONFIG_FILE


def parse_bool(value: str, line_no: int) -> bool:
    lowered = value.strip().lower()
    if lowered in {"true", "yes", "on", "1"}:
        return True
    if lowered in {"false", "no", "off", "0"}:
        return False
    raise ConfigurationError(f"Line {line_no}: expected true/false, got {value!r}.")


def parse_config_value(value: str, kind: str, line_no: int, choices=None):
    cleaned = value.split("#", 1)[0].strip()
    if kind == "bool":
        return parse_bool(cleaned, line_no)
    if kind == "float":
        try:
            return float(cleaned)
        except ValueError as exc:
            raise ConfigurationError(f"Line {line_no}: expected a number, got {value!r}.") from exc
    if kind == "optional_float":
        if cleaned.lower() in {"", "auto", "none"}:
            return None
        return parse_config_value(cleaned, "float", line_no)
    if kind == "int":
        try:
            return int(cleaned)
        except ValueError as exc:
            raise ConfigurationError(f"Line {line_no}: expected a whole number, got {value!r}.") from exc
    if kind == "percent":
        return parse_config_value(cleaned, "float", line_no) / 100.0
    if kind == "optional_sign":
        if cleaned.lower() in {"", "auto", "none"}:
            return None
        parsed = parse_config_value(cleaned, "int", line_no)
        if parsed not in {-1, 1}:
            raise ConfigurationError(f"Line {line_no}: setup sign must be -1, 1, or auto.")
        return parsed
    if kind == "choice":
        lowered = cleaned.lower()
        if lowered not in choices:
            allowed = ", ".join(sorted(choices))
            raise ConfigurationError(f"Line {line_no}: expected one of {allowed}, got {value!r}.")
        return lowered
    raise ConfigurationError(f"Line {line_no}: unsupported configuration value type {kind!r}.")


def target_text(metric: str, spec: dict) -> str:
    if spec.get("abs", False):
        value = float(spec["green_max"])
        if metric == "forming_depth":
            return f"|d| <= {value:g} mm"
        if metric in {"mean_signed", "median_signed", "delta_r"}:
            return f"|x| <= {value:g} mm"
        return f"<= {value:g} mm"
    return f">= {100.0 * float(spec['green_min']):g}%"


def parse_configuration_file(path: Path) -> dict:
    ensure_configuration_file()
    config_kwargs: dict = {}
    target_overrides: dict = {}
    raw_values: dict = {}

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#") or (line.startswith("[") and line.endswith("]")):
            continue
        if "=" not in line:
            raise ConfigurationError(f"Line {line_no}: expected key = value.")
        key, value = line.split("=", 1)
        key = key.strip().lower()
        value = value.strip()
        raw_values[key] = value.split("#", 1)[0].strip()

        if key in CONFIG_FIELD_SPECS:
            attr, kind, choices = CONFIG_FIELD_SPECS[key]
            config_kwargs[attr] = parse_config_value(value, kind, line_no, choices)
        elif key in TARGET_FIELD_SPECS:
            metric, field_name, kind = TARGET_FIELD_SPECS[key]
            target_overrides.setdefault(metric, {})[field_name] = parse_config_value(
                value, kind, line_no
            )
        else:
            raise ConfigurationError(
                f"Line {line_no}: unknown configuration key {key!r}."
            )

    for metric, changes in target_overrides.items():
        spec = dict(DEFAULT_STATS_CARD_TARGETS[metric])
        spec.update(changes)
        if spec.get("abs", False):
            if float(spec["amber_max"]) < float(spec["green_max"]):
                raise ConfigurationError(
                    f"Target {metric}: amber max must be >= green max."
                )
        elif float(spec["green_min"]) < float(spec["amber_min"]):
            raise ConfigurationError(
                f"Target {metric}: green minimum must be >= amber minimum."
            )
        changes["text"] = target_text(metric, spec)

    return {
        "config_kwargs": config_kwargs,
        "metric_target_overrides": target_overrides,
        "raw_values": raw_values,
    }


class ProductApp(TkBase):
    def __init__(self) -> None:
        super().__init__()
        self.title("CFRTP SPIF Evaluator")
        self.geometry("1040x760")
        self.minsize(900, 660)

        self.feed_rate_var = tk.StringVar(value="400")
        self.spindle_speed_var = tk.StringVar(value="400")
        self.temperature_var = tk.StringVar(value="120")
        self.results_dir_var = tk.StringVar(value=str(DEFAULT_RESULTS_DIR))
        self.cad_path_var = tk.StringVar()
        self.scan_path_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Ready")
        self.last_viewer_path: Path | None = None
        self.last_run_dir: Path | None = None
        self.config_file = ensure_configuration_file()
        self.log_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self.worker: threading.Thread | None = None

        self._configure_style()
        self._build()
        self.after(100, self._drain_log_queue)

    def _configure_style(self) -> None:
        self.configure(bg="#f5f7fb")
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", font=("Helvetica", 12), background="#f5f7fb")
        style.configure("TFrame", background="#f5f7fb")
        style.configure("Panel.TFrame", background="#ffffff", relief="solid", borderwidth=1)
        style.configure("TLabel", background="#f5f7fb", foreground="#172033")
        style.configure("Panel.TLabel", background="#ffffff", foreground="#172033")
        style.configure("Header.TLabel", font=("Helvetica", 26, "bold"), foreground="#101827")
        style.configure("Subhead.TLabel", font=("Helvetica", 12), foreground="#4e5b70")
        style.configure("Field.TLabel", font=("Helvetica", 13, "bold"), background="#ffffff")
        style.configure("Drop.TFrame", background="#eef3f8", relief="solid", borderwidth=1)
        style.configure("Drop.TLabel", background="#eef3f8", foreground="#172033")
        style.configure("Primary.TButton", font=("Helvetica", 14, "bold"), padding=(18, 12))
        style.configure("Secondary.TButton", font=("Helvetica", 12), padding=(12, 8))
        style.configure("TEntry", padding=(8, 7))

    def _build(self) -> None:
        root = ttk.Frame(self, padding=24)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(3, weight=1)

        ttk.Label(root, text="CFRTP SPIF Evaluator", style="Header.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            root,
            text="Enter process settings, choose the CAD and scan files, then evaluate.",
            style="Subhead.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(4, 18))

        process_panel = ttk.Frame(root, style="Panel.TFrame", padding=18)
        process_panel.grid(row=2, column=0, sticky="ew", pady=(0, 14))
        for col in range(3):
            process_panel.columnconfigure(col, weight=1, uniform="process")

        self._number_field(
            process_panel,
            0,
            "Feed Rate",
            "(mm/min)",
            self.feed_rate_var,
        )
        self._number_field(
            process_panel,
            1,
            "Spindle Speed",
            "(RPM)",
            self.spindle_speed_var,
        )
        self._number_field(
            process_panel,
            2,
            "Temperature",
            "(degrees C)",
            self.temperature_var,
        )

        main = ttk.Frame(root)
        main.grid(row=3, column=0, sticky="nsew")
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(0, weight=1)

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        left.rowconfigure(2, weight=1)

        results_panel = ttk.Frame(left, style="Panel.TFrame", padding=18)
        results_panel.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        results_panel.columnconfigure(1, weight=1)
        ttk.Label(results_panel, text="Results Folder", style="Field.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w"
        )
        ttk.Entry(results_panel, textvariable=self.results_dir_var).grid(
            row=1, column=0, columnspan=2, sticky="ew", pady=(10, 0), padx=(0, 10)
        )
        ttk.Button(
            results_panel,
            text="Browse",
            style="Secondary.TButton",
            command=self._choose_results_dir,
        ).grid(row=1, column=2, sticky="e", pady=(10, 0))

        self._drop_zone(
            left,
            row=1,
            title="CAD STL File",
            detail="Drop CAD STL here",
            variable=self.cad_path_var,
            browse_command=self._choose_cad_file,
            file_kind="cad",
        )
        self._drop_zone(
            left,
            row=2,
            title="Scan File",
            detail="Drop scan STL, PLY, ASC, or XYZ here",
            variable=self.scan_path_var,
            browse_command=self._choose_scan_file,
            file_kind="scan",
        )

        right = ttk.Frame(main, style="Panel.TFrame", padding=18)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)

        button_row = ttk.Frame(right, style="Panel.TFrame")
        button_row.grid(row=0, column=0, sticky="ew")
        button_row.columnconfigure(0, weight=1)
        self.evaluate_button = ttk.Button(
            button_row,
            text="Evaluate",
            style="Primary.TButton",
            command=self._start_evaluation,
        )
        self.evaluate_button.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.open_viewer_button = ttk.Button(
            button_row,
            text="Open Viewer",
            style="Secondary.TButton",
            command=self._open_viewer,
            state="disabled",
        )
        self.open_viewer_button.grid(row=1, column=0, sticky="ew")
        self.open_folder_button = ttk.Button(
            button_row,
            text="Open Results Folder",
            style="Secondary.TButton",
            command=self._open_results_folder,
            state="disabled",
        )
        self.open_folder_button.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        ttk.Button(
            button_row,
            text="Open Configuration",
            style="Secondary.TButton",
            command=self._open_configuration,
        ).grid(row=3, column=0, sticky="ew", pady=(14, 0))
        ttk.Button(
            button_row,
            text="Reset Configuration",
            style="Secondary.TButton",
            command=self._reset_configuration,
        ).grid(row=4, column=0, sticky="ew", pady=(8, 0))

        ttk.Label(right, textvariable=self.status_var, style="Panel.TLabel").grid(
            row=1, column=0, sticky="w", pady=(18, 8)
        )
        self.log_text = tk.Text(
            right,
            height=20,
            wrap="word",
            font=("Menlo", 11),
            bg="#101827",
            fg="#edf2f7",
            insertbackground="#edf2f7",
            relief="flat",
            padx=12,
            pady=12,
        )
        self.log_text.grid(row=2, column=0, sticky="nsew")
        self.log_text.insert(
            "end",
            "Evaluation log will appear here.\n"
            "The CAD Z flip is applied automatically for the current CAD files.\n"
            f"Configuration file: {self.config_file}\n",
        )
        if not DRAG_DROP_AVAILABLE:
            self.log_text.insert(
                "end",
                "\nDrag-and-drop is not installed yet. Use Browse, or run:\n"
                "pip install tkinterdnd2\n",
            )
        self.log_text.configure(state="disabled")

    def _number_field(
        self,
        parent: ttk.Frame,
        col: int,
        label: str,
        unit: str,
        variable: tk.StringVar,
    ) -> None:
        box = ttk.Frame(parent, style="Panel.TFrame", padding=(8, 0))
        box.grid(row=0, column=col, sticky="ew", padx=8)
        ttk.Label(box, text=label, style="Field.TLabel", anchor="center").pack(fill="x")
        ttk.Label(box, text=unit, style="Field.TLabel", anchor="center").pack(fill="x")
        entry = ttk.Entry(box, textvariable=variable, justify="center", font=("Helvetica", 22))
        entry.pack(fill="x", pady=(12, 0))

    def _drop_zone(
        self,
        parent: ttk.Frame,
        row: int,
        title: str,
        detail: str,
        variable: tk.StringVar,
        browse_command,
        file_kind: str,
    ) -> None:
        panel = ttk.Frame(parent, style="Panel.TFrame", padding=18)
        panel.grid(row=row, column=0, sticky="nsew", pady=(0, 14))
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(1, weight=1)

        top = ttk.Frame(panel, style="Panel.TFrame")
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(0, weight=1)
        ttk.Label(top, text=title, style="Field.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Button(
            top,
            text="Browse",
            style="Secondary.TButton",
            command=browse_command,
        ).grid(row=0, column=1, sticky="e")

        drop = ttk.Frame(panel, style="Drop.TFrame", padding=18)
        drop.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
        drop.columnconfigure(0, weight=1)
        drop.rowconfigure(0, weight=1)
        ttk.Label(
            drop,
            text=detail if DRAG_DROP_AVAILABLE else detail.replace("Drop", "Choose"),
            style="Drop.TLabel",
            font=("Helvetica", 15, "bold"),
            anchor="center",
        ).grid(row=0, column=0, sticky="nsew")
        ttk.Label(
            drop,
            textvariable=variable,
            style="Drop.TLabel",
            anchor="center",
            wraplength=520,
        ).grid(row=1, column=0, sticky="ew", pady=(10, 0))

        if DRAG_DROP_AVAILABLE:
            drop.drop_target_register(DND_FILES)
            drop.dnd_bind(
                "<<Drop>>",
                lambda event, kind=file_kind, var=variable: self._handle_drop(
                    event, kind, var
                ),
            )

    def _choose_results_dir(self) -> None:
        path = filedialog.askdirectory(
            title="Choose Results Folder",
            initialdir=self.results_dir_var.get() or str(DEFAULT_RESULTS_DIR),
        )
        if path:
            self.results_dir_var.set(path)

    def _choose_cad_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose CAD STL File",
            filetypes=[("STL files", "*.stl"), ("All files", "*.*")],
        )
        if path:
            self.cad_path_var.set(path)

    def _choose_scan_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose Scan File",
            filetypes=[
                ("Scan files", "*.stl *.ply *.asc *.xyz"),
                ("STL files", "*.stl"),
                ("PLY files", "*.ply"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.scan_path_var.set(path)

    def _handle_drop(self, event, file_kind: str, variable: tk.StringVar) -> None:
        paths = self.tk.splitlist(event.data)
        if not paths:
            return
        path = str(Path(paths[0]).expanduser())
        if file_kind == "cad" and Path(path).suffix.lower() != ".stl":
            messagebox.showerror("CAD file", "Please use an STL file for CAD.")
            return
        if file_kind == "scan" and Path(path).suffix.lower() not in {".stl", ".ply", ".asc", ".xyz"}:
            messagebox.showerror("Scan file", "Please use STL, PLY, ASC, or XYZ for the scan.")
            return
        variable.set(path)

    def _validate(self) -> tuple[Path, Path, Path, str, dict, dict] | None:
        try:
            feed_rate = clean_number(self.feed_rate_var.get())
            spindle_speed = clean_number(self.spindle_speed_var.get())
            temperature = clean_number(self.temperature_var.get())
        except ValueError:
            messagebox.showerror("Process settings", "Feed rate, spindle speed, and temperature must be numbers.")
            return None

        if not feed_rate or not spindle_speed or not temperature:
            messagebox.showerror("Process settings", "Enter feed rate, spindle speed, and temperature.")
            return None

        cad_path = Path(self.cad_path_var.get()).expanduser()
        scan_path = Path(self.scan_path_var.get()).expanduser()
        results_base = Path(self.results_dir_var.get()).expanduser()

        if not cad_path.exists():
            messagebox.showerror("CAD file", "Choose a valid CAD STL file.")
            return None
        if cad_path.suffix.lower() != ".stl":
            messagebox.showerror("CAD file", "The CAD file must be an STL file.")
            return None
        if not scan_path.exists():
            messagebox.showerror("Scan file", "Choose a valid scan file.")
            return None
        if scan_path.suffix.lower() not in {".stl", ".ply", ".asc", ".xyz"}:
            messagebox.showerror("Scan file", "The scan file must be STL, PLY, ASC, or XYZ.")
            return None

        try:
            app_config = parse_configuration_file(self.config_file)
        except ConfigurationError as exc:
            messagebox.showerror("Configuration", str(exc))
            return None

        date = datetime.now().strftime("%Y-%m-%d")
        run_stem = slugify(f"{date}_F{feed_rate}_S{spindle_speed}_T{temperature}")
        run_dir = unique_run_folder(results_base, run_stem)
        run_id = run_dir.name
        metadata = {
            "process_inputs": {
                "feed_rate_mm_min": float(self.feed_rate_var.get()),
                "spindle_speed_rpm": float(self.spindle_speed_var.get()),
                "temperature_c": float(self.temperature_var.get()),
            },
            "cad_file": str(cad_path),
            "scan_file": str(scan_path),
            "results_folder": str(run_dir),
            "created_by": "Product GUI",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "configuration": {
                "file": str(self.config_file),
                "values": app_config["raw_values"],
                "metric_target_overrides": app_config["metric_target_overrides"],
            },
        }
        return cad_path, scan_path, run_dir, run_id, metadata, app_config

    def _start_evaluation(self) -> None:
        validated = self._validate()
        if validated is None:
            return
        cad_path, scan_path, run_dir, run_id, metadata, app_config = validated
        run_dir.mkdir(parents=True, exist_ok=True)
        self.last_viewer_path = None
        self.last_run_dir = run_dir
        self.open_viewer_button.configure(state="disabled")
        self.open_folder_button.configure(state="disabled")
        self.evaluate_button.configure(state="disabled")
        self.status_var.set(f"Running: {run_id}")
        self._clear_log()
        self._append_log(f"Run folder: {run_dir}\n")
        self._append_log(f"Configuration: {self.config_file}\n")
        self._append_log("Starting pipeline...\n\n")

        self.worker = threading.Thread(
            target=self._run_pipeline,
            args=(cad_path, scan_path, run_dir, run_id, metadata, app_config),
            daemon=True,
        )
        self.worker.start()

    def _run_pipeline(
        self,
        cad_path: Path,
        scan_path: Path,
        run_dir: Path,
        run_id: str,
        metadata: dict,
        app_config: dict,
    ) -> None:
        try:
            config_kwargs = dict(app_config.get("config_kwargs", {}))
            config_kwargs.update(
                flip_cad_z=True,
                process_inputs=metadata["process_inputs"],
                metric_target_overrides=app_config.get("metric_target_overrides", {}),
                user_config_file=str(self.config_file),
            )
            cfg = Config(**config_kwargs)
            with redirect_stdout(QueueWriter(self.log_queue)):
                evaluate(
                    str(cad_path),
                    str(scan_path),
                    str(run_dir),
                    run_id=run_id,
                    config=cfg,
                )
            self._write_run_metadata(run_dir, run_id, metadata)
            viewer_path = run_dir / f"{run_id}_viewer.html"
            self.log_queue.put(("done", str(viewer_path)))
        except Exception:
            self.log_queue.put(
                (
                    "failed",
                    "Evaluation failed.\n\n" + traceback.format_exc(limit=8),
                )
            )

    def _write_run_metadata(self, run_dir: Path, run_id: str, metadata: dict) -> None:
        metadata_path = run_dir / f"{run_id}_process_inputs.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        results_path = run_dir / f"{run_id}_results.json"
        if results_path.exists():
            results = json.loads(results_path.read_text(encoding="utf-8"))
            results["process_inputs"] = metadata["process_inputs"]
            results["process_input_file"] = metadata_path.name
            results["product_configuration"] = metadata.get("configuration", {})
            results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def _drain_log_queue(self) -> None:
        try:
            while True:
                event, payload = self.log_queue.get_nowait()
                if event == "log":
                    self._append_log(payload)
                elif event == "done":
                    self.last_viewer_path = Path(payload)
                    self.last_run_dir = self.last_viewer_path.parent
                    self.status_var.set("Evaluation complete")
                    self.evaluate_button.configure(state="normal")
                    self.open_viewer_button.configure(state="normal")
                    self.open_folder_button.configure(state="normal")
                    self._append_log(f"\nDone. Viewer: {self.last_viewer_path}\n")
                elif event == "failed":
                    self.status_var.set("Evaluation failed")
                    self.evaluate_button.configure(state="normal")
                    if self.last_run_dir and self.last_run_dir.exists():
                        self.open_folder_button.configure(state="normal")
                    self._append_log(f"\n{payload}")
                    messagebox.showerror("Evaluation failed", payload)
        except queue.Empty:
            pass
        self.after(100, self._drain_log_queue)

    def _clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _open_configuration(self) -> None:
        self.config_file = ensure_configuration_file()
        self._open_path(self.config_file)

    def _reset_configuration(self) -> None:
        if not messagebox.askyesno(
            "Reset configuration",
            "Replace configure.txt with the default settings?",
        ):
            return
        self.config_file = ensure_configuration_file(reset=True)
        messagebox.showinfo(
            "Configuration reset",
            f"Default configuration was written to:\n{self.config_file}",
        )
        self._open_path(self.config_file)

    def _open_viewer(self) -> None:
        if not self.last_viewer_path or not self.last_viewer_path.exists():
            messagebox.showerror("Viewer", "No viewer file is available yet.")
            return
        self._open_path(self.last_viewer_path)

    def _open_results_folder(self) -> None:
        if not self.last_run_dir or not self.last_run_dir.exists():
            messagebox.showerror("Results folder", "No results folder is available yet.")
            return
        self._open_path(self.last_run_dir)

    def _open_path(self, path: Path) -> None:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        elif os.name == "nt":
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(path)])


if __name__ == "__main__":
    DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_configuration_file()
    app = ProductApp()
    app.mainloop()
