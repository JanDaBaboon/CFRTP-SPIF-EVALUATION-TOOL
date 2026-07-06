from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


APP_NAME = "CFRTP SPIF Evaluator"
PRODUCT_DIR = Path(__file__).resolve().parent
DIST_DIR = PRODUCT_DIR / "dist"
BUILD_DIR = PRODUCT_DIR / "build"
RELEASE_DIR = PRODUCT_DIR / "release"


def zip_path(source: Path, destination: Path) -> None:
    if destination.exists():
        destination.unlink()
    if sys.platform == "darwin" and shutil.which("ditto"):
        # ditto preserves the symlinks and executable bits inside a .app
        # bundle, which zipfile flattens.
        subprocess.run(
            ["ditto", "-c", "-k", "--keepParent", str(source), str(destination)],
            check=True,
        )
        return
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        if source.is_file():
            archive.write(source, source.name)
            return
        for path in source.rglob("*"):
            archive.write(path, path.relative_to(source.parent))


def build() -> Path:
    try:
        import PyInstaller.__main__
    except ImportError as exc:
        raise SystemExit(
            "PyInstaller is not installed. Run:\n"
            "  python -m pip install -r requirements-build.txt"
        ) from exc

    shutil.rmtree(DIST_DIR, ignore_errors=True)
    shutil.rmtree(BUILD_DIR, ignore_errors=True)
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    command = [
        str(PRODUCT_DIR / "gui.py"),
        "--name",
        APP_NAME,
        "--windowed",
        "--onedir",
        "--noconfirm",
        "--clean",
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(BUILD_DIR),
        "--specpath",
        str(BUILD_DIR),
        "--hidden-import",
        "pipeline.build_viewer",
        # collect-all, not collect-data: the tkdnd drag-and-drop libraries are
        # native binaries and are skipped by a data-only collect.
        "--collect-all",
        "tkinterdnd2",
        # plotly.min.js is package data the viewer embeds into each HTML file.
        "--collect-data",
        "plotly",
    ]
    if sys.platform == "darwin":
        command.extend(
            [
                "--osx-bundle-identifier",
                "edu.research.cfrtp-spif-evaluator",
            ]
        )

    PyInstaller.__main__.run(command)

    system = platform.system().lower()
    machine = platform.machine().lower() or "unknown"
    artifact_name = f"cfrtp-spif-evaluator-{system}-{machine}.zip"
    artifact_path = RELEASE_DIR / artifact_name

    mac_app = DIST_DIR / f"{APP_NAME}.app"
    app_folder = DIST_DIR / APP_NAME
    if mac_app.exists():
        zip_path(mac_app, artifact_path)
    elif app_folder.exists():
        zip_path(app_folder, artifact_path)
    else:
        raise SystemExit(f"Build output was not found in {DIST_DIR}")

    return artifact_path


if __name__ == "__main__":
    output = build()
    print(f"Created downloadable app: {output}")
