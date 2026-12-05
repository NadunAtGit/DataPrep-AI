import os
from pathlib import Path

from dataprep_mcp.engine.loading import SUPPORTED_SUFFIXES


class PathNotAllowedError(PermissionError):
    pass


def allowed_dirs() -> list[Path]:
    raw = os.environ.get("DATAPREP_ALLOWED_DIRS", "")
    return [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]


def max_file_mb() -> float:
    return float(os.environ.get("DATAPREP_MAX_FILE_MB", "100"))


def validate_dataset_path(path_str: str) -> Path:
    dirs = allowed_dirs()
    if not dirs:
        raise PathNotAllowedError(
            "No allowed folders configured. Set DATAPREP_ALLOWED_DIRS."
        )

    # resolve() follows symlinks and removes "..", so escapes are caught
    path = Path(path_str).expanduser().resolve()
    if not any(path.is_relative_to(d) for d in dirs):
        raise PathNotAllowedError(f"'{path}' is outside the allowed folders.")
    if not path.is_file():
        raise FileNotFoundError(f"File not found: '{path}'")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type '{path.suffix}'.")

    size_mb = path.stat().st_size / 1024**2
    if size_mb > max_file_mb():
        raise ValueError(
            f"File is {size_mb:.1f} MB; the limit is {max_file_mb():.0f} MB."
        )
    return path

def reports_dir() -> Path:
    """Folder for exported reports: DATAPREP_REPORTS_DIR, else <first allowed folder>/reports."""
    configured = os.environ.get("DATAPREP_REPORTS_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    dirs = allowed_dirs()
    if not dirs:
        raise PathNotAllowedError(
            "No folder to write reports to. Set DATAPREP_REPORTS_DIR or DATAPREP_ALLOWED_DIRS."
        )
    return dirs[0] / "reports"

def exports_dir() -> Path:
    """Folder for exported data: DATAPREP_EXPORT_DIR, else <first allowed folder>/exports.

    The default sits inside an allowed folder, so an exported file can be loaded
    again with load_dataset.
    """
    configured = os.environ.get("DATAPREP_EXPORT_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    dirs = allowed_dirs()
    if not dirs:
        raise PathNotAllowedError(
            "No folder to write exports to. Set DATAPREP_EXPORT_DIR or DATAPREP_ALLOWED_DIRS."
        )
    return dirs[0] / "exports"


