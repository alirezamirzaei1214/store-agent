"""Safe JSON read/write helpers for the store's data files.

Responsibility: the ONLY file that touches products.json / orders.json /
returns.json. Uses atomic writes so a crash never leaves a half-written file.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


class DataError(Exception):
    """Raised when a data file is missing, unreadable or invalid JSON."""


def load_json(path: Path) -> Any:
    """Read a JSON file. Raises DataError with a clear message on failure."""
    if not path.exists():
        raise DataError(f"Data file not found: {path.name}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        raise DataError(f"Invalid JSON in {path.name}: {exc}") from exc
    except OSError as exc:
        raise DataError(f"Cannot read {path.name}: {exc}") from exc


def save_json(path: Path, data: Any) -> None:
    """Write JSON atomically: write to a temp file first, then replace the
    target. If the process dies mid-write the original file stays intact."""
    directory = path.parent
    if not directory.exists():
        directory.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(directory)
    )
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)  # atomic on Windows and Unix
    except OSError as exc:
        # Best-effort cleanup of the temp file
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise DataError(f"Cannot write {path.name}: {exc}") from exc


def next_id(existing_ids: list[str], prefix: str) -> str:
    """Generate a new ID like RET-0007 that does not clash with existing ones."""
    numbers = []
    for item_id in existing_ids:
        if item_id.startswith(prefix + "-"):
            tail = item_id[len(prefix) + 1:]
            if tail.isdigit():
                numbers.append(int(tail))
    next_num = (max(numbers) + 1) if numbers else 1
    return f"{prefix}-{next_num:04d}"
