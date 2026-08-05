from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_json(path: str | Path) -> dict[str, Any]:
    """read a utf-8 json file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def project_root(start: str | Path | None = None) -> Path:
    """find the repository root from a path inside the project."""
    current = Path(start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise FileNotFoundError("could not find pyproject.toml")
