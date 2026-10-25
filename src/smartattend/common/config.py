"""Load configs/config.yaml and resolve paths relative to the repository root."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(relative_path: str | Path) -> Path:
    """Turn a path from config.yaml into an absolute path inside the repo."""
    p = Path(relative_path)
    return p if p.is_absolute() else REPO_ROOT / p
