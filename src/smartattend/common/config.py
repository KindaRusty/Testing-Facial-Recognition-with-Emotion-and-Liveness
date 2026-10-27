from __future__ import annotations
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"

#Load config.yaml as a dict
def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

# Turn a path to absolute path inside repo
def resolve(path: str | Path) -> Path:
    return REPO_ROOT / path