from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"


@lru_cache(maxsize=1)
def load_settings() -> dict[str, Any]:
    path = CONFIG_DIR / "settings.yaml"
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


@lru_cache(maxsize=1)
def load_concept_synonyms() -> dict[str, str]:
    """Return mapping: raw_keyword -> canonical_theme."""
    path = CONFIG_DIR / "concept_synonyms.yaml"
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    mapping: dict[str, str] = {}
    for canonical, aliases in raw.items():
        mapping[str(canonical).strip()] = str(canonical).strip()
        for a in aliases or []:
            mapping[str(a).strip()] = str(canonical).strip()
    return mapping


@lru_cache(maxsize=1)
def load_concept_stopwords() -> set[str]:
    path = CONFIG_DIR / "concept_stopwords.yaml"
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return {str(w).strip() for w in (raw.get("stopwords") or [])}


def get_warehouse_dir() -> Path:
    cfg = load_settings()
    p = REPO_ROOT / cfg["paths"]["warehouse_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_parquet_dir(table: str | None = None) -> Path:
    cfg = load_settings()
    p = REPO_ROOT / cfg["paths"]["parquet_dir"]
    if table:
        p = p / table
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_ops_db_path() -> Path:
    cfg = load_settings()
    p = REPO_ROOT / cfg["paths"]["ops_db"]
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def get_log_dir() -> Path:
    cfg = load_settings()
    p = REPO_ROOT / cfg["paths"]["log_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p
