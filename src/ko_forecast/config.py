"""Chargement de la configuration (configs/config.toml) et des chemins du projet."""
from __future__ import annotations

import os
import tomllib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.toml"
DATA_DIR = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"


@lru_cache(maxsize=1)
def load_config(path: str | os.PathLike | None = None) -> dict:
    with open(path or CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Lit un .env minimal (CLE=valeur) sans écraser les variables déjà définies."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
