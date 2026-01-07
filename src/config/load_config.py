from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import yaml


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = _deep_update(base[k], v)
        else:
            base[k] = v
    return base


@dataclass
class AppConfig:
    """
    Lightweight config wrapper around dict.
    We keep it flexible (product-style) while still providing a stable API.
    """

    data: Dict[str, Any]

    def get(self, path: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def load_preset(preset_name: str, root_dir: Optional[str] = None, override: Optional[Dict[str, Any]] = None) -> AppConfig:
    """
    Load YAML preset from `config/presets/<preset_name>.yaml`.
    """
    if root_dir is None:
        # repo root is two levels above this file: src/config/load_config.py
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    path = os.path.join(root_dir, "config", "presets", f"{preset_name}.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Preset not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if override:
        data = _deep_update(data, override)

    return AppConfig(data=data)


