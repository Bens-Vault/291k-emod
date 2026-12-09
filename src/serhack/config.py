"""Locating the repository and loading YAML configs.

Dataset locations live in ``configs/paths.yaml`` (gitignored); ``configs/paths.example.yaml`` is the
committed template. Set ``SERHACK_PATHS`` to point at a different paths file, or ``SERHACK_ROOT`` to
override repository-root discovery. ``SERHACK_RESULTS`` and ``SERHACK_WORK`` redirect the results
directory and the RL working directory (used for scratch smoke tests).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_MARKER = Path("configs") / "paths.example.yaml"


def repo_root() -> Path:
    """Return the repository root (the directory that holds ``configs/paths.example.yaml``)."""
    env = os.environ.get("SERHACK_ROOT")
    if env:
        return Path(env).resolve()
    for start in (Path.cwd(), Path(__file__).resolve()):
        for candidate in (start, *start.parents):
            if (candidate / _MARKER).is_file():
                return candidate
    raise FileNotFoundError(
        f"Could not find the repository root (no {_MARKER} above {Path.cwd()}); set SERHACK_ROOT."
    )


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass(frozen=True)
class Paths:
    cremad_root: Path | None
    iemocap_root: Path | None
    data_cache: Path
    results: Path
    cuda12_dll_dir: Path | None = None


def load_paths(path: str | Path | None = None) -> Paths:
    """Load dataset/cache locations. Relative entries resolve against the repository root."""
    root = repo_root()
    path = Path(path or os.environ.get("SERHACK_PATHS") or root / "configs" / "paths.yaml")
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Copy configs/paths.example.yaml to configs/paths.yaml and edit it."
        )
    raw = load_yaml(path)

    def resolve(key: str, default: str | None = None) -> Path | None:
        value = raw.get(key, default)
        if value is None:
            return None
        p = Path(os.path.expandvars(os.path.expanduser(str(value))))
        return p if p.is_absolute() else (root / p).resolve()

    results = Path(os.environ["SERHACK_RESULTS"]).resolve() if os.environ.get("SERHACK_RESULTS") else resolve("results", "results")
    return Paths(
        cremad_root=resolve("cremad_root"),
        iemocap_root=resolve("iemocap_root"),
        data_cache=resolve("data_cache", "data_cache"),
        results=results,
        cuda12_dll_dir=resolve("cuda12_dll_dir"),
    )


def rl_work_dir(paths: Paths | None = None) -> Path:
    """Working dir for RL caches, eval manifests and rendered audio (override with SERHACK_WORK for scratch runs)."""
    if os.environ.get("SERHACK_WORK"):
        return Path(os.environ["SERHACK_WORK"]).resolve()
    return (paths or load_paths()).data_cache / "rl"


def load_data_config(path: str | Path | None = None) -> dict[str, Any]:
    return load_yaml(path or repo_root() / "configs" / "data.yaml")
