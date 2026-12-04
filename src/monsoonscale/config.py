"""YAML configuration loading.

Configuration files may inherit from one another with a top-level ``base:``
key (a path relative to the including file). Mappings are merged
recursively and the including file wins; a mapping that contains
``_replace: true`` replaces the inherited mapping as a whole.

String values support two kinds of substitution, resolved after merging:

* ``${ENV_VAR:default}`` is replaced by the environment variable, or by
  ``default`` when it is unset;
* ``{data_root}`` (or any other key of the ``paths`` section) is replaced by
  that path, so data locations need to be set in one place only.

Relative paths in ``paths`` are resolved against the repository root (the
parent directory of ``configs/``), not the current working directory.
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge ``override`` into ``base``. A mapping containing ``_replace: true``
    replaces the inherited mapping instead of being merged into it."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and value.get("_replace"):
            merged[key] = {k: copy.deepcopy(v) for k, v in value.items() if k != "_replace"}
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _read_with_bases(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    base = cfg.pop("base", None)
    if base is not None:
        cfg = _deep_merge(_read_with_bases((path.parent / base).resolve()), cfg)
    return cfg


def _resolve_paths(paths: dict[str, str], root: Path) -> dict[str, Path]:
    """Substitute ``{key}`` references between path entries and make them absolute."""
    resolved: dict[str, Path] = {}
    pending = dict(paths)
    for _ in range(len(pending) + 1):
        for key, value in list(pending.items()):
            refs = re.findall(r"\{(\w+)\}", value)
            if all(r in resolved for r in refs):
                text = value.format(**{r: str(resolved[r]) for r in refs})
                p = Path(text).expanduser()
                resolved[key] = p if p.is_absolute() else (root / p).resolve()
                del pending[key]
        if not pending:
            return resolved
    raise ValueError(f"Unresolvable or circular path references: {sorted(pending)}")


def load_config(path: str | os.PathLike, overrides: dict | None = None) -> dict:
    """Load a configuration file, apply ``overrides`` and resolve paths.

    Parameters
    ----------
    path
        YAML file, for example ``configs/training.yaml``.
    overrides
        Nested mapping merged on top of the file contents (used by the
        command-line scripts, e.g. ``{"paths": {"data_root": "/data"}}``).

    Returns
    -------
    dict
        The merged configuration. ``cfg["paths"]`` holds absolute
        :class:`pathlib.Path` objects; ``cfg["_config_file"]`` records the
        file that was loaded.
    """
    path = Path(path).resolve()
    cfg = _read_with_bases(path)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    cfg = _expand_env(cfg)
    repo_root = path.parent.parent if path.parent.name == "configs" else path.parent
    cfg["paths"] = _resolve_paths({k: str(v) for k, v in cfg.get("paths", {}).items()}, repo_root)
    cfg["_config_file"] = str(path)
    return cfg


def config_to_serialisable(cfg: dict) -> dict:
    """Return a copy of ``cfg`` with paths converted to strings (for JSON/YAML dumps)."""

    def convert(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        if isinstance(value, list):
            return [convert(v) for v in value]
        return value

    return convert(cfg)
