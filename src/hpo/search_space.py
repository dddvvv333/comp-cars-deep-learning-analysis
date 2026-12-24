"""Declarative YAML Optuna search-space parser and sampler (PyTorch-free).

Supports ``int``, ``float``, ``logfloat``, and ``categorical`` parameter specs,
optional ``when`` conditional guards for nested/loss-specific spaces, and
dotted-key injection onto base Stage 1 or Stage 2 config dictionaries.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from src.config.loader import ConfigError

__all__ = [
    "HPOConfigError",
    "apply_dotted_params",
    "load_hpo_config",
    "sample_search_space",
    "validate_search_space",
]

_VALID_PARAM_TYPES: frozenset[str] = frozenset(
    {"int", "float", "logfloat", "categorical"}
)
_VALID_STAGES: frozenset[str] = frozenset({"stage1", "stage2"})
_VALID_DIRECTIONS: frozenset[str] = frozenset({"maximize", "minimize"})
_REQUIRED_HPO_KEYS: tuple[str, ...] = (
    "study_name",
    "stage",
    "direction",
    "objective_metric",
    "n_trials",
    "base_config",
    "search_space",
)


class HPOConfigError(ConfigError):
    """Raised when an HPO YAML configuration or search space is invalid."""


def _condition_matches(
    when: Mapping[str, Any],
    sampled: Mapping[str, Any],
    base_config: Mapping[str, Any] | None = None,
) -> bool:
    """Return True if all ``when`` guard clauses match current parameter values."""
    for key, expected in when.items():
        if key in sampled:
            actual = sampled[key]
        elif base_config is not None:
            actual = _get_dotted(base_config, key)
        else:
            return False
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def _get_dotted(mapping: Mapping[str, Any], dotted_key: str) -> Any:
    """Fetch a nested value by dotted key, returning ``None`` when absent."""
    cur: Any = mapping
    for part in dotted_key.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def validate_search_space(search_space: Mapping[str, Any]) -> None:
    """Validate a declarative YAML search-space mapping.

    Args:
        search_space: Mapping from dotted parameter name to spec dictionary.

    Raises:
        HPOConfigError: If any parameter spec is malformed.
    """
    if not isinstance(search_space, Mapping):
        raise HPOConfigError("search_space must be a mapping.")

    for param_name, spec in search_space.items():
        if not isinstance(param_name, str) or not param_name.strip():
            raise HPOConfigError(f"Invalid parameter name: {param_name!r}")
        if not isinstance(spec, Mapping):
            raise HPOConfigError(
                f"Spec for parameter '{param_name}' must be a mapping."
            )
        p_type = spec.get("type")
        if p_type not in _VALID_PARAM_TYPES:
            raise HPOConfigError(
                f"Parameter '{param_name}' has invalid type '{p_type}'. "
                f"Expected one of {sorted(_VALID_PARAM_TYPES)}."
            )
        if p_type == "categorical":
            choices = spec.get("choices")
            if not isinstance(choices, list) or not choices:
                raise HPOConfigError(
                    f"Categorical parameter '{param_name}' requires non-empty "
                    "'choices' list."
                )
        else:
            if "low" not in spec or "high" not in spec:
                raise HPOConfigError(
                    f"Parameter '{param_name}' of type '{p_type}' requires "
                    "'low' and 'high'."
                )
            if float(spec["low"]) > float(spec["high"]):
                raise HPOConfigError(
                    f"Parameter '{param_name}' has low ({spec['low']}) > "
                    f"high ({spec['high']})."
                )
        if "when" in spec and not isinstance(spec["when"], Mapping):
            raise HPOConfigError(
                f"Guard 'when' for parameter '{param_name}' must be a mapping."
            )


def sample_search_space(
    trial: Any,
    search_space: Mapping[str, Any],
    *,
    base_config: Mapping[str, Any] | None = None,
    bounds_override: Mapping[str, tuple[float | int, float | int]] | None = None,
) -> dict[str, Any]:
    """Sample parameters from a declarative search space using an Optuna trial.

    Args:
        trial: Optuna ``Trial`` object.
        search_space: Validated parameter spec mapping.
        base_config: Optional base config used when evaluating ``when`` guards.
        bounds_override: Optional per-parameter ``(min, max)`` clamps (e.g., to
            keep Stage 2 ``n_neighbors``/``perplexity`` within sample count).

    Returns:
        Dictionary of sampled ``{dotted_key: value}`` entries.
    """
    sampled: dict[str, Any] = {}
    for param_name, spec in search_space.items():
        when = spec.get("when")
        if when and not _condition_matches(when, sampled, base_config):
            continue

        p_type = spec["type"]
        if p_type == "categorical":
            sampled[param_name] = trial.suggest_categorical(
                param_name, spec["choices"]
            )
            continue

        low: Any = spec["low"]
        high: Any = spec["high"]
        if bounds_override and param_name in bounds_override:
            b_low, b_high = bounds_override[param_name]
            low = max(low, b_low)
            high = min(high, b_high)
            if low > high:
                low = high

        if p_type == "int":
            low_i = int(low)
            high_i = max(low_i, int(high))
            if low_i == high_i:
                sampled[param_name] = low_i
            else:
                step = int(spec.get("step", 1))
                log = bool(spec.get("log", False))
                sampled[param_name] = int(
                    trial.suggest_int(param_name, low_i, high_i, step=step, log=log)
                )
        elif p_type == "logfloat":
            low_f = float(low)
            high_f = max(low_f, float(high))
            if low_f == high_f:
                sampled[param_name] = low_f
            else:
                sampled[param_name] = float(
                    trial.suggest_float(param_name, low_f, high_f, log=True)
                )
        else:
            low_f = float(low)
            high_f = max(low_f, float(high))
            if low_f == high_f:
                sampled[param_name] = low_f
            else:
                step_raw = spec.get("step")
                log = bool(spec.get("log", False))
                kwargs: dict[str, Any] = {"log": log}
                if step_raw is not None and not log:
                    kwargs["step"] = float(step_raw)
                sampled[param_name] = float(
                    trial.suggest_float(param_name, low_f, high_f, **kwargs)
                )
    return sampled


def apply_dotted_params(
    base_config: Mapping[str, Any],
    sampled: Mapping[str, Any],
) -> dict[str, Any]:
    """Deep-copy ``base_config`` and apply dotted-key parameter overrides.

    For example, ``{"finetune_criterion.margin": 0.5}`` sets
    ``config["finetune_criterion"]["margin"] = 0.5`` (converting a string
    ``finetune_criterion: "arcface"`` into ``{"type": "arcface", "margin": 0.5}``
    automatically).
    """
    result: dict[str, Any] = copy.deepcopy(dict(base_config))
    for dotted_key, value in sampled.items():
        parts = dotted_key.split(".")
        cursor: dict[str, Any] = result
        for part in parts[:-1]:
            existing = cursor.get(part)
            if isinstance(existing, dict):
                cursor = existing
            elif isinstance(existing, str):
                new_dict: dict[str, Any] = {"type": existing}
                cursor[part] = new_dict
                cursor = new_dict
            else:
                new_dict = {}
                cursor[part] = new_dict
                cursor = new_dict
        cursor[parts[-1]] = value
    return result


def load_hpo_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a declarative YAML HPO configuration file.

    Args:
        path: Path to the HPO YAML file.

    Returns:
        Validated HPO configuration dictionary.

    Raises:
        HPOConfigError: If the file is missing or fails schema validation.
    """
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise HPOConfigError(f"HPO configuration file not found: {cfg_path}")

    with open(cfg_path, encoding="utf-8") as file_handle:
        raw = yaml.safe_load(file_handle)

    if not isinstance(raw, Mapping):
        raise HPOConfigError(f"HPO config must be a YAML mapping: {cfg_path}")

    cfg = dict(raw)
    missing = [key for key in _REQUIRED_HPO_KEYS if key not in cfg]
    if missing:
        raise HPOConfigError(f"HPO config missing required key(s): {missing}")

    if not isinstance(cfg["study_name"], str) or not cfg["study_name"].strip():
        raise HPOConfigError("study_name must be a non-empty string.")
    if cfg["stage"] not in _VALID_STAGES:
        raise HPOConfigError(
            f"stage must be one of {sorted(_VALID_STAGES)}, got '{cfg['stage']}'."
        )
    if cfg["direction"] not in _VALID_DIRECTIONS:
        raise HPOConfigError(
            f"direction must be one of {sorted(_VALID_DIRECTIONS)}, "
            f"got '{cfg['direction']}'."
        )
    if not isinstance(cfg["n_trials"], int) or cfg["n_trials"] < 1:
        raise HPOConfigError("n_trials must be an integer >= 1.")
    if not isinstance(cfg["base_config"], Mapping):
        raise HPOConfigError("base_config must be a mapping.")

    if cfg["stage"] == "stage1":
        validate_search_space(cfg["search_space"])
    else:
        ss = cfg["search_space"]
        if not isinstance(ss, Mapping):
            raise HPOConfigError("Stage 2 search_space must be a mapping.")
        for method_name, method_space in ss.items():
            if not isinstance(method_space, Mapping):
                raise HPOConfigError(
                    f"Stage 2 search_space entry '{method_name}' must be a mapping."
                )
            validate_search_space(method_space)

    return cfg
