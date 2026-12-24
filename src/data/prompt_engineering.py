"""Declarative multimodal prompt engineering and manufacturer-origin registry.

Supports six explicit training prompt presets (``minimal``, ``standard``,
``rich_origin``, ``rich_attributes``, ``natural_descriptive``, ``ensemble``)
plus evaluation presets (``standard_partial``, ``generic``) and custom format
templates. ``standard`` and ``standard_partial`` reproduce the legacy
``v3.2.0`` phrasing bit-for-bit.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "DEFAULT_ENSEMBLE_TEMPLATES",
    "MAKE_ORIGIN_MAP",
    "PROMPT_PRESETS",
    "PromptBuilder",
    "load_origin_map",
]

PROMPT_PRESETS: frozenset[str] = frozenset(
    {
        "minimal",
        "standard",
        "standard_partial",
        "rich_origin",
        "rich_attributes",
        "natural_descriptive",
        "ensemble",
        "generic",
    }
)

MAKE_ORIGIN_MAP: dict[str, str] = {
    "acura": "Japanese",
    "alfa romeo": "Italian",
    "aston martin": "British",
    "audi": "German",
    "bentley": "British",
    "bmw": "German",
    "buick": "American",
    "byd": "Chinese",
    "cadillac": "American",
    "changan": "Chinese",
    "chery": "Chinese",
    "chevrolet": "American",
    "chrysler": "American",
    "citroen": "French",
    "dodge": "American",
    "faw": "Chinese",
    "ferrari": "Italian",
    "fiat": "Italian",
    "ford": "American",
    "gac": "Chinese",
    "geely": "Chinese",
    "genesis": "South Korean",
    "gmc": "American",
    "great wall": "Chinese",
    "haval": "Chinese",
    "honda": "Japanese",
    "hyundai": "South Korean",
    "infiniti": "Japanese",
    "jaguar": "British",
    "jeep": "American",
    "kia": "South Korean",
    "lamborghini": "Italian",
    "land rover": "British",
    "lexus": "Japanese",
    "lincoln": "American",
    "maserati": "Italian",
    "mazda": "Japanese",
    "mclaren": "British",
    "mercedes-benz": "German",
    "benz": "German",
    "mg": "British",
    "mini": "British",
    "mitsubishi": "Japanese",
    "nissan": "Japanese",
    "opel": "German",
    "peugeot": "French",
    "porsche": "German",
    "renault": "French",
    "roewe": "Chinese",
    "rolls-royce": "British",
    "saab": "Swedish",
    "seat": "Spanish",
    "skoda": "Czech",
    "smart": "German",
    "subaru": "Japanese",
    "suzuki": "Japanese",
    "tesla": "American",
    "toyota": "Japanese",
    "volkswagen": "German",
    "volvo": "Swedish",
    "wuling": "Chinese",
}

DEFAULT_ENSEMBLE_TEMPLATES: tuple[str, ...] = (
    "The {view} view image of a {make} {model} vehicle from {year} type {type}.",
    "A {view}-angle photograph of a {year} {origin} {make} {model} {type}.",
    "A traffic camera photo showing the {view} of a {origin} {make} {model} {type}.",
    "Exterior {view} view of a {year} {make} {model}, a {origin} {type}.",
    "Close-up {view} shot of a {make} {model} {type} released in {year}.",
)


def load_origin_map(path: str | Path | None = None) -> dict[str, str]:
    """Return :data:`MAKE_ORIGIN_MAP` merged with an optional YAML/JSON file.

    Args:
        path: Optional path to a YAML or JSON mapping of ``{make: demonym}``.

    Returns:
        Case-normalized dictionary mapping lowercase make names to origin text.
    """
    merged = dict(MAKE_ORIGIN_MAP)
    if path is None:
        return merged
    map_path = Path(path)
    if not map_path.exists():
        raise FileNotFoundError(f"Origin map file not found: {map_path}")
    text = map_path.read_text(encoding="utf-8")
    raw = (
        json.loads(text)
        if map_path.suffix.lower() == ".json"
        else yaml.safe_load(text)
    )
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            merged[str(k).strip().lower()] = str(v).strip()
    return merged


def _format_view_prefix(viewpoints: Sequence[str]) -> str:
    """Format legacy CompCars viewpoint prefix matching ``v3.2.0``."""
    if len(viewpoints) == 1:
        return f"The {viewpoints[0]} view image of a"
    return f"The {' and '.join(viewpoints)} view images of a"


def _clean_text(value: Any) -> str:
    """Convert optional/NaN metadata fields into clean strings."""
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN check
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


class PromptBuilder:
    """Composable multimodal prompt generator for vehicle image-text pairs."""

    def __init__(
        self,
        *,
        train_preset: str = "standard",
        eval_preset: str = "standard_partial",
        description_include: str = "",
        prompt_dropout_prob: float = 0.0,
        custom_template: str | None = None,
        origin_map: Mapping[str, str] | None = None,
        seed: int = 333,
    ) -> None:
        """Initialize the prompt builder.

        Args:
            train_preset: Preset used when ``split == "train"``.
            eval_preset: Preset used for ``"val"``, ``"test"``, and ``"oneshot"``.
            description_include: Legacy detail level (``""``, ``"make"``,
                ``"model"``, ``"full"``) honored by the ``"standard"`` preset.
            prompt_dropout_prob: Probability of dropping optional attributes
                (year, origin, tabular attributes) during ``"train"``.
            custom_template: Optional Python format string overriding presets
                during training.
            origin_map: Optional make-to-origin demonym lookup dict.
            seed: Random seed for reproducible ``"ensemble"`` / dropout draws.

        Raises:
            ValueError: If preset name or dropout probability is invalid.
        """
        if train_preset not in PROMPT_PRESETS:
            raise ValueError(
                f"Unsupported train_preset '{train_preset}'. "
                f"Expected one of {sorted(PROMPT_PRESETS)}."
            )
        if eval_preset not in PROMPT_PRESETS:
            raise ValueError(
                f"Unsupported eval_preset '{eval_preset}'. "
                f"Expected one of {sorted(PROMPT_PRESETS)}."
            )
        if not (0.0 <= prompt_dropout_prob <= 1.0):
            raise ValueError(
                f"prompt_dropout_prob must be in [0, 1], got {prompt_dropout_prob}"
            )

        self.train_preset = train_preset
        self.eval_preset = eval_preset
        self.description_include = description_include
        self.prompt_dropout_prob = float(prompt_dropout_prob)
        self.custom_template = custom_template
        self.origin_map: dict[str, str] = (
            {str(k).strip().lower(): str(v).strip() for k, v in origin_map.items()}
            if origin_map is not None
            else dict(MAKE_ORIGIN_MAP)
        )
        self._rng = random.Random(seed)

    def lookup_origin(self, make: str) -> str:
        """Return country-of-origin demonym for ``make``, or empty string."""
        return self.origin_map.get(make.strip().lower(), "")

    def _format_attributes_clause(self, meta: Mapping[str, Any]) -> str:
        """Format optional CompCars ``attributes.txt`` metadata fields."""
        parts: list[str] = []
        doors = _clean_text(meta.get("door_number"))
        seats = _clean_text(meta.get("seat_number"))
        disp = _clean_text(meta.get("displacement"))
        if doors and doors != "0":
            parts.append(f"{doors} doors")
        if seats and seats != "0":
            parts.append(f"{seats} seats")
        if disp and disp != "0":
            parts.append(f"{disp}L engine")
        return f" with {', '.join(parts)}" if parts else ""

    def build(
        self,
        metadata: Mapping[str, Any],
        viewpoints: Sequence[str],
        *,
        split: str,
    ) -> str:
        """Render a text description for a vehicle sample and split.

        Args:
            metadata: Metadata mapping containing ``make``, ``model``,
                ``released_year``, optional ``type``, and optional attributes.
            viewpoints: Ordered viewpoints represented by the image tuple.
            split: Active split (``"train"``, ``"val"``, ``"test"``, or
                ``"oneshot"``).

        Returns:
            Rendered prompt string.
        """
        make = _clean_text(metadata.get("make"))
        model = _clean_text(metadata.get("model"))
        year = _clean_text(metadata.get("released_year"))
        type_str = _clean_text(metadata.get("type"))
        origin = self.lookup_origin(make)
        view_text = " and ".join(str(v) for v in viewpoints)
        view_prefix = _format_view_prefix([str(v) for v in viewpoints])
        type_suffix = f" type {type_str}" if type_str else ""

        if split in ("val", "test", "oneshot"):
            preset = self.eval_preset
            use_dropout = False
        elif split == "train":
            if self.custom_template:
                safe = {
                    "view": view_text,
                    "make": make,
                    "model": model,
                    "year": year,
                    "type": type_str or "vehicle",
                    "origin": origin,
                    "door_number": _clean_text(metadata.get("door_number")),
                    "seat_number": _clean_text(metadata.get("seat_number")),
                    "displacement": _clean_text(metadata.get("displacement")),
                }
                return " ".join(self.custom_template.format(**safe).split())
            preset = self.train_preset
            use_dropout = self.prompt_dropout_prob > 0.0
        else:
            raise ValueError(f"Invalid split: {split}")

        if preset == "generic":
            return "A photograph of a vehicle."

        if preset == "standard_partial":
            return f"{view_prefix} {make} vehicle{type_suffix}."

        if preset == "minimal":
            return " ".join(f"{make} {model}".split())

        if preset == "standard":
            if self.description_include == "full":
                return f"{view_prefix} {make} {model} vehicle from {year}{type_suffix}."
            if self.description_include == "model":
                return f"{view_prefix} {make} {model} vehicle{type_suffix}."
            if self.description_include == "make":
                return f"{view_prefix} {make} vehicle{type_suffix}."
            return f"{view_prefix} vehicle{type_suffix}."

        # Apply optional stochastic attribute dropout during training.
        if use_dropout:
            if self._rng.random() < self.prompt_dropout_prob:
                year = ""
            if self._rng.random() < self.prompt_dropout_prob:
                origin = ""
            if self._rng.random() < self.prompt_dropout_prob:
                meta_for_attr: Mapping[str, Any] = {}
            else:
                meta_for_attr = metadata
        else:
            meta_for_attr = metadata

        origin_tok = f"{origin} " if origin else ""
        year_tok = f"from {year}" if year else ""

        if preset == "rich_origin":
            core = f"{view_prefix} {origin_tok}{make} {model} vehicle"
            tail = f" {year_tok}{type_suffix}."
            return " ".join((core + tail).split())

        if preset == "rich_attributes":
            attr_clause = self._format_attributes_clause(meta_for_attr)
            core = f"{view_prefix} {origin_tok}{make} {model} vehicle"
            tail = f" {year_tok}{type_suffix}{attr_clause}."
            return " ".join((core + tail).split())

        if preset == "natural_descriptive":
            y_tok = f"{year} " if year else ""
            t_tok = f" {type_str}" if type_str else " vehicle"
            raw = (
                f"A {view_text}-angle photograph of a "
                f"{y_tok}{origin_tok}{make} {model}{t_tok}."
            )
            return " ".join(raw.split())

        # preset == "ensemble"
        tpl = self._rng.choice(DEFAULT_ENSEMBLE_TEMPLATES)
        safe_vals = {
            "view": view_text,
            "make": make,
            "model": model,
            "year": year,
            "type": type_str or "vehicle",
            "origin": origin,
        }
        rendered = tpl.format(**safe_vals)
        return " ".join(rendered.replace("from .", ".").replace("in .", ".").split())
