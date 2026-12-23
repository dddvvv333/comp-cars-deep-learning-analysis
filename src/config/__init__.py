"""Configuration package for the CompCars project.

Exports transform configuration classes and factory functions.
"""

from __future__ import annotations

import logging

from .transform_config import TransformConfig, create_standard_transform

__all__ = [
    "TransformConfig",
    "create_standard_transform",
]

__version__ = "1.0.1"
__author__ = "Diego Vega"

logging.getLogger(__name__).addHandler(logging.NullHandler())
