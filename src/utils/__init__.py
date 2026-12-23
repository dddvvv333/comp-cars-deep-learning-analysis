"""Utility package for the CompCars project.

Exports pure I/O, array conversion, and JSON serialization helpers.
"""

from __future__ import annotations

import logging

from .io_utils import load_embedding_array, to_numpy
from .json_utils import (
    NumpyJSONEncoder,
    convert_numpy_keys,
    safe_json_dump,
    safe_json_dumps,
)

__all__ = [
    "NumpyJSONEncoder",
    "convert_numpy_keys",
    "load_embedding_array",
    "safe_json_dump",
    "safe_json_dumps",
    "to_numpy",
]

__version__ = "2.0.0"
__author__ = "Diego Vega"

logging.getLogger(__name__).addHandler(logging.NullHandler())
