"""Data package for the CompCars project.

Exports dataset builders, custom PyTorch datasets, and sampler wrappers.
"""

from __future__ import annotations

import logging

from .car_dataset import (
    CarDataset,
    CarDatasetError,
    MPerClassSamplerWrapper,
    create_car_dataset,
    robust_collate_fn,
)
from .dataframe_maker import (
    CompCarsDatasetError,
    DataFrameMaker,
    create_compcars_dataset,
)

__all__ = [
    "CarDataset",
    "CarDatasetError",
    "CompCarsDatasetError",
    "DataFrameMaker",
    "MPerClassSamplerWrapper",
    "create_car_dataset",
    "create_compcars_dataset",
    "robust_collate_fn",
]

__version__ = "1.0.2"
__author__ = "Diego Vega"

logging.getLogger(__name__).addHandler(logging.NullHandler())
