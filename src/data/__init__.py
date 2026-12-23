"""Data package for the CompCars project.

Exports dataset builders, custom PyTorch datasets, sampler wrappers, and image
transformation utilities.
"""

from __future__ import annotations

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
from .transforms import TransformConfig, create_standard_transform

__all__ = [
    "CarDataset",
    "CarDatasetError",
    "CompCarsDatasetError",
    "DataFrameMaker",
    "MPerClassSamplerWrapper",
    "TransformConfig",
    "create_car_dataset",
    "create_compcars_dataset",
    "create_standard_transform",
    "robust_collate_fn",
]

__version__ = "2.2.1"
__author__ = "Diego Vega"
