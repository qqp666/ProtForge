"""PyTorch training, assay dataset encoding, and uncertainty calibration utilities."""

from protforge.training.calibration import compute_calibration_metrics
from protforge.training.dataset import (
    ProteinAssaySample,
    build_protein_assay_sample,
    encode_variants,
)
from protforge.training.trainer import GeoEpiTrainer, TrainConfig

__all__ = [
    "GeoEpiTrainer",
    "ProteinAssaySample",
    "TrainConfig",
    "build_protein_assay_sample",
    "compute_calibration_metrics",
    "encode_variants",
]
