"""Verification metrics, climate indices, variability and spatial-structure diagnostics."""

from monsoonscale.evaluation import benchmark, indices, metrics, spatial, variability
from monsoonscale.evaluation.inference import interpolate_coarse_precip, predict

__all__ = ["benchmark", "indices", "interpolate_coarse_precip", "metrics", "predict", "spatial", "variability"]
