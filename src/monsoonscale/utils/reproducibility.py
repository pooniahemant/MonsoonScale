"""Random-seed management."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> torch.Generator:
    """Seed Python, NumPy and PyTorch, and return a seeded generator for data shuffling.

    Parameters
    ----------
    seed
        Seed value (the reference runs used 42).
    deterministic
        If True, request deterministic cuDNN/CUDA kernels. This makes GPU
        training repeatable at some cost in speed. Without it, GPU runs with
        the same seed agree only to within floating-point non-determinism.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds legacy global-state NumPy calls in third-party code
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    return torch.Generator().manual_seed(seed)
