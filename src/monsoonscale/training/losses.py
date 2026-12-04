"""Loss functions."""

from __future__ import annotations

import torch


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over valid (land) cells only.

    Parameters
    ----------
    pred, target
        ``(B, H, W)`` rainfall in mm/day.
    mask
        ``(H, W)`` boolean, True for IMD land cells.

    Returns
    -------
    torch.Tensor
        Scalar MSE in mm^2 day^-2, averaged over the batch and the land cells.
    """
    return ((pred - target) ** 2)[:, mask].mean()
