"""Batched inference and interpolation baselines."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from monsoonscale.data.preprocess import inverse_tp_transform


@torch.no_grad()
def predict(model: torch.nn.Module, X: np.ndarray, months: np.ndarray, batch_size: int = 15,
            device: str | torch.device = "cpu", clip: bool = True) -> np.ndarray:
    """Run ``model`` over scaled predictors in temporal order.

    Returns
    -------
    numpy.ndarray
        ``(T, H_f, W_f)`` float32 rainfall in mm/day, clipped at 0 when ``clip``.
    """
    model.eval()
    out = []
    for start in range(0, len(months), batch_size):
        x = torch.from_numpy(np.ascontiguousarray(X[start:start + batch_size])).to(device)
        m = torch.from_numpy(np.ascontiguousarray(months[start:start + batch_size])).to(device)
        pred = model(x, m)
        if clip:
            pred = pred.clamp(min=0)
        out.append(pred.cpu().numpy())
    return np.concatenate(out).astype("float32")


def interpolate_coarse_precip(tp_scaled: np.ndarray, scale: int = 4, method: str = "bilinear",
                              tp_divisor: float = 5.0, chunk: int = 512) -> np.ndarray:
    """Interpolation baseline: undo the tp scaling and resample 1 deg -> 0.25 deg.

    ``tp_scaled`` is channel 0 of the prepared predictors, ``(T, H_c, W_c)``.
    ``method`` is ``"bilinear"``, ``"bicubic"`` or ``"nearest"`` (PyTorch
    ``interpolate`` with ``align_corners=False``, the same operator Y-Net
    uses internally). Results are clipped at 0 mm/day.
    """
    kwargs = {} if method == "nearest" else {"align_corners": False}
    out = []
    for start in range(0, len(tp_scaled), chunk):
        mm = inverse_tp_transform(np.asarray(tp_scaled[start:start + chunk]), tp_divisor)
        t = torch.from_numpy(np.ascontiguousarray(mm))[:, None]
        up = F.interpolate(t, scale_factor=scale, mode=method, **kwargs)[:, 0].clamp(min=0)
        out.append(up.numpy())
    return np.concatenate(out).astype("float32")
