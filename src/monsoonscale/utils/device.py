"""Compute-device selection."""

from __future__ import annotations

import torch


def select_device(preference: str = "auto") -> torch.device:
    """Return the device to run on.

    ``"auto"`` picks CUDA, then Apple MPS, then CPU. ``"cpu"``, ``"cuda"``,
    ``"cuda:1"`` or ``"mps"`` force a device; asking for an unavailable
    accelerator raises instead of silently falling back.
    """
    preference = (preference or "auto").lower()
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(preference)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; use --device cpu")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available; use --device cpu")
    return device
