"""Y-Net for precipitation downscaling.

Re-implementation of the Y-Net architecture of Liu, Ganguly & Dy (2020),
"Climate Downscaling Using YNet: A Deep Convolutional Network with Skip
Connections and Fusion", KDD '20, with the layer counts used by
Chandel et al. (2025, JGR: Atmospheres, https://doi.org/10.1029/2025JD044167)
for Indian monsoon rainfall.

Structure (shapes for the India set-up, batch ``B``)::

    x  (B, C_in, 34, 36)  scaled ERA5 predictors, channel 0 = precipitation
    |
    |  encoder: 15 blocks of [conv3x3 -> ReLU -> conv3x3 -> ReLU], 64 channels,
    |           stride 1 (resolution is kept at 34 x 36)
    |  decoder: 15 blocks of [convT3x3 -> ReLU -> conv3x3], each followed by an
    |           additive skip from the mirrored encoder block (14 skips) and ReLU
    |  conv3x3 64 -> 35, ReLU
    |  bilinear upsampling x4                    -> (B, 35, 136, 144)
    |  conv3x3 35 -> 35, ReLU
    |  concatenate: features (35) + bilinear-upsampled input precipitation (1)
    |               + elevation (1) + monthly climatology (1)   -> 38 channels
    |  conv3x3 38 -> 64, ReLU
    |  conv1x1 64 -> 1                          -> (B, 136, 144) rainfall, mm/day
    |  (negative outputs are clipped to 0 at inference, not inside the network)

The parameter names (``enc``, ``dec``, ``up_conv1``, ``up_conv2``, ``fuse1``,
``fuse2`` and the buffers ``elev``, ``clim``) match the original research
notebook, so checkpoints trained there load without conversion.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class YNet(nn.Module):
    """Y-Net with residual skip connections and high-resolution fusion.

    Parameters
    ----------
    in_channels
        Number of coarse predictor channels. Channel 0 must be scaled precipitation.
    elev
        ``(H_f, W_f)`` scaled elevation, stored as a non-trainable buffer.
    clim
        ``(n_months, H_f, W_f)`` scaled monthly rainfall climatology, stored as a
        non-trainable buffer and selected per sample with ``month``.
    num_blocks
        Number of encoder blocks and decoder blocks (``C`` = 15).
    features
        Channels in the encoder, decoder and fusion layer (``D1`` = 64).
    upsample_features
        Channels in the upsampling stage (``D2`` = 35).
    scale
        Upsampling factor between the coarse and fine grids (4 for 1 deg -> 0.25 deg).
    """

    def __init__(self, in_channels: int, elev: np.ndarray | torch.Tensor,
                 clim: np.ndarray | torch.Tensor, num_blocks: int = 15, features: int = 64,
                 upsample_features: int = 35, scale: int = 4) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_blocks = num_blocks
        self.scale = scale
        self.register_buffer("elev", torch.as_tensor(elev, dtype=torch.float32)[None, None])
        self.register_buffer("clim", torch.as_tensor(clim, dtype=torch.float32))

        d1, d2 = features, upsample_features
        self.enc = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(in_channels if i == 0 else d1, d1, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(d1, d1, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            )
            for i in range(num_blocks)
        )
        self.dec = nn.ModuleList(
            nn.Sequential(
                nn.ConvTranspose2d(d1, d1, kernel_size=3, stride=1, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(d1, d1, kernel_size=3, padding=1),
            )
            for _ in range(num_blocks)
        )
        self.up_conv1 = nn.Conv2d(d1, d2, kernel_size=3, padding=1)
        self.up_conv2 = nn.Conv2d(d2, d2, kernel_size=3, padding=1)
        # fusion input: upsampled features + upsampled precipitation + elevation + climatology
        self.fuse1 = nn.Conv2d(d2 + 3, d1, kernel_size=3, padding=1)
        self.fuse2 = nn.Conv2d(d1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, month: torch.Tensor) -> torch.Tensor:
        """Downscale a batch.

        Parameters
        ----------
        x
            ``(B, in_channels, H_c, W_c)`` scaled predictors.
        month
            ``(B,)`` integer month index (0 = June) selecting the climatology map.

        Returns
        -------
        torch.Tensor
            ``(B, H_c * scale, W_c * scale)`` rainfall in mm/day (may be slightly
            negative; clip at 0 for evaluation).
        """
        batch = x.shape[0]
        skips, h = [], x
        for block in self.enc:
            h = block(h)
            skips.append(h)
        for k, block in enumerate(self.dec):
            h = block(h)
            j = self.num_blocks - 2 - k  # mirrored encoder block; the last one is the decoder input
            if j >= 0:
                h = h + skips[j]
            h = F.relu(h)

        h = F.relu(self.up_conv1(h))
        h = F.interpolate(h, scale_factor=self.scale, mode="bilinear", align_corners=False)
        h = F.relu(self.up_conv2(h))

        tp_up = F.interpolate(x[:, 0:1], scale_factor=self.scale, mode="bilinear", align_corners=False)
        aux = torch.cat([self.elev.expand(batch, -1, -1, -1), self.clim[month].unsqueeze(1)], dim=1)
        h = torch.cat([h, tp_up, aux], dim=1)
        h = F.relu(self.fuse1(h))
        return self.fuse2(h).squeeze(1)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_ynet(model_cfg: dict, in_channels: int, elev: np.ndarray, clim: np.ndarray, scale: int) -> YNet:
    """Construct :class:`YNet` from the ``model`` section of a training config."""
    return YNet(in_channels, elev, clim,
                num_blocks=int(model_cfg.get("num_blocks", 15)),
                features=int(model_cfg.get("features", 64)),
                upsample_features=int(model_cfg.get("upsample_features", 35)),
                scale=scale)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    """Load a checkpoint dictionary (``model``, ``epoch``, ``in_vars``, ``val_mse``, ...)."""
    return torch.load(path, map_location=map_location, weights_only=False)


def model_from_checkpoint(path: str | Path, device: str | torch.device = "cpu",
                          model_cfg: dict | None = None, scale: int = 4) -> tuple[YNet, dict]:
    """Rebuild a model from a checkpoint.

    Static fields are restored from the checkpoint's own buffers, so the model
    is self-contained. Architecture sizes are inferred from the weights when
    ``model_cfg`` is not given.
    """
    ckpt = load_checkpoint(path, map_location="cpu")
    state = ckpt["model"]
    num_blocks = len({k.split(".")[1] for k in state if k.startswith("enc.")})
    in_channels = state["enc.0.0.weight"].shape[1]
    cfg = {"num_blocks": num_blocks, "features": state["enc.0.0.weight"].shape[0],
           "upsample_features": state["up_conv1.weight"].shape[0]}
    if model_cfg:
        cfg.update({k: v for k, v in model_cfg.items() if k in cfg})
    elev = state["elev"][0, 0].numpy()
    clim = state["clim"].numpy()
    model = build_ynet(cfg, in_channels, elev, clim, scale)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, ckpt
