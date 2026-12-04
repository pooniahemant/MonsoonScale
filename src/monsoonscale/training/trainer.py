"""Supervised training of Y-Net on prepared arrays.

The loop is the one used for the reference runs (Adam, learning rate 1e-4,
batch size 15, masked MSE, validation MSE on clipped predictions, best
checkpoint selected on validation MSE). Compared with the notebook it adds
optimizer state to every checkpoint, an always-written ``*_last.pt`` for
exact resumption, logging, and configurable device and seed handling.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from monsoonscale.config import config_to_serialisable
from monsoonscale.data.dataset import load_split, load_static, resolve_channels
from monsoonscale.models.ynet import build_ynet, count_parameters
from monsoonscale.training.losses import masked_mse
from monsoonscale.utils.device import select_device
from monsoonscale.utils.io import load_json, save_json
from monsoonscale.utils.logging import get_logger
from monsoonscale.utils.reproducibility import set_seed

log = get_logger(__name__)


@dataclass
class TrainResult:
    run_name: str
    best_epoch: int
    best_val_rmse: float
    history: list[dict]
    checkpoint: Path


def _run_epoch(model, loader, mask, device, optimizer=None, clip=True) -> float:
    """One pass over ``loader``; trains if ``optimizer`` is given. Returns mean MSE per day."""
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, y, month in loader:
            x, y, month = x.to(device), y.to(device), month.to(device)
            pred = model(x, month)
            if not training and clip:
                pred = pred.clamp(min=0)
            loss = masked_mse(pred, y, mask)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(x)
            n += len(x)
    return total / n


def train(cfg: dict) -> TrainResult:
    """Train the model described by a training configuration.

    Writes ``<run_name>_best.pt``, ``<run_name>_last.pt``,
    ``<run_name>_history.json`` and ``<run_name>_config.json`` to
    ``paths.checkpoint_dir``.
    """
    tcfg = cfg["training"]
    run = cfg["run_name"]
    generator = set_seed(int(cfg["runtime"]["seed"]), deterministic=bool(tcfg.get("deterministic", False)))
    device = select_device(cfg["runtime"].get("device", "auto"))
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    prepared = Path(cfg["paths"]["prepared_dir"])

    variables = cfg["data"]["variables"]
    channels = resolve_channels(cfg["in_vars"], variables)
    static = load_static(prepared)
    train_split = load_split(prepared, "train", channels)
    val_split = load_split(prepared, "val", channels)   # the test split is never loaded here
    mask = torch.from_numpy(static.mask).to(device)
    log.info("run %s | device %s | inputs %s | train %d days | val %d days | land cells %d",
             run, device, [variables[c] for c in channels], len(train_split), len(val_split), int(static.mask.sum()))

    pin = device.type == "cuda"
    bs = int(tcfg["batch_size"])
    train_dl = DataLoader(train_split.to_tensor_dataset(), batch_size=bs, shuffle=True, generator=generator,
                          num_workers=int(tcfg.get("num_workers", 0)), pin_memory=pin)
    val_dl = DataLoader(val_split.to_tensor_dataset(), batch_size=bs, shuffle=False, pin_memory=pin)

    model = build_ynet(cfg["model"], len(channels), static.elev_norm, static.clim_norm,
                       int(cfg["data"]["scale_factor"])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(tcfg["learning_rate"]))
    log.info("Y-Net with %s trainable parameters", f"{count_parameters(model):,}")

    history: list[dict] = []
    best_val, best_epoch, start_epoch = float("inf"), 0, 1
    last_path, best_path = ckpt_dir / f"{run}_last.pt", ckpt_dir / f"{run}_best.pt"
    hist_path = ckpt_dir / f"{run}_history.json"
    if tcfg.get("resume") and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        history = load_json(hist_path) if hist_path.exists() else []
        start_epoch = int(state["epoch"]) + 1
        if history:
            best = min(history, key=lambda e: e["val_mse"])
            best_val, best_epoch = best["val_mse"], best["epoch"]
        log.info("resumed from %s at epoch %d", last_path.name, start_epoch)

    save_json(config_to_serialisable(cfg), ckpt_dir / f"{run}_config.json")
    for epoch in range(start_epoch, int(tcfg["epochs"]) + 1):
        t0 = time.time()
        tr = _run_epoch(model, train_dl, mask, device, optimizer)
        va = _run_epoch(model, val_dl, mask, device, clip=bool(tcfg.get("clip_predictions_for_validation", True)))
        history.append({"epoch": epoch, "train_mse": tr, "val_mse": va})
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                 "in_vars": channels, "in_var_names": [variables[c] for c in channels], "val_mse": va,
                 "model_cfg": dict(cfg["model"])}
        torch.save(state, last_path)
        improved = va < best_val
        if improved:
            best_val, best_epoch = va, epoch
            torch.save(state, best_path)
        save_json(history, hist_path)
        log.info("epoch %3d | train RMSE %6.2f | val RMSE %6.2f mm/day | %5.1fs%s",
                 epoch, np.sqrt(tr), np.sqrt(va), time.time() - t0, "  <- best" if improved else "")

    return TrainResult(run, best_epoch, float(np.sqrt(best_val)), history, best_path)
