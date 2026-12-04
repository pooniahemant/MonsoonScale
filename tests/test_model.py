"""Y-Net: shapes, parameter count and numerical equivalence with the original notebook code."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from monsoonscale.models.ynet import YNet, count_parameters, model_from_checkpoint

LEGACY = Path(__file__).with_name("_legacy_ynet.py")


def _legacy_class():
    spec = importlib.util.spec_from_file_location("legacy_ynet", LEGACY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.YNet


@pytest.fixture
def static_fields():
    rng = np.random.default_rng(0)
    return rng.random((136, 144)).astype("float32"), rng.random((4, 136, 144)).astype("float32")


@pytest.mark.parametrize("cin", [1, 9])
def test_forward_shape(static_fields, cin):
    elev, clim = static_fields
    model = YNet(cin, elev, clim, num_blocks=2, features=8, upsample_features=5).eval()
    out = model(torch.randn(3, cin, 34, 36), torch.tensor([0, 1, 3]))
    assert out.shape == (3, 136, 144)
    assert torch.isfinite(out).all()


def test_parameter_count_matches_reference_configuration(static_fields):
    # 9-channel model with C=15, D1=64, D2=35, as reported by the original checkpoint
    model = YNet(9, *static_fields)
    assert count_parameters(model) == 2_237_272


def test_state_dict_compatible_and_numerically_identical_to_legacy(static_fields):
    elev, clim = static_fields
    legacy = _legacy_class()(9, elev, clim).eval()
    new = YNet(9, elev, clim).eval()
    assert list(legacy.state_dict()) == list(new.state_dict())
    new.load_state_dict(legacy.state_dict())
    x = torch.randn(4, 9, 34, 36)
    month = torch.tensor([0, 1, 2, 3])
    with torch.no_grad():
        torch.testing.assert_close(new(x, month), legacy(x, month), rtol=0, atol=0)


def test_month_selects_climatology_map(static_fields):
    elev, clim = static_fields
    model = YNet(1, elev, clim, num_blocks=1, features=4, upsample_features=3).eval()
    x = torch.zeros(1, 1, 34, 36)
    with torch.no_grad():
        a, b = model(x, torch.tensor([0])), model(x, torch.tensor([2]))
    assert not torch.allclose(a, b)


def test_gradients_reach_first_layer(static_fields):
    model = YNet(2, *static_fields, num_blocks=2, features=8, upsample_features=4)
    model(torch.randn(2, 2, 34, 36), torch.tensor([0, 1])).mean().backward()
    assert model.enc[0][0].weight.grad.abs().sum() > 0


def test_checkpoint_roundtrip(tmp_path, static_fields):
    elev, clim = static_fields
    model = YNet(3, elev, clim, num_blocks=2, features=8, upsample_features=4).eval()
    torch.save({"model": model.state_dict(), "epoch": 5, "in_vars": [0, 1, 2], "val_mse": 1.0}, tmp_path / "m.pt")
    rebuilt, ckpt = model_from_checkpoint(tmp_path / "m.pt")
    assert ckpt["epoch"] == 5 and rebuilt.num_blocks == 2 and rebuilt.in_channels == 3
    x, m = torch.randn(2, 3, 34, 36), torch.tensor([1, 2])
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(x, m), model(x, m))
