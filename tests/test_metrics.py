"""Point-wise metrics, seasonal indices, variability and spatial diagnostics on hand-made inputs."""

import numpy as np
import pytest

from monsoonscale.evaluation import indices as ix
from monsoonscale.evaluation import metrics as mt
from monsoonscale.evaluation import spatial as sp
from monsoonscale.evaluation import variability as var
from monsoonscale.evaluation.benchmark import benchmark_row


# ----------------------------------------------------------------------------- metrics
def test_rmse_mae_bias():
    obs = np.array([[0.0, 2.0], [2.0, 2.0]])
    pred = np.array([[1.0, 2.0], [3.0, 0.0]])
    np.testing.assert_allclose(mt.rmse_map(pred, obs), [1.0, np.sqrt(2.0)])
    np.testing.assert_allclose(mt.mae_map(pred, obs), [1.0, 1.0])
    np.testing.assert_allclose(mt.bias_map(pred, obs), [1.0, -1.0])


def test_correlations():
    rng = np.random.default_rng(1)
    obs = rng.random((50, 7))
    np.testing.assert_allclose(mt.temporal_correlation_map(2 * obs + 3, obs), 1.0)
    np.testing.assert_allclose(mt.temporal_correlation_map(-obs, obs), -1.0)
    assert np.isnan(mt.temporal_correlation_map(np.ones_like(obs), obs)).all()
    assert mt.pattern_correlation(obs[0] * 5 - 1, obs[0]) == pytest.approx(1.0)
    np.testing.assert_allclose(mt.daily_pattern_correlation(obs + 1, obs), 1.0)


def test_conditional_errors_classes():
    obs = np.array([0.5, 5.0, 50.0, 200.0])
    pred = np.array([1.5, 5.0, 40.0, 100.0])
    ce = mt.conditional_errors(pred[None], obs[None], [0, 1, 10, 100])
    np.testing.assert_allclose(ce["bias"], [1.0, 0.0, -10.0, -100.0])
    np.testing.assert_array_equal(ce["count"], [1, 1, 1, 1])


# ----------------------------------------------------------------------------- indices
@pytest.fixture
def two_seasons():
    # one cell, two 6-day "seasons"
    rain = np.array([0, 2, 3, 0, 0, 0,   5, 5, 5, 5, 0, 1], dtype=float)[:, None]
    years = np.array([1] * 6 + [2] * 6)
    return rain, years


def test_spell_indices_do_not_cross_seasons(two_seasons):
    rain, years = two_seasons
    # season 1: longest dry 3 (days 4-6), wet 2; season 2: dry 1, wet 4
    assert ix.consecutive_dry_days(rain, years)[0] == pytest.approx((3 + 1) / 2)
    assert ix.consecutive_wet_days(rain, years)[0] == pytest.approx((2 + 4) / 2)
    # crossing the boundary would give a wet spell of 4 + ... -> must not happen
    rain2 = np.array([0, 0, 0, 0, 1, 1,   1, 1, 0, 0, 0, 0], dtype=float)[:, None]
    assert ix.consecutive_wet_days(rain2, years)[0] == pytest.approx(2.0)


def test_amount_indices(two_seasons):
    rain, years = two_seasons
    assert ix.rx1day(rain, years)[0] == pytest.approx((3 + 5) / 2)
    assert ix.rx5day(rain, years)[0] == pytest.approx((5 + 20) / 2)
    assert ix.seasonal_total(rain, years)[0] == pytest.approx((5 + 21) / 2)
    assert ix.wet_day_frequency(rain, years)[0] == pytest.approx((2 / 6 + 5 / 6) / 2)
    assert ix.days_above(rain, years, 4.0)[0] == pytest.approx((0 + 4) / 2)


def test_percentile_total_and_thresholds():
    rain = np.array([[0.5, 0.0], [2.0, 0.0], [4.0, 0.0], [10.0, 0.0]])
    years = np.array([1, 1, 2, 2])
    thr = ix.percentile_thresholds(rain, 50, wet=1.0)
    assert thr[0] == pytest.approx(4.0)       # median of wet days 2, 4, 10
    assert np.isnan(thr[1])                    # no wet days
    tot = ix.percentile_total(rain, years, thr)
    np.testing.assert_allclose(tot, [10.0 / 2, 0.0])


def test_benchmark_row_perfect_prediction():
    rng = np.random.default_rng(3)
    obs = rng.gamma(0.5, 10.0, size=(40, 6)).astype("float32")
    years = np.repeat([1, 2], 20)
    active = np.zeros(40, bool)
    active[:5] = True
    row = benchmark_row(obs, obs, years, active, ~active)
    for key in ("RMSE", "MAE", "Bias_mean", "Bias_SD", "Bias_R95p", "Bias_R20", "Bias_active", "Bias_break"):
        assert row[key] == pytest.approx(0.0, abs=1e-6)


# ----------------------------------------------------------------------------- variability
def test_spells_and_active_break():
    flags = np.array([1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1], bool)
    years = np.array([1] * 6 + [2] * 5)
    np.testing.assert_array_equal(var.spells(flags, years, 3),
                                  [1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
    series = np.concatenate([np.full(10, 5.0), np.full(5, 20.0), np.full(10, 5.0), np.full(5, -10.0)])
    active, brk = var.active_break_days(series, np.ones(30, int), 1.0, 3)
    assert active[10:15].all() and not active[:10].any()
    assert brk[25:].all()


def test_seasonal_totals_and_wet_dry():
    rain = np.ones((6, 2))
    rain[3:] *= 3
    years = np.array([1, 1, 1, 2, 2, 2])
    np.testing.assert_allclose(var.seasonal_totals(rain, years), [3.0, 9.0])
    _, wet, dry = var.wet_dry_seasons(rain, years, 0.5)
    assert list(wet) == [2] and list(dry) == [1]


# ----------------------------------------------------------------------------- spatial
def test_largest_full_rectangle():
    valid = np.zeros((6, 7), bool)
    valid[1:5, 2:6] = True
    valid[0, 0] = True
    rows, cols = sp.largest_full_rectangle(valid)
    assert (rows.start, rows.stop, cols.start, cols.stop) == (1, 5, 2, 6)


def test_power_spectrum_peaks_at_imposed_wavelength():
    n, dx, wl = 64, 25.0, 400.0
    x = np.arange(n) * dx
    field = np.sin(2 * np.pi * x / wl)[None, :] * np.ones((n, 1))
    wavelength, power = sp.radial_power_spectrum(field[None], dx)
    assert wavelength[np.argmax(power)] == pytest.approx(wl, rel=0.05)


def test_haversine_one_degree_latitude():
    assert sp.haversine_km(10.0, 80.0, 11.0, 80.0) == pytest.approx(111.2, abs=0.2)
