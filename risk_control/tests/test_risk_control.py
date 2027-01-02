import numpy as np
import pandas as pd
import pytest

from risk_control import DrawdownBreaker, apply_volatility_targeting, build_risk_control_config


def test_build_risk_control_config_validation():
    cfg = build_risk_control_config({"enabled": True, "drawdown_control": {"max_drawdown_threshold": -0.15}})
    assert cfg["enabled"] is True
    assert cfg["drawdown_control"]["max_drawdown_threshold"] == -0.15
    with pytest.raises(ValueError):
        build_risk_control_config({"drawdown_control": {"max_drawdown_threshold": 0.1}})


def test_apply_volatility_targeting_scales_down_in_high_vol():
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    prices = pd.Series([1.0, 1.05, 0.95, 1.06, 0.94, 1.07, 0.93, 1.08, 0.92, 1.09], index=dates)
    target_pos = pd.Series([1.0] * 10, index=dates)
    scaled_pos, scale_series = apply_volatility_targeting(
        price_series=prices,
        target_position_series=target_pos,
        vol_config={"enabled": True, "target_annual_vol": 0.15, "window": 3, "annual_factor": 252.0, "min_scale": 0.0, "max_scale": 1.0},
    )
    assert np.isclose(scale_series.iloc[0], 1.0)
    assert np.isclose(scale_series.iloc[3], 1.0)
    assert scale_series.iloc[4] < 1.0
    assert scaled_pos.iloc[4] < 1.0


def test_drawdown_breaker_triggers_cools_down_and_recovers():
    breaker = DrawdownBreaker(
        {
            "enabled": True,
            "max_drawdown_threshold": -0.10,
            "recovery_drawdown_threshold": -0.05,
            "cooldown_days": 2,
            "breaker_position_cap": 0.2,
        }
    )
    assert breaker.update(100.0) is False
    assert np.isclose(breaker.apply_position_cap(0.8), 0.8)

    assert breaker.update(89.0) is True
    assert np.isclose(breaker.apply_position_cap(0.8), 0.2)

    assert breaker.update(96.0) is True
    assert np.isclose(breaker.apply_position_cap(0.8), 0.2)

    assert breaker.update(96.0) is False
    assert np.isclose(breaker.apply_position_cap(0.8), 0.8)

    summary = breaker.get_summary()
    assert summary["trigger_count"] == 1
    assert summary["breaker_active_days"] == 2
