import numpy as np
import pandas as pd

from portfolio import build_target_weight_df, execute_portfolio_backtest


def test_build_target_weight_df_equal_and_inverse_vol():
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    price_df = pd.DataFrame(
        {
            "000001": [1.0, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08, 1.09],
            "000002": [1.0, 1.10, 0.90, 1.12, 0.88, 1.15, 0.85, 1.16, 0.84, 1.18],
            "000003": [1.0] * 10,
        },
        index=dates,
    )
    score_df = pd.DataFrame(
        {
            "000001": [0.9] * 10,
            "000002": [0.8] * 10,
            "000003": [0.1] * 10,
        },
        index=dates,
    )
    eq_weights = build_target_weight_df(
        score_df=score_df,
        price_df=price_df,
        portfolio_config={"top_k": 2, "weighting_method": "equal_weight", "max_single_weight": 0.5, "rebalance_freq": 5},
    )
    assert np.isclose(eq_weights.iloc[0]["000001"], 0.5)
    assert np.isclose(eq_weights.iloc[0]["000002"], 0.5)
    assert np.isclose(eq_weights.iloc[0]["000003"], 0.0)

    iv_weights = build_target_weight_df(
        score_df=score_df,
        price_df=price_df,
        portfolio_config={"top_k": 2, "weighting_method": "inverse_volatility", "vol_window": 3, "max_single_weight": 0.8, "rebalance_freq": 5},
    )
    assert iv_weights.iloc[5]["000001"] > iv_weights.iloc[5]["000002"]


def test_execute_portfolio_backtest_rotation_sell_first_and_penalty_fee():
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    price_df = pd.DataFrame({"A": [1.0] * 6, "B": [1.0] * 6}, index=dates)
    target_weight_df = pd.DataFrame(
        {
            "A": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            "B": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        },
        index=dates,
    )
    res = execute_portfolio_backtest(
        price_df=price_df,
        target_weight_df=target_weight_df,
        portfolio_config={
            "init_cash": 10000.0,
            "cost_config": {
                "enabled": True,
                "purchase_fee": 0.001,
                "redemption_fee_tiers": [
                    {"max_holding_days": 7, "fee_rate": 0.015},
                    {"max_holding_days": None, "fee_rate": 0.0},
                ],
                "penalty_holding_days": 7,
                "execution_delay_days": 0,
            },
        },
    )
    assert res["cost_summary"]["total_penalty_redemption_fee"] > 0.0
    assert res["actual_weight_df"].iloc[-1]["B"] > 0.99
    assert np.isclose(res["actual_weight_df"].iloc[-1]["A"], 0.0)
    assert res["trade_count"] == 3


def test_execute_portfolio_backtest_drawdown_breaker():
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    price_df = pd.DataFrame({"A": [1.0, 1.0, 0.85, 0.70, 0.60, 0.60]}, index=dates)
    target_weight_df = pd.DataFrame({"A": [1.0] * 6}, index=dates)
    res = execute_portfolio_backtest(
        price_df=price_df,
        target_weight_df=target_weight_df,
        portfolio_config={
            "init_cash": 10000.0,
            "cost_config": {"enabled": False, "execution_delay_days": 0},
            "risk_config": {
                "enabled": True,
                "drawdown_control": {
                    "enabled": True,
                    "max_drawdown_threshold": -0.10,
                    "recovery_drawdown_threshold": -0.05,
                    "cooldown_days": 5,
                    "breaker_position_cap": 0.0,
                },
            },
        },
    )
    assert res["risk_summary"]["trigger_count"] == 1
    assert np.isclose(res["equity_curve"].iloc[-1], 8500.0)
