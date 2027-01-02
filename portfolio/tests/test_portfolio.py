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
    assert np.isclose(iv_weights.iloc[5].sum(), 1.0)


def test_build_target_weight_df_cap_renormalization_and_new_weighting_methods():
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    price_df = pd.DataFrame(
        {
            "BOND": [1.0, 1.001, 1.002, 1.003, 1.004, 1.005, 1.006, 1.007, 1.008, 1.009],
            "EQ1": [1.0, 1.08, 0.94, 1.09, 0.93, 1.10, 0.92, 1.11, 0.91, 1.12],
            "EQ2": [1.0, 1.15, 0.85, 1.16, 0.84, 1.18, 0.82, 1.19, 0.81, 1.20],
        },
        index=dates,
    )
    score_df = pd.DataFrame(
        {
            "BOND": [0.6] * 10,
            "EQ1": [0.3] * 10,
            "EQ2": [0.1] * 10,
        },
        index=dates,
    )
    iv_w = build_target_weight_df(
        score_df=score_df,
        price_df=price_df,
        portfolio_config={"top_k": 3, "weighting_method": "inverse_volatility", "vol_window": 3, "max_single_weight": 0.5, "rebalance_freq": 5},
    )
    assert np.isclose(iv_w.iloc[5]["BOND"], 0.5)
    assert np.isclose(iv_w.iloc[5].sum(), 1.0)
    assert iv_w.iloc[5]["EQ1"] > iv_w.iloc[5]["EQ2"]

    sqrt_w = build_target_weight_df(
        score_df=score_df,
        price_df=price_df,
        portfolio_config={"top_k": 3, "weighting_method": "inv_sqrt_volatility", "vol_window": 3, "max_single_weight": 0.8, "rebalance_freq": 5},
    )
    assert np.isclose(sqrt_w.iloc[5].sum(), 1.0)
    assert sqrt_w.iloc[5]["BOND"] > sqrt_w.iloc[5]["EQ1"] > sqrt_w.iloc[5]["EQ2"]

    score_w = build_target_weight_df(
        score_df=score_df,
        price_df=price_df,
        portfolio_config={"top_k": 3, "weighting_method": "score_weighted", "max_single_weight": 0.5, "rebalance_freq": 5},
    )
    assert np.isclose(score_w.iloc[0]["BOND"], 0.5)
    assert np.isclose(score_w.iloc[0]["EQ1"], 0.375)
    assert np.isclose(score_w.iloc[0]["EQ2"], 0.125)
    assert np.isclose(score_w.iloc[0].sum(), 1.0)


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


def test_execute_portfolio_backtest_volatility_targeting():
    dates = pd.date_range("2024-01-01", periods=15, freq="D")
    prices = [1.0, 1.05, 0.95, 1.06, 0.94, 1.07, 0.93, 1.08, 0.92, 1.09, 0.91, 1.10, 0.90, 1.11, 0.89]
    price_df = pd.DataFrame({"A": prices}, index=dates)
    target_weight_df = pd.DataFrame({"A": [1.0] * len(dates)}, index=dates)
    res = execute_portfolio_backtest(
        price_df=price_df,
        target_weight_df=target_weight_df,
        portfolio_config={
            "init_cash": 10000.0,
            "cost_config": {"enabled": False, "execution_delay_days": 0},
            "risk_config": {
                "enabled": True,
                "volatility_targeting": {
                    "enabled": True,
                    "target_annual_vol": 0.10,
                    "window": 4,
                    "min_scale": 0.1,
                    "max_scale": 1.0,
                },
                "drawdown_control": {"enabled": False},
            },
        },
    )
    assert res["risk_summary"]["vol_target_active_days"] > 0
    assert res["risk_summary"]["vol_target_min_scale"] < 0.5
    assert res["actual_weight_df"].iloc[-1]["A"] < 0.5


def test_build_target_weight_df_four_orthogonal_weighting_schemes():
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    price_df = pd.DataFrame(
        {
            "A": [1.0, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08, 1.09],
            "B": [1.0, 1.05, 0.96, 1.06, 0.95, 1.07, 0.94, 1.08, 0.93, 1.09],
            "C": [1.0, 1.10, 0.90, 1.12, 0.88, 1.14, 0.86, 1.16, 0.84, 1.18],
            "D": [1.0, 1.02, 1.01, 1.03, 1.02, 1.04, 1.03, 1.05, 1.04, 1.06],
        },
        index=dates,
    )
    score_df = pd.DataFrame(
        {
            "A": [0.9] * 10,
            "B": [0.7] * 10,
            "C": [0.5] * 10,
            "D": [0.2] * 10,
        },
        index=dates,
    )
    lin_zero = build_target_weight_df(
        score_df=score_df,
        price_df=price_df,
        portfolio_config={"top_k": 4, "weighting_method": "score_linear", "weight_slope": 0.0, "max_single_weight": 0.5, "rebalance_freq": 5},
    )
    for col in ["A", "B", "C", "D"]:
        assert np.isclose(lin_zero.iloc[0][col], 0.25)

    lin_pos = build_target_weight_df(
        score_df=score_df,
        price_df=price_df,
        portfolio_config={"top_k": 4, "weighting_method": "score_linear", "weight_slope": 1.0, "max_single_weight": 0.6, "rebalance_freq": 5},
    )
    assert lin_pos.iloc[0]["A"] > lin_pos.iloc[0]["B"] > lin_pos.iloc[0]["C"] >= lin_pos.iloc[0]["D"]
    assert np.isclose(lin_pos.iloc[0].sum(), 1.0)

    sm_w = build_target_weight_df(
        score_df=score_df,
        price_df=price_df,
        portfolio_config={"top_k": 4, "weighting_method": "score_softmax", "softmax_beta": 2.0, "max_single_weight": 0.8, "rebalance_freq": 5},
    )
    assert sm_w.iloc[0]["A"] > sm_w.iloc[0]["B"] > sm_w.iloc[0]["C"] > sm_w.iloc[0]["D"]
    assert np.isclose(sm_w.iloc[0].sum(), 1.0)

    siv_w = build_target_weight_df(
        score_df=score_df,
        price_df=price_df,
        portfolio_config={"top_k": 4, "weighting_method": "score_inv_vol", "vol_window": 3, "vol_power": 0.5, "max_single_weight": 0.8, "rebalance_freq": 5},
    )
    assert siv_w.iloc[5]["A"] > siv_w.iloc[5]["C"]
    assert np.isclose(siv_w.iloc[5].sum(), 1.0)
