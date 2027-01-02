import numpy as np
import pandas as pd

from factor_mining import ast_engine
from factor_mining.config import build_mining_config
from factor_mining.evaluator import (
    STAGE_L1_FAILED,
    STAGE_L2_PASSED,
    apply_multiple_testing,
    build_evaluator,
    select_orthogonal,
)
from factor_mining.types import FIELD_TYPE_PRICE, FIELD_TYPE_RATIO, FactorPanel


def _make_ts_panel(seed=10, t_size=500):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=t_size, freq="B").to_numpy(dtype="datetime64[ns]")
    signal = np.zeros(t_size)
    for t in range(1, t_size):
        signal[t] = 0.85 * signal[t - 1] + rng.normal(0.0, 1.0)
    ret = 0.012 * np.roll(signal, 2) + rng.normal(0.0, 0.008, size=t_size)
    ret[:2] = 0.0
    close = np.exp(np.cumsum(ret)) * 100.0
    noise = rng.normal(0.0, 1.0, size=t_size)
    return FactorPanel(
        dates=dates,
        codes=["007301"],
        fields={"close": close[:, None], "signal": signal[:, None], "noise": noise[:, None]},
        field_types={"close": FIELD_TYPE_PRICE, "signal": FIELD_TYPE_RATIO, "noise": FIELD_TYPE_RATIO},
        target_field="close",
    )


def _make_cs_panel(seed=20, t_size=400, n_assets=8):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=t_size, freq="B").to_numpy(dtype="datetime64[ns]")
    signal = np.zeros((t_size, n_assets))
    for t in range(1, t_size):
        signal[t] = 0.85 * signal[t - 1] + rng.normal(0.0, 1.0, size=n_assets)
    ret = 0.005 * np.roll(signal, 1, axis=0) + rng.normal(0.0, 0.01, size=(t_size, n_assets))
    ret[0] = 0.0
    close = np.exp(np.cumsum(ret, axis=0)) * 100.0
    noise = rng.normal(0.0, 1.0, size=(t_size, n_assets))
    return FactorPanel(
        dates=dates,
        codes=[f"F{i:03d}" for i in range(n_assets)],
        fields={"close": close, "signal": signal, "noise": noise},
        field_types={"close": FIELD_TYPE_PRICE, "signal": FIELD_TYPE_RATIO, "noise": FIELD_TYPE_RATIO},
        target_field="close",
    )


def test_time_series_evaluator_funnel_and_orthogonality():
    panel = _make_ts_panel()
    config = build_mining_config(
        {
            "mode": "time_series",
            "label": {"forward_window": 5, "execution_lag": 1},
            "split": {"min_segment_size": 30, "n_folds": 3},
            "evaluator": {"l1_min_abs_ic": 0.05, "l2_min_valid_ic": 0.05, "max_abs_corr": 0.7},
        }
    )
    evaluator = build_evaluator(panel, config)

    good_node = ast_engine.op("ts_mean", ast_engine.field("signal"), window=5)
    good_rec = evaluator.evaluate(good_node)
    assert good_rec["stage"] == STAGE_L2_PASSED
    assert np.isfinite(good_rec["metrics"]["ic_oos_decay_ratio"])
    assert set(good_rec["metrics"]["ic_decay"].keys()) == {"1", "5", "10", "20"}
    assert np.isfinite(good_rec["metrics"]["ic_decay_retention"])
    seg_res = evaluator.evaluate_segment(good_node, good_rec["direction"], (int(evaluator.split["test_start"]), panel.T), use_full=True)
    assert set(seg_res["ic_decay"].keys()) == {"1", "5", "10", "20"}

    noise_node = ast_engine.op("ts_mean", ast_engine.field("noise"), window=5)
    noise_rec = evaluator.evaluate(noise_node)
    assert noise_rec["stage"] != STAGE_L2_PASSED

    dup_node = ast_engine.op("ts_decay_linear", ast_engine.field("signal"), window=5)
    dup_rec = evaluator.evaluate(dup_node)
    selected = select_orthogonal([good_rec, dup_rec], max_abs_corr=0.7, min_obs=30)
    assert len(selected) == 1

    apply_multiple_testing(selected, evaluator.trial_count, alpha=0.05, method="bh")
    assert selected[0]["status"] == "validated"

    evaluator.add_reference("ref_good", good_rec["values"])
    redundant_node = ast_engine.op("ts_mean", ast_engine.field("signal"), window=10)
    redundant_rec = evaluator.evaluate(redundant_node)
    assert redundant_rec["stage"] == STAGE_L1_FAILED


def test_cross_sectional_evaluator_funnel():
    panel = _make_cs_panel()
    config = build_mining_config(
        {
            "mode": "cross_sectional",
            "label": {"forward_window": 5, "execution_lag": 1},
            "split": {"min_segment_size": 30, "n_folds": 3},
            "evaluator": {"min_assets": 4, "n_groups": 4, "l1_min_abs_ic": 0.05, "l2_min_valid_ic": 0.05},
        }
    )
    evaluator = build_evaluator(panel, config)
    good_node = ast_engine.op("cs_rank", ast_engine.op("ts_mean", ast_engine.field("signal"), window=5))
    good_rec = evaluator.evaluate(good_node)
    assert good_rec["stage"] == STAGE_L2_PASSED
    assert good_rec["metrics"]["long_short"] > 0.0
    assert good_rec["metrics"]["monotonicity"] > 0.0
    assert set(good_rec["metrics"]["ic_decay"].keys()) == {"1", "5", "10", "20"}
    assert np.isfinite(good_rec["metrics"]["turnover"])
    assert np.isfinite(good_rec["metrics"]["net_sharpe"])


def test_fee_toggle_and_turnover_filter():
    panel = _make_ts_panel()
    base_override = {
        "mode": "time_series",
        "label": {"forward_window": 5, "execution_lag": 1},
        "split": {"min_segment_size": 30, "n_folds": 3},
        "evaluator": {"l1_min_abs_ic": 0.05, "l2_min_valid_ic": 0.05, "fee_rate": 0.005, "enable_fee": True},
    }
    eval_fee_on = build_evaluator(panel, build_mining_config(base_override))
    node = ast_engine.op("ts_mean", ast_engine.field("signal"), window=5)
    rec_on = eval_fee_on.evaluate(node)
    assert rec_on["stage"] == STAGE_L2_PASSED
    assert rec_on["metrics"]["effective_fee_rate"] == 0.005
    assert rec_on["metrics"]["net_return"] <= rec_on["metrics"]["gross_return"]

    no_fee_override = {**base_override, "evaluator": {**base_override["evaluator"], "enable_fee": False}}
    eval_fee_off = build_evaluator(panel, build_mining_config(no_fee_override))
    rec_off = eval_fee_off.evaluate(node)
    assert rec_off["metrics"]["effective_fee_rate"] == 0.0
    assert np.isclose(rec_off["metrics"]["net_return"], rec_off["metrics"]["gross_return"])

    strict_override = {**base_override, "evaluator": {**base_override["evaluator"], "l2_max_turnover": 1e-6}}
    eval_strict = build_evaluator(panel, build_mining_config(strict_override))
    rec_strict = eval_strict.evaluate(node)
    assert rec_strict["stage"] != STAGE_L2_PASSED
    assert any(reason.startswith("turnover=") for reason in rec_strict["reasons"])
