from copy import deepcopy

from risk_control.config import DEFAULT_RISK_CONTROL_CONFIG, build_risk_control_config
from tradition.config import DEFAULT_TRADE_COST_CONFIG


DEFAULT_PORTFOLIO_CONFIG = {
    "top_k": 2,
    "weighting_method": "equal_weight",
    "weight_slope": 1.0,
    "softmax_beta": 2.0,
    "vol_power": 0.5,
    "vol_window": 20,
    "annual_factor": 252.0,
    "max_single_weight": 0.5,
    "max_total_weight": 1.0,
    "min_score_threshold": None,
    "rebalance_freq": 5,
    "init_cash": 10000.0,
    "min_trade_amount": 1.0,
    "rebalance_on_weight_change_only": True,
    "min_rebalance_weight_diff": 0.02,
    "cost_config": {
        **deepcopy(DEFAULT_TRADE_COST_CONFIG),
        "enabled": True,
    },
    "risk_config": deepcopy(DEFAULT_RISK_CONTROL_CONFIG),
}


def _deep_update(base, override):
    for key, value in dict(override).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def validate_portfolio_config(config):
    if not isinstance(config, dict):
        raise ValueError("portfolio_config 必须为 dict。")
    if int(config.get("top_k", 2)) <= 0:
        raise ValueError("top_k 必须为正整数。")
    if str(config.get("weighting_method", "equal_weight")) not in {
        "equal_weight",
        "inverse_volatility",
        "inv_sqrt_volatility",
        "score_weighted",
        "score_linear",
        "score_softmax",
        "score_inv_vol",
    }:
        raise ValueError(
            "weighting_method 仅支持 equal_weight、inverse_volatility、inv_sqrt_volatility、"
            "score_weighted、score_linear、score_softmax 或 score_inv_vol。"
        )
    if int(config.get("vol_window", 20)) <= 1:
        raise ValueError("vol_window 必须大于 1。")
    max_single = float(config.get("max_single_weight", 0.5))
    max_total = float(config.get("max_total_weight", 1.0))
    if max_single <= 0.0 or max_single > 1.0:
        raise ValueError("max_single_weight 必须在 (0, 1] 之间。")
    if max_total <= 0.0 or max_total > 1.0:
        raise ValueError("max_total_weight 必须在 (0, 1] 之间。")
    if int(config.get("rebalance_freq", 5)) <= 0:
        raise ValueError("rebalance_freq 必须为正整数。")
    if float(config.get("init_cash", 10000.0)) <= 0.0:
        raise ValueError("init_cash 必须大于 0。")
    min_weight_diff = float(config.get("min_rebalance_weight_diff", 0.02))
    if min_weight_diff < 0.0 or min_weight_diff > 1.0:
        raise ValueError("min_rebalance_weight_diff 必须在 [0, 1] 之间。")
    config["risk_config"] = build_risk_control_config(config.get("risk_config"))
    return config


def build_portfolio_config(config_override=None):
    config = deepcopy(DEFAULT_PORTFOLIO_CONFIG)
    if config_override is not None:
        if not isinstance(config_override, dict):
            raise ValueError("config_override 必须为 dict。")
        _deep_update(config, config_override)
    return validate_portfolio_config(config)
