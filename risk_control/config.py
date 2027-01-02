from copy import deepcopy


DEFAULT_RISK_CONTROL_CONFIG = {
    "enabled": False,
    "volatility_targeting": {
        "enabled": True,
        "target_annual_vol": 0.15,
        "window": 20,
        "annual_factor": 252.0,
        "min_scale": 0.0,
        "max_scale": 1.0,
    },
    "drawdown_control": {
        "enabled": True,
        "max_drawdown_threshold": -0.10,
        "recovery_drawdown_threshold": -0.05,
        "cooldown_days": 5,
        "breaker_position_cap": 0.0,
    },
}


def _deep_update(base, override):
    for key, value in dict(override).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def validate_risk_control_config(config):
    if not isinstance(config, dict):
        raise ValueError("risk_control_config 必须为 dict。")
    vol_cfg = dict(config.get("volatility_targeting", {}))
    if int(vol_cfg.get("window", 20)) <= 1:
        raise ValueError("volatility_targeting.window 必须大于 1。")
    if float(vol_cfg.get("target_annual_vol", 0.15)) <= 0.0:
        raise ValueError("volatility_targeting.target_annual_vol 必须大于 0。")
    min_scale = float(vol_cfg.get("min_scale", 0.0))
    max_scale = float(vol_cfg.get("max_scale", 1.0))
    if min_scale < 0.0 or max_scale < min_scale:
        raise ValueError("volatility_targeting.min_scale/max_scale 配置非法。")

    dd_cfg = dict(config.get("drawdown_control", {}))
    max_dd = float(dd_cfg.get("max_drawdown_threshold", -0.10))
    rec_dd = float(dd_cfg.get("recovery_drawdown_threshold", -0.05))
    if max_dd >= 0.0:
        raise ValueError("drawdown_control.max_drawdown_threshold 必须为负数。")
    if rec_dd < max_dd or rec_dd > 0.0:
        raise ValueError("drawdown_control.recovery_drawdown_threshold 必须在 [max_drawdown_threshold, 0] 之间。")
    if int(dd_cfg.get("cooldown_days", 5)) < 0:
        raise ValueError("drawdown_control.cooldown_days 不能为负数。")
    cap = float(dd_cfg.get("breaker_position_cap", 0.0))
    if cap < 0.0 or cap > 1.0:
        raise ValueError("drawdown_control.breaker_position_cap 必须在 [0, 1] 之间。")
    return config


def build_risk_control_config(config_override=None):
    config = deepcopy(DEFAULT_RISK_CONTROL_CONFIG)
    if config_override is not None:
        if not isinstance(config_override, dict):
            raise ValueError("config_override 必须为 dict。")
        _deep_update(config, config_override)
    return validate_risk_control_config(config)
