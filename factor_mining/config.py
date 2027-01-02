from copy import deepcopy
from pathlib import Path

from factor_mining.types import MODE_LIST


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "factor_mining"

POST_PROCESS_METHOD_LIST = ["none", "rolling_zscore", "expanding_zscore", "cs_rank"]

DEFAULT_MINING_CONFIG = {
    "mode": "time_series",
    "label": {
        "forward_window": 5,
        "execution_lag": 1,
    },
    "data": {
        "ffill_limit": 5,
    },
    "split": {
        "test_ratio": 0.2,
        "valid_fraction": 0.4,
        "n_folds": 4,
        "wf_mode": "expanding",
        "train_window": 500,
        "min_segment_size": 60,
    },
    "ast": {
        "max_depth": 4,
        "max_nodes": 9,
        "windows": [1, 5, 10, 20, 40, 60, 120],
        "final_allowed_type_list": ["ratio", "return", "other"],
    },
    "post_process": {
        "method": "none",
        "window": 60,
    },
    "evaluator": {
        "min_obs": 30,
        "min_assets": 3,
        "min_coverage": 0.8,
        "min_unique": 5,
        "l1_min_abs_ic": 0.02,
        "max_abs_corr": 0.7,
        "l2_min_valid_ic": 0.01,
        "l2_min_valid_positive_ratio": 0.5,
        "l2_min_sign_consistency": 0.5,
        "l2_min_perturb_retention": 0.5,
        "l2_min_autocorr": 0.1,
        "l2_min_asset_positive_ratio": 0.5,
        "l2_min_monotonicity": 0.0,
        "n_groups": 5,
        "l3_alpha": 0.05,
        "l3_method": "bh",
        "complexity_penalty": 0.002,
        "corr_penalty": 0.05,
        "icir_weight": 0.01,
        "value_cache_size": 512,
        "ic_decay_windows": [1, 5, 10, 20],
        "enable_fee": True,
        "fee_rate": 0.001,
        "l2_max_turnover": None,
        "l2_min_net_sharpe": None,
    },
    "template": {
        "windows": [5, 10, 20, 40, 60, 120],
        "max_pair_fields": 6,
    },
    "gp": {
        "population_size": 100,
        "generations": 20,
        "tournament_size": 5,
        "crossover_rate": 0.6,
        "mutation_rate": 0.35,
        "elite_size": 5,
        "promote_top_k": 5,
        "patience": 6,
        "init_max_depth": 3,
        "max_retry": 30,
        "n_jobs": 1,
    },
    "seed": 42,
    "output": {
        "output_dir": str(DEFAULT_OUTPUT_DIR),
        "registry_path": str(DEFAULT_OUTPUT_DIR / "factor_registry.sqlite"),
    },
}


def _deep_update(base, override):
    for key, value in dict(override).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def validate_mining_config(config):
    if str(config["mode"]) not in MODE_LIST:
        raise ValueError(f"未支持的 mode: {config['mode']}")
    label = config["label"]
    if int(label["forward_window"]) < 1:
        raise ValueError("forward_window 必须为正整数。")
    if int(label["execution_lag"]) < 0:
        raise ValueError("execution_lag 不能为负数。")
    split = config["split"]
    if not 0.0 <= float(split["test_ratio"]) < 1.0:
        raise ValueError("test_ratio 必须位于 [0, 1)。")
    if not 0.0 < float(split["valid_fraction"]) < 1.0:
        raise ValueError("valid_fraction 必须位于 (0, 1)。")
    if int(split["n_folds"]) < 1:
        raise ValueError("n_folds 必须为正整数。")
    if str(split["wf_mode"]) not in {"expanding", "rolling"}:
        raise ValueError(f"未支持的 wf_mode: {split['wf_mode']}")
    window_list = [int(window) for window in config["ast"]["windows"]]
    if len(window_list) == 0 or min(window_list) < 1:
        raise ValueError("ast.windows 必须为非空正整数列表。")
    config["ast"]["windows"] = sorted(set(window_list))
    config["template"]["windows"] = sorted(set(int(window) for window in config["template"]["windows"]))
    if str(config["post_process"]["method"]) not in POST_PROCESS_METHOD_LIST:
        raise ValueError(f"未支持的 post_process.method: {config['post_process']['method']}")
    if str(config["evaluator"]["l3_method"]) not in {"bh", "bonferroni"}:
        raise ValueError(f"未支持的 l3_method: {config['evaluator']['l3_method']}")
    decay_window_list = [int(window) for window in config["evaluator"]["ic_decay_windows"]]
    if len(decay_window_list) == 0 or min(decay_window_list) < 1:
        raise ValueError("evaluator.ic_decay_windows 必须为非空正整数列表。")
    config["evaluator"]["ic_decay_windows"] = sorted(set(decay_window_list))
    config["evaluator"]["enable_fee"] = bool(config["evaluator"].get("enable_fee", True))
    if float(config["evaluator"]["fee_rate"]) < 0.0:
        raise ValueError("evaluator.fee_rate 不能为负数。")
    if config["evaluator"].get("l2_max_turnover") is not None and float(config["evaluator"]["l2_max_turnover"]) <= 0.0:
        raise ValueError("evaluator.l2_max_turnover 必须为正数。")
    if int(config["gp"]["n_jobs"]) < 1:
        raise ValueError("gp.n_jobs 必须为正整数。")
    return config


def build_mining_config(config_override=None):
    config = deepcopy(DEFAULT_MINING_CONFIG)
    if config_override is not None:
        if not isinstance(config_override, dict):
            raise ValueError("config_override 必须为dict。")
        _deep_update(config, config_override)
    return validate_mining_config(config)


def resolve_purge_gap(config):
    return int(config["label"]["forward_window"]) + int(config["label"]["execution_lag"])
