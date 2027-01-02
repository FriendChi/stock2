import numpy as np
import pandas as pd

from portfolio.config import build_portfolio_config


def _normalize_raw_weights(selected_codes, raw_weights):
    total_raw = sum(raw_weights.values())
    if total_raw <= 1e-12:
        return {code: 1.0 / len(selected_codes) for code in selected_codes}
    return {code: val / total_raw for code, val in raw_weights.items()}


def _weight_equal(selected_codes, vol_row, score_row, config):
    return {code: 1.0 / len(selected_codes) for code in selected_codes}


def _weight_inv_vol(selected_codes, vol_row, score_row, config, power=1.0):
    if vol_row is None:
        return _weight_equal(selected_codes, vol_row, score_row, config)
    raw = {}
    for code in selected_codes:
        vol_val = vol_row.get(code, np.nan)
        if pd.notna(vol_val) and float(vol_val) > 1e-12:
            raw[code] = 1.0 / (float(vol_val) ** float(power))
        else:
            raw[code] = 0.0
    return _normalize_raw_weights(selected_codes, raw)


def _weight_score_weighted(selected_codes, vol_row, score_row, config):
    if score_row is None:
        return _weight_equal(selected_codes, vol_row, score_row, config)
    raw = {}
    for code in selected_codes:
        s_val = score_row.get(code, np.nan)
        raw[code] = max(0.0, float(s_val)) if pd.notna(s_val) else 0.0
    return _normalize_raw_weights(selected_codes, raw)


def _weight_score_linear(selected_codes, vol_row, score_row, config):
    if score_row is None:
        return _weight_equal(selected_codes, vol_row, score_row, config)
    slope = float(config.get("weight_slope", 1.0))
    if abs(slope) <= 1e-12:
        return _weight_equal(selected_codes, vol_row, score_row, config)
    scores = np.array([float(score_row.get(code, np.nan)) for code in selected_codes], dtype=float)
    valid = scores[~np.isnan(scores)]
    if len(valid) == 0:
        return _weight_equal(selected_codes, vol_row, score_row, config)
    med = float(np.median(valid))
    std = float(np.std(valid, ddof=0))
    scale = std if std > 1e-12 else 1.0
    raw = {}
    for code, s_val in zip(selected_codes, scores):
        if np.isnan(s_val):
            raw[code] = 0.0
        else:
            raw[code] = max(0.0, 1.0 + slope * ((s_val - med) / scale))
    return _normalize_raw_weights(selected_codes, raw)


def _weight_score_softmax(selected_codes, vol_row, score_row, config):
    if score_row is None:
        return _weight_equal(selected_codes, vol_row, score_row, config)
    beta = float(config.get("softmax_beta", 2.0))
    scores = np.array([float(score_row.get(code, np.nan)) for code in selected_codes], dtype=float)
    valid = scores[~np.isnan(scores)]
    if len(valid) == 0:
        return _weight_equal(selected_codes, vol_row, score_row, config)
    max_s = float(np.max(valid))
    std = float(np.std(valid, ddof=0))
    scale = std if std > 1e-12 else 1.0
    raw = {}
    for code, s_val in zip(selected_codes, scores):
        if np.isnan(s_val):
            raw[code] = 0.0
        else:
            raw[code] = float(np.exp(np.clip(beta * ((s_val - max_s) / scale), -50.0, 0.0)))
    return _normalize_raw_weights(selected_codes, raw)


def _weight_score_inv_vol(selected_codes, vol_row, score_row, config):
    score_w = _weight_score_softmax(selected_codes, vol_row, score_row, config)
    vol_power = float(config.get("vol_power", 0.5))
    vol_w = _weight_inv_vol(selected_codes, vol_row, score_row, config, power=vol_power)
    raw = {code: score_w[code] * vol_w[code] for code in selected_codes}
    return _normalize_raw_weights(selected_codes, raw)


_WEIGHTING_STRATEGIES = {
    "equal_weight": _weight_equal,
    "inverse_volatility": lambda codes, vr, sr, cfg: _weight_inv_vol(codes, vr, sr, cfg, power=1.0),
    "inv_sqrt_volatility": lambda codes, vr, sr, cfg: _weight_inv_vol(codes, vr, sr, cfg, power=0.5),
    "score_weighted": _weight_score_weighted,
    "score_linear": _weight_score_linear,
    "score_softmax": _weight_score_softmax,
    "score_inv_vol": _weight_score_inv_vol,
}


def _allocate_single_day_weights(
    selected_codes,
    weighting_method,
    vol_row,
    max_single_weight,
    max_total_weight,
    score_row=None,
    config=None,
):
    if len(selected_codes) == 0:
        return {}
    strategy_fn = _WEIGHTING_STRATEGIES.get(weighting_method, _weight_equal)
    raw_weights = strategy_fn(selected_codes, vol_row, score_row, config or {})

    cap = float(max_single_weight)
    target_total = min(float(max_total_weight), cap * len(selected_codes))
    scaled = {}
    remaining_codes = list(selected_codes)
    remaining_budget = target_total

    while remaining_codes and remaining_budget > 1e-12:
        rem_raw_sum = sum(raw_weights[code] for code in remaining_codes)
        if rem_raw_sum <= 1e-12:
            provisional = {code: remaining_budget / len(remaining_codes) for code in remaining_codes}
        else:
            provisional = {code: remaining_budget * (raw_weights[code] / rem_raw_sum) for code in remaining_codes}
        capped_now = [code for code, val in provisional.items() if val >= cap - 1e-12]
        if not capped_now:
            scaled.update(provisional)
            break
        for code in capped_now:
            scaled[code] = cap
            remaining_budget -= cap
        remaining_codes = [code for code in remaining_codes if code not in capped_now]

    for code in selected_codes:
        scaled.setdefault(code, 0.0)
    return scaled


def build_target_weight_df(score_df, price_df, portfolio_config=None):
    config = build_portfolio_config(portfolio_config)
    price_df = pd.DataFrame(price_df).copy().sort_index()
    score_df = pd.DataFrame(score_df).copy().reindex(index=price_df.index, columns=price_df.columns)
    common_codes = list(price_df.columns)
    if len(common_codes) == 0 or len(price_df) == 0:
        raise ValueError("price_df 不能为空。")

    top_k = int(config["top_k"])
    weighting_method = str(config["weighting_method"])
    vol_window = int(config["vol_window"])
    annual_factor = float(config["annual_factor"])
    max_single_weight = float(config["max_single_weight"])
    max_total_weight = float(config["max_total_weight"])
    min_score_threshold = config.get("min_score_threshold")
    rebalance_freq = int(config["rebalance_freq"])
    rebalance_offset = int(config.get("rebalance_offset", 0)) % rebalance_freq

    returns_df = price_df.pct_change()
    lagged_vol_df = returns_df.rolling(window=vol_window, min_periods=vol_window).std(ddof=0).shift(1) * np.sqrt(annual_factor)

    weight_rows = []
    current_weights = {code: 0.0 for code in common_codes}
    for idx, dt in enumerate(price_df.index):
        if idx == 0 or (idx - rebalance_offset) % rebalance_freq == 0:
            score_row = score_df.loc[dt]
            price_row = price_df.loc[dt]
            valid_candidates = []
            for code in common_codes:
                s_val = score_row.get(code, np.nan)
                p_val = price_row.get(code, np.nan)
                if pd.isna(s_val) or pd.isna(p_val) or float(p_val) <= 0.0:
                    continue
                if min_score_threshold is not None and float(s_val) < float(min_score_threshold):
                    continue
                valid_candidates.append((code, float(s_val)))
            valid_candidates.sort(key=lambda item: (-item[1], str(item[0])))
            selected_codes = [code for code, _ in valid_candidates[:top_k]]
            vol_row = lagged_vol_df.loc[dt] if dt in lagged_vol_df.index else None
            allocated = _allocate_single_day_weights(
                selected_codes=selected_codes,
                weighting_method=weighting_method,
                vol_row=vol_row,
                max_single_weight=max_single_weight,
                max_total_weight=max_total_weight,
                score_row=score_row,
                config=config,
            )
            current_weights = {code: float(allocated.get(code, 0.0)) for code in common_codes}
        weight_rows.append(dict(current_weights))

    return pd.DataFrame(weight_rows, index=price_df.index, columns=common_codes, dtype=float)
