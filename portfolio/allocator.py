import numpy as np
import pandas as pd

from portfolio.config import build_portfolio_config


def _allocate_single_day_weights(
    selected_codes,
    weighting_method,
    vol_row,
    max_single_weight,
    max_total_weight,
):
    if len(selected_codes) == 0:
        return {}
    if weighting_method == "inverse_volatility" and vol_row is not None:
        raw_weights = {}
        for code in selected_codes:
            vol_val = vol_row.get(code, np.nan)
            if pd.notna(vol_val) and float(vol_val) > 1e-12:
                raw_weights[code] = 1.0 / float(vol_val)
            else:
                raw_weights[code] = 0.0
        total_raw = sum(raw_weights.values())
        if total_raw <= 1e-12:
            raw_weights = {code: 1.0 / len(selected_codes) for code in selected_codes}
        else:
            raw_weights = {code: val / total_raw for code, val in raw_weights.items()}
    else:
        raw_weights = {code: 1.0 / len(selected_codes) for code in selected_codes}

    scaled = {code: min(float(max_single_weight), float(weight) * float(max_total_weight)) for code, weight in raw_weights.items()}
    total_scaled = sum(scaled.values())
    if total_scaled > float(max_total_weight) and total_scaled > 1e-12:
        factor = float(max_total_weight) / total_scaled
        scaled = {code: val * factor for code, val in scaled.items()}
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

    returns_df = price_df.pct_change()
    lagged_vol_df = returns_df.rolling(window=vol_window, min_periods=vol_window).std(ddof=0).shift(1) * np.sqrt(annual_factor)

    weight_rows = []
    current_weights = {code: 0.0 for code in common_codes}
    for idx, dt in enumerate(price_df.index):
        if idx % rebalance_freq == 0:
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
            )
            current_weights = {code: float(allocated.get(code, 0.0)) for code in common_codes}
        weight_rows.append(dict(current_weights))

    return pd.DataFrame(weight_rows, index=price_df.index, columns=common_codes, dtype=float)
