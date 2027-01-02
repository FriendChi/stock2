import numpy as np
import pandas as pd


def apply_volatility_targeting(price_series, target_position_series, vol_config):
    price_series = pd.Series(price_series, copy=True).astype(float)
    target_position_series = pd.Series(target_position_series, copy=True).astype(float).reindex(price_series.index).ffill().fillna(0.0).clip(lower=0.0, upper=1.0)
    if not isinstance(vol_config, dict) or not bool(vol_config.get("enabled", True)):
        return target_position_series, pd.Series(1.0, index=price_series.index, dtype=float)

    window = int(vol_config.get("window", 20))
    target_annual_vol = float(vol_config.get("target_annual_vol", 0.15))
    annual_factor = float(vol_config.get("annual_factor", 252.0))
    min_scale = float(vol_config.get("min_scale", 0.0))
    max_scale = float(vol_config.get("max_scale", 1.0))

    returns = price_series.pct_change()
    rolling_vol = returns.rolling(window=window, min_periods=window).std(ddof=0) * np.sqrt(annual_factor)
    lagged_vol = rolling_vol.shift(1)

    scale_values = np.ones(len(price_series), dtype=float)
    valid_mask = lagged_vol.notna() & (lagged_vol > 1e-12)
    scale_values[valid_mask.to_numpy()] = np.clip(
        target_annual_vol / lagged_vol[valid_mask].to_numpy(),
        min_scale,
        max_scale,
    )
    scale_series = pd.Series(scale_values, index=price_series.index, dtype=float)
    scaled_position_series = (target_position_series * scale_series).clip(lower=0.0, upper=1.0)
    return scaled_position_series, scale_series
