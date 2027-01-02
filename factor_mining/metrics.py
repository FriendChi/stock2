import math

import numpy as np
import pandas as pd


EPS = 1e-12


def rankdata(values):
    values = np.asarray(values, dtype=float)
    sorter = np.argsort(values, kind="mergesort")
    inverse = np.empty(sorter.size, dtype=np.intp)
    inverse[sorter] = np.arange(sorter.size, dtype=np.intp)
    sorted_values = values[sorter]
    obs = np.r_[True, sorted_values[1:] != sorted_values[:-1]]
    dense = obs.cumsum()[inverse]
    count = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def pearson_1d(x, y):
    centered_x = x - x.mean()
    centered_y = y - y.mean()
    denominator = math.sqrt(float((centered_x ** 2).sum()) * float((centered_y ** 2).sum()))
    if denominator <= EPS:
        return float("nan")
    return float((centered_x * centered_y).sum() / denominator)


def spearman_1d(x, y, min_obs=2):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < max(int(min_obs), 2):
        return float("nan"), int(mask.sum())
    return pearson_1d(rankdata(x[mask]), rankdata(y[mask])), int(mask.sum())


def ts_asset_ic(factor, label, start, end, min_obs):
    asset_count = factor.shape[1]
    ic_array = np.full(asset_count, np.nan)
    obs_array = np.zeros(asset_count, dtype=int)
    for asset_index in range(asset_count):
        ic_array[asset_index], obs_array[asset_index] = spearman_1d(
            factor[start:end, asset_index],
            label[start:end, asset_index],
            min_obs=min_obs,
        )
    return ic_array, obs_array


def _joint_mask(factor, label):
    mask = np.isfinite(factor) & np.isfinite(label)
    return np.where(mask, factor, np.nan), np.where(mask, label, np.nan), mask


def cs_daily_ic(factor, label, start, end, min_assets):
    factor_segment, label_segment, mask = _joint_mask(factor[start:end], label[start:end])
    rank_factor = pd.DataFrame(factor_segment).rank(axis=1).to_numpy(dtype=float)
    rank_label = pd.DataFrame(label_segment).rank(axis=1).to_numpy(dtype=float)
    valid_count = mask.sum(axis=1)
    with np.errstate(all="ignore"):
        centered_factor = rank_factor - np.nanmean(rank_factor, axis=1, keepdims=True)
        centered_label = rank_label - np.nanmean(rank_label, axis=1, keepdims=True)
        covariance = np.nansum(centered_factor * centered_label, axis=1)
        denominator = np.sqrt(np.nansum(centered_factor ** 2, axis=1) * np.nansum(centered_label ** 2, axis=1))
        daily_ic = np.where(denominator > EPS, covariance / denominator, np.nan)
    daily_ic[valid_count < int(min_assets)] = np.nan
    return daily_ic


def cs_group_return(factor, label, start, end, n_groups, min_assets):
    factor_segment, label_segment, mask = _joint_mask(factor[start:end], label[start:end])
    valid_count = mask.sum(axis=1)
    row_mask = valid_count >= max(int(min_assets), int(n_groups))
    rank_pct = pd.DataFrame(factor_segment).rank(axis=1, pct=True).to_numpy(dtype=float)
    group_mean = np.full(int(n_groups), np.nan)
    if not row_mask.any():
        return group_mean
    rank_pct = rank_pct[row_mask]
    label_segment = label_segment[row_mask]
    cell_mask = np.isfinite(rank_pct) & np.isfinite(label_segment)
    group_index = np.minimum((rank_pct[cell_mask] * int(n_groups) - 1e-9).astype(int), int(n_groups) - 1)
    group_label = label_segment[cell_mask]
    for group in range(int(n_groups)):
        selected = group_label[group_index == group]
        if selected.size > 0:
            group_mean[group] = float(selected.mean())
    return group_mean


def monotonicity(group_mean):
    group_mean = np.asarray(group_mean, dtype=float)
    value, _ = spearman_1d(np.arange(group_mean.size, dtype=float), group_mean, min_obs=3)
    return value


def lag1_autocorr(factor, start, end, min_obs):
    segment = factor[start:end]
    value_list = []
    for asset_index in range(segment.shape[1]):
        current = segment[1:, asset_index]
        previous = segment[:-1, asset_index]
        mask = np.isfinite(current) & np.isfinite(previous)
        if int(mask.sum()) >= int(min_obs):
            value = pearson_1d(current[mask], previous[mask])
            if np.isfinite(value):
                value_list.append(value)
    if len(value_list) == 0:
        return float("nan")
    return float(np.mean(value_list))


def flat_abs_corr(a, b, min_obs=30):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < int(min_obs):
        return 0.0
    value = pearson_1d(a[mask], b[mask])
    if not np.isfinite(value):
        return 0.0
    return abs(value)


def summarize(value_list):
    series = np.asarray([value for value in value_list if np.isfinite(value)], dtype=float)
    if series.size == 0:
        return {"count": 0, "mean": float("nan"), "std": float("nan"), "icir": 0.0, "positive_ratio": 0.0}
    std = float(series.std(ddof=0))
    mean = float(series.mean())
    icir = float(mean / std) if std > EPS else float(np.sign(mean) * 10.0)
    return {
        "count": int(series.size),
        "mean": mean,
        "std": std,
        "icir": float(np.clip(icir, -10.0, 10.0)),
        "positive_ratio": float((series > 0).mean()),
    }


def one_sided_p_value(z_score):
    if not np.isfinite(z_score):
        return 1.0
    return float(0.5 * math.erfc(float(z_score) / math.sqrt(2.0)))


def multiple_testing_pass(p_value_list, n_trials, alpha, method):
    p_array = np.asarray(p_value_list, dtype=float)
    n_trials = max(int(n_trials), len(p_array), 1)
    if p_array.size == 0:
        return np.zeros(0, dtype=bool)
    if method == "bonferroni":
        return p_array <= float(alpha) / n_trials
    order = np.argsort(p_array, kind="mergesort")
    threshold = float(alpha) * np.arange(1, p_array.size + 1) / n_trials
    passed_sorted = p_array[order] <= threshold
    if not passed_sorted.any():
        return np.zeros(p_array.size, dtype=bool)
    last_index = int(np.nonzero(passed_sorted)[0].max())
    passed = np.zeros(p_array.size, dtype=bool)
    passed[order[: last_index + 1]] = True
    return passed


def _daily_return_matrix(price):
    price = np.asarray(price, dtype=float)
    ret = np.full_like(price, np.nan, dtype=float)
    if price.shape[0] < 2:
        return ret
    prev = price[:-1]
    curr = price[1:]
    valid = np.isfinite(prev) & np.isfinite(curr) & (np.abs(prev) > EPS)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret[1:] = np.where(valid, curr / prev - 1.0, np.nan)
    return ret


def _annualized_sharpe(return_series):
    series = np.asarray(return_series, dtype=float)
    series = series[np.isfinite(series)]
    if series.size < 2:
        return float("nan")
    std = float(series.std(ddof=0))
    if std <= EPS:
        return 0.0
    return float(series.mean() / std * math.sqrt(252.0))


def _compound_return(return_series):
    series = np.asarray(return_series, dtype=float)
    series = series[np.isfinite(series)]
    if series.size == 0:
        return float("nan")
    clipped = np.clip(series, -0.999999, None)
    return float(np.prod(1.0 + clipped) - 1.0)


def ts_turnover_and_return(factor, price, start, end, execution_lag=1, fee_rate=0.001, min_obs=30):
    lag = max(int(execution_lag), 0) + 1
    daily_ret = _daily_return_matrix(price)
    factor_seg = np.asarray(factor[start:end], dtype=float)
    ret_seg = daily_ret[start:end]
    if factor_seg.shape[0] <= lag:
        return {"turnover": float("nan"), "gross_return": float("nan"), "net_return": float("nan"), "gross_sharpe": float("nan"), "net_sharpe": float("nan")}
    turnover_list = []
    gross_ret_list = []
    net_ret_list = []
    gross_sharpe_list = []
    net_sharpe_list = []
    for asset_idx in range(factor_seg.shape[1]):
        sig = factor_seg[:-lag, asset_idx]
        ret = ret_seg[lag:, asset_idx]
        valid = np.isfinite(sig) & np.isfinite(ret)
        if int(valid.sum()) < max(int(min_obs), 2):
            continue
        pos = np.full_like(sig, np.nan, dtype=float)
        ranks = rankdata(sig[valid])
        pos[valid] = (ranks - 0.5) / float(ranks.size)
        pos_valid = pos[valid]
        ret_valid = ret[valid]
        turn = np.abs(np.diff(pos_valid, prepend=0.0))
        gross = pos_valid * ret_valid
        net = gross - float(fee_rate) * turn
        turnover_list.append(float(turn.mean()))
        gross_ret_list.append(_compound_return(gross))
        net_ret_list.append(_compound_return(net))
        gross_sharpe_list.append(_annualized_sharpe(gross))
        net_sharpe_list.append(_annualized_sharpe(net))
    if len(turnover_list) == 0:
        return {"turnover": float("nan"), "gross_return": float("nan"), "net_return": float("nan"), "gross_sharpe": float("nan"), "net_sharpe": float("nan")}
    return {
        "turnover": float(np.nanmean(turnover_list)),
        "gross_return": float(np.nanmean(gross_ret_list)),
        "net_return": float(np.nanmean(net_ret_list)),
        "gross_sharpe": float(np.nanmean(gross_sharpe_list)),
        "net_sharpe": float(np.nanmean(net_sharpe_list)),
    }


def cs_turnover_and_return(factor, price, start, end, n_groups=5, min_assets=3, execution_lag=1, fee_rate=0.001, min_obs=30):
    lag = max(int(execution_lag), 0) + 1
    daily_ret = _daily_return_matrix(price)
    factor_seg = np.asarray(factor[start:end], dtype=float)
    ret_seg = daily_ret[start:end]
    if factor_seg.shape[0] <= lag:
        return {"turnover": float("nan"), "gross_return": float("nan"), "net_return": float("nan"), "gross_sharpe": float("nan"), "net_sharpe": float("nan")}
    sig = factor_seg[:-lag]
    ret = ret_seg[lag:]
    n_days, n_assets = sig.shape
    weights = np.zeros((n_days, n_assets), dtype=float)
    valid_days = np.zeros(n_days, dtype=bool)
    min_req = max(int(min_assets), 2)
    q = max(int(n_groups), 2)
    for t in range(n_days):
        mask = np.isfinite(sig[t]) & np.isfinite(ret[t])
        count = int(mask.sum())
        if count < min_req:
            continue
        k = max(1, count // q)
        idx = np.nonzero(mask)[0]
        order = idx[np.argsort(sig[t, idx], kind="mergesort")]
        weights[t, order[:k]] = -1.0 / float(k)
        weights[t, order[-k:]] = 1.0 / float(k)
        valid_days[t] = True
    if int(valid_days.sum()) < max(int(min_obs), 2):
        return {"turnover": float("nan"), "gross_return": float("nan"), "net_return": float("nan"), "gross_sharpe": float("nan"), "net_sharpe": float("nan")}
    w_valid = weights[valid_days]
    r_valid = np.where(np.isfinite(ret[valid_days]), ret[valid_days], 0.0)
    prev_w = np.vstack([np.zeros((1, n_assets), dtype=float), w_valid[:-1]])
    turn = 0.5 * np.abs(w_valid - prev_w).sum(axis=1)
    gross = (w_valid * r_valid).sum(axis=1)
    net = gross - float(fee_rate) * turn
    return {
        "turnover": float(turn.mean()),
        "gross_return": _compound_return(gross),
        "net_return": _compound_return(net),
        "gross_sharpe": _annualized_sharpe(gross),
        "net_sharpe": _annualized_sharpe(net),
    }
