from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from factor_mining.types import (
    FIELD_TYPE_OTHER,
    FIELD_TYPE_PRICE,
    FIELD_TYPE_RATIO,
    FIELD_TYPE_RETURN,
    FIELD_TYPE_VOLUME,
)


EPS = 1e-12
LEVEL_TYPE_SET = {FIELD_TYPE_PRICE, FIELD_TYPE_VOLUME}


class InvalidExpressionError(ValueError):
    pass


def _clean(values):
    values = np.asarray(values, dtype=float)
    values[~np.isfinite(values)] = np.nan
    return values


def _pad_front(values, window):
    output = np.full((values.shape[0] + window - 1,) + values.shape[1:], np.nan)
    output[window - 1 :] = values
    return output


def _rolling_view(x, window):
    if window > x.shape[0]:
        return None
    return sliding_window_view(x, window, axis=0)


def _rolling_apply(x, window, func):
    view = _rolling_view(x, window)
    if view is None:
        return np.full(x.shape, np.nan)
    with np.errstate(all="ignore"):
        return _clean(_pad_front(func(view), window))


def _safe_div(a, b):
    with np.errstate(all="ignore"):
        return _clean(np.where(np.abs(b) > EPS, a / b, np.nan))


def op_add(a, b):
    return _clean(a + b)


def op_sub(a, b):
    return _clean(a - b)


def op_mul(a, b):
    with np.errstate(all="ignore"):
        return _clean(a * b)


def op_div(a, b):
    return _safe_div(a, b)


def op_neg(a):
    return -a


def op_abs(a):
    return np.abs(a)


def op_signed_log(a):
    return np.sign(a) * np.log1p(np.abs(a))


def op_signed_sqrt(a):
    return np.sign(a) * np.sqrt(np.abs(a))


def ts_delay(x, window):
    output = np.full(x.shape, np.nan)
    if window < x.shape[0]:
        output[window:] = x[:-window]
    return output


def ts_delta(x, window):
    return _clean(x - ts_delay(x, window))


def ts_pct_change(x, window):
    return _clean(_safe_div(x, ts_delay(x, window)) - 1.0)


def ts_mean(x, window):
    return _rolling_apply(x, window, lambda view: view.mean(axis=-1))


def ts_std(x, window):
    return _rolling_apply(x, window, lambda view: view.std(axis=-1, ddof=1))


def ts_min(x, window):
    return _rolling_apply(x, window, lambda view: view.min(axis=-1))


def ts_max(x, window):
    return _rolling_apply(x, window, lambda view: view.max(axis=-1))


def ts_zscore(x, window):
    return _safe_div(x - ts_mean(x, window), ts_std(x, window))


def ts_rank(x, window):
    def compute(view):
        current = view[..., -1:]
        less = (view < current).sum(axis=-1)
        equal = (view == current).sum(axis=-1)
        rank = (less + 0.5 * (equal - 1)) / (window - 1)
        rank[np.isnan(view).any(axis=-1)] = np.nan
        return rank

    return _rolling_apply(x, window, compute)


def ts_decay_linear(x, window):
    weight = np.arange(1, window + 1, dtype=float)
    weight = weight / weight.sum()
    return _rolling_apply(x, window, lambda view: view @ weight)


def ts_corr(x, y, window):
    view_x = _rolling_view(x, window)
    view_y = _rolling_view(y, window)
    if view_x is None:
        return np.full(x.shape, np.nan)
    with np.errstate(all="ignore"):
        centered_x = view_x - view_x.mean(axis=-1, keepdims=True)
        centered_y = view_y - view_y.mean(axis=-1, keepdims=True)
        covariance = (centered_x * centered_y).sum(axis=-1)
        denominator = np.sqrt((centered_x ** 2).sum(axis=-1) * (centered_y ** 2).sum(axis=-1))
        corr = np.where(denominator > EPS, covariance / denominator, np.nan)
    return _clean(_pad_front(corr, window))


def _linreg_components(x, window):
    view = _rolling_view(x, window)
    if view is None:
        return None, None, None
    time_index = np.arange(window, dtype=float)
    time_index = time_index - time_index.mean()
    sxx = float((time_index ** 2).sum())
    with np.errstate(all="ignore"):
        slope = (view @ time_index) / sxx
        centered = view - view.mean(axis=-1, keepdims=True)
        syy = (centered ** 2).sum(axis=-1)
    return slope, syy, sxx


def ts_linreg_slope(x, window):
    slope, _, _ = _linreg_components(x, window)
    if slope is None:
        return np.full(x.shape, np.nan)
    return _clean(_pad_front(slope, window))


def ts_linreg_r2(x, window):
    slope, syy, sxx = _linreg_components(x, window)
    if slope is None:
        return np.full(x.shape, np.nan)
    with np.errstate(all="ignore"):
        r2 = np.where(syy > EPS, slope ** 2 * sxx / syy, np.nan)
    return _clean(_pad_front(np.clip(r2, 0.0, 1.0), window))


def cs_rank(x):
    rank = pd.DataFrame(x).rank(axis=1, pct=True).to_numpy(dtype=float, copy=True)
    valid_count = np.isfinite(x).sum(axis=1)
    rank[valid_count < 2] = np.nan
    return rank


def cs_zscore(x):
    valid_count = np.isfinite(x).sum(axis=1, keepdims=True)
    with np.errstate(all="ignore"):
        mean = np.nanmean(np.where(valid_count >= 2, x, np.nan), axis=1, keepdims=True)
        std = np.nanstd(np.where(valid_count >= 2, x, np.nan), axis=1, keepdims=True)
    return _safe_div(x - mean, std)


def cs_demean(x):
    valid_count = np.isfinite(x).sum(axis=1, keepdims=True)
    with np.errstate(all="ignore"):
        mean = np.nanmean(np.where(valid_count >= 2, x, np.nan), axis=1, keepdims=True)
    return _clean(x - mean)


def _same_type(type_list):
    if type_list[0] != type_list[1]:
        raise InvalidExpressionError(f"类型不一致: {type_list}")
    return type_list[0]


def _keep_type(type_list):
    return type_list[0]


def _to_ratio(type_list):
    return FIELD_TYPE_RATIO


def _to_other(type_list):
    return FIELD_TYPE_OTHER


def _div_type(type_list):
    _same_type(type_list)
    return FIELD_TYPE_RATIO


def _mul_type(type_list):
    if type_list[0] in LEVEL_TYPE_SET and type_list[1] in LEVEL_TYPE_SET:
        raise InvalidExpressionError(f"禁止水平量相乘: {type_list}")
    if type_list[0] == FIELD_TYPE_RATIO:
        return type_list[1]
    if type_list[1] == FIELD_TYPE_RATIO:
        return type_list[0]
    return FIELD_TYPE_OTHER


def _transform_type(type_list):
    if type_list[0] in {FIELD_TYPE_RETURN, FIELD_TYPE_RATIO}:
        return type_list[0]
    return FIELD_TYPE_OTHER


def _pct_change_type(type_list):
    if type_list[0] not in LEVEL_TYPE_SET:
        raise InvalidExpressionError(f"ts_pct_change 仅支持价格或成交量字段: {type_list}")
    return FIELD_TYPE_RETURN


def _corr_type(type_list):
    if type_list[0] in LEVEL_TYPE_SET or type_list[1] in LEVEL_TYPE_SET:
        raise InvalidExpressionError(f"ts_corr 禁止直接作用于水平量: {type_list}")
    return FIELD_TYPE_RATIO


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    arity: int
    func: object
    type_rule: object
    has_window: bool = False
    min_window: int = 1
    cs_only: bool = False
    commutative: bool = False


OPERATOR_SPEC_LIST = [
    OperatorSpec("add", 2, op_add, _same_type, commutative=True),
    OperatorSpec("sub", 2, op_sub, _same_type),
    OperatorSpec("mul", 2, op_mul, _mul_type, commutative=True),
    OperatorSpec("div", 2, op_div, _div_type),
    OperatorSpec("neg", 1, op_neg, _keep_type),
    OperatorSpec("abs", 1, op_abs, _keep_type),
    OperatorSpec("signed_log", 1, op_signed_log, _transform_type),
    OperatorSpec("signed_sqrt", 1, op_signed_sqrt, _transform_type),
    OperatorSpec("ts_delay", 1, ts_delay, _keep_type, has_window=True),
    OperatorSpec("ts_delta", 1, ts_delta, _keep_type, has_window=True),
    OperatorSpec("ts_pct_change", 1, ts_pct_change, _pct_change_type, has_window=True),
    OperatorSpec("ts_mean", 1, ts_mean, _keep_type, has_window=True, min_window=2),
    OperatorSpec("ts_std", 1, ts_std, _keep_type, has_window=True, min_window=2),
    OperatorSpec("ts_min", 1, ts_min, _keep_type, has_window=True, min_window=2),
    OperatorSpec("ts_max", 1, ts_max, _keep_type, has_window=True, min_window=2),
    OperatorSpec("ts_zscore", 1, ts_zscore, _to_ratio, has_window=True, min_window=5),
    OperatorSpec("ts_rank", 1, ts_rank, _to_ratio, has_window=True, min_window=5),
    OperatorSpec("ts_decay_linear", 1, ts_decay_linear, _keep_type, has_window=True, min_window=2),
    OperatorSpec("ts_corr", 2, ts_corr, _corr_type, has_window=True, min_window=5, commutative=True),
    OperatorSpec("ts_linreg_slope", 1, ts_linreg_slope, _to_other, has_window=True, min_window=5),
    OperatorSpec("ts_linreg_r2", 1, ts_linreg_r2, _to_ratio, has_window=True, min_window=5),
    OperatorSpec("cs_rank", 1, cs_rank, _to_ratio, cs_only=True),
    OperatorSpec("cs_zscore", 1, cs_zscore, _to_ratio, cs_only=True),
    OperatorSpec("cs_demean", 1, cs_demean, _keep_type, cs_only=True),
]

OPERATOR_REGISTRY = {spec.name: spec for spec in OPERATOR_SPEC_LIST}


def get_operator(name):
    if name not in OPERATOR_REGISTRY:
        raise InvalidExpressionError(f"未定义算子: {name}")
    return OPERATOR_REGISTRY[name]


def resolve_operator_list(mode):
    return [spec for spec in OPERATOR_SPEC_LIST if mode == "cross_sectional" or not spec.cs_only]


def expanding_zscore(x, min_periods=20):
    frame = pd.DataFrame(x)
    mean = frame.expanding(min_periods=min_periods).mean().to_numpy(dtype=float)
    std = frame.expanding(min_periods=min_periods).std(ddof=0).to_numpy(dtype=float)
    return _safe_div(x - mean, std)


def apply_post_process(values, method, window):
    if method == "none":
        return values
    if method == "rolling_zscore":
        return ts_zscore(values, int(window))
    if method == "expanding_zscore":
        return expanding_zscore(values)
    if method == "cs_rank":
        return cs_rank(values)
    raise ValueError(f"未支持的后处理方式: {method}")
