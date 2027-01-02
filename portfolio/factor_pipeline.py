import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.allocator import build_target_weight_df
from portfolio.backtest import compute_portfolio_metrics, execute_portfolio_backtest
from tradition.factor_library import (
    calculate_breakout_strength,
    calculate_drawdown,
    calculate_factor_momentum,
    calculate_ma_slope,
    calculate_ma_trend_state,
    calculate_price_position,
    calculate_risk_adjusted_momentum,
    calculate_sharpe_like_trend,
    calculate_volatility,
)


COMBINE_METHOD_LIST = [
    "equal_rank",
    "equal_zscore",
    "icir_weighted_rank",
    "ic_weighted_rank",
    "shrinkage_icir_rank",
]


def _apply_columnwise(price_df, func, **kwargs):
    return pd.DataFrame(
        {col: func(price_df[col], **kwargs) for col in price_df.columns},
        index=price_df.index,
        dtype=float,
    )


def build_cross_sectional_factors(price_df, windows=(10, 20, 40, 60, 120)):
    price_df = pd.DataFrame(price_df).copy().sort_index().astype(float)
    factor_dict = {}
    for w in windows:
        w = int(w)
        factor_dict[f"momentum_{w}"] = _apply_columnwise(price_df, calculate_factor_momentum, window=w)
        factor_dict[f"risk_adj_mom_{w}"] = _apply_columnwise(price_df, calculate_risk_adjusted_momentum, window=w)
        factor_dict[f"sharpe_trend_{w}"] = _apply_columnwise(price_df, calculate_sharpe_like_trend, window=w)
        factor_dict[f"ma_trend_{w}"] = _apply_columnwise(price_df, calculate_ma_trend_state, window=w)
        factor_dict[f"price_pos_{w}"] = _apply_columnwise(price_df, calculate_price_position, window=w)
        factor_dict[f"breakout_{w}"] = _apply_columnwise(price_df, calculate_breakout_strength, window=w)
        factor_dict[f"drawdown_{w}"] = _apply_columnwise(price_df, calculate_drawdown, window=w)
        factor_dict[f"neg_vol_{w}"] = _apply_columnwise(price_df, lambda s, window=w: -calculate_volatility(s, window=window))
    for w in (20, 60):
        if w in windows:
            factor_dict[f"ma_slope_{w}_5"] = _apply_columnwise(price_df, calculate_ma_slope, ma_window=w, lookback_window=5)
    return factor_dict


def _cross_sectional_rank_ic(score_df, fwd_return_df):
    ranked_score = score_df.rank(axis=1)
    ranked_fwd = fwd_return_df.rank(axis=1)
    return ranked_score.corrwith(ranked_fwd, axis=1).dropna()


def screen_factors_in_sample(factor_dict, price_df, forward_window=20, execution_lag=1, min_icir=0.15):
    price_df = pd.DataFrame(price_df).copy().sort_index().astype(float)
    lag = max(0, int(execution_lag))
    horizon = max(1, int(forward_window))
    fwd_return_df = price_df.shift(-(lag + horizon)) / price_df.shift(-lag) - 1.0

    rows = []
    for name, fdf in factor_dict.items():
        aligned = pd.DataFrame(fdf).reindex(index=price_df.index, columns=price_df.columns)
        ic_series = _cross_sectional_rank_ic(aligned, fwd_return_df)
        if len(ic_series) == 0 or float(ic_series.std(ddof=0)) <= 1e-12:
            ic_mean = 0.0
            ic_std = 0.0
            icir = 0.0
            pos_ratio = 0.0
        else:
            ic_mean = float(ic_series.mean())
            ic_std = float(ic_series.std(ddof=0))
            icir = float(ic_mean / ic_std)
            pos_ratio = float((ic_series > 0.0).mean())
        rows.append(
            {
                "factor": name,
                "ic_mean": ic_mean,
                "ic_std": ic_std,
                "icir": icir,
                "pos_ratio": pos_ratio,
                "n_obs": int(len(ic_series)),
                "passed": bool(icir >= float(min_icir)),
            }
        )
    screen_df = pd.DataFrame(rows).sort_values(["icir", "ic_mean"], ascending=[False, False]).reset_index(drop=True)
    passed_names = screen_df[screen_df["passed"]]["factor"].tolist()
    return screen_df, passed_names


def compute_cross_sectional_corr_matrix(factor_dict, factor_names, index=None, columns=None):
    names = list(factor_names)
    ranked_map = {}
    for name in names:
        fdf = pd.DataFrame(factor_dict[name])
        if index is not None or columns is not None:
            fdf = fdf.reindex(index=index if index is not None else fdf.index, columns=columns if columns is not None else fdf.columns)
        ranked_map[name] = fdf.rank(axis=1)

    corr_mat = pd.DataFrame(np.eye(len(names)), index=names, columns=names, dtype=float)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            series = ranked_map[a].corrwith(ranked_map[b], axis=1).dropna()
            val = float(series.mean()) if len(series) > 0 else 0.0
            corr_mat.loc[a, b] = val
            corr_mat.loc[b, a] = val
    return corr_mat


def deduplicate_factors_by_corr(factor_dict, screen_df, selected_names=None, max_abs_corr=0.70, index=None, columns=None):
    if selected_names is None:
        ordered = screen_df[screen_df["passed"]]["factor"].tolist()
    else:
        allowed = set(selected_names)
        ordered = [name for name in screen_df["factor"].tolist() if name in allowed]

    if len(ordered) == 0:
        return [], pd.DataFrame(), []

    corr_matrix = compute_cross_sectional_corr_matrix(factor_dict, ordered, index=index, columns=columns)
    kept = []
    dropped_log = []
    threshold = float(max_abs_corr)

    for candidate in ordered:
        if len(kept) == 0:
            kept.append(candidate)
            continue
        corrs = {k: abs(float(corr_matrix.loc[candidate, k])) for k in kept}
        max_partner = max(corrs, key=corrs.get)
        max_val = corrs[max_partner]
        if max_val <= threshold:
            kept.append(candidate)
        else:
            dropped_log.append(
                {
                    "factor": candidate,
                    "dropped_by": max_partner,
                    "abs_corr": max_val,
                }
            )
    return kept, corr_matrix, dropped_log


def _cs_rank_pct(df):
    return df.rank(axis=1, pct=True)


def _cs_zscore(df):
    mean = df.mean(axis=1)
    std = df.std(axis=1, ddof=0).replace(0.0, np.nan)
    return df.sub(mean, axis=0).div(std, axis=0)


def _resolve_metric_weights(factor_names, is_metrics_df, col_name):
    metric_map = {}
    if is_metrics_df is not None and not is_metrics_df.empty:
        metric_map = dict(zip(is_metrics_df["factor"], is_metrics_df[col_name]))
    raw = {name: max(0.0, float(metric_map.get(name, 0.0))) for name in factor_names}
    total = sum(raw.values())
    if total <= 1e-12:
        return {name: 1.0 / len(factor_names) for name in factor_names}
    return {name: val / total for name, val in raw.items()}


def combine_factors(factor_dict, factor_names, method="equal_rank", is_metrics_df=None, shrinkage=0.5):
    names = list(factor_names)
    if len(names) == 0:
        raise ValueError("factor_names 不能为空。")
    if method not in COMBINE_METHOD_LIST:
        raise ValueError(f"不支持的因子合成方式: {method}")

    if method == "equal_rank":
        weights = {name: 1.0 / len(names) for name in names}
        transformed = {name: _cs_rank_pct(factor_dict[name]) for name in names}
    elif method == "equal_zscore":
        weights = {name: 1.0 / len(names) for name in names}
        transformed = {name: _cs_zscore(factor_dict[name]) for name in names}
    elif method == "icir_weighted_rank":
        weights = _resolve_metric_weights(names, is_metrics_df, "icir")
        transformed = {name: _cs_rank_pct(factor_dict[name]) for name in names}
    elif method == "ic_weighted_rank":
        weights = _resolve_metric_weights(names, is_metrics_df, "ic_mean")
        transformed = {name: _cs_rank_pct(factor_dict[name]) for name in names}
    else:
        icir_w = _resolve_metric_weights(names, is_metrics_df, "icir")
        eq_w = 1.0 / len(names)
        alpha = float(np.clip(shrinkage, 0.0, 1.0))
        weights = {name: alpha * eq_w + (1.0 - alpha) * icir_w[name] for name in names}
        transformed = {name: _cs_rank_pct(factor_dict[name]) for name in names}

    combined = None
    for name in names:
        weighted_df = transformed[name] * float(weights[name])
        combined = weighted_df if combined is None else combined.add(weighted_df, fill_value=0.0)
    return combined, weights


def build_default_portfolio_configs():
    top_k_caps = [(2, 0.6), (3, 0.5), (4, 0.45), (5, 0.4)]
    weighting_profiles = [
        ("equal", {"weighting_method": "equal_weight"}),
        ("lin_s1", {"weighting_method": "score_linear", "weight_slope": 1.0}),
        ("softmax_b2", {"weighting_method": "score_softmax", "softmax_beta": 2.0}),
        ("score_iv", {"weighting_method": "score_inv_vol", "vol_power": 0.5}),
        ("invvol", {"weighting_method": "inverse_volatility"}),
    ]
    rebalance_freqs = [20, 30]
    risk_profiles = [
        ("norisk", {"enabled": False}),
        (
            "dd8",
            {
                "enabled": True,
                "volatility_targeting": {"enabled": False},
                "drawdown_control": {
                    "enabled": True,
                    "max_drawdown_threshold": -0.08,
                    "recovery_drawdown_threshold": -0.03,
                    "cooldown_days": 5,
                    "breaker_position_cap": 0.5,
                },
            },
        ),
        (
            "vt15",
            {
                "enabled": True,
                "volatility_targeting": {
                    "enabled": True,
                    "target_annual_vol": 0.15,
                    "window": 20,
                    "min_scale": 0.2,
                    "max_scale": 1.0,
                },
                "drawdown_control": {"enabled": False},
            },
        ),
    ]
    configs = []
    for top_k, max_single in top_k_caps:
        for w_tag, w_cfg in weighting_profiles:
            for freq in rebalance_freqs:
                for r_tag, r_cfg in risk_profiles:
                    cfg_name = f"Top{top_k}_{w_tag}_{freq}d_{r_tag}"
                    configs.append(
                        (
                            cfg_name,
                            {
                                "top_k": top_k,
                                **w_cfg,
                                "max_single_weight": max_single,
                                "rebalance_freq": freq,
                                "risk_config": r_cfg,
                            },
                        )
                    )
    return configs


def _evaluate_submission(price_seg, score_seg, portfolio_config):
    weight_df = build_target_weight_df(score_seg, price_seg, portfolio_config=portfolio_config)
    res = execute_portfolio_backtest(price_seg, weight_df, portfolio_config=portfolio_config)
    return res["stats"], res["trade_count"], res["equity_curve"]


def _compute_time_series_cv_metrics(equity_curve, n_folds=3, annual_factor=252.0):
    eq = pd.Series(equity_curve, dtype=float).dropna()
    folds = max(1, int(n_folds))
    if len(eq) < folds * 20:
        m = compute_portfolio_metrics(eq, annual_factor=annual_factor)
        return float(m["sharpe"]), 0.0, float(m["sharpe"])
    edges = np.linspace(0, len(eq), folds + 1, dtype=int)
    sharpes = []
    for i in range(folds):
        seg = eq.iloc[edges[i]:edges[i + 1]]
        if len(seg) >= 5:
            sharpes.append(float(compute_portfolio_metrics(seg, annual_factor=annual_factor)["sharpe"]))
    if not sharpes:
        return 0.0, 0.0, 0.0
    return float(np.mean(sharpes)), float(np.std(sharpes, ddof=0)), float(np.min(sharpes))


def _evaluate_is_robust(price_seg, score_seg, portfolio_config, n_folds=3, use_phase_shift=True, std_penalty=0.5):
    base_stats, base_trades, base_eq = _evaluate_submission(price_seg, score_seg, portfolio_config)
    freq = int(portfolio_config.get("rebalance_freq", 20))
    offsets = [0]
    if use_phase_shift and freq >= 15:
        offsets = [0, freq // 3, (2 * freq) // 3]

    fold_means = []
    fold_stds = []
    fold_mins = []
    phase_sharpes = []

    for off in offsets:
        if off == 0:
            stats_i, eq_i = base_stats, base_eq
        else:
            cfg_off = dict(portfolio_config)
            cfg_off["rebalance_offset"] = off
            stats_i, _, eq_i = _evaluate_submission(price_seg, score_seg, cfg_off)
        f_mean, f_std, f_min = _compute_time_series_cv_metrics(eq_i, n_folds=n_folds)
        fold_means.append(f_mean)
        fold_stds.append(f_std)
        fold_mins.append(f_min)
        phase_sharpes.append(float(stats_i["sharpe"]))

    mean_fold_sharpe = float(np.mean(fold_means))
    mean_fold_std = float(np.mean(fold_stds))
    min_fold_sharpe = float(np.min(fold_mins))
    phase_sharpe_mean = float(np.mean(phase_sharpes))
    phase_sharpe_std = float(np.std(phase_sharpes, ddof=0))
    robust_score = float(mean_fold_sharpe - float(std_penalty) * (mean_fold_std + phase_sharpe_std))
    return (
        base_stats,
        base_trades,
        {
            "is_robust_score": robust_score,
            "is_fold_sharpe_mean": mean_fold_sharpe,
            "is_fold_sharpe_std": mean_fold_std,
            "is_fold_sharpe_min": min_fold_sharpe,
            "is_phase_sharpe_mean": phase_sharpe_mean,
        },
    )


def run_kaggle_leaderboard(
    price_df,
    factor_dict=None,
    split_ratio=0.7,
    forward_window=20,
    execution_lag=1,
    min_icir=0.15,
    max_abs_corr=0.70,
    combine_methods=None,
    portfolio_configs=None,
    rank_by="robust_score",
    benchmark_code=None,
    cv_folds=3,
    use_phase_shift=True,
):
    price_df = pd.DataFrame(price_df).copy().sort_index().astype(float)
    if len(price_df) < 60:
        raise ValueError("price_df 样本长度不足。")

    split_idx = int(len(price_df) * float(split_ratio))
    is_dates = price_df.index[:split_idx]
    oos_dates = price_df.index[split_idx:]
    is_price = price_df.loc[is_dates]
    oos_price = price_df.loc[oos_dates]

    if factor_dict is None:
        factor_dict = build_cross_sectional_factors(price_df)

    screen_df, passed_names = screen_factors_in_sample(
        factor_dict=factor_dict,
        price_df=is_price,
        forward_window=forward_window,
        execution_lag=execution_lag,
        min_icir=min_icir,
    )
    if len(passed_names) == 0:
        passed_names = screen_df.head(3)["factor"].tolist()

    kept_factors, corr_matrix, dropped_log = deduplicate_factors_by_corr(
        factor_dict=factor_dict,
        screen_df=screen_df,
        selected_names=passed_names,
        max_abs_corr=max_abs_corr,
        index=is_dates,
        columns=price_df.columns,
    )

    if combine_methods is None:
        combine_methods = list(COMBINE_METHOD_LIST)
    if portfolio_configs is None:
        portfolio_configs = build_default_portfolio_configs()

    rows = []
    weights_by_method = {}
    for method in combine_methods:
        score_full, factor_weights = combine_factors(
            factor_dict=factor_dict,
            factor_names=kept_factors,
            method=method,
            is_metrics_df=screen_df,
        )
        weights_by_method[method] = factor_weights
        for cfg_name, cfg in portfolio_configs:
            is_stats, is_trades, robust_info = _evaluate_is_robust(
                is_price,
                score_full.loc[is_dates],
                cfg,
                n_folds=cv_folds,
                use_phase_shift=use_phase_shift,
            )
            oos_stats, oos_trades, _ = _evaluate_submission(oos_price, score_full.loc[oos_dates], cfg)
            rows.append(
                {
                    "submission": f"{method}__{cfg_name}",
                    "combine_method": method,
                    "portfolio_rule": cfg_name,
                    "is_annual_return": float(is_stats["annual_return"]),
                    "is_max_drawdown": float(is_stats["max_drawdown"]),
                    "is_sharpe": float(is_stats["sharpe"]),
                    "is_calmar": float(is_stats["calmar"]),
                    "is_trades": int(is_trades),
                    "is_robust_score": float(robust_info["is_robust_score"]),
                    "is_fold_sharpe_mean": float(robust_info["is_fold_sharpe_mean"]),
                    "is_fold_sharpe_std": float(robust_info["is_fold_sharpe_std"]),
                    "is_fold_sharpe_min": float(robust_info["is_fold_sharpe_min"]),
                    "is_phase_sharpe_mean": float(robust_info["is_phase_sharpe_mean"]),
                    "oos_annual_return": float(oos_stats["annual_return"]),
                    "oos_max_drawdown": float(oos_stats["max_drawdown"]),
                    "oos_sharpe": float(oos_stats["sharpe"]),
                    "oos_calmar": float(oos_stats["calmar"]),
                    "oos_trades": int(oos_trades),
                    "is_benchmark": False,
                }
            )

    n_assets = len(price_df.columns)
    eq_w_is = pd.DataFrame(1.0 / n_assets, index=is_dates, columns=price_df.columns)
    eq_w_oos = pd.DataFrame(1.0 / n_assets, index=oos_dates, columns=price_df.columns)
    eq_is = execute_portfolio_backtest(is_price, eq_w_is, portfolio_config={"risk_config": {"enabled": False}})
    eq_oos = execute_portfolio_backtest(oos_price, eq_w_oos, portfolio_config={"risk_config": {"enabled": False}})
    eq_f_mean, eq_f_std, eq_f_min = _compute_time_series_cv_metrics(eq_is["equity_curve"], n_folds=cv_folds)
    rows.append(
        {
            "submission": "BENCHMARK__equal_weight_all",
            "combine_method": "benchmark",
            "portfolio_rule": "equal_weight_all",
            "is_annual_return": float(eq_is["stats"]["annual_return"]),
            "is_max_drawdown": float(eq_is["stats"]["max_drawdown"]),
            "is_sharpe": float(eq_is["stats"]["sharpe"]),
            "is_calmar": float(eq_is["stats"]["calmar"]),
            "is_trades": int(eq_is["trade_count"]),
            "is_robust_score": float(eq_f_mean - 0.5 * eq_f_std),
            "is_fold_sharpe_mean": float(eq_f_mean),
            "is_fold_sharpe_std": float(eq_f_std),
            "is_fold_sharpe_min": float(eq_f_min),
            "is_phase_sharpe_mean": float(eq_is["stats"]["sharpe"]),
            "oos_annual_return": float(eq_oos["stats"]["annual_return"]),
            "oos_max_drawdown": float(eq_oos["stats"]["max_drawdown"]),
            "oos_sharpe": float(eq_oos["stats"]["sharpe"]),
            "oos_calmar": float(eq_oos["stats"]["calmar"]),
            "oos_trades": int(eq_oos["trade_count"]),
            "is_benchmark": True,
        }
    )

    if benchmark_code is not None and benchmark_code in price_df.columns:
        bm_is = compute_portfolio_metrics(is_price[benchmark_code])
        bm_oos = compute_portfolio_metrics(oos_price[benchmark_code])
        bm_f_mean, bm_f_std, bm_f_min = _compute_time_series_cv_metrics(is_price[benchmark_code], n_folds=cv_folds)
        rows.append(
            {
                "submission": f"BENCHMARK__{benchmark_code}",
                "combine_method": "benchmark",
                "portfolio_rule": str(benchmark_code),
                "is_annual_return": float(bm_is["annual_return"]),
                "is_max_drawdown": float(bm_is["max_drawdown"]),
                "is_sharpe": float(bm_is["sharpe"]),
                "is_calmar": float(bm_is["calmar"]),
                "is_trades": 1,
                "is_robust_score": float(bm_f_mean - 0.5 * bm_f_std),
                "is_fold_sharpe_mean": float(bm_f_mean),
                "is_fold_sharpe_std": float(bm_f_std),
                "is_fold_sharpe_min": float(bm_f_min),
                "is_phase_sharpe_mean": float(bm_is["sharpe"]),
                "oos_annual_return": float(bm_oos["annual_return"]),
                "oos_max_drawdown": float(bm_oos["max_drawdown"]),
                "oos_sharpe": float(bm_oos["sharpe"]),
                "oos_calmar": float(bm_oos["calmar"]),
                "oos_trades": 1,
                "is_benchmark": True,
            }
        )

    lb = pd.DataFrame(rows)
    if rank_by == "robust_score":
        lb["cv_rank"] = lb["is_robust_score"].rank(ascending=False, method="min").astype(int)
        lb["private_rank"] = lb["oos_sharpe"].rank(ascending=False, method="min").astype(int)
    else:
        valid_rank_cols = {"sharpe", "calmar", "annual_return"}
        metric_key = rank_by if rank_by in valid_rank_cols else "sharpe"
        lb["cv_rank"] = lb[f"is_{metric_key}"].rank(ascending=False, method="min").astype(int)
        lb["private_rank"] = lb[f"oos_{metric_key}"].rank(ascending=False, method="min").astype(int)
    lb["shake_up"] = lb["cv_rank"] - lb["private_rank"]
    lb = lb.sort_values(["cv_rank", "private_rank"]).reset_index(drop=True)

    return {
        "split": {
            "is_start": str(is_dates[0].date()),
            "is_end": str(is_dates[-1].date()),
            "oos_start": str(oos_dates[0].date()),
            "oos_end": str(oos_dates[-1].date()),
            "is_days": int(len(is_dates)),
            "oos_days": int(len(oos_dates)),
        },
        "screen_df": screen_df,
        "kept_factors": kept_factors,
        "corr_matrix": corr_matrix,
        "dropped_log": dropped_log,
        "weights_by_method": weights_by_method,
        "leaderboard": lb,
    }


def export_latest_portfolio_advice(
    price_df,
    factor_dict=None,
    split_ratio=0.7,
    forward_window=20,
    execution_lag=1,
    min_icir=0.15,
    max_abs_corr=0.70,
    combine_method="icir_weighted_rank",
    portfolio_config=None,
    output_path=None,
):
    price_df = pd.DataFrame(price_df).copy().sort_index().astype(float)
    split_idx = int(len(price_df) * float(split_ratio))
    is_dates = price_df.index[:split_idx]
    is_price = price_df.loc[is_dates]

    if factor_dict is None:
        factor_dict = build_cross_sectional_factors(price_df)

    screen_df, passed_names = screen_factors_in_sample(
        factor_dict=factor_dict,
        price_df=is_price,
        forward_window=forward_window,
        execution_lag=execution_lag,
        min_icir=min_icir,
    )
    if len(passed_names) == 0:
        passed_names = screen_df.head(3)["factor"].tolist()

    kept_factors, _, _ = deduplicate_factors_by_corr(
        factor_dict=factor_dict,
        screen_df=screen_df,
        selected_names=passed_names,
        max_abs_corr=max_abs_corr,
        index=is_dates,
        columns=price_df.columns,
    )
    score_df, factor_weights = combine_factors(
        factor_dict=factor_dict,
        factor_names=kept_factors,
        method=combine_method,
        is_metrics_df=screen_df,
    )

    cfg = portfolio_config or {
        "top_k": 3,
        "weighting_method": "inverse_volatility",
        "max_single_weight": 0.5,
        "rebalance_freq": 30,
    }
    weight_df = build_target_weight_df(score_df, price_df, portfolio_config=cfg)
    latest_date = price_df.index[-1]
    payload = {
        "trade_date": pd.Timestamp(latest_date).strftime("%Y-%m-%d"),
        "target_weight_dict": {str(c).zfill(6): float(weight_df.loc[latest_date, c]) for c in price_df.columns},
        "nav_dict": {str(c).zfill(6): float(price_df.loc[latest_date, c]) for c in price_df.columns},
        "scores": {str(c).zfill(6): float(score_df.loc[latest_date, c]) for c in price_df.columns},
        "kept_factors": list(kept_factors),
        "factor_weights": {k: float(v) for k, v in factor_weights.items()},
        "combine_method": str(combine_method),
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
