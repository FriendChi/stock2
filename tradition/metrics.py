from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def align_rf_series_to_returns(returns_index, rf_series, annual_factor=252.0):
    # 无风险利率统一按年化收益率序列传入，并在这里对齐到策略收益频率后折算成日频收益。
    if rf_series is None:
        return None
    rf_series = pd.Series(rf_series, copy=True)
    rf_series.index = pd.to_datetime(rf_series.index, errors="coerce")
    rf_series = pd.to_numeric(rf_series, errors="coerce")
    rf_series = rf_series.dropna().sort_index()
    if rf_series.empty:
        raise ValueError("rf_series 为空，无法对齐无风险利率。")

    aligned_index = rf_series.index.union(pd.DatetimeIndex(returns_index)).sort_values()
    aligned_rf = rf_series.reindex(aligned_index).ffill().reindex(pd.DatetimeIndex(returns_index)).bfill()
    if aligned_rf.isna().any():
        raise ValueError("rf_series 对齐后仍存在缺失值。")
    return (1.0 + aligned_rf.astype(float)).pow(1.0 / annual_factor) - 1.0


def compute_return_metrics(equity_curve, rf_series=None):
    # 优先用量化统计库补充指标，Sharpe 统一在本地按对齐后的无风险利率序列计算，避免默认 rf=0。
    if len(equity_curve) == 0:
        raise ValueError("equity_curve 为空，无法计算指标。")

    equity_series = pd.Series(equity_curve, dtype=float).dropna()
    if equity_series.empty:
        raise ValueError("equity_curve 全为空，无法计算指标。")
    returns = equity_series.pct_change().dropna()
    cumulative_return = float(equity_series.iloc[-1] / equity_series.iloc[0] - 1.0)
    if len(returns) == 0:
        return {
            "cumulative_return": cumulative_return,
            "annual_return": 0.0,
            "annual_volatility": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
            "sortino": 0.0,
        }

    annual_factor = 252.0
    annual_return = float((1.0 + cumulative_return) ** (annual_factor / len(returns)) - 1.0)
    annual_volatility = float(returns.std(ddof=0) * np.sqrt(annual_factor))
    daily_rf = align_rf_series_to_returns(returns.index, rf_series=rf_series, annual_factor=annual_factor)
    excess_returns = returns if daily_rf is None else returns - daily_rf
    sharpe = 0.0
    excess_volatility = float(excess_returns.std(ddof=0) * np.sqrt(annual_factor))
    if excess_volatility > 0:
        sharpe = float(excess_returns.mean() / excess_returns.std(ddof=0) * np.sqrt(annual_factor))
    drawdown = equity_series / equity_series.cummax() - 1.0
    max_drawdown = float(drawdown.min())

    try:
        import quantstats as qs

        annual_return = float(qs.stats.cagr(returns))
        annual_volatility = float(qs.stats.volatility(returns))
        max_drawdown = float(qs.stats.max_drawdown(returns))
    except ImportError:
        pass

    downside_returns = excess_returns[excess_returns < 0.0]
    sortino = 0.0
    if len(downside_returns) > 0:
        downside_std = float(np.sqrt(np.mean(np.square(downside_returns.to_numpy(dtype=float)))) * np.sqrt(annual_factor))
        if downside_std > 0.0:
            sortino = float(excess_returns.mean() * annual_factor / downside_std)
    calmar = float(annual_return / abs(max_drawdown)) if max_drawdown < 0.0 else 0.0

    return {
        "cumulative_return": cumulative_return,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
        "sortino": sortino,
    }


def save_equity_curve_plot(equity_curve, output_path, title, benchmark_curve=None, highlight_start=None, highlight_end=None, highlight_label=None):
    # 图像输出固定为静态 PNG，默认同时支持展示基金净值归一化曲线，便于直观看相对表现。
    equity_series = pd.Series(equity_curve, dtype=float).dropna()
    if equity_series.empty:
        raise ValueError("equity_curve 为空，无法保存图像。")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    normalized_equity = equity_series / float(equity_series.iloc[0])
    ax.plot(normalized_equity.index, normalized_equity.values, label="strategy")
    if benchmark_curve is not None:
        benchmark_series = pd.Series(benchmark_curve, dtype=float).dropna()
        benchmark_series = benchmark_series.reindex(normalized_equity.index).dropna()
        if not benchmark_series.empty:
            normalized_benchmark = benchmark_series / float(benchmark_series.iloc[0])
            ax.plot(normalized_benchmark.index, normalized_benchmark.values, label="fund")
    # 逻辑块：对测试集区间做背景标记，保证流程5产出的整段净值图能直接区分测试样本位置。
    if highlight_start is not None and highlight_end is not None:
        highlight_start = pd.Timestamp(highlight_start)
        highlight_end = pd.Timestamp(highlight_end)
        if highlight_start <= highlight_end:
            ax.axvspan(
                highlight_start,
                highlight_end,
                color="#f59e0b",
                alpha=0.12,
                label=str(highlight_label or "highlight"),
            )
    ax.set_title(title)
    ax.set_xlabel("date")
    ax.set_ylabel("normalized value")
    ax.grid(True, alpha=0.3)
    if benchmark_curve is not None or (highlight_start is not None and highlight_end is not None):
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
