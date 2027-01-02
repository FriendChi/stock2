import numpy as np
import pandas as pd

from portfolio.config import build_portfolio_config
from risk_control import DrawdownBreaker


def _resolve_redemption_fee_rate(holding_days, redemption_fee_tiers):
    holding_days = int(holding_days)
    for tier in list(redemption_fee_tiers):
        max_holding_days = tier.get("max_holding_days")
        if max_holding_days is None or holding_days < int(max_holding_days):
            return float(tier.get("fee_rate", 0.0))
    return 0.0


def compute_portfolio_metrics(equity_curve, annual_factor=252.0):
    equity_series = pd.Series(equity_curve, dtype=float).dropna()
    if equity_series.empty:
        raise ValueError("equity_curve 为空，无法计算组合指标。")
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
    annual_return = float((1.0 + cumulative_return) ** (float(annual_factor) / len(returns)) - 1.0)
    annual_volatility = float(returns.std(ddof=0) * np.sqrt(float(annual_factor)))
    sharpe = float(returns.mean() / returns.std(ddof=0) * np.sqrt(float(annual_factor))) if annual_volatility > 0.0 else 0.0
    drawdown = equity_series / equity_series.cummax() - 1.0
    max_drawdown = float(drawdown.min())
    calmar = float(annual_return / abs(max_drawdown)) if max_drawdown < 0.0 else 0.0
    downside = returns[returns < 0.0]
    sortino = 0.0
    if len(downside) > 0:
        downside_std = float(np.sqrt(np.mean(np.square(downside.to_numpy(dtype=float)))) * np.sqrt(float(annual_factor)))
        if downside_std > 0.0:
            sortino = float(returns.mean() * float(annual_factor) / downside_std)
    return {
        "cumulative_return": cumulative_return,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
        "sortino": sortino,
    }


def execute_portfolio_backtest(price_df, target_weight_df, portfolio_config=None):
    config = build_portfolio_config(portfolio_config)
    price_df = pd.DataFrame(price_df).copy().sort_index().astype(float)
    target_weight_df = pd.DataFrame(target_weight_df).copy().reindex(index=price_df.index, columns=price_df.columns).ffill().fillna(0.0).clip(lower=0.0, upper=1.0)
    codes = list(price_df.columns)

    cost_config = dict(config.get("cost_config", {}))
    risk_config = dict(config.get("risk_config", {}))
    execution_delay_days = max(0, int(cost_config.get("execution_delay_days", 1)))
    purchase_fee_rate = max(0.0, float(cost_config.get("purchase_fee", 0.0))) if bool(cost_config.get("enabled", True)) else 0.0
    redemption_fee_tiers = list(cost_config.get("redemption_fee_tiers", [])) if bool(cost_config.get("enabled", True)) else []
    penalty_holding_days = int(cost_config.get("penalty_holding_days", 7))
    min_trade_amount = float(config.get("min_trade_amount", 1.0))
    rebalance_on_weight_change_only = bool(config.get("rebalance_on_weight_change_only", True))
    min_rebalance_weight_diff = float(config.get("min_rebalance_weight_diff", 0.02))

    effective_weight_df = target_weight_df.shift(execution_delay_days).fillna(0.0) if execution_delay_days > 0 else target_weight_df

    dd_enabled = bool(risk_config.get("enabled", False)) and bool(risk_config.get("drawdown_control", {}).get("enabled", True))
    breaker = DrawdownBreaker(risk_config["drawdown_control"]) if dd_enabled else None
    vol_cfg = dict(risk_config.get("volatility_targeting", {}))
    vol_enabled = bool(risk_config.get("enabled", False)) and bool(vol_cfg.get("enabled", False))
    vol_window = int(vol_cfg.get("window", 20))
    vol_target = float(vol_cfg.get("target_annual_vol", 0.15))
    vol_annual_factor = float(vol_cfg.get("annual_factor", config["annual_factor"]))
    vol_min_scale = float(vol_cfg.get("min_scale", 0.0))
    vol_max_scale = float(vol_cfg.get("max_scale", 1.0))

    cash = float(config["init_cash"])
    lots_by_code = {code: [] for code in codes}
    last_valid_price = {code: np.nan for code in codes}

    equity_values = []
    actual_weight_rows = []
    vol_scale_history = []
    trade_count = 0
    total_purchase_fee = 0.0
    total_redemption_fee = 0.0
    total_penalty_redemption_fee = 0.0
    total_turnover = 0.0
    prev_target_weights = None

    for current_date in price_df.index:
        current_ts = pd.Timestamp(current_date)
        price_row = price_df.loc[current_date]
        for code in codes:
            val = price_row.get(code, np.nan)
            if pd.notna(val) and float(val) > 0.0:
                last_valid_price[code] = float(val)

        holding_values = {}
        for code in codes:
            shares = sum(lot[1] for lot in lots_by_code[code])
            px = last_valid_price[code]
            holding_values[code] = shares * px if (shares > 0.0 and pd.notna(px)) else 0.0
        total_equity = cash + sum(holding_values.values())

        target_weights = {code: float(effective_weight_df.loc[current_date, code]) for code in codes}
        if vol_enabled:
            vol_scale = 1.0
            if len(equity_values) > vol_window:
                recent_eq = np.asarray(equity_values[-(vol_window + 1):], dtype=float)
                if np.all(recent_eq > 0.0):
                    recent_ret = np.diff(recent_eq) / recent_eq[:-1]
                    realized_vol = float(np.std(recent_ret, ddof=0) * np.sqrt(vol_annual_factor))
                    if realized_vol > 1e-12:
                        vol_scale = float(np.clip(vol_target / realized_vol, vol_min_scale, vol_max_scale))
            vol_scale_history.append(vol_scale)
            if vol_scale < 1.0 - 1e-12:
                target_weights = {code: val * vol_scale for code, val in target_weights.items()}

        total_target_weight = sum(target_weights.values())
        if breaker is not None:
            breaker.update(total_equity)
            capped_total = breaker.apply_position_cap(total_target_weight)
            if total_target_weight > 1e-12 and capped_total < total_target_weight:
                scale = capped_total / total_target_weight
                target_weights = {code: val * scale for code, val in target_weights.items()}

        should_rebalance = (
            (not rebalance_on_weight_change_only)
            or (prev_target_weights is None)
            or any(abs(target_weights[code] - prev_target_weights[code]) > 1e-12 for code in codes)
        )
        prev_target_weights = dict(target_weights)

        deltas = {}
        if should_rebalance:
            for code in codes:
                px = price_row.get(code, np.nan)
                if pd.isna(px) or float(px) <= 0.0:
                    deltas[code] = 0.0
                    continue
                current_weight = (holding_values[code] / total_equity) if total_equity > 0.0 else 0.0
                if target_weights[code] > 1e-12 and abs(target_weights[code] - current_weight) < min_rebalance_weight_diff:
                    deltas[code] = 0.0
                    continue
                deltas[code] = target_weights[code] * total_equity - holding_values[code]
        else:
            deltas = {code: 0.0 for code in codes}

        for code in codes:
            delta_val = deltas[code]
            if delta_val > -min_trade_amount:
                continue
            px = float(price_row[code])
            total_shares = sum(lot[1] for lot in lots_by_code[code])
            if total_shares <= 1e-12:
                continue
            shares_to_sell = min(abs(delta_val) / px, total_shares)
            remaining = shares_to_sell
            sold_total = 0.0
            lots = lots_by_code[code]
            while remaining > 1e-12 and len(lots) > 0:
                lot_date, lot_shares = lots[0]
                sell_shares = min(remaining, lot_shares)
                holding_days = max(0, int((current_ts - lot_date).days))
                rate = _resolve_redemption_fee_rate(holding_days, redemption_fee_tiers)
                gross_proceeds = sell_shares * px
                fee = gross_proceeds * rate
                cash += gross_proceeds - fee
                total_redemption_fee += fee
                if holding_days < penalty_holding_days and rate > 0.0:
                    total_penalty_redemption_fee += fee
                remaining -= sell_shares
                sold_total += sell_shares
                if lot_shares - sell_shares <= 1e-12:
                    lots.pop(0)
                else:
                    lots[0][1] = lot_shares - sell_shares
            if sold_total > 1e-12:
                if total_equity > 0.0:
                    total_turnover += (sold_total * px) / total_equity
                trade_count += 1

        for code in codes:
            delta_val = deltas[code]
            if delta_val < min_trade_amount or cash < min_trade_amount:
                continue
            px = float(price_row[code])
            buy_amount = min(delta_val, cash)
            fee = buy_amount * purchase_fee_rate
            net_buy_amount = max(0.0, buy_amount - fee)
            new_shares = net_buy_amount / px
            if new_shares > 0.0:
                lots_by_code[code].append([current_ts, new_shares])
            cash -= buy_amount
            total_purchase_fee += fee
            if total_equity > 0.0:
                total_turnover += buy_amount / total_equity
            trade_count += 1

        final_values = {}
        for code in codes:
            shares = sum(lot[1] for lot in lots_by_code[code])
            px = last_valid_price[code]
            final_values[code] = shares * px if (shares > 0.0 and pd.notna(px)) else 0.0
        final_equity = cash + sum(final_values.values())
        equity_values.append(final_equity)
        actual_weight_rows.append(
            {code: (final_values[code] / final_equity if final_equity > 0.0 else 0.0) for code in codes}
        )

    equity_curve = pd.Series(equity_values, index=price_df.index, dtype=float)
    actual_weight_df = pd.DataFrame(actual_weight_rows, index=price_df.index, columns=codes, dtype=float)
    result = {
        "equity_curve": equity_curve,
        "actual_weight_df": actual_weight_df,
        "trade_count": int(trade_count),
        "stats": compute_portfolio_metrics(equity_curve, annual_factor=float(config["annual_factor"])),
        "cost_summary": {
            "total_purchase_fee": float(total_purchase_fee),
            "total_redemption_fee": float(total_redemption_fee),
            "total_penalty_redemption_fee": float(total_penalty_redemption_fee),
            "total_fee": float(total_purchase_fee + total_redemption_fee),
            "total_turnover": float(total_turnover),
        },
    }
    if breaker is not None or vol_enabled:
        risk_summary = breaker.get_summary() if breaker is not None else {}
        if vol_enabled and len(vol_scale_history) > 0:
            risk_summary["vol_target_avg_scale"] = float(np.mean(vol_scale_history))
            risk_summary["vol_target_min_scale"] = float(np.min(vol_scale_history))
            risk_summary["vol_target_active_days"] = int(sum(1 for s in vol_scale_history if s < 1.0 - 1e-12))
        result["risk_summary"] = risk_summary
    return result
