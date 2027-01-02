import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pandas as pd

from paper_trading.store import load_account, save_account
from risk_control import DrawdownBreaker, build_risk_control_config


def _resolve_redemption_fee_rate(holding_days, redemption_fee_tiers):
    holding_days = int(holding_days)
    for tier in list(redemption_fee_tiers):
        max_holding_days = tier.get("max_holding_days")
        if max_holding_days is None or holding_days < int(max_holding_days):
            return float(tier.get("fee_rate", 0.0))
    return 0.0


def _restore_breaker(risk_config, breaker_state):
    resolved_risk = build_risk_control_config(risk_config)
    dd_cfg = resolved_risk["drawdown_control"]
    breaker = DrawdownBreaker(dd_cfg)
    state = dict(breaker_state or {})
    if state.get("peak_equity") is not None:
        breaker.peak_equity = float(state["peak_equity"])
    breaker.is_triggered = bool(state.get("is_triggered", False))
    breaker.cooldown_remaining = int(state.get("cooldown_remaining", 0))
    breaker.trigger_count = int(state.get("trigger_count", 0))
    breaker.breaker_active_days = int(state.get("breaker_active_days", 0))
    return breaker


def _dump_breaker(breaker):
    return {
        "peak_equity": breaker.peak_equity,
        "is_triggered": bool(breaker.is_triggered),
        "cooldown_remaining": int(breaker.cooldown_remaining),
        "trigger_count": int(breaker.trigger_count),
        "breaker_active_days": int(breaker.breaker_active_days),
    }


def load_signal_from_advice_json(advice_path):
    path = Path(advice_path)
    if not path.exists():
        raise FileNotFoundError(f"流程6建议文件不存在: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    advice = dict(payload.get("strategy_advice_output", payload))
    fund_code = str(advice["fund_code"]).zfill(6)
    trade_date = str(advice["latest_date"])
    target_position = float(advice["latest_target_position"])

    nav = advice.get("latest_nav")
    if nav is None:
        wide_path = advice.get("latest_wide_feature_path")
        if not wide_path or not Path(wide_path).exists():
            raise ValueError("建议文件缺少 latest_nav 且无法读取 latest_wide_feature_path。")
        wide_df = pd.read_csv(wide_path)
        wide_df["date"] = pd.to_datetime(wide_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        matched = wide_df[wide_df["date"] == trade_date]
        if matched.empty:
            raise ValueError(f"宽表快照中未找到日期 {trade_date} 的净值记录。")
        nav_col = None
        for candidate_col in [f"{fund_code}__cumulative_nav", f"{fund_code}__nav", "cumulative_nav", "nav"]:
            if candidate_col in matched.columns:
                nav_col = candidate_col
                break
        if nav_col is None:
            raise ValueError(f"宽表快照中未找到基金 {fund_code} 的净值列。")
        nav = float(matched.iloc[-1][nav_col])

    return {
        "trade_date": trade_date,
        "fund_code": fund_code,
        "target_position": target_position,
        "nav": float(nav),
    }


def load_portfolio_signal_from_advice_json(advice_path):
    path = Path(advice_path)
    if not path.exists():
        raise FileNotFoundError(f"组合建议文件不存在: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    trade_date = str(payload["trade_date"])
    target_weight_dict = {str(k).zfill(6): float(v) for k, v in dict(payload["target_weight_dict"]).items()}
    nav_dict = {str(k).zfill(6): float(v) for k, v in dict(payload["nav_dict"]).items()}
    return {
        "trade_date": trade_date,
        "target_weight_dict": target_weight_dict,
        "nav_dict": nav_dict,
    }


def step_paper_account(
    account_path,
    trade_date,
    fund_code,
    target_position,
    nav,
    dry_run=False,
    min_trade_amount=1.0,
):
    account = load_account(account_path)
    trade_date = pd.Timestamp(trade_date).strftime("%Y-%m-%d")
    fund_code = str(fund_code).zfill(6)
    target_position = float(min(1.0, max(0.0, float(target_position))))
    nav = float(nav)
    if nav <= 0.0:
        raise ValueError("nav 必须大于 0。")

    existing_dates = {str(item["date"]) for item in account.get("nav_history", [])}
    if trade_date in existing_dates and not dry_run:
        last_record = next(item for item in reversed(account["nav_history"]) if str(item["date"]) == trade_date)
        return {
            "skipped": True,
            "reason": f"交易日 {trade_date} 已记账，跳过重复执行。",
            "trade_date": trade_date,
            "fund_code": fund_code,
            "equity_after": float(last_record["equity"]),
            "cash_after": float(last_record["cash"]),
            "actual_position_after": float(last_record["actual_position"]),
        }

    work_account = deepcopy(account)
    cash = float(work_account["cash"])
    lots = list(work_account.get("lots", []))
    cost_config = dict(work_account.get("cost_config", {}))
    risk_config = dict(work_account.get("risk_config", {}))

    fund_shares = sum(float(lot["shares"]) for lot in lots if str(lot["fund_code"]) == fund_code)
    other_market_value = sum(
        float(lot["shares"]) * float(lot.get("last_nav", lot["buy_nav"]))
        for lot in lots
        if str(lot["fund_code"]) != fund_code
    )
    current_fund_value = fund_shares * nav
    total_equity = cash + current_fund_value + other_market_value

    effective_target_position = target_position
    breaker_triggered = False
    breaker = None
    if bool(risk_config.get("enabled", False)) and bool(risk_config.get("drawdown_control", {}).get("enabled", True)):
        breaker = _restore_breaker(risk_config=risk_config, breaker_state=work_account.get("breaker_state"))
        breaker_triggered = breaker.update(total_equity)
        effective_target_position = breaker.apply_position_cap(target_position)

    target_value = effective_target_position * total_equity
    delta_value = target_value - current_fund_value

    purchase_fee_rate = max(0.0, float(cost_config.get("purchase_fee", 0.0)))
    redemption_fee_tiers = list(cost_config.get("redemption_fee_tiers", []))
    penalty_holding_days = int(cost_config.get("penalty_holding_days", 7))

    action = "持有"
    trade_amount = 0.0
    trade_shares = 0.0
    fee = 0.0
    penalty_fee = 0.0
    penalty_warnings = []
    current_ts = pd.Timestamp(trade_date)

    if delta_value >= float(min_trade_amount) and cash >= float(min_trade_amount):
        action = "申购"
        buy_amount = min(delta_value, cash)
        fee = buy_amount * purchase_fee_rate
        net_buy_amount = max(0.0, buy_amount - fee)
        new_shares = net_buy_amount / nav
        if new_shares > 0.0:
            lots.append(
                {
                    "fund_code": fund_code,
                    "buy_date": trade_date,
                    "shares": float(new_shares),
                    "buy_nav": nav,
                    "last_nav": nav,
                }
            )
        cash -= buy_amount
        trade_amount = float(buy_amount)
        trade_shares = float(new_shares)
    elif delta_value <= -float(min_trade_amount) and fund_shares > 1e-12:
        action = "赎回"
        shares_to_sell = min(abs(delta_value) / nav, fund_shares)
        remaining = shares_to_sell
        updated_lots = []
        for lot in lots:
            if str(lot["fund_code"]) != fund_code or remaining <= 1e-12:
                updated_lots.append(lot)
                continue
            lot_shares = float(lot["shares"])
            sell_shares = min(remaining, lot_shares)
            holding_days = max(0, int((current_ts - pd.Timestamp(lot["buy_date"])).days))
            rate = _resolve_redemption_fee_rate(holding_days=holding_days, redemption_fee_tiers=redemption_fee_tiers)
            gross_proceeds = sell_shares * nav
            lot_fee = gross_proceeds * rate
            cash += gross_proceeds - lot_fee
            fee += lot_fee
            trade_amount += gross_proceeds
            trade_shares += sell_shares
            if holding_days < penalty_holding_days and rate > 0.0:
                penalty_fee += lot_fee
                penalty_warnings.append(
                    {
                        "fund_code": fund_code,
                        "buy_date": str(lot["buy_date"]),
                        "holding_days": holding_days,
                        "sell_shares": float(sell_shares),
                        "fee_rate": float(rate),
                        "penalty_fee": float(lot_fee),
                    }
                )
            remaining -= sell_shares
            if lot_shares - sell_shares > 1e-12:
                kept_lot = dict(lot)
                kept_lot["shares"] = float(lot_shares - sell_shares)
                kept_lot["last_nav"] = nav
                updated_lots.append(kept_lot)
        lots = updated_lots

    for lot in lots:
        if str(lot["fund_code"]) == fund_code:
            lot["last_nav"] = nav

    final_fund_shares = sum(float(lot["shares"]) for lot in lots if str(lot["fund_code"]) == fund_code)
    final_other_value = sum(
        float(lot["shares"]) * float(lot.get("last_nav", lot["buy_nav"]))
        for lot in lots
        if str(lot["fund_code"]) != fund_code
    )
    equity_after = cash + final_fund_shares * nav + final_other_value
    actual_position_after = (final_fund_shares * nav / equity_after) if equity_after > 0.0 else 0.0

    trade_record = {
        "date": trade_date,
        "fund_code": fund_code,
        "action": action,
        "nav": nav,
        "raw_target_position": target_position,
        "effective_target_position": effective_target_position,
        "trade_amount": float(trade_amount),
        "trade_shares": float(trade_shares),
        "fee": float(fee),
        "penalty_fee": float(penalty_fee),
        "breaker_triggered": bool(breaker_triggered),
    }

    if not dry_run:
        work_account["cash"] = float(cash)
        work_account["lots"] = lots
        if breaker is not None:
            work_account["breaker_state"] = _dump_breaker(breaker)
        if action != "持有":
            work_account["trades"].append(trade_record)
        work_account["nav_history"].append(
            {
                "date": trade_date,
                "equity": float(equity_after),
                "cash": float(cash),
                "actual_position": float(actual_position_after),
                "cum_return": float(equity_after / float(work_account["init_cash"]) - 1.0),
            }
        )
        save_account(account=work_account, account_path=account_path)

    return {
        "skipped": False,
        "dry_run": bool(dry_run),
        "trade_date": trade_date,
        "fund_code": fund_code,
        "action": action,
        "nav": nav,
        "raw_target_position": target_position,
        "effective_target_position": effective_target_position,
        "trade_amount": float(trade_amount),
        "trade_shares": float(trade_shares),
        "fee": float(fee),
        "penalty_fee": float(penalty_fee),
        "penalty_warnings": penalty_warnings,
        "breaker_triggered": bool(breaker_triggered),
        "equity_after": float(equity_after),
        "cash_after": float(cash),
        "actual_position_after": float(actual_position_after),
    }


def step_paper_portfolio(
    account_path,
    trade_date,
    target_weight_dict,
    nav_dict,
    dry_run=False,
    min_trade_amount=1.0,
):
    account = load_account(account_path)
    trade_date = pd.Timestamp(trade_date).strftime("%Y-%m-%d")
    normalized_targets = {str(code).zfill(6): float(min(1.0, max(0.0, float(w)))) for code, w in dict(target_weight_dict).items()}
    normalized_navs = {str(code).zfill(6): float(px) for code, px in dict(nav_dict).items()}

    existing_dates = {str(item["date"]) for item in account.get("nav_history", [])}
    if trade_date in existing_dates and not dry_run:
        last_record = next(item for item in reversed(account["nav_history"]) if str(item["date"]) == trade_date)
        return {
            "skipped": True,
            "reason": f"交易日 {trade_date} 已记账，跳过重复执行。",
            "trade_date": trade_date,
            "equity_after": float(last_record["equity"]),
            "cash_after": float(last_record["cash"]),
        }

    work_account = deepcopy(account)
    cash = float(work_account["cash"])
    lots = list(work_account.get("lots", []))
    cost_config = dict(work_account.get("cost_config", {}))
    risk_config = dict(work_account.get("risk_config", {}))

    all_codes = sorted(set(normalized_targets.keys()) | {str(lot["fund_code"]).zfill(6) for lot in lots})
    for lot in lots:
        code = str(lot["fund_code"]).zfill(6)
        if code in normalized_navs and normalized_navs[code] > 0.0:
            lot["last_nav"] = normalized_navs[code]

    holding_values = {}
    for code in all_codes:
        shares = sum(float(lot["shares"]) for lot in lots if str(lot["fund_code"]).zfill(6) == code)
        px = normalized_navs.get(code)
        if px is None:
            matching_lots = [lot for lot in lots if str(lot["fund_code"]).zfill(6) == code]
            px = float(matching_lots[-1].get("last_nav", matching_lots[-1]["buy_nav"])) if matching_lots else 0.0
        holding_values[code] = shares * px
    total_equity = cash + sum(holding_values.values())

    effective_targets = {code: float(normalized_targets.get(code, 0.0)) for code in all_codes}
    total_target_weight = sum(effective_targets.values())
    if total_target_weight > 1.0 + 1e-12:
        effective_targets = {code: w / total_target_weight for code, w in effective_targets.items()}
        total_target_weight = 1.0

    breaker_triggered = False
    breaker = None
    if bool(risk_config.get("enabled", False)) and bool(risk_config.get("drawdown_control", {}).get("enabled", True)):
        breaker = _restore_breaker(risk_config=risk_config, breaker_state=work_account.get("breaker_state"))
        breaker_triggered = breaker.update(total_equity)
        capped_total = breaker.apply_position_cap(total_target_weight)
        if total_target_weight > 1e-12 and capped_total < total_target_weight:
            scale = capped_total / total_target_weight
            effective_targets = {code: w * scale for code, w in effective_targets.items()}

    purchase_fee_rate = max(0.0, float(cost_config.get("purchase_fee", 0.0)))
    redemption_fee_tiers = list(cost_config.get("redemption_fee_tiers", []))
    penalty_holding_days = int(cost_config.get("penalty_holding_days", 7))
    current_ts = pd.Timestamp(trade_date)

    deltas = {}
    for code in all_codes:
        if code not in normalized_navs or normalized_navs[code] <= 0.0:
            deltas[code] = 0.0
            continue
        deltas[code] = effective_targets[code] * total_equity - holding_values[code]

    orders = []
    penalty_warnings = []
    total_fee = 0.0
    total_penalty_fee = 0.0

    for code in all_codes:
        delta_val = deltas[code]
        if delta_val > -float(min_trade_amount):
            continue
        nav = normalized_navs[code]
        fund_shares = sum(float(lot["shares"]) for lot in lots if str(lot["fund_code"]).zfill(6) == code)
        if fund_shares <= 1e-12:
            continue
        shares_to_sell = min(abs(delta_val) / nav, fund_shares)
        remaining = shares_to_sell
        updated_lots = []
        sold_amount = 0.0
        sold_shares = 0.0
        order_fee = 0.0
        order_penalty = 0.0
        for lot in lots:
            if str(lot["fund_code"]).zfill(6) != code or remaining <= 1e-12:
                updated_lots.append(lot)
                continue
            lot_shares = float(lot["shares"])
            sell_shares = min(remaining, lot_shares)
            holding_days = max(0, int((current_ts - pd.Timestamp(lot["buy_date"])).days))
            rate = _resolve_redemption_fee_rate(holding_days=holding_days, redemption_fee_tiers=redemption_fee_tiers)
            gross_proceeds = sell_shares * nav
            lot_fee = gross_proceeds * rate
            cash += gross_proceeds - lot_fee
            sold_amount += gross_proceeds
            sold_shares += sell_shares
            order_fee += lot_fee
            if holding_days < penalty_holding_days and rate > 0.0:
                order_penalty += lot_fee
                penalty_warnings.append(
                    {
                        "fund_code": code,
                        "buy_date": str(lot["buy_date"]),
                        "holding_days": holding_days,
                        "sell_shares": float(sell_shares),
                        "fee_rate": float(rate),
                        "penalty_fee": float(lot_fee),
                    }
                )
            remaining -= sell_shares
            if lot_shares - sell_shares > 1e-12:
                kept_lot = dict(lot)
                kept_lot["shares"] = float(lot_shares - sell_shares)
                kept_lot["last_nav"] = nav
                updated_lots.append(kept_lot)
        lots = updated_lots
        total_fee += order_fee
        total_penalty_fee += order_penalty
        orders.append(
            {
                "date": trade_date,
                "fund_code": code,
                "action": "赎回",
                "nav": nav,
                "trade_amount": float(sold_amount),
                "trade_shares": float(sold_shares),
                "fee": float(order_fee),
                "penalty_fee": float(order_penalty),
            }
        )

    for code in all_codes:
        delta_val = deltas[code]
        if delta_val < float(min_trade_amount) or cash < float(min_trade_amount):
            continue
        nav = normalized_navs[code]
        buy_amount = min(delta_val, cash)
        order_fee = buy_amount * purchase_fee_rate
        net_buy = max(0.0, buy_amount - order_fee)
        new_shares = net_buy / nav
        if new_shares > 0.0:
            lots.append(
                {
                    "fund_code": code,
                    "buy_date": trade_date,
                    "shares": float(new_shares),
                    "buy_nav": nav,
                    "last_nav": nav,
                }
            )
        cash -= buy_amount
        total_fee += order_fee
        orders.append(
            {
                "date": trade_date,
                "fund_code": code,
                "action": "申购",
                "nav": nav,
                "trade_amount": float(buy_amount),
                "trade_shares": float(new_shares),
                "fee": float(order_fee),
                "penalty_fee": 0.0,
            }
        )

    final_values = {}
    for code in all_codes:
        shares = sum(float(lot["shares"]) for lot in lots if str(lot["fund_code"]).zfill(6) == code)
        px = normalized_navs.get(code)
        if px is None:
            matching_lots = [lot for lot in lots if str(lot["fund_code"]).zfill(6) == code]
            px = float(matching_lots[-1].get("last_nav", matching_lots[-1]["buy_nav"])) if matching_lots else 0.0
        final_values[code] = shares * px
    equity_after = cash + sum(final_values.values())
    actual_weights_after = {code: (final_values[code] / equity_after if equity_after > 0.0 else 0.0) for code in all_codes}

    if not dry_run:
        work_account["cash"] = float(cash)
        work_account["lots"] = lots
        if breaker is not None:
            work_account["breaker_state"] = _dump_breaker(breaker)
        work_account["trades"].extend(orders)
        work_account["nav_history"].append(
            {
                "date": trade_date,
                "equity": float(equity_after),
                "cash": float(cash),
                "actual_position": float(sum(actual_weights_after.values())),
                "cum_return": float(equity_after / float(work_account["init_cash"]) - 1.0),
            }
        )
        save_account(account=work_account, account_path=account_path)

    return {
        "skipped": False,
        "dry_run": bool(dry_run),
        "trade_date": trade_date,
        "orders": orders,
        "total_fee": float(total_fee),
        "total_penalty_fee": float(total_penalty_fee),
        "penalty_warnings": penalty_warnings,
        "breaker_triggered": bool(breaker_triggered),
        "equity_after": float(equity_after),
        "cash_after": float(cash),
        "actual_weights_after": actual_weights_after,
    }


def get_account_status(account_path, as_of_date=None):
    account = load_account(account_path)
    as_of_ts = pd.Timestamp(as_of_date) if as_of_date is not None else pd.Timestamp(datetime.today().strftime("%Y-%m-%d"))
    init_cash = float(account["init_cash"])
    cash = float(account["cash"])
    lots = list(account.get("lots", []))
    nav_history = list(account.get("nav_history", []))

    market_value = sum(float(lot["shares"]) * float(lot.get("last_nav", lot["buy_nav"])) for lot in lots)
    total_equity = cash + market_value
    cum_return = float(total_equity / init_cash - 1.0) if init_cash > 0.0 else 0.0

    max_drawdown = 0.0
    if len(nav_history) > 0:
        equities = pd.Series([float(item["equity"]) for item in nav_history], dtype=float)
        drawdowns = equities / equities.cummax() - 1.0
        max_drawdown = float(drawdowns.min())

    lot_details = []
    for lot in lots:
        holding_days = max(0, int((as_of_ts - pd.Timestamp(lot["buy_date"])).days))
        lot_details.append(
            {
                "fund_code": str(lot["fund_code"]),
                "buy_date": str(lot["buy_date"]),
                "shares": float(lot["shares"]),
                "buy_nav": float(lot["buy_nav"]),
                "last_nav": float(lot.get("last_nav", lot["buy_nav"])),
                "holding_days": holding_days,
                "under_7d_penalty": bool(holding_days < int(account.get("cost_config", {}).get("penalty_holding_days", 7))),
            }
        )

    return {
        "account_name": str(account["account_name"]),
        "init_cash": init_cash,
        "cash": cash,
        "market_value": float(market_value),
        "total_equity": float(total_equity),
        "cum_return": cum_return,
        "max_drawdown": max_drawdown,
        "trade_count": int(len(account.get("trades", []))),
        "days_tracked": int(len(nav_history)),
        "breaker_triggered": bool(account.get("breaker_state", {}).get("is_triggered", False)),
        "lots": lot_details,
    }
