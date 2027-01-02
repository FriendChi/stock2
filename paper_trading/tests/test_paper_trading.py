import json

import numpy as np
import pandas as pd

from paper_trading import (
    get_account_status,
    init_account,
    load_signal_from_advice_json,
    step_paper_account,
    step_paper_portfolio,
)


def test_paper_trading_buy_sell_penalty_warning_and_idempotency(tmp_path):
    account_path, _ = init_account(
        account_name="demo",
        init_cash=10000.0,
        store_dir=tmp_path,
    )
    buy_res = step_paper_account(
        account_path=account_path,
        trade_date="2024-01-01",
        fund_code="007301",
        target_position=1.0,
        nav=1.0,
    )
    assert buy_res["action"] == "申购"
    assert np.isclose(buy_res["fee"], 15.0)
    assert np.isclose(buy_res["equity_after"], 9985.0)

    dup_res = step_paper_account(
        account_path=account_path,
        trade_date="2024-01-01",
        fund_code="007301",
        target_position=0.0,
        nav=1.0,
    )
    assert dup_res["skipped"] is True

    sell_res = step_paper_account(
        account_path=account_path,
        trade_date="2024-01-04",
        fund_code="007301",
        target_position=0.0,
        nav=1.0,
    )
    assert sell_res["action"] == "赎回"
    assert len(sell_res["penalty_warnings"]) == 1
    assert sell_res["penalty_warnings"][0]["holding_days"] == 3
    assert np.isclose(sell_res["penalty_fee"], 9985.0 * 0.015)

    status = get_account_status(account_path=account_path, as_of_date="2024-01-04")
    assert status["trade_count"] == 2
    assert status["days_tracked"] == 2
    assert np.isclose(status["total_equity"], 9985.0 * (1.0 - 0.015))


def test_paper_trading_drawdown_breaker_integration(tmp_path):
    account_path, _ = init_account(
        account_name="risk_demo",
        init_cash=10000.0,
        cost_config={"purchase_fee": 0.0, "redemption_fee_tiers": [{"max_holding_days": None, "fee_rate": 0.0}]},
        risk_config={
            "enabled": True,
            "drawdown_control": {
                "enabled": True,
                "max_drawdown_threshold": -0.10,
                "recovery_drawdown_threshold": -0.05,
                "cooldown_days": 3,
                "breaker_position_cap": 0.0,
            },
        },
        store_dir=tmp_path,
    )
    step_paper_account(account_path=account_path, trade_date="2024-01-01", fund_code="007301", target_position=1.0, nav=1.0)
    crash_res = step_paper_account(account_path=account_path, trade_date="2024-01-02", fund_code="007301", target_position=1.0, nav=0.85)
    assert crash_res["breaker_triggered"] is True
    assert crash_res["effective_target_position"] == 0.0
    assert crash_res["action"] == "赎回"
    assert np.isclose(crash_res["actual_position_after"], 0.0)


def test_load_signal_from_advice_json_reads_nav_from_wide_csv(tmp_path):
    wide_csv = tmp_path / "wide.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02"],
            "008115__cumulative_nav": [1.0, 1.05],
        }
    ).to_csv(wide_csv, index=False)
    advice_json = tmp_path / "strategy_advice_008115.json"
    advice_json.write_text(
        json.dumps(
            {
                "strategy_advice_output": {
                    "fund_code": "008115",
                    "latest_date": "2024-01-02",
                    "latest_target_position": 0.6,
                    "latest_wide_feature_path": str(wide_csv),
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    signal = load_signal_from_advice_json(advice_json)
    assert signal["fund_code"] == "008115"
    assert signal["trade_date"] == "2024-01-02"
    assert np.isclose(signal["target_position"], 0.6)
    assert np.isclose(signal["nav"], 1.05)


def test_step_paper_portfolio_rotation_and_penalty_warning(tmp_path):
    account_path, _ = init_account(
        account_name="portfolio_demo",
        init_cash=10000.0,
        store_dir=tmp_path,
    )
    res1 = step_paper_portfolio(
        account_path=account_path,
        trade_date="2024-01-01",
        target_weight_dict={"007301": 0.5, "008115": 0.5},
        nav_dict={"007301": 1.0, "008115": 1.0},
    )
    assert len(res1["orders"]) == 2
    assert np.isclose(res1["actual_weights_after"]["007301"], 0.5, atol=1e-3)
    assert np.isclose(res1["actual_weights_after"]["008115"], 0.5, atol=1e-3)

    res2 = step_paper_portfolio(
        account_path=account_path,
        trade_date="2024-01-04",
        target_weight_dict={"007301": 0.0, "008115": 1.0},
        nav_dict={"007301": 1.0, "008115": 1.0},
    )
    assert len(res2["penalty_warnings"]) == 1
    assert res2["penalty_warnings"][0]["fund_code"] == "007301"
    assert res2["actual_weights_after"]["008115"] > 0.99
    assert np.isclose(res2["actual_weights_after"]["007301"], 0.0)
