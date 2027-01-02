import pytest

from portfolio.strategy_registry import (
    delete_strategy,
    list_strategies,
    load_strategy,
    save_strategy,
)


def test_strategy_registry_crud(tmp_path):
    reg_dir = tmp_path / "strategies"
    path, saved = save_strategy(
        strategy_id="demo_strat_v1",
        name="演示策略",
        universe={"003376": "国开债", "007339": "沪深300"},
        factors=["neg_vol_120", "risk_adj_mom_120"],
        factor_weights={"neg_vol_120": 0.6, "risk_adj_mom_120": 0.4},
        combine_method="icir_weighted_rank",
        portfolio_config={"top_k": 2, "weighting_method": "inverse_volatility", "rebalance_freq": 30},
        risk_config={"enabled": True},
        metrics_snapshot={"oos_sharpe": 2.1},
        tags=["multi_fund", "v1"],
        registry_dir=reg_dir,
    )
    assert path.exists()
    assert saved["strategy_id"] == "demo_strat_v1"

    with pytest.raises(FileExistsError):
        save_strategy(
            strategy_id="demo_strat_v1",
            name="重复策略",
            universe={},
            factors=[],
            factor_weights={},
            combine_method="equal_rank",
            portfolio_config={},
            registry_dir=reg_dir,
            overwrite=False,
        )

    loaded = load_strategy("demo_strat_v1", registry_dir=reg_dir)
    assert loaded["name"] == "演示策略"
    assert loaded["metrics_snapshot"]["oos_sharpe"] == 2.1

    items = list_strategies(registry_dir=reg_dir)
    assert len(items) == 1
    assert items[0]["strategy_id"] == "demo_strat_v1"

    delete_strategy("demo_strat_v1", registry_dir=reg_dir)
    assert list_strategies(registry_dir=reg_dir) == []


def test_strategy_registry_invalid_id(tmp_path):
    with pytest.raises(ValueError):
        save_strategy(
            strategy_id="../bad_id",
            name="非法",
            universe={},
            factors=[],
            factor_weights={},
            combine_method="equal_rank",
            portfolio_config={},
            registry_dir=tmp_path,
        )
