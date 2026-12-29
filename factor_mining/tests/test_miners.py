import numpy as np
import pandas as pd

from factor_mining.config import build_mining_config
from factor_mining.evaluator import build_evaluator
from factor_mining.miners import build_miner, finalize_mining
from factor_mining.types import FIELD_TYPE_PRICE, FIELD_TYPE_RATIO, FIELD_TYPE_VOLUME, FactorPanel


def _make_panel(seed=33, t_size=400, n_assets=6):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=t_size, freq="B").to_numpy(dtype="datetime64[ns]")
    signal = np.zeros((t_size, n_assets))
    for t in range(1, t_size):
        signal[t] = 0.85 * signal[t - 1] + rng.normal(0.0, 1.0, size=n_assets)
    ret = 0.005 * np.roll(signal, 1, axis=0) + rng.normal(0.0, 0.01, size=(t_size, n_assets))
    ret[0] = 0.0
    close = np.exp(np.cumsum(ret, axis=0)) * 100.0
    volume = rng.uniform(100.0, 500.0, size=(t_size, n_assets))
    return FactorPanel(
        dates=dates,
        codes=[f"A{i:02d}" for i in range(n_assets)],
        fields={"close": close, "volume": volume, "signal": signal},
        field_types={"close": FIELD_TYPE_PRICE, "volume": FIELD_TYPE_VOLUME, "signal": FIELD_TYPE_RATIO},
        target_field="close",
    )


def test_template_miner_dedup_and_discovery():
    panel = _make_panel()
    config = build_mining_config(
        {
            "mode": "cross_sectional",
            "split": {"min_segment_size": 30, "n_folds": 3},
            "template": {"windows": [5, 10]},
            "evaluator": {"min_assets": 4, "n_groups": 4},
        }
    )
    evaluator = build_evaluator(panel, config)
    miner = build_miner("template", evaluator, config)
    candidates = miner.build_candidates()
    assert len(candidates) > 10
    records = miner.mine()
    summary = finalize_mining(evaluator, records, config)
    assert summary["trials"] == len(candidates)
    assert len(summary["selected"]) >= 1


def test_gp_miner_reproducible_and_respects_depth():
    panel = _make_panel()
    config = build_mining_config(
        {
            "mode": "time_series",
            "seed": 123,
            "split": {"min_segment_size": 30, "n_folds": 3},
            "ast": {"max_depth": 3, "max_nodes": 7, "windows": [5, 10, 20]},
            "gp": {"population_size": 16, "generations": 3, "elite_size": 2, "patience": 3},
        }
    )
    eval_a = build_evaluator(panel, config)
    miner_a = build_miner("gp", eval_a, config)
    res_a = finalize_mining(eval_a, miner_a.mine(), config)

    eval_b = build_evaluator(panel, config)
    miner_b = build_miner("gp", eval_b, config)
    res_b = finalize_mining(eval_b, miner_b.mine(), config)

    assert res_a["trials"] == res_b["trials"]
    assert [r["hash"] for r in res_a["selected"]] == [r["hash"] for r in res_b["selected"]]
    for rec in eval_a.record_cache.values():
        assert rec["depth"] <= 3
        assert rec["node_count"] <= 7


def test_gp_miner_multiprocess_matches_single_process():
    panel = _make_panel()
    base_override = {
        "mode": "time_series",
        "seed": 123,
        "split": {"min_segment_size": 30, "n_folds": 3},
        "ast": {"max_depth": 3, "max_nodes": 7, "windows": [5, 10, 20]},
        "gp": {"population_size": 16, "generations": 3, "elite_size": 2, "patience": 3, "n_jobs": 1},
    }
    config_single = build_mining_config(base_override)
    eval_single = build_evaluator(panel, config_single)
    res_single = finalize_mining(eval_single, build_miner("gp", eval_single, config_single).mine(), config_single)

    mp_override = dict(base_override, gp={**base_override["gp"], "n_jobs": 2})
    config_mp = build_mining_config(mp_override)
    eval_mp = build_evaluator(panel, config_mp)
    res_mp = finalize_mining(eval_mp, build_miner("gp", eval_mp, config_mp).mine(), config_mp)

    assert res_mp["trials"] == res_single["trials"]
    assert res_mp["stage_counts"] == res_single["stage_counts"]
    assert [r["hash"] for r in res_mp["selected"]] == [r["hash"] for r in res_single["selected"]]


def test_gp_miner_parallel_population_eval_matches_serial():
    from concurrent.futures import ThreadPoolExecutor

    from factor_mining.miners import gp_miner

    panel = _make_panel()
    config = build_mining_config(
        {
            "mode": "time_series",
            "seed": 123,
            "split": {"min_segment_size": 30, "n_folds": 3},
            "ast": {"max_depth": 3, "max_nodes": 7, "windows": [5, 10, 20]},
            "gp": {"population_size": 12, "generations": 2, "elite_size": 2, "patience": 2, "n_jobs": 1},
        }
    )
    eval_serial = build_evaluator(panel, config)
    miner_serial = build_miner("gp", eval_serial, config)
    population = miner_serial._init_population()
    serial_result = miner_serial._evaluate_population(population, executor=None)

    eval_parallel = build_evaluator(panel, config)
    miner_parallel = build_miner("gp", eval_parallel, config)
    gp_miner._init_worker(eval_parallel.panel, eval_parallel.config, eval_parallel.reference_values)
    with ThreadPoolExecutor(max_workers=2) as executor:
        parallel_result = miner_parallel._evaluate_population(population, executor=executor)

    assert eval_parallel.trial_count == eval_serial.trial_count
    assert [rec["hash"] for _, rec in parallel_result] == [rec["hash"] for _, rec in serial_result]
    assert [rec["fitness"] for _, rec in parallel_result] == [rec["fitness"] for _, rec in serial_result]
