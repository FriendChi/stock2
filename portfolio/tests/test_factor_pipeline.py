import numpy as np
import pandas as pd

from paper_trading.runner import main as paper_main
from portfolio.factor_pipeline import (
    COMBINE_METHOD_LIST,
    build_cross_sectional_factors,
    combine_factors,
    deduplicate_factors_by_corr,
    export_latest_portfolio_advice,
    run_kaggle_leaderboard,
    screen_factors_in_sample,
)


def _make_synthetic_price_df(n_days=260, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_days, freq="B")
    drifts = [0.0008, 0.0005, 0.0003, 0.0001, -0.0002, -0.0004]
    vols = [0.005, 0.008, 0.012, 0.015, 0.020, 0.025]
    data = {}
    for idx, (mu, sigma) in enumerate(zip(drifts, vols)):
        rets = rng.normal(loc=mu, scale=sigma, size=n_days)
        data[f"00000{idx + 1}"] = np.cumprod(1.0 + rets)
    return pd.DataFrame(data, index=dates)


def test_deduplicate_factors_by_corr():
    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    cols = ["A", "B", "C", "D", "E"]
    rng = np.random.default_rng(7)
    base = pd.DataFrame(rng.normal(size=(30, 5)), index=dates, columns=cols)
    dup = base * 2.0 + 0.01 * rng.normal(size=(30, 5))
    orth = pd.DataFrame(rng.normal(size=(30, 5)), index=dates, columns=cols)

    factor_dict = {"f_top": base, "f_dup": dup, "f_orth": orth}
    screen_df = pd.DataFrame(
        [
            {"factor": "f_top", "icir": 0.40, "ic_mean": 0.12, "passed": True},
            {"factor": "f_dup", "icir": 0.35, "ic_mean": 0.11, "passed": True},
            {"factor": "f_orth", "icir": 0.20, "ic_mean": 0.06, "passed": True},
        ]
    )
    kept, corr_mat, dropped_log = deduplicate_factors_by_corr(factor_dict, screen_df, max_abs_corr=0.70)
    assert kept == ["f_top", "f_orth"]
    assert len(dropped_log) == 1
    assert dropped_log[0]["factor"] == "f_dup"
    assert dropped_log[0]["dropped_by"] == "f_top"
    assert corr_mat.loc["f_top", "f_dup"] > 0.9


def test_combine_factors_all_methods():
    price_df = _make_synthetic_price_df(n_days=160)
    factor_dict = build_cross_sectional_factors(price_df, windows=(10, 20))
    screen_df, _ = screen_factors_in_sample(factor_dict, price_df, forward_window=10, min_icir=-10.0)
    names = screen_df["factor"].head(3).tolist()
    for method in COMBINE_METHOD_LIST:
        score_df, weights = combine_factors(factor_dict, names, method=method, is_metrics_df=screen_df)
        assert list(score_df.columns) == list(price_df.columns)
        assert len(score_df) == len(price_df)
        assert np.isclose(sum(weights.values()), 1.0)


def test_run_kaggle_leaderboard_end_to_end():
    price_df = _make_synthetic_price_df(n_days=260)
    res = run_kaggle_leaderboard(
        price_df=price_df,
        split_ratio=0.7,
        forward_window=10,
        min_icir=0.05,
        max_abs_corr=0.70,
        combine_methods=["equal_rank", "icir_weighted_rank"],
        benchmark_code="000001",
    )
    assert len(res["kept_factors"]) >= 1
    lb = res["leaderboard"]
    assert not lb.empty
    assert {"submission", "cv_rank", "private_rank", "shake_up", "is_sharpe", "oos_sharpe"}.issubset(set(lb.columns))
    assert any(lb["is_benchmark"])


def test_export_advice_and_paper_trading_step_portfolio(tmp_path):
    price_df = _make_synthetic_price_df(n_days=260)
    advice_path = tmp_path / "latest_advice.json"
    payload = export_latest_portfolio_advice(
        price_df=price_df,
        split_ratio=0.7,
        forward_window=10,
        min_icir=0.05,
        output_path=advice_path,
    )
    assert advice_path.exists()
    assert len(payload["target_weight_dict"]) == len(price_df.columns)

    store_dir = str(tmp_path / "accounts")
    assert paper_main(["init", "--account", "demo_port", "--init-cash", "10000", "--enable-risk", "--store-dir", store_dir]) == 0
    assert paper_main(["step-portfolio", "--account", "demo_port", "--advice-path", str(advice_path), "--store-dir", store_dir]) == 0
    assert paper_main(["status", "--account", "demo_port", "--as-of-date", payload["trade_date"], "--store-dir", store_dir]) == 0
