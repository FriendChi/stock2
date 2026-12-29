import numpy as np
import pandas as pd
import pytest

from factor_mining.config import build_mining_config, resolve_purge_gap
from factor_mining.data_panel import (
    build_panel_from_long,
    build_panel_from_wide,
    compute_forward_return,
    compute_panel_fingerprint,
    load_snapshot,
    save_snapshot,
)
from factor_mining.splitter import build_mining_split


def test_long_and_wide_panel_snapshot_roundtrip(tmp_path):
    dates = pd.date_range("2022-01-01", periods=40, freq="B")
    rows = []
    for code_idx, code in enumerate(["000001", "000002", "000003"]):
        base = 1.0 + 0.1 * code_idx
        for i, dt in enumerate(dates):
            rows.append(
                {
                    "date": dt,
                    "code": code,
                    "close": base + 0.01 * i,
                    "volume": 1000.0 + 5.0 * i + code_idx * 10.0,
                }
            )
    long_df = pd.DataFrame(rows)
    panel = build_panel_from_long(long_df, target_field="close")
    assert panel.T == 40
    assert panel.N == 3
    assert panel.field_types["close"] == "price"
    assert panel.field_types["volume"] == "volume"

    meta_path = save_snapshot(panel, tmp_path)
    loaded = load_snapshot(meta_path)
    assert compute_panel_fingerprint(loaded) == compute_panel_fingerprint(panel)
    assert np.allclose(loaded.fields["close"], panel.fields["close"], equal_nan=True)

    wide_df = pd.DataFrame({"date": dates, "nav": np.linspace(1.0, 1.5, len(dates)), "linked_close": np.linspace(2.0, 2.5, len(dates))})
    wide_panel = build_panel_from_wide(wide_df, target_field="nav", code="007301")
    assert wide_panel.T == 40
    assert wide_panel.N == 1
    assert wide_panel.codes == ["007301"]


def test_forward_return_execution_lag_and_purge_gap():
    price = np.array([[100.0], [110.0], [121.0], [133.1], [146.41], [161.051]])
    ret_lag0 = compute_forward_return(price, forward_window=2, execution_lag=0)
    assert np.isclose(ret_lag0[0, 0], 121.0 / 100.0 - 1.0)
    assert np.isnan(ret_lag0[-2:, 0]).all()

    ret_lag1 = compute_forward_return(price, forward_window=2, execution_lag=1)
    assert np.isclose(ret_lag1[0, 0], 133.1 / 110.0 - 1.0)
    assert np.isnan(ret_lag1[-3:, 0]).all()

    config = build_mining_config({"label": {"forward_window": 5, "execution_lag": 1}, "split": {"min_segment_size": 30, "n_folds": 3}})
    purge_gap = resolve_purge_gap(config)
    assert purge_gap == 6
    split = build_mining_split(total_size=400, split_config=config["split"], purge_gap=purge_gap)
    assert split["dev_end"] + purge_gap == split["test_start"]
    for fold in split["folds"]:
        assert fold["train"][1] + purge_gap == fold["valid"][0]
        assert fold["valid"][1] <= split["dev_end"]
