import json
import numpy as np
import pandas as pd

from factor_mining.registry import FactorRegistry
from factor_mining.runner import main as cli_main


def test_cli_end_to_end_and_registry(tmp_path):
    rng = np.random.default_rng(99)
    t_size, n_assets = 360, 5
    dates = pd.date_range("2020-01-01", periods=t_size, freq="B")
    signal = np.zeros((t_size, n_assets))
    for t in range(1, t_size):
        signal[t] = 0.85 * signal[t - 1] + rng.normal(0.0, 1.0, size=n_assets)
    ret = 0.005 * np.roll(signal, 1, axis=0) + rng.normal(0.0, 0.01, size=(t_size, n_assets))
    ret[0] = 0.0
    close = np.exp(np.cumsum(ret, axis=0)) * 100.0

    rows = []
    for a in range(n_assets):
        code = f"F{a:03d}"
        for t, dt in enumerate(dates):
            rows.append({"date": dt, "code": code, "close": close[t, a], "signal": signal[t, a]})
    csv_path = tmp_path / "panel.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    snap_dir = tmp_path / "snaps"
    meta_path = cli_main(
        [
            "build-snapshot",
            "--input",
            str(csv_path),
            "--layout",
            "long",
            "--target-field",
            "close",
            "--field-types",
            "close=price,signal=ratio",
            "--output-dir",
            str(snap_dir),
        ]
    )
    assert meta_path.exists()

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "split": {"min_segment_size": 30, "n_folds": 3},
                "template": {"windows": [5, 10]},
                "gp": {"population_size": 12, "generations": 2, "elite_size": 2, "patience": 2},
                "evaluator": {"min_assets": 4, "n_groups": 4},
            }
        ),
        encoding="utf-8",
    )
    db_path = tmp_path / "registry.sqlite"

    res_tpl = cli_main(
        [
            "mine-template",
            "--snapshot",
            str(meta_path),
            "--mode",
            "cross_sectional",
            "--registry",
            str(db_path),
            "--config",
            str(cfg_path),
            "--quiet",
        ]
    )
    assert len(res_tpl["saved_ids"]) >= 1

    cli_main(
        [
            "mine-gp",
            "--snapshot",
            str(meta_path),
            "--mode",
            "cross_sectional",
            "--registry",
            str(db_path),
            "--config",
            str(cfg_path),
            "--warm-start",
            "--quiet",
        ]
    )

    listed = cli_main(["list-factors", "--registry", str(db_path), "--mode", "cross_sectional"])
    assert len(listed) >= 1
    shown = cli_main(["show-factor", "--registry", str(db_path), "--factor-id", listed[0]["factor_id"]])
    assert shown["factor_id"] == listed[0]["factor_id"]

    export_dir = tmp_path / "export"
    parquet_path, export_meta_path = cli_main(
        [
            "export-factors",
            "--snapshot",
            str(meta_path),
            "--output-dir",
            str(export_dir),
            "--registry",
            str(db_path),
            "--mode",
            "cross_sectional",
        ]
    )
    assert parquet_path.exists() and export_meta_path.exists()
    exported_df = pd.read_parquet(parquet_path)
    assert listed[0]["factor_id"] in exported_df.columns

    tradition_dir = tmp_path / "export_tradition"
    trad_parquet, trad_selection = cli_main(
        [
            "export-factors",
            "--snapshot",
            str(meta_path),
            "--output-dir",
            str(tradition_dir),
            "--registry",
            str(db_path),
            "--mode",
            "cross_sectional",
            "--format",
            "tradition",
            "--fund-code",
            "F000",
        ]
    )
    assert trad_parquet.exists() and trad_selection.exists()
    selection_input = json.loads(trad_selection.read_text(encoding="utf-8"))
    selection_output = selection_input["factor_selection_output"]
    assert selection_input["path_code"] == "fm0000"
    assert selection_output["fund_code"] == "F000"
    assert selection_output["target_nav_column"] == "close"
    assert selection_output["preprocess_path"] == str(trad_parquet.resolve())
    selected_records = [rec for rec in selection_output["record_dict"].values() if rec.get("selected")]
    assert len(selected_records) == len(listed)
    trad_df = pd.read_parquet(trad_parquet)
    assert "date" in trad_df.columns and "close" in trad_df.columns
    for rec in selected_records:
        assert rec["candidate_label"] in trad_df.columns

    re_res = cli_main(
        [
            "reevaluate",
            "--snapshot",
            str(meta_path),
            "--mode",
            "cross_sectional",
            "--segment",
            "test",
            "--registry",
            str(db_path),
            "--config",
            str(cfg_path),
        ]
    )
    assert len(re_res) >= 1
    with FactorRegistry(db_path) as registry:
        assert len(registry.list_evaluations(listed[0]["factor_id"])) == 1
