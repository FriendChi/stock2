from datetime import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from factor_mining.types import STATUS_LIST


def _json_dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


class FactorRegistry:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.values_dir = self.db_path.parent / "factor_values"
        self.values_dir.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        self._conn.close()

    def _init_schema(self):
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS mining_runs (
                run_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                miner TEXT NOT NULL,
                snapshot_fingerprint TEXT NOT NULL,
                config_json TEXT NOT NULL,
                seed INTEGER NOT NULL,
                n_trials INTEGER NOT NULL,
                l2_passed INTEGER NOT NULL,
                saved_count INTEGER NOT NULL,
                stage_counts_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS factors (
                factor_id TEXT PRIMARY KEY,
                structure_hash TEXT NOT NULL,
                mode TEXT NOT NULL,
                expression TEXT NOT NULL,
                ast_json TEXT NOT NULL,
                fields_json TEXT NOT NULL,
                post_process_json TEXT NOT NULL,
                direction INTEGER NOT NULL,
                status TEXT NOT NULL,
                fitness REAL NOT NULL,
                train_ic REAL,
                valid_ic_mean REAL,
                valid_icir REAL,
                p_value REAL,
                max_ref_corr REAL,
                metrics_json TEXT NOT NULL,
                run_id TEXT NOT NULL,
                snapshot_fingerprint TEXT NOT NULL,
                values_path TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS factor_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                factor_id TEXT NOT NULL,
                snapshot_fingerprint TEXT NOT NULL,
                segment_name TEXT NOT NULL,
                ic REAL,
                z_score REAL,
                p_value REAL,
                metrics_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def record_run(self, run_id, mode, miner, snapshot_fingerprint, config, seed, summary, saved_count):
        now = datetime.now().isoformat(timespec="seconds")
        self._conn.execute(
            """
            INSERT OR REPLACE INTO mining_runs (
                run_id, mode, miner, snapshot_fingerprint, config_json, seed,
                n_trials, l2_passed, saved_count, stage_counts_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(run_id),
                str(mode),
                str(miner),
                str(snapshot_fingerprint),
                _json_dumps(config),
                int(seed),
                int(summary["trials"]),
                int(summary["l2_passed_count"]),
                int(saved_count),
                _json_dumps(summary["stage_counts"]),
                now,
            ),
        )
        self._conn.commit()

    def save_factors(self, record_list, run_id, snapshot_fingerprint, post_process_config):
        now = datetime.now().isoformat(timespec="seconds")
        saved_ids = []
        for record in record_list:
            factor_id = f"{record['mode']}_{record['hash'][:16]}"
            values_path = None
            if record.get("values") is not None:
                path = self.values_dir / f"{factor_id}.npy"
                np.save(path, np.asarray(record["values"], dtype=np.float32))
                values_path = str(path.resolve())
            metrics = dict(record.get("metrics", {}))
            self._conn.execute(
                """
                INSERT OR REPLACE INTO factors (
                    factor_id, structure_hash, mode, expression, ast_json, fields_json,
                    post_process_json, direction, status, fitness, train_ic, valid_ic_mean,
                    valid_icir, p_value, max_ref_corr, metrics_json, run_id,
                    snapshot_fingerprint, values_path, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    factor_id,
                    str(record["hash"]),
                    str(record["mode"]),
                    str(record["expression"]),
                    _json_dumps(record["ast"]),
                    _json_dumps(record["fields"]),
                    _json_dumps(post_process_config),
                    int(record["direction"]),
                    str(record.get("status", "candidate")),
                    float(record["fitness"]),
                    metrics.get("train_ic"),
                    metrics.get("valid_ic_mean"),
                    metrics.get("valid_icir"),
                    metrics.get("p_value"),
                    metrics.get("max_ref_corr"),
                    _json_dumps(metrics),
                    str(run_id),
                    str(snapshot_fingerprint),
                    values_path,
                    now,
                    now,
                ),
            )
            saved_ids.append(factor_id)
        self._conn.commit()
        return saved_ids

    def _row_to_dict(self, row):
        if row is None:
            return None
        return {
            "factor_id": row["factor_id"],
            "structure_hash": row["structure_hash"],
            "mode": row["mode"],
            "expression": row["expression"],
            "ast": json.loads(row["ast_json"]),
            "fields": json.loads(row["fields_json"]),
            "post_process": json.loads(row["post_process_json"]),
            "direction": int(row["direction"]),
            "status": row["status"],
            "fitness": float(row["fitness"]),
            "train_ic": row["train_ic"],
            "valid_ic_mean": row["valid_ic_mean"],
            "valid_icir": row["valid_icir"],
            "p_value": row["p_value"],
            "max_ref_corr": row["max_ref_corr"],
            "metrics": json.loads(row["metrics_json"]),
            "run_id": row["run_id"],
            "snapshot_fingerprint": row["snapshot_fingerprint"],
            "values_path": row["values_path"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_factors(self, mode=None, status=None, limit=50):
        clause_list = []
        param_list = []
        if mode is not None:
            clause_list.append("mode = ?")
            param_list.append(str(mode))
        if status is not None:
            clause_list.append("status = ?")
            param_list.append(str(status))
        where_sql = f"WHERE {' AND '.join(clause_list)}" if len(clause_list) > 0 else ""
        rows = self._conn.execute(
            f"SELECT * FROM factors {where_sql} ORDER BY fitness DESC, factor_id ASC LIMIT ?",
            (*param_list, int(limit)),
        ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def get_factor(self, factor_id):
        row = self._conn.execute("SELECT * FROM factors WHERE factor_id = ?", (str(factor_id),)).fetchone()
        return self._row_to_dict(row)

    def update_status(self, factor_id, status):
        if str(status) not in STATUS_LIST:
            raise ValueError(f"未支持的状态: {status}")
        now = datetime.now().isoformat(timespec="seconds")
        self._conn.execute(
            "UPDATE factors SET status = ?, updated_at = ? WHERE factor_id = ?",
            (str(status), now, str(factor_id)),
        )
        self._conn.commit()

    def load_reference_values(self, mode, snapshot_fingerprint=None, status_list=None):
        clause_list = ["mode = ?", "values_path IS NOT NULL"]
        param_list = [str(mode)]
        if snapshot_fingerprint is not None:
            clause_list.append("snapshot_fingerprint = ?")
            param_list.append(str(snapshot_fingerprint))
        if status_list is not None and len(status_list) > 0:
            placeholders = ",".join("?" for _ in status_list)
            clause_list.append(f"status IN ({placeholders})")
            param_list.extend(str(item) for item in status_list)
        rows = self._conn.execute(
            f"SELECT factor_id, values_path FROM factors WHERE {' AND '.join(clause_list)}",
            tuple(param_list),
        ).fetchall()
        reference_dict = {}
        for row in rows:
            path = Path(row["values_path"])
            if path.exists():
                reference_dict[row["factor_id"]] = np.load(path)
        return reference_dict

    def record_evaluation(self, factor_id, snapshot_fingerprint, segment_name, result):
        now = datetime.now().isoformat(timespec="seconds")
        self._conn.execute(
            """
            INSERT INTO factor_evaluations (
                factor_id, snapshot_fingerprint, segment_name, ic, z_score, p_value, metrics_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(factor_id),
                str(snapshot_fingerprint),
                str(segment_name),
                result.get("ic"),
                result.get("z_score"),
                result.get("p_value"),
                _json_dumps(result),
                now,
            ),
        )
        self._conn.commit()

    def list_evaluations(self, factor_id):
        rows = self._conn.execute(
            "SELECT * FROM factor_evaluations WHERE factor_id = ? ORDER BY id DESC",
            (str(factor_id),),
        ).fetchall()
        return [dict(row) for row in rows]

    def export_factors(self, panel, output_dir, mode=None, status=None, top_k=20):
        from factor_mining import ast_engine
        from factor_mining.evaluator import compute_factor_values

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        factor_list = self.list_factors(mode=mode, status=status, limit=int(top_k))
        dates = pd.to_datetime(panel.dates)
        records_meta = []
        frame_dict = {}
        for factor in factor_list:
            node = ast_engine.from_dict(factor["ast"])
            values = compute_factor_values(node, panel.fields, factor["post_process"]) * int(factor["direction"])
            frame_dict[factor["factor_id"]] = values
            records_meta.append(
                {
                    "factor_id": factor["factor_id"],
                    "expression": factor["expression"],
                    "ast": factor["ast"],
                    "fields": factor["fields"],
                    "post_process": factor["post_process"],
                    "direction": factor["direction"],
                    "mode": factor["mode"],
                    "status": factor["status"],
                    "fitness": factor["fitness"],
                    "metrics": factor["metrics"],
                }
            )
        if panel.N == 1:
            export_df = pd.DataFrame({"date": dates})
            for factor_id, values in frame_dict.items():
                export_df[factor_id] = values[:, 0]
        else:
            date_col = np.repeat(dates.to_numpy(), panel.N)
            code_col = np.tile(np.asarray(panel.codes, dtype=object), panel.T)
            data_dict = {"date": date_col, "code": code_col}
            for factor_id, values in frame_dict.items():
                data_dict[factor_id] = values.reshape(-1)
            export_df = pd.DataFrame(data_dict)
        parquet_path = output_dir / "exported_factors.parquet"
        meta_path = output_dir / "exported_factors.json"
        export_df.to_parquet(parquet_path, index=False)
        meta_payload = {
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "snapshot_fingerprint": panel.meta.get("fingerprint", ""),
            "codes": list(panel.codes),
            "target_field": panel.target_field,
            "factor_count": len(records_meta),
            "parquet_path": str(parquet_path.resolve()),
            "factors": records_meta,
        }
        with meta_path.open("w", encoding="utf-8") as output_file:
            json.dump(meta_payload, output_file, ensure_ascii=False, indent=2)
        return parquet_path, meta_path

    def export_for_tradition(self, panel, output_dir, fund_code=None, mode=None, status=None, top_k=20):
        from factor_mining import ast_engine
        from factor_mining.evaluator import compute_factor_values

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        code_list = [str(item) for item in panel.codes]
        if fund_code is None:
            if panel.N != 1:
                raise ValueError("多标的面板导出 tradition 格式必须指定 fund_code。")
            target_code = code_list[0]
            asset_index = 0
        else:
            target_code = str(fund_code).strip()
            if target_code not in code_list:
                raise ValueError(f"面板中不存在标的: {target_code}")
            asset_index = code_list.index(target_code)
        factor_list = self.list_factors(mode=mode, status=status, limit=int(top_k))
        if len(factor_list) == 0:
            raise ValueError("注册表中没有可导出的因子。")
        dates = pd.to_datetime(panel.dates)
        export_dict = {
            "date": dates,
            panel.target_field: panel.target_price()[:, asset_index].astype(float),
        }
        record_dict = {}
        factor_id_list = []
        for factor in factor_list:
            factor_id = str(factor["factor_id"])
            node = ast_engine.from_dict(factor["ast"])
            values = compute_factor_values(node, panel.fields, factor["post_process"]) * int(factor["direction"])
            export_dict[factor_id] = values[:, asset_index].astype(float)
            factor_id_list.append(factor_id)
            record_dict[factor_id] = {
                "candidate_label": factor_id,
                "factor_group": "factor_mining",
                "factor_name": factor_id,
                "factor_param_dict": {
                    "expression": factor["expression"],
                    "direction": int(factor["direction"]),
                    "mode": factor["mode"],
                },
                "binding_mode": "factor_mining",
                "bound_field_name_list": [str(field) for field in factor["fields"]],
                "bound_source_column_list": [str(field) for field in factor["fields"]],
                "selected": True,
            }
        date_str = datetime.now().strftime("%Y-%m-%d")
        normalized_code = target_code.zfill(6) if target_code.isdigit() else target_code
        path_code = "fm0000"
        parquet_path = output_dir / f"data_preprocess_{normalized_code}_{date_str}_{path_code}.parquet"
        selection_path = output_dir / f"factor_selection_{normalized_code}_{date_str}_{path_code}.json"
        pd.DataFrame(export_dict).to_parquet(parquet_path, index=False)
        selection_payload = {
            "path_code": path_code,
            "fund_code": normalized_code,
            "source": "factor_mining",
            "snapshot_fingerprint": panel.meta.get("fingerprint", ""),
            "factor_selection_output": {
                "fund_code": normalized_code,
                "data_mode": "feature_matrix",
                "preprocess_path": str(parquet_path.resolve()),
                "preprocess_metadata_path": None,
                "analysis_date": date_str,
                "target_nav_column": panel.target_field,
                "factor_group_list": ["factor_mining"],
                "candidate_factor_name_list": factor_id_list,
                "selected_factor_name_list": factor_id_list,
                "selected_candidate_label_list": factor_id_list,
                "candidate_count": len(factor_id_list),
                "selected_count": len(factor_id_list),
                "record_dict": record_dict,
            },
        }
        with selection_path.open("w", encoding="utf-8") as output_file:
            json.dump(selection_payload, output_file, ensure_ascii=False, indent=2)
        return parquet_path, selection_path
