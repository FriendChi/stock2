from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from factor_mining.types import (
    FIELD_TYPE_LIST,
    FIELD_TYPE_OTHER,
    FIELD_TYPE_PRICE,
    FIELD_TYPE_RETURN,
    FIELD_TYPE_VOLUME,
    FactorPanel,
)


PRICE_TOKEN_SET = {"price", "close", "open", "high", "low", "nav", "cumulative"}
VOLUME_TOKEN_SET = {"volume", "amount", "turnover"}
RETURN_TOKEN_SET = {"return", "ret", "growth", "pct"}
SNAPSHOT_META_NAME = "snapshot.json"
SNAPSHOT_ARRAY_NAME = "panel.npz"
EPS = 1e-12


def infer_field_type(field_name):
    token_set = set(str(field_name).strip().lower().replace("-", "_").split("_"))
    if token_set & RETURN_TOKEN_SET:
        return FIELD_TYPE_RETURN
    if token_set & VOLUME_TOKEN_SET:
        return FIELD_TYPE_VOLUME
    if token_set & PRICE_TOKEN_SET:
        return FIELD_TYPE_PRICE
    return FIELD_TYPE_OTHER


def resolve_field_type_dict(field_list, field_type_overrides=None):
    field_type_overrides = dict(field_type_overrides or {})
    field_type_dict = {}
    for field_name in field_list:
        field_type = str(field_type_overrides.get(field_name, infer_field_type(field_name)))
        if field_type not in FIELD_TYPE_LIST:
            raise ValueError(f"未支持的字段类型: {field_name}={field_type}")
        field_type_dict[str(field_name)] = field_type
    return field_type_dict


def load_table(path, code_col="code"):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path, dtype={code_col: str})
    raise ValueError(f"未支持的数据文件格式: {suffix}")


def _resolve_numeric_field_list(df, exclude_column_list, field_list=None):
    if field_list is not None:
        missing_field_list = [field_name for field_name in field_list if field_name not in df.columns]
        if len(missing_field_list) > 0:
            raise ValueError(f"数据缺少字段: {missing_field_list}")
        candidate_list = [str(field_name) for field_name in field_list]
    else:
        candidate_list = [str(column) for column in df.columns if column not in exclude_column_list]
    resolved_list = []
    for column in candidate_list:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        if df[column].notna().any():
            resolved_list.append(column)
    return resolved_list


def _finalize_panel(dates, codes, fields, field_types, target_field, meta):
    target = fields[target_field]
    row_mask = np.isfinite(target).any(axis=1)
    if not row_mask.any():
        raise ValueError(f"目标字段无有效数据: {target_field}")
    dates = np.asarray(dates, dtype="datetime64[ns]")[row_mask]
    fields = {name: np.ascontiguousarray(values[row_mask], dtype=float) for name, values in fields.items()}
    return FactorPanel(
        dates=dates,
        codes=[str(code) for code in codes],
        fields=fields,
        field_types=dict(field_types),
        target_field=str(target_field),
        meta=dict(meta),
    )


def build_panel_from_long(df, target_field, date_col="date", code_col="code", field_list=None, field_type_overrides=None, ffill_limit=0):
    df = pd.DataFrame(df, copy=True)
    missing_column_list = [column for column in (date_col, code_col) if column not in df.columns]
    if len(missing_column_list) > 0:
        raise ValueError(f"长表缺少字段: {missing_column_list}")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[code_col] = df[code_col].astype(str).str.strip()
    df = df.dropna(subset=[date_col])
    resolved_field_list = _resolve_numeric_field_list(df, exclude_column_list=[date_col, code_col], field_list=field_list)
    if target_field not in resolved_field_list:
        raise ValueError(f"目标字段不存在或无有效数值: {target_field}")
    df = df.sort_values([date_col, code_col]).drop_duplicates(subset=[date_col, code_col], keep="last")
    date_index = pd.DatetimeIndex(sorted(df[date_col].unique()))
    code_list = sorted(df[code_col].unique().tolist())
    fields = {}
    for field_name in resolved_field_list:
        wide_df = df.pivot(index=date_col, columns=code_col, values=field_name).reindex(index=date_index, columns=code_list)
        if int(ffill_limit) > 0:
            wide_df = wide_df.ffill(limit=int(ffill_limit))
        fields[field_name] = wide_df.to_numpy(dtype=float)
    return _finalize_panel(
        dates=date_index.to_numpy(dtype="datetime64[ns]"),
        codes=code_list,
        fields=fields,
        field_types=resolve_field_type_dict(resolved_field_list, field_type_overrides),
        target_field=target_field,
        meta={"layout": "long"},
    )


def build_panel_from_wide(df, target_field, code="TARGET", date_col="date", field_list=None, field_type_overrides=None, ffill_limit=0):
    df = pd.DataFrame(df, copy=True)
    if date_col not in df.columns:
        raise ValueError(f"宽表缺少字段: {date_col}")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).drop_duplicates(subset=[date_col], keep="last")
    resolved_field_list = _resolve_numeric_field_list(df, exclude_column_list=[date_col], field_list=field_list)
    if target_field not in resolved_field_list:
        raise ValueError(f"目标字段不存在或无有效数值: {target_field}")
    df = df.set_index(date_col)
    if int(ffill_limit) > 0:
        df[resolved_field_list] = df[resolved_field_list].ffill(limit=int(ffill_limit))
    fields = {field_name: df[field_name].to_numpy(dtype=float).reshape(-1, 1) for field_name in resolved_field_list}
    return _finalize_panel(
        dates=df.index.to_numpy(dtype="datetime64[ns]"),
        codes=[str(code)],
        fields=fields,
        field_types=resolve_field_type_dict(resolved_field_list, field_type_overrides),
        target_field=target_field,
        meta={"layout": "wide"},
    )


def build_panel(path, layout, target_field, code="TARGET", date_col="date", code_col="code", field_list=None, field_type_overrides=None, ffill_limit=0):
    df = load_table(path, code_col=code_col)
    if layout == "long":
        panel = build_panel_from_long(df, target_field, date_col, code_col, field_list, field_type_overrides, ffill_limit)
    elif layout == "wide":
        panel = build_panel_from_wide(df, target_field, code, date_col, field_list, field_type_overrides, ffill_limit)
    else:
        raise ValueError(f"未支持的 layout: {layout}")
    panel.meta["source_path"] = str(Path(path).resolve())
    return panel


def compute_forward_return(price, forward_window, execution_lag):
    price = np.asarray(price, dtype=float)
    forward_window = int(forward_window)
    execution_lag = int(execution_lag)
    total_size = price.shape[0]
    end_offset = execution_lag + forward_window
    label = np.full(price.shape, np.nan)
    if end_offset >= total_size:
        return label
    numerator = price[end_offset:]
    denominator = price[execution_lag : total_size - end_offset + execution_lag]
    with np.errstate(all="ignore"):
        label[: total_size - end_offset] = np.where(np.abs(denominator) > EPS, numerator / denominator - 1.0, np.nan)
    return label


def compute_panel_fingerprint(panel):
    hasher = hashlib.sha256()
    hasher.update(np.asarray(panel.dates, dtype="datetime64[ns]").astype("int64").tobytes())
    hasher.update(json.dumps(list(panel.codes), ensure_ascii=False).encode("utf-8"))
    hasher.update(str(panel.target_field).encode("utf-8"))
    for field_name in sorted(panel.fields):
        hasher.update(field_name.encode("utf-8"))
        hasher.update(str(panel.field_types[field_name]).encode("utf-8"))
        hasher.update(np.ascontiguousarray(panel.fields[field_name], dtype=float).tobytes())
    return hasher.hexdigest()[:16]


def save_snapshot(panel, output_dir):
    fingerprint = compute_panel_fingerprint(panel)
    snapshot_dir = Path(output_dir) / f"snapshot_{fingerprint}"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    field_name_list = sorted(panel.fields)
    array_dict = {"dates": np.asarray(panel.dates, dtype="datetime64[ns]").astype("int64")}
    for index, field_name in enumerate(field_name_list):
        array_dict[f"field_{index}"] = panel.fields[field_name]
    np.savez_compressed(snapshot_dir / SNAPSHOT_ARRAY_NAME, **array_dict)
    meta = {
        "fingerprint": fingerprint,
        "codes": list(panel.codes),
        "field_name_list": field_name_list,
        "field_types": dict(panel.field_types),
        "target_field": panel.target_field,
        "T": panel.T,
        "N": panel.N,
        "start_date": str(pd.Timestamp(panel.dates[0]).date()),
        "end_date": str(pd.Timestamp(panel.dates[-1]).date()),
        "panel_meta": dict(panel.meta),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    meta_path = snapshot_dir / SNAPSHOT_META_NAME
    with meta_path.open("w", encoding="utf-8") as output_file:
        json.dump(meta, output_file, ensure_ascii=False, indent=2)
    return meta_path


def load_snapshot(path):
    path = Path(path)
    meta_path = path / SNAPSHOT_META_NAME if path.is_dir() else path
    if not meta_path.exists():
        raise FileNotFoundError(f"快照元信息不存在: {meta_path}")
    with meta_path.open("r", encoding="utf-8") as input_file:
        meta = json.load(input_file)
    with np.load(meta_path.parent / SNAPSHOT_ARRAY_NAME) as array_file:
        dates = array_file["dates"].astype("datetime64[ns]")
        fields = {field_name: np.asarray(array_file[f"field_{index}"], dtype=float) for index, field_name in enumerate(meta["field_name_list"])}
    panel = FactorPanel(
        dates=dates,
        codes=list(meta["codes"]),
        fields=fields,
        field_types=dict(meta["field_types"]),
        target_field=str(meta["target_field"]),
        meta=dict(meta.get("panel_meta", {})),
    )
    if compute_panel_fingerprint(panel) != meta["fingerprint"]:
        raise ValueError(f"快照指纹校验失败: {meta_path}")
    panel.meta["fingerprint"] = meta["fingerprint"]
    panel.meta["snapshot_path"] = str(meta_path.resolve())
    return panel
