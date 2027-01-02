from datetime import datetime
import json
from pathlib import Path
import re


DEFAULT_STRATEGY_REGISTRY_DIR = Path(__file__).resolve().parent / "strategies"
_VALID_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _validate_strategy_id(strategy_id):
    sid = str(strategy_id or "").strip()
    if not _VALID_ID_PATTERN.match(sid):
        raise ValueError(f"非法的 strategy_id: {strategy_id}")
    return sid


def resolve_strategy_path(strategy_id, registry_dir=None):
    sid = _validate_strategy_id(strategy_id)
    base_dir = Path(registry_dir) if registry_dir is not None else DEFAULT_STRATEGY_REGISTRY_DIR
    return base_dir / f"{sid}.json"


def save_strategy(
    strategy_id,
    name,
    universe,
    factors,
    factor_weights,
    combine_method,
    portfolio_config,
    risk_config=None,
    metrics_snapshot=None,
    description="",
    tags=None,
    registry_dir=None,
    overwrite=False,
):
    path = resolve_strategy_path(strategy_id=strategy_id, registry_dir=registry_dir)
    if path.exists() and not overwrite:
        raise FileExistsError(f"策略已存在: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    created_at = now_str
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            created_at = str(existing.get("created_at", now_str))
        except Exception:
            created_at = now_str

    record = {
        "strategy_id": _validate_strategy_id(strategy_id),
        "name": str(name),
        "description": str(description or ""),
        "tags": list(tags or []),
        "created_at": created_at,
        "updated_at": now_str,
        "universe": dict(universe) if isinstance(universe, dict) else list(universe),
        "factors": list(factors),
        "factor_weights": {str(k): float(v) for k, v in dict(factor_weights).items()},
        "combine_method": str(combine_method),
        "portfolio_config": dict(portfolio_config),
        "risk_config": dict(risk_config) if risk_config is not None else dict(portfolio_config.get("risk_config", {})),
        "metrics_snapshot": dict(metrics_snapshot or {}),
    }
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return path, record


def load_strategy(strategy_id, registry_dir=None):
    path = resolve_strategy_path(strategy_id=strategy_id, registry_dir=registry_dir)
    if not path.exists():
        raise FileNotFoundError(f"策略不存在: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def list_strategies(registry_dir=None):
    base_dir = Path(registry_dir) if registry_dir is not None else DEFAULT_STRATEGY_REGISTRY_DIR
    if not base_dir.exists():
        return []
    summaries = []
    for file_path in sorted(base_dir.glob("*.json")):
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        summaries.append(
            {
                "strategy_id": payload.get("strategy_id", file_path.stem),
                "name": payload.get("name", ""),
                "combine_method": payload.get("combine_method", ""),
                "factors": payload.get("factors", []),
                "updated_at": payload.get("updated_at", ""),
                "tags": payload.get("tags", []),
                "metrics_snapshot": payload.get("metrics_snapshot", {}),
                "path": str(file_path),
            }
        )
    return summaries


def delete_strategy(strategy_id, registry_dir=None):
    path = resolve_strategy_path(strategy_id=strategy_id, registry_dir=registry_dir)
    if not path.exists():
        raise FileNotFoundError(f"策略不存在: {path}")
    path.unlink()
    return path
