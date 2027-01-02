import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from risk_control.config import build_risk_control_config
from tradition.config import DEFAULT_TRADE_COST_CONFIG

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORE_DIR = PROJECT_ROOT / "data" / "paper_trading"


def resolve_account_path(account_name, store_dir=None):
    base_dir = Path(store_dir) if store_dir is not None else DEFAULT_STORE_DIR
    return base_dir / f"{str(account_name).strip()}.json"


def init_account(
    account_name,
    init_cash=10000.0,
    cost_config=None,
    risk_config=None,
    store_dir=None,
    overwrite=False,
):
    account_path = resolve_account_path(account_name=account_name, store_dir=store_dir)
    if account_path.exists() and not overwrite:
        raise FileExistsError(f"模拟盘账户已存在: {account_path}")
    account_path.parent.mkdir(parents=True, exist_ok=True)

    resolved_cost_config = deepcopy(DEFAULT_TRADE_COST_CONFIG)
    resolved_cost_config["enabled"] = True
    if cost_config is not None:
        resolved_cost_config.update(deepcopy(cost_config))

    resolved_risk_config = build_risk_control_config(risk_config)
    init_cash = float(init_cash)
    if init_cash <= 0.0:
        raise ValueError("init_cash 必须大于 0。")

    account = {
        "account_name": str(account_name).strip(),
        "created_at": datetime.today().strftime("%Y-%m-%d %H:%M:%S"),
        "init_cash": init_cash,
        "cash": init_cash,
        "cost_config": resolved_cost_config,
        "risk_config": resolved_risk_config,
        "lots": [],
        "breaker_state": {
            "peak_equity": init_cash,
            "is_triggered": False,
            "cooldown_remaining": 0,
            "trigger_count": 0,
            "breaker_active_days": 0,
        },
        "trades": [],
        "nav_history": [],
    }
    save_account(account=account, account_path=account_path)
    return account_path, account


def load_account(account_path):
    path = Path(account_path)
    if not path.exists():
        raise FileNotFoundError(f"模拟盘账户文件不存在: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_account(account, account_path):
    path = Path(account_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(account, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
