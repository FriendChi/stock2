import argparse
import json

from paper_trading.engine import (
    get_account_status,
    load_portfolio_signal_from_advice_json,
    load_signal_from_advice_json,
    step_paper_account,
    step_paper_portfolio,
)
from paper_trading.store import init_account, resolve_account_path


def build_parser():
    parser = argparse.ArgumentParser(description="场外基金模拟盘账本与执行工具")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init", help="初始化模拟盘账户")
    init_parser.add_argument("--account", required=True, help="账户名称")
    init_parser.add_argument("--init-cash", type=float, default=10000.0, help="初始资金")
    init_parser.add_argument("--enable-risk", action="store_true", help="启用基础风控")
    init_parser.add_argument("--store-dir", default=None, help="账本存储目录")
    init_parser.add_argument("--overwrite", action="store_true", help="覆盖已有账户")

    step_parser = subparsers.add_parser("step", help="推进一个交易日并执行对账")
    step_parser.add_argument("--account", required=True, help="账户名称")
    step_parser.add_argument("--advice-path", default=None, help="流程6输出 JSON 路径")
    step_parser.add_argument("--date", default=None, help="交易日期 YYYY-MM-DD")
    step_parser.add_argument("--fund-code", default=None, help="基金代码")
    step_parser.add_argument("--target-position", type=float, default=None, help="目标仓位 [0, 1]")
    step_parser.add_argument("--nav", type=float, default=None, help="当日净值")
    step_parser.add_argument("--dry-run", action="store_true", help="仅预览对账，不落盘")
    step_parser.add_argument("--store-dir", default=None, help="账本存储目录")

    step_port_parser = subparsers.add_parser("step-portfolio", help="按多基金目标权重推进一个交易日并执行对账")
    step_port_parser.add_argument("--account", required=True, help="账户名称")
    step_port_parser.add_argument("--advice-path", required=True, help="多基金组合建议 JSON 路径")
    step_port_parser.add_argument("--dry-run", action="store_true", help="仅预览对账，不落盘")
    step_port_parser.add_argument("--store-dir", default=None, help="账本存储目录")

    status_parser = subparsers.add_parser("status", help="查看模拟盘账户状态")
    status_parser.add_argument("--account", required=True, help="账户名称")
    status_parser.add_argument("--as-of-date", default=None, help="统计日期 YYYY-MM-DD")
    status_parser.add_argument("--store-dir", default=None, help="账本存储目录")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "init":
        risk_config = {"enabled": True} if args.enable_risk else None
        account_path, account = init_account(
            account_name=args.account,
            init_cash=args.init_cash,
            risk_config=risk_config,
            store_dir=args.store_dir,
            overwrite=args.overwrite,
        )
        print(json.dumps({"account_path": str(account_path), "init_cash": account["init_cash"]}, ensure_ascii=False, indent=2))
        return 0

    account_path = resolve_account_path(account_name=args.account, store_dir=args.store_dir)
    if args.command == "step":
        if args.advice_path:
            signal = load_signal_from_advice_json(args.advice_path)
        else:
            if not args.date or not args.fund_code or args.target_position is None or args.nav is None:
                raise ValueError("未提供 --advice-path 时，必须提供 --date、--fund-code、--target-position 和 --nav。")
            signal = {
                "trade_date": args.date,
                "fund_code": args.fund_code,
                "target_position": args.target_position,
                "nav": args.nav,
            }
        result = step_paper_account(
            account_path=account_path,
            trade_date=signal["trade_date"],
            fund_code=signal["fund_code"],
            target_position=signal["target_position"],
            nav=signal["nav"],
            dry_run=args.dry_run,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "step-portfolio":
        signal = load_portfolio_signal_from_advice_json(args.advice_path)
        result = step_paper_portfolio(
            account_path=account_path,
            trade_date=signal["trade_date"],
            target_weight_dict=signal["target_weight_dict"],
            nav_dict=signal["nav_dict"],
            dry_run=args.dry_run,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "status":
        status = get_account_status(account_path=account_path, as_of_date=args.as_of_date)
        print(json.dumps(status, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
