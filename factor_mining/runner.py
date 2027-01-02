import argparse
from datetime import datetime
import json
from pathlib import Path

from factor_mining import ast_engine
from factor_mining.config import build_mining_config
from factor_mining.data_panel import build_panel, compute_panel_fingerprint, load_snapshot, save_snapshot
from factor_mining.evaluator import build_evaluator
from factor_mining.miners import ConsoleObserver, build_miner, finalize_mining
from factor_mining.registry import FactorRegistry


def _parse_csv_list(text):
    if text is None:
        return None
    return [item.strip() for item in str(text).split(",") if item.strip()]


def _parse_field_types(text):
    if text is None:
        return None
    result = {}
    for item in _parse_csv_list(text):
        key, value = item.split("=", 1)
        result[key.strip()] = value.strip()
    return result


def _load_config_override(args):
    override = {}
    if getattr(args, "config", None):
        with Path(args.config).open("r", encoding="utf-8") as input_file:
            override = json.load(input_file)
    if getattr(args, "mode", None):
        override["mode"] = args.mode
    if getattr(args, "seed", None) is not None:
        override["seed"] = int(args.seed)
    if getattr(args, "registry", None):
        override.setdefault("output", {})["registry_path"] = str(args.registry)
    if getattr(args, "generations", None) is not None:
        override.setdefault("gp", {})["generations"] = int(args.generations)
    if getattr(args, "population_size", None) is not None:
        override.setdefault("gp", {})["population_size"] = int(args.population_size)
    if getattr(args, "n_jobs", None) is not None:
        override.setdefault("gp", {})["n_jobs"] = int(args.n_jobs)
    if getattr(args, "fee_rate", None) is not None:
        override.setdefault("evaluator", {})["fee_rate"] = float(args.fee_rate)
    if getattr(args, "disable_fee", False):
        override.setdefault("evaluator", {})["enable_fee"] = False
    return build_mining_config(override)


def cmd_build_snapshot(args):
    panel = build_panel(
        path=args.input,
        layout=args.layout,
        target_field=args.target_field,
        code=args.code,
        date_col=args.date_col,
        code_col=args.code_col,
        field_list=_parse_csv_list(args.fields),
        field_type_overrides=_parse_field_types(args.field_types),
        ffill_limit=int(args.ffill_limit),
    )
    meta_path = save_snapshot(panel, args.output_dir)
    print(f"快照已生成: {meta_path}")
    return meta_path


def _run_mining(args, miner_name):
    config = _load_config_override(args)
    panel = load_snapshot(args.snapshot)
    fingerprint = panel.meta.get("fingerprint") or compute_panel_fingerprint(panel)
    registry_path = config["output"]["registry_path"]
    with FactorRegistry(registry_path) as registry:
        reference_values = registry.load_reference_values(config["mode"], snapshot_fingerprint=fingerprint)
        evaluator = build_evaluator(panel, config, reference_values=reference_values)
        kwargs = {}
        if miner_name == "gp" and getattr(args, "warm_start", False):
            existing = registry.list_factors(mode=config["mode"], limit=int(config["gp"]["population_size"] // 2))
            kwargs["seed_nodes"] = [ast_engine.from_dict(item["ast"]) for item in existing]
        observer_list = [] if getattr(args, "quiet", False) else [ConsoleObserver()]
        miner = build_miner(miner_name, evaluator, config, observer_list=observer_list, **kwargs)
        records = miner.mine()
        summary = finalize_mining(evaluator, records, config)
        miner.notify("finish", {"trials": summary["trials"], "stage_counts": summary["stage_counts"]})
        run_id = f"{miner_name}_{config['mode']}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        saved_ids = registry.save_factors(summary["selected"], run_id, fingerprint, config["post_process"])
        registry.record_run(run_id, config["mode"], miner_name, fingerprint, config, config["seed"], summary, len(saved_ids))
    print(f"入库因子数: {len(saved_ids)} (run_id={run_id})")
    return {"run_id": run_id, "saved_ids": saved_ids, "summary": summary}


def cmd_mine_template(args):
    return _run_mining(args, "template")


def cmd_mine_gp(args):
    return _run_mining(args, "gp")


def cmd_list_factors(args):
    config = _load_config_override(args)
    with FactorRegistry(config["output"]["registry_path"]) as registry:
        factor_list = registry.list_factors(mode=args.mode, status=args.status, limit=int(args.limit))
    for item in factor_list:
        icir_text = f"{item['valid_icir']:.3f}" if item["valid_icir"] is not None else "nan"
        decay_ratio = item["metrics"].get("ic_oos_decay_ratio")
        decay_text = f"{decay_ratio:.3f}" if decay_ratio is not None else "nan"
        turnover = item["metrics"].get("turnover")
        turnover_text = f"{turnover:.3f}" if turnover is not None else "nan"
        net_sharpe = item["metrics"].get("net_sharpe")
        net_sharpe_text = f"{net_sharpe:.3f}" if net_sharpe is not None else "nan"
        print(
            f"{item['factor_id']} | {item['status']} | fitness={item['fitness']:.4f} "
            f"| valid_ic={item['valid_ic_mean']} | icir={icir_text} | oos_decay={decay_text} "
            f"| turn={turnover_text} | net_sr={net_sharpe_text} | expr={item['expression']}"
        )
    return factor_list


def cmd_show_factor(args):
    config = _load_config_override(args)
    with FactorRegistry(config["output"]["registry_path"]) as registry:
        factor = registry.get_factor(args.factor_id)
    if factor is None:
        raise ValueError(f"未找到因子: {args.factor_id}")
    print(json.dumps(factor, ensure_ascii=False, indent=2))
    return factor


def cmd_export_factors(args):
    config = _load_config_override(args)
    panel = load_snapshot(args.snapshot)
    with FactorRegistry(config["output"]["registry_path"]) as registry:
        if getattr(args, "format", "standard") == "tradition":
            parquet_path, meta_path = registry.export_for_tradition(
                panel=panel,
                output_dir=args.output_dir,
                fund_code=getattr(args, "fund_code", None),
                mode=args.mode,
                status=args.status,
                top_k=int(args.top_k),
            )
        else:
            parquet_path, meta_path = registry.export_factors(
                panel=panel,
                output_dir=args.output_dir,
                mode=args.mode,
                status=args.status,
                top_k=int(args.top_k),
            )
    print(f"已导出: {parquet_path} 和 {meta_path}")
    return parquet_path, meta_path


def cmd_reevaluate(args):
    config = _load_config_override(args)
    panel = load_snapshot(args.snapshot)
    fingerprint = panel.meta.get("fingerprint") or compute_panel_fingerprint(panel)
    evaluator = build_evaluator(panel, config)
    if args.segment == "test":
        segment = (int(evaluator.split["test_start"]), int(panel.T))
        use_full = True
    elif args.segment == "valid":
        segment = evaluator.valid_region
        use_full = False
    else:
        segment = (0, int(panel.T))
        use_full = True
    results = []
    with FactorRegistry(config["output"]["registry_path"]) as registry:
        factor_list = registry.list_factors(mode=config["mode"], status=args.status, limit=int(args.limit))
        for item in factor_list:
            node = ast_engine.from_dict(item["ast"])
            res = evaluator.evaluate_segment(node, item["direction"], segment, use_full=use_full)
            registry.record_evaluation(item["factor_id"], fingerprint, args.segment, res)
            results.append({"factor_id": item["factor_id"], **res})
            decay_items = ",".join(f"{k}d:{v:.3f}" for k, v in res.get("ic_decay", {}).items())
            print(
                f"{item['factor_id']} | segment={args.segment} | ic={res['ic']:.4f} "
                f"| p={res['p_value']:.4g} | turn={res['turnover']:.3f} | net_sr={res['net_sharpe']:.3f} "
                f"| decay=[{decay_items}]"
            )
    return results


def build_parser():
    parser = argparse.ArgumentParser(prog="factor_mining")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_snap = subparsers.add_parser("build-snapshot")
    p_snap.add_argument("--input", required=True)
    p_snap.add_argument("--layout", choices=["long", "wide"], required=True)
    p_snap.add_argument("--target-field", required=True)
    p_snap.add_argument("--output-dir", required=True)
    p_snap.add_argument("--code", default="TARGET")
    p_snap.add_argument("--date-col", default="date")
    p_snap.add_argument("--code-col", default="code")
    p_snap.add_argument("--fields", default=None)
    p_snap.add_argument("--field-types", default=None)
    p_snap.add_argument("--ffill-limit", type=int, default=5)
    p_snap.set_defaults(func=cmd_build_snapshot)

    for name, func in [("mine-template", cmd_mine_template), ("mine-gp", cmd_mine_gp)]:
        p = subparsers.add_parser(name)
        p.add_argument("--snapshot", required=True)
        p.add_argument("--mode", choices=["time_series", "cross_sectional"], default="time_series")
        p.add_argument("--registry", default=None)
        p.add_argument("--config", default=None)
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--fee-rate", type=float, default=None)
        p.add_argument("--disable-fee", action="store_true")
        p.add_argument("--quiet", action="store_true")
        if name == "mine-gp":
            p.add_argument("--generations", type=int, default=None)
            p.add_argument("--population-size", type=int, default=None)
            p.add_argument("--n-jobs", type=int, default=None)
            p.add_argument("--warm-start", action="store_true")
        p.set_defaults(func=func)

    p_list = subparsers.add_parser("list-factors")
    p_list.add_argument("--registry", default=None)
    p_list.add_argument("--mode", choices=["time_series", "cross_sectional"], default=None)
    p_list.add_argument("--status", default=None)
    p_list.add_argument("--limit", type=int, default=50)
    p_list.set_defaults(func=cmd_list_factors)

    p_show = subparsers.add_parser("show-factor")
    p_show.add_argument("--registry", default=None)
    p_show.add_argument("--factor-id", required=True)
    p_show.set_defaults(func=cmd_show_factor)

    p_exp = subparsers.add_parser("export-factors")
    p_exp.add_argument("--snapshot", required=True)
    p_exp.add_argument("--output-dir", required=True)
    p_exp.add_argument("--registry", default=None)
    p_exp.add_argument("--mode", choices=["time_series", "cross_sectional"], default=None)
    p_exp.add_argument("--status", default=None)
    p_exp.add_argument("--top-k", type=int, default=20)
    p_exp.add_argument("--format", choices=["standard", "tradition"], default="standard")
    p_exp.add_argument("--fund-code", default=None)
    p_exp.set_defaults(func=cmd_export_factors)

    p_re = subparsers.add_parser("reevaluate")
    p_re.add_argument("--snapshot", required=True)
    p_re.add_argument("--mode", choices=["time_series", "cross_sectional"], default="time_series")
    p_re.add_argument("--segment", choices=["valid", "test", "full"], default="test")
    p_re.add_argument("--registry", default=None)
    p_re.add_argument("--config", default=None)
    p_re.add_argument("--status", default=None)
    p_re.add_argument("--limit", type=int, default=50)
    p_re.add_argument("--fee-rate", type=float, default=None)
    p_re.add_argument("--disable-fee", action="store_true")
    p_re.set_defaults(func=cmd_reevaluate)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
