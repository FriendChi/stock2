import math

import numpy as np

from factor_mining import ast_engine
from factor_mining.config import resolve_purge_gap
from factor_mining.data_panel import compute_forward_return
from factor_mining.metrics import (
    cs_daily_ic,
    cs_group_return,
    cs_turnover_and_return,
    flat_abs_corr,
    lag1_autocorr,
    monotonicity,
    multiple_testing_pass,
    one_sided_p_value,
    summarize,
    ts_asset_ic,
    ts_turnover_and_return,
)
from factor_mining.operators import InvalidExpressionError, apply_post_process
from factor_mining.splitter import build_mining_split
from factor_mining.types import (
    MODE_CROSS_SECTIONAL,
    MODE_TIME_SERIES,
    STATUS_CANDIDATE,
    STATUS_REJECTED,
    STATUS_VALIDATED,
)


STAGE_INVALID = "invalid"
STAGE_L1_FAILED = "l1_failed"
STAGE_L2_FAILED = "l2_failed"
STAGE_L2_PASSED = "l2_passed"
INVALID_FITNESS = -1e9


def compute_factor_values(node, fields, post_process_config):
    values = ast_engine.evaluate(node, fields, cache={})
    values = apply_post_process(np.array(values, dtype=float, copy=True), str(post_process_config["method"]), int(post_process_config["window"]))
    values[~np.isfinite(values)] = np.nan
    return values


class BaseFactorEvaluator:
    mode = None

    def __init__(self, panel, config, reference_values=None):
        self.panel = panel
        self.config = config
        self.eval_config = dict(config["evaluator"])
        self.ast_config = dict(config["ast"])
        self.post_process_config = dict(config["post_process"])
        self.forward_window = int(config["label"]["forward_window"])
        self.execution_lag = int(config["label"]["execution_lag"])
        self.effective_fee_rate = float(self.eval_config["fee_rate"]) if bool(self.eval_config.get("enable_fee", True)) else 0.0
        self.split = build_mining_split(panel.T, config["split"], resolve_purge_gap(config))
        self.dev_end = int(self.split["dev_end"])
        self.full_train = (0, int(self.split["valid_start"]) - int(self.split["purge_gap"]))
        self.valid_region = (int(self.split["valid_start"]), self.dev_end)
        self.full_price = panel.target_price()
        self.price = self.full_price[: self.dev_end]
        full_label = compute_forward_return(self.full_price, self.forward_window, self.execution_lag)
        self.full_label = full_label
        self.label = full_label[: self.dev_end]
        self.decay_windows = sorted(set([int(w) for w in self.eval_config["ic_decay_windows"]] + [self.forward_window]))
        self.full_decay_labels = {
            window: (
                full_label
                if window == self.forward_window
                else compute_forward_return(panel.target_price(), window, int(config["label"]["execution_lag"]))
            )
            for window in self.decay_windows
        }
        self.decay_labels = {window: values[: self.dev_end] for window, values in self.full_decay_labels.items()}
        self.fields = {name: values[: self.dev_end] for name, values in panel.fields.items()}
        self.reference_values = {}
        for name, values in dict(reference_values or {}).items():
            self.add_reference(name, values)
        self.trial_count = 0
        self.record_cache = {}

    def add_reference(self, name, values):
        values = np.asarray(values, dtype=float)
        self.reference_values[str(name)] = values[: self.dev_end].astype(np.float32)

    def segment_ic(self, values, segment, label=None):
        raise NotImplementedError

    def segment_z_score(self, values, segment, direction):
        raise NotImplementedError

    def segment_cost_metrics(self, values, direction, segment, use_full=False):
        raise NotImplementedError

    def extra_l2_checks(self, values, direction, fold_detail_list):
        return {}, []

    def max_reference_corr(self, values):
        max_corr = 0.0
        max_name = None
        for name, reference in self.reference_values.items():
            corr = flat_abs_corr(values, reference, min_obs=int(self.eval_config["min_obs"]))
            if corr > max_corr:
                max_corr = corr
                max_name = name
        return float(max_corr), max_name

    def fold_ic_list(self, values, direction):
        fold_detail_list = []
        for fold in self.split["folds"]:
            train_ic, train_detail = self.segment_ic(values, fold["train"])
            valid_ic, valid_detail = self.segment_ic(values, fold["valid"])
            fold_detail_list.append(
                {
                    "fold_id": int(fold["fold_id"]),
                    "train_ic": float(direction * train_ic),
                    "valid_ic": float(direction * valid_ic),
                    "valid_detail": valid_detail,
                }
            )
        return fold_detail_list

    def compute_fitness(self, train_abs_ic, valid_summary, node_count, max_corr):
        valid_mean = valid_summary["mean"] if np.isfinite(valid_summary["mean"]) else -abs(train_abs_ic)
        return float(
            0.5 * train_abs_ic
            + 0.5 * valid_mean
            + float(self.eval_config["icir_weight"]) * valid_summary["icir"]
            - float(self.eval_config["complexity_penalty"]) * node_count
            - float(self.eval_config["corr_penalty"]) * max_corr
        )

    def perturbation_retention(self, node, direction, base_valid_mean):
        variant_list = ast_engine.build_perturbation_list(node, self.ast_config["windows"])
        if len(variant_list) == 0 or not np.isfinite(base_valid_mean) or base_valid_mean <= 0:
            return 1.0, 0
        ratio_list = []
        for variant in variant_list:
            try:
                variant_values = compute_factor_values(variant, self.fields, self.post_process_config)
            except InvalidExpressionError:
                continue
            variant_summary = summarize([item["valid_ic"] for item in self.fold_ic_list(variant_values, direction)])
            variant_mean = variant_summary["mean"] if np.isfinite(variant_summary["mean"]) else 0.0
            ratio_list.append(variant_mean / base_valid_mean)
        if len(ratio_list) == 0:
            return 1.0, 0
        return float(np.mean(ratio_list)), len(ratio_list)

    def _new_record(self, node):
        canonical = ast_engine.canonicalize(node)
        return canonical, {
            "expression": ast_engine.to_string(canonical),
            "hash": ast_engine.structure_hash(canonical),
            "ast": ast_engine.to_dict(canonical),
            "depth": ast_engine.depth(canonical),
            "node_count": ast_engine.node_count(canonical),
            "fields": ast_engine.field_list(canonical),
            "mode": self.mode,
            "stage": STAGE_INVALID,
            "reasons": [],
            "metrics": {},
            "direction": 1,
            "fitness": INVALID_FITNESS,
            "values": None,
        }

    def evaluate_uncached(self, node):
        canonical, record = self._new_record(node)
        try:
            record["output_type"] = ast_engine.validate(canonical, self.panel.field_types, self.mode, self.ast_config)
            values = compute_factor_values(canonical, self.fields, self.post_process_config)
        except InvalidExpressionError as error:
            record["reasons"].append(str(error))
            return record
        self._evaluate_values(canonical, values, record)
        return record

    def evaluate(self, node):
        canonical, record = self._new_record(node)
        cached = self.record_cache.get(record["hash"])
        if cached is not None:
            return cached
        self.trial_count += 1
        record = self.evaluate_uncached(canonical)
        self.record_cache[record["hash"]] = record
        return record

    def _evaluate_values(self, canonical, values, record):
        cfg = self.eval_config
        metrics = record["metrics"]
        warm = min(ast_engine.lookback(canonical), self.dev_end // 2)
        label_mask = np.isfinite(self.label[warm:])
        factor_mask = np.isfinite(values[warm:])
        coverage = float((label_mask & factor_mask).sum() / max(int(label_mask.sum()), 1))
        finite_values = values[warm:][factor_mask]
        unique_count = int(np.unique(finite_values[: 20000]).size) if finite_values.size > 0 else 0
        metrics["coverage"] = coverage
        metrics["unique_count"] = unique_count
        if coverage < float(cfg["min_coverage"]):
            record["reasons"].append(f"coverage={coverage:.3f}")
        if unique_count < int(cfg["min_unique"]):
            record["reasons"].append(f"unique_count={unique_count}")
        if len(record["reasons"]) > 0:
            record["stage"] = STAGE_L1_FAILED
            record["fitness"] = -1.0
            return

        train_ic, _ = self.segment_ic(values, self.full_train)
        if not np.isfinite(train_ic):
            record["stage"] = STAGE_L1_FAILED
            record["reasons"].append("train_ic=nan")
            record["fitness"] = -1.0
            return
        direction = 1 if train_ic >= 0 else -1
        record["direction"] = direction
        fold_detail_list = self.fold_ic_list(values, direction)
        train_summary = summarize([item["train_ic"] for item in fold_detail_list])
        valid_summary = summarize([item["valid_ic"] for item in fold_detail_list])
        max_corr, max_corr_name = self.max_reference_corr(values)
        train_abs_ic = float(abs(train_ic))
        oos_decay_ratio = float(valid_summary["mean"] / train_abs_ic) if np.isfinite(valid_summary["mean"]) and train_abs_ic > 1e-12 else float("nan")
        metrics.update(
            {
                "train_ic": train_abs_ic,
                "fold_train_ic_mean": train_summary["mean"],
                "fold_train_positive_ratio": train_summary["positive_ratio"],
                "valid_ic_mean": valid_summary["mean"],
                "valid_ic_std": valid_summary["std"],
                "valid_icir": valid_summary["icir"],
                "valid_positive_ratio": valid_summary["positive_ratio"],
                "ic_oos_decay_ratio": oos_decay_ratio,
                "fold_valid_ic_list": [item["valid_ic"] for item in fold_detail_list],
                "max_ref_corr": max_corr,
                "max_ref_corr_name": max_corr_name,
            }
        )
        record["fitness"] = self.compute_fitness(abs(train_ic), valid_summary, record["node_count"], max_corr)

        if abs(train_ic) < float(cfg["l1_min_abs_ic"]):
            record["reasons"].append(f"train_ic={abs(train_ic):.4f}")
        if max_corr > float(cfg["max_abs_corr"]):
            record["reasons"].append(f"max_ref_corr={max_corr:.3f}")
        if len(record["reasons"]) > 0:
            record["stage"] = STAGE_L1_FAILED
            return

        if not np.isfinite(valid_summary["mean"]) or valid_summary["mean"] < float(cfg["l2_min_valid_ic"]):
            record["reasons"].append(f"valid_ic_mean={valid_summary['mean']:.4f}")
        if valid_summary["positive_ratio"] < float(cfg["l2_min_valid_positive_ratio"]):
            record["reasons"].append(f"valid_positive_ratio={valid_summary['positive_ratio']:.2f}")
        if train_summary["positive_ratio"] < float(cfg["l2_min_sign_consistency"]):
            record["reasons"].append(f"train_sign_consistency={train_summary['positive_ratio']:.2f}")
        autocorr = lag1_autocorr(values, self.full_train[0], self.full_train[1], int(cfg["min_obs"]))
        metrics["autocorr"] = autocorr
        if not np.isfinite(autocorr) or autocorr < float(cfg["l2_min_autocorr"]):
            record["reasons"].append(f"autocorr={autocorr:.3f}")
        cost_metrics = self.segment_cost_metrics(values, direction, self.valid_region, use_full=False)
        metrics.update(cost_metrics)
        metrics["effective_fee_rate"] = self.effective_fee_rate
        if cfg.get("l2_max_turnover") is not None:
            turnover_val = cost_metrics["turnover"]
            if not np.isfinite(turnover_val) or turnover_val > float(cfg["l2_max_turnover"]):
                record["reasons"].append(f"turnover={turnover_val:.4f}")
        if cfg.get("l2_min_net_sharpe") is not None:
            net_sharpe_val = cost_metrics["net_sharpe"]
            if not np.isfinite(net_sharpe_val) or net_sharpe_val < float(cfg["l2_min_net_sharpe"]):
                record["reasons"].append(f"net_sharpe={net_sharpe_val:.3f}")
        extra_metrics, extra_reasons = self.extra_l2_checks(values, direction, fold_detail_list)
        metrics.update(extra_metrics)
        record["reasons"].extend(extra_reasons)
        if len(record["reasons"]) == 0:
            retention, variant_count = self.perturbation_retention(canonical, direction, valid_summary["mean"])
            metrics["perturb_retention"] = retention
            metrics["perturb_variant_count"] = variant_count
            if retention < float(cfg["l2_min_perturb_retention"]):
                record["reasons"].append(f"perturb_retention={retention:.2f}")
        if len(record["reasons"]) > 0:
            record["stage"] = STAGE_L2_FAILED
            return

        z_score = self.segment_z_score(values, self.valid_region, direction)
        metrics["valid_z_score"] = float(z_score)
        metrics["p_value"] = one_sided_p_value(z_score)
        ic_decay = self.compute_ic_decay(values, direction, self.valid_region, use_full=False)
        metrics["ic_decay"] = ic_decay
        base_decay_ic = ic_decay.get(str(self.forward_window), float("nan"))
        longest_decay_ic = ic_decay.get(str(self.decay_windows[-1]), float("nan"))
        metrics["ic_decay_retention"] = (
            float(longest_decay_ic / base_decay_ic)
            if np.isfinite(base_decay_ic) and abs(base_decay_ic) > 1e-12 and np.isfinite(longest_decay_ic)
            else float("nan")
        )
        record["stage"] = STAGE_L2_PASSED
        record["values"] = values.astype(np.float32)

    def compute_ic_decay(self, values, direction, segment, use_full=False):
        label_map = self.full_decay_labels if use_full else self.decay_labels
        decay_dict = {}
        for window in self.decay_windows:
            ic, _ = self.segment_ic(values, segment, label=label_map[window])
            decay_dict[str(window)] = float(direction * ic)
        return decay_dict

    def evaluate_segment(self, node, direction, segment, use_full=False):
        fields = self.panel.fields if use_full else self.fields
        values = compute_factor_values(ast_engine.canonicalize(node), fields, self.post_process_config)
        original_label = self.label
        if use_full:
            self.label = self.full_label
        try:
            ic, _ = self.segment_ic(values, segment)
            z_score = self.segment_z_score(values, segment, direction)
        finally:
            self.label = original_label
        ic_decay = self.compute_ic_decay(values, direction, segment, use_full=use_full)
        cost_metrics = self.segment_cost_metrics(values, direction, segment, use_full=use_full)
        return {
            "ic": float(direction * ic),
            "z_score": float(z_score),
            "p_value": one_sided_p_value(z_score),
            "ic_decay": ic_decay,
            "effective_fee_rate": self.effective_fee_rate,
            **cost_metrics,
        }


class TimeSeriesEvaluator(BaseFactorEvaluator):
    mode = MODE_TIME_SERIES

    def segment_ic(self, values, segment, label=None):
        target_label = self.label if label is None else label
        ic_array, obs_array = ts_asset_ic(values, target_label, segment[0], segment[1], int(self.eval_config["min_obs"]))
        finite_ic = ic_array[np.isfinite(ic_array)]
        if finite_ic.size == 0:
            return float("nan"), {"asset_ic": ic_array, "obs": obs_array}
        return float(finite_ic.mean()), {"asset_ic": ic_array, "obs": obs_array}

    def segment_z_score(self, values, segment, direction):
        ic, detail = self.segment_ic(values, segment)
        n_obs = int(detail["obs"][np.isfinite(detail["asset_ic"])].sum())
        if not np.isfinite(ic) or n_obs <= 0:
            return float("nan")
        effective_size = max(n_obs / float(self.forward_window), 1.0)
        return float(direction * ic * math.sqrt(effective_size))

    def segment_cost_metrics(self, values, direction, segment, use_full=False):
        price = self.full_price if use_full else self.price
        return ts_turnover_and_return(
            direction * values,
            price,
            segment[0],
            segment[1],
            execution_lag=self.execution_lag,
            fee_rate=self.effective_fee_rate,
            min_obs=int(self.eval_config["min_obs"]),
        )

    def extra_l2_checks(self, values, direction, fold_detail_list):
        if self.panel.N < 2:
            return {}, []
        asset_ic_matrix = np.vstack([item["valid_detail"]["asset_ic"] for item in fold_detail_list]) * direction
        with np.errstate(all="ignore"):
            asset_mean = np.nanmean(asset_ic_matrix, axis=0)
        asset_mean = asset_mean[np.isfinite(asset_mean)]
        ratio = float((asset_mean > 0).mean()) if asset_mean.size > 0 else 0.0
        reasons = []
        if ratio < float(self.eval_config["l2_min_asset_positive_ratio"]):
            reasons.append(f"asset_positive_ratio={ratio:.2f}")
        return {"asset_positive_ratio": ratio}, reasons


class CrossSectionalEvaluator(BaseFactorEvaluator):
    mode = MODE_CROSS_SECTIONAL

    def __init__(self, panel, config, reference_values=None):
        if panel.N < int(config["evaluator"]["min_assets"]):
            raise ValueError(f"横截面模式要求标的数量不少于 {config['evaluator']['min_assets']}，当前 {panel.N}。")
        super().__init__(panel, config, reference_values)

    def segment_ic(self, values, segment, label=None):
        target_label = self.label if label is None else label
        daily_ic = cs_daily_ic(values, target_label, segment[0], segment[1], int(self.eval_config["min_assets"]))
        finite_ic = daily_ic[np.isfinite(daily_ic)]
        if finite_ic.size < int(self.eval_config["min_obs"]):
            return float("nan"), {"daily_ic": daily_ic}
        return float(finite_ic.mean()), {"daily_ic": daily_ic}

    def segment_z_score(self, values, segment, direction):
        _, detail = self.segment_ic(values, segment)
        summary = summarize(detail["daily_ic"])
        if summary["count"] < 2 or not np.isfinite(summary["std"]) or summary["std"] <= 0:
            return float("nan")
        effective_size = max(summary["count"] / float(self.forward_window), 1.0)
        return float(direction * summary["mean"] / summary["std"] * math.sqrt(effective_size))

    def segment_cost_metrics(self, values, direction, segment, use_full=False):
        price = self.full_price if use_full else self.price
        return cs_turnover_and_return(
            direction * values,
            price,
            segment[0],
            segment[1],
            n_groups=int(self.eval_config["n_groups"]),
            min_assets=int(self.eval_config["min_assets"]),
            execution_lag=self.execution_lag,
            fee_rate=self.effective_fee_rate,
            min_obs=int(self.eval_config["min_obs"]),
        )

    def extra_l2_checks(self, values, direction, fold_detail_list):
        group_mean = cs_group_return(
            direction * values,
            self.label,
            self.valid_region[0],
            self.valid_region[1],
            int(self.eval_config["n_groups"]),
            int(self.eval_config["min_assets"]),
        )
        mono = monotonicity(group_mean)
        long_short = float(group_mean[-1] - group_mean[0]) if np.isfinite(group_mean[[0, -1]]).all() else float("nan")
        reasons = []
        if not np.isfinite(mono) or mono < float(self.eval_config["l2_min_monotonicity"]):
            reasons.append(f"monotonicity={mono:.2f}")
        if not np.isfinite(long_short) or long_short <= 0:
            reasons.append(f"long_short={long_short:.5f}")
        return {"group_return": [float(item) for item in group_mean], "monotonicity": mono, "long_short": long_short}, reasons


def build_evaluator(panel, config, reference_values=None):
    if config["mode"] == MODE_CROSS_SECTIONAL:
        return CrossSectionalEvaluator(panel, config, reference_values)
    return TimeSeriesEvaluator(panel, config, reference_values)


def select_orthogonal(record_list, max_abs_corr, min_obs=30):
    candidate_list = sorted(
        [record for record in record_list if record["stage"] == STAGE_L2_PASSED and record["values"] is not None],
        key=lambda record: (-record["fitness"], record["hash"]),
    )
    accepted_list = []
    for record in candidate_list:
        max_corr = 0.0
        for accepted in accepted_list:
            max_corr = max(max_corr, flat_abs_corr(record["values"], accepted["values"], min_obs=min_obs))
            if max_corr > float(max_abs_corr):
                break
        record["metrics"]["max_run_corr"] = float(max_corr)
        if max_corr <= float(max_abs_corr):
            accepted_list.append(record)
    return accepted_list


def apply_multiple_testing(record_list, n_trials, alpha, method):
    passed_array = multiple_testing_pass([record["metrics"].get("p_value", 1.0) for record in record_list], n_trials, alpha, method)
    for record, passed in zip(record_list, passed_array):
        record["status"] = STATUS_VALIDATED if bool(passed) else STATUS_CANDIDATE
        record["metrics"]["l3_passed"] = bool(passed)
    return record_list


def summarize_stage_counts(record_iterable):
    count_dict = {STAGE_INVALID: 0, STAGE_L1_FAILED: 0, STAGE_L2_FAILED: 0, STAGE_L2_PASSED: 0}
    for record in record_iterable:
        count_dict[record["stage"]] = count_dict.get(record["stage"], 0) + 1
    return count_dict


__all__ = [
    "STATUS_REJECTED",
    "build_evaluator",
    "compute_factor_values",
    "select_orthogonal",
    "apply_multiple_testing",
    "summarize_stage_counts",
]
