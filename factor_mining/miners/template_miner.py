from itertools import combinations

from factor_mining.ast_engine import canonicalize, field, op, structure_hash
from factor_mining.miners.base import BaseFactorMiner
from factor_mining.operators import InvalidExpressionError
from factor_mining.types import (
    FIELD_TYPE_PRICE,
    FIELD_TYPE_RATIO,
    FIELD_TYPE_RETURN,
    FIELD_TYPE_VOLUME,
    MODE_CROSS_SECTIONAL,
)


def _daily_return(node):
    return op("ts_pct_change", node, window=1)


def trend_templates(p, w):
    return [
        op("ts_pct_change", p, window=w),
        op("div", p, op("ts_mean", p, window=w)),
        op("ts_linreg_r2", p, window=w),
        op("mul", op("ts_pct_change", p, window=w), op("ts_linreg_r2", p, window=w)),
        op("ts_zscore", p, window=w),
        op("ts_rank", p, window=w),
    ]


def risk_templates(p, w):
    daily_return = _daily_return(p)
    return [
        op("div", op("ts_pct_change", p, window=w), op("ts_std", daily_return, window=w)),
        op("div", op("ts_mean", daily_return, window=w), op("ts_std", daily_return, window=w)),
        op("div", p, op("ts_max", p, window=w)),
        op("div", p, op("ts_min", p, window=w)),
        op("ts_std", daily_return, window=w),
    ]


def structure_templates(p, w):
    return [
        op("div", op("sub", p, op("ts_min", p, window=w)), op("sub", op("ts_max", p, window=w), op("ts_min", p, window=w))),
        op("div", p, op("ts_decay_linear", p, window=w)),
    ]


def flow_templates(r, w):
    return [
        op("ts_mean", r, window=w),
        op("ts_zscore", r, window=w),
        op("ts_decay_linear", r, window=w),
    ]


def volume_price_templates(p, v, w):
    return [
        op("ts_corr", _daily_return(p), _daily_return(v), window=w),
        op("div", v, op("ts_mean", v, window=w)),
        op("mul", op("ts_pct_change", p, window=w), op("ts_zscore", v, window=w)),
    ]


def pair_templates(a, b, w):
    return [
        op("sub", op("ts_pct_change", a, window=w), op("ts_pct_change", b, window=w)),
        op("ts_corr", _daily_return(a), _daily_return(b), window=w),
        op("ts_zscore", op("div", a, b), window=w),
    ]


def cross_sectional_templates(p, w):
    daily_return = _daily_return(p)
    return [
        op("cs_demean", op("ts_pct_change", p, window=w)),
        op("cs_zscore", op("div", op("ts_pct_change", p, window=w), op("ts_std", daily_return, window=w))),
        op("cs_rank", op("ts_std", daily_return, window=w)),
    ]


class TemplateMiner(BaseFactorMiner):
    name = "template"

    def __init__(self, evaluator, config, observer_list=None, progress_every=200):
        super().__init__(evaluator, config, observer_list)
        self.progress_every = int(progress_every)

    def build_candidates(self):
        field_types = self.evaluator.panel.field_types
        window_list = list(self.config["template"]["windows"])
        price_list = [name for name, kind in field_types.items() if kind == FIELD_TYPE_PRICE]
        volume_list = [name for name, kind in field_types.items() if kind == FIELD_TYPE_VOLUME]
        flow_list = [name for name, kind in field_types.items() if kind in {FIELD_TYPE_RETURN, FIELD_TYPE_RATIO, "other"}]
        pair_list = price_list[: int(self.config["template"]["max_pair_fields"])]
        builder_list = []
        for w in window_list:
            for p in price_list + volume_list:
                builder_list.append(lambda p=p, w=w: trend_templates(field(p), w))
                builder_list.append(lambda p=p, w=w: risk_templates(field(p), w))
                builder_list.append(lambda p=p, w=w: structure_templates(field(p), w))
            for r in flow_list:
                builder_list.append(lambda r=r, w=w: flow_templates(field(r), w))
            for p in price_list:
                for v in volume_list:
                    builder_list.append(lambda p=p, v=v, w=w: volume_price_templates(field(p), field(v), w))
            for a, b in combinations(pair_list, 2):
                builder_list.append(lambda a=a, b=b, w=w: pair_templates(field(a), field(b), w))
            if self.evaluator.mode == MODE_CROSS_SECTIONAL:
                for p in price_list:
                    builder_list.append(lambda p=p, w=w: cross_sectional_templates(field(p), w))

        candidate_list = []
        seen_hash_set = set()
        for builder in builder_list:
            try:
                node_list = builder()
            except InvalidExpressionError:
                continue
            for node in node_list:
                node_hash = structure_hash(canonicalize(node))
                if node_hash in seen_hash_set:
                    continue
                seen_hash_set.add(node_hash)
                candidate_list.append(node)
        return candidate_list

    def mine(self):
        candidate_list = self.build_candidates()
        self.notify("start", {"mode": self.evaluator.mode, "candidate_count": len(candidate_list)})
        record_list = []
        l2_passed = 0
        for index, node in enumerate(candidate_list, start=1):
            record = self.evaluator.evaluate(node)
            record_list.append(record)
            l2_passed += int(record["stage"] == "l2_passed")
            if index % self.progress_every == 0 or index == len(candidate_list):
                self.notify("progress", {"done": index, "total": len(candidate_list), "l2_passed": l2_passed})
        return record_list
