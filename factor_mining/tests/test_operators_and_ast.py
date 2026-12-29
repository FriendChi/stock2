import numpy as np
import pytest

from factor_mining import ast_engine
from factor_mining.config import build_mining_config
from factor_mining.operators import InvalidExpressionError, OPERATOR_REGISTRY, apply_post_process
from factor_mining.types import FIELD_TYPE_PRICE, FIELD_TYPE_RATIO, FIELD_TYPE_RETURN, FIELD_TYPE_VOLUME


def test_operators_vectorized_values_and_boundaries():
    rng = np.random.default_rng(7)
    t_size, n_assets = 80, 5
    close = np.exp(np.cumsum(rng.normal(0.001, 0.02, size=(t_size, n_assets)), axis=0)) * 100.0
    volume = rng.uniform(100.0, 500.0, size=(t_size, n_assets))
    fields = {"close": close, "volume": volume}

    node = ast_engine.op("div", ast_engine.field("close"), ast_engine.op("ts_mean", ast_engine.field("close"), window=5))
    val = ast_engine.evaluate(node, fields)
    assert val.shape == (t_size, n_assets)
    assert np.isnan(val[:4]).all()
    assert np.isclose(val[10, 0], close[10, 0] / close[6:11, 0].mean())

    slope_node = ast_engine.op("ts_linreg_slope", ast_engine.field("close"), window=10)
    r2_node = ast_engine.op("ts_linreg_r2", ast_engine.field("close"), window=10)
    r2_val = ast_engine.evaluate(r2_node, fields)
    assert np.isfinite(r2_val[10:]).all()
    assert ((r2_val[10:] >= 0.0) & (r2_val[10:] <= 1.0)).all()
    assert ast_engine.evaluate(slope_node, fields).shape == (t_size, n_assets)

    zero_div = ast_engine.op("div", ast_engine.field("close"), ast_engine.op("sub", ast_engine.field("close"), ast_engine.field("close")))
    assert np.isnan(ast_engine.evaluate(zero_div, fields)).all()

    cs_val = ast_engine.evaluate(ast_engine.op("cs_rank", ast_engine.field("close")), fields)
    assert np.isfinite(cs_val).all()
    assert np.isclose(cs_val.min(), 0.2) and np.isclose(cs_val.max(), 1.0)

    post = apply_post_process(val, "rolling_zscore", 10)
    assert post.shape == val.shape
    assert len(OPERATOR_REGISTRY) >= 22


def test_ast_type_constraints_canonicalization_and_parse_roundtrip():
    field_types = {"close": FIELD_TYPE_PRICE, "volume": FIELD_TYPE_VOLUME, "ret": FIELD_TYPE_RETURN}
    config = build_mining_config()

    bad_add = ast_engine.op("add", ast_engine.field("close"), ast_engine.field("volume"))
    with pytest.raises(InvalidExpressionError):
        ast_engine.infer_type(bad_add, field_types, "time_series")

    bad_cs = ast_engine.op("cs_rank", ast_engine.field("close"))
    with pytest.raises(InvalidExpressionError):
        ast_engine.infer_type(bad_cs, field_types, "time_series")
    assert ast_engine.infer_type(bad_cs, field_types, "cross_sectional") == FIELD_TYPE_RATIO

    a = ast_engine.op("add", ast_engine.op("ts_pct_change", ast_engine.field("close"), window=5), ast_engine.field("ret"))
    b = ast_engine.op("add", ast_engine.field("ret"), ast_engine.op("ts_pct_change", ast_engine.field("close"), window=5))
    assert ast_engine.structure_hash(a) == ast_engine.structure_hash(b)
    assert ast_engine.validate(a, field_types, "time_series", config["ast"]) == FIELD_TYPE_RETURN

    expr_str = ast_engine.to_string(ast_engine.canonicalize(a))
    reparsed = ast_engine.parse(expr_str)
    assert ast_engine.structure_hash(reparsed) == ast_engine.structure_hash(a)
    assert ast_engine.from_dict(ast_engine.to_dict(reparsed)) == reparsed

    variants = ast_engine.build_perturbation_list(reparsed, config["ast"]["windows"])
    assert len(variants) >= 1
