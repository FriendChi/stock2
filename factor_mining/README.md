# factor_mining

独立顶层因子挖掘系统，同时支持**时序择时（`time_series`）**与**多标的横截面选基/轮动（`cross_sectional`）**，内置**受控模板枚举**与**受控 GP 遗传编程**双引擎、三级反过拟合评估漏斗以及 SQLite + Parquet 因子注册表。

## 模块结构

- `config.py`：默认配置与校验入口（含 `forward_window=5`、`execution_lag=1`、Purge Gap 与评估漏斗阈值）。
- `types.py`：字段语义类型、研究模式、生命周期状态与 `FactorPanel` 数据契约。
- `data_panel.py`：长表/宽表 CSV 与 Parquet 加载、只读三维面板构建、前向收益标签与 SHA-256 快照持久化。
- `splitter.py`：Holdout Test 物理隔离与带 Purge Gap 的 Walk-Forward 多折切片。
- `operators.py`：纯 NumPy 向量化算子库（安全数学、时序、横截面）与语义量纲规则。
- `ast_engine.py`：表达式 AST 解析/序列化、规范化去重、类型校验、求值与窗口邻域扰动。
- `metrics.py`：时序与横截面向量化 Rank IC、ICIR、分组单调性、滞后自相关、多重检验校正（BH-FDR / Bonferroni）。
- `evaluator.py`：模板方法模式实现的 L1/L2/L3 三级评估漏斗与正交性筛选。
- `miners/`：策略模式挖掘器（`template_miner.py`、`gp_miner.py`）与观察者事件通知。
- `registry.py`：SQLite（WAL）+ Parquet 因子注册表、复评追踪与标准产物导出。
- `runner.py`：独立命令行入口 `python -m factor_mining.runner`。

## 常用命令

```bash
# 1. 构建只读快照（长表或宽表）
python -m factor_mining.runner build-snapshot \
  --input path/to/data.csv --layout long --target-field close --output-dir data/factor_mining

# 2. 受控模板枚举挖掘
python -m factor_mining.runner mine-template \
  --snapshot data/factor_mining/snapshot_<fp>/snapshot.json --mode time_series

# 3. 受控 GP 遗传编程挖掘（支持 --warm-start）
python -m factor_mining.runner mine-gp \
  --snapshot data/factor_mining/snapshot_<fp>/snapshot.json --mode cross_sectional --warm-start

# 4. 查询与导出因子（支持 standard 与 tradition 两种格式）
python -m factor_mining.runner list-factors --mode time_series
python -m factor_mining.runner export-factors \
  --snapshot data/factor_mining/snapshot_<fp>/snapshot.json --output-dir data/factor_mining/export
python -m factor_mining.runner export-factors \
  --snapshot data/factor_mining/snapshot_<fp>/snapshot.json --output-dir data/factor_mining/export_tradition \
  --format tradition --fund-code 008115

# 5. 在留出测试段复评已入库因子（支持 --fee-rate / --disable-fee 切换交易成本）
python -m factor_mining.runner reevaluate \
  --snapshot data/factor_mining/snapshot_<fp>/snapshot.json --mode time_series --segment test

# 6. 将导出的 tradition 契约文件直接接入 tradition/factor_analysis 流程 2～5
python -m tradition.runner research stability \
  --factor-selection-path data/factor_mining/export_tradition/factor_selection_008115_<date>_fm0000.json
```

## 运行测试

```bash
env/.venv/bin/pytest factor_mining/tests -v
```
