# 周线数据缺口导致“超长持仓”的修复说明

## 现象
- 个别指数在回测里出现“持仓跨多年/3000+天”的交易。

## 根因
- `指数策略/csi_data/*.csv` 中部分指数历史区间缺失 `open/high/low`（但 `close/amount` 存在）。
- 旧的周线合成逻辑在 `convert_to_weekly.py` 中 `resample(...).agg(...).dropna()` 会把这些周线整行删掉，形成多年周线缺口。
- 回测在缺口期间无法触发卖出，导致“穿越持仓”的假象。

## 修复点
- `指数策略/convert_to_weekly.py`：
  - 当日线 `open/high/low` 缺失时，用 `close` 回填生成近似 OHLC，避免周线缺口。
  - 周线只按 `close` 判空，不再整行 `dropna()`。
  - 确保周线输出日期列名为 `date`。

## 推荐工作流（重建周线 + 指标）
1) 生成带指标的周线数据到 `指数策略/processed_weekly/`：
   - `python3 指数策略/rebuild_weekly_indicators_from_daily.py --overwrite`
2) 导出周线入场策略交易明细（次周开盘成交）：
   - `python3 指数策略/export_weekly_trend_segment_trades.py --start 2010-01-01 --end 2025-12-26 --adx-threshold 15 --use-next-open`
3) 生成统计报表：
   - `python3 指数策略/generate_weekly_filter_report.py --input <上一步导出的xlsx> --output <输出报表xlsx>`

## 仅在 OHLC 齐全时回测（排除“仅收盘价回溯”区间）
有些指数历史区间只有 `close`，常见于指数未正式发布前的回溯序列。若你希望只在 `open/high/low/close` 都存在的区间回测：

1) 重建到单独目录（避免覆盖默认版本）：
   - `python3 指数策略/rebuild_weekly_indicators_from_daily.py --out-dir 指数策略/processed_weekly_ohlc --require-ohlc --overwrite`
2) 用该目录回测并导出：
   - `python3 指数策略/export_weekly_trend_segment_trades.py --start 2010-01-01 --end 2025-12-26 --adx-threshold 15 --use-next-open --weekly-dir 指数策略/processed_weekly_ohlc --require-weekly-ohlc`

## legacy `weekly/` 出现 1970 伪日期/周成交量异常
### 现象
- `指数策略/weekly/*_weekly.csv` 里出现 `1970-01-01 00:00:00.000000xxx` 的日期行。
- 对应周的 `volume/amount` 会变成“只统计周末最后一天”，导致“最近几周周成交量不对”。

### 根因（数据已损坏）
- 历史某次生成/增量更新时把“行号（如 681）”写进了 `date` 列；后续 `pd.to_datetime` 会把它解释为 epoch 纳秒时间，变成 1970 的伪日期。
- 排序后伪日期会跑到文件最前面，并破坏该周的聚合结果（常见表现：同一周同时存在一条伪日期行+一条真实日期行）。

### 修复（推荐：从日线全量重建）
- 备份旧目录后，直接从 `指数策略/csi_data/` 重建 `指数策略/weekly/`：
  - `python3 指数策略/rebuild_weekly_indicators_from_daily.py --out-dir 指数策略/weekly --overwrite`

## BASICTREND_SHORT 规则
见：`总量策略/utils/technical_indicators.py` 的 `calculate_basictrend_short`：
- `DMP > DMN`
- `ADX > DMN`
- `收盘 > MA30`
- `MA60.diff() > 0`
