# 月线数据与指标更新说明

## 目录与文件
- 数据目录：`data/monthly/*_monthly.pkl`
- 日志目录：`总量策略/logs`
- 报告目录：`data/reports/monthly_update_report_*.json`

## 更新顺序（每日全量流程已在 `daily_update.py` 中串联）
1. `python update_monthly_data.py` —— 读取 `data/processed/*_daily.pkl`，增量生成月线数据（标签为当月最后一个交易日）。
2. `python update_monthly_indicators.py` —— 计算月线技术指标与未来最大涨幅，写回 `*_monthly.pkl`，并刷新月度成交额排名。

## 常用参数
- `update_monthly_data.py`
  - `--workers / -w`：并行进程数（默认 CPU 核心数）
  - `--test`：仅处理前 10 只股票
  - `--verbose`：控制台输出调试日志
- `update_monthly_indicators.py`
  - `--workers`：工作进程数

## 运行结果
- 成功时日志中会给出处理耗时、跳过/成功/失败数量，报告文件记录详细统计与失败列表。
- 月线文件写入列包含：基础 OHLCV/成交额、涨跌幅/振幅、`FUTURE_MAX_GAIN`、`AMOUNT_CHANGE`、`AMOUNT_CHANGE_MA5`、`AMOUNT_RANK` 以及 `TechnicalIndicators.calculate_all` 生成的全部指标。

## 注意
- 请先完成日线数据与周线更新，确保 `data/processed` 最新。
- 月线标签采用当月最后一个有交易日，避免空月或跨月重复。
