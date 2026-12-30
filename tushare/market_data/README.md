# TuShare 数据抓取模块

该模块封装了基于 TuShare Pro 接口的行情下载逻辑，实现以下能力：

- 全量 A 股列表维护（含退市证券）。
- 按交易日批量抓取日线行情，并生成全市场前复权快照。
- 分钟级盘中数据的按股票增量更新。
- 元数据与日志化处理，方便断点续传与长期维护。

## 快速开始

1. 准备 TuShare Token：设置环境变量 `TUSHARE_TOKEN`，或在项目根目录放置 `.tushare_token` / `config/tushare_token.txt` 文件。
2. 安装依赖：`pip install -r requirements.txt`（如缺少 `tushare` 模块，请额外安装）。
3. 使用命令行工具：

```bash
python tushare/update_tushare_data.py stock-list --force
python -m tushare.update_tushare_data daily --start-date 20100101 --workers 3 --min-interval 0.2
python tushare/split_daily_to_pkl.py --output-dir 总量策略/data/processed --precision 2
python tushare/update_tushare_data.py intraday --freq 5min --start "20240101 09:30:00"
# 或者执行调度脚本（默认仅更新日线）：
pwsh tushare/run_daily_update.ps1
```

默认数据将保存在 `data/market_data` 目录，目录结构示例：

```
data/market_data/
├── stock_list.parquet
├── metadata.json
├── daily/
│   ├── daily_raw.parquet      # daily 接口原始数据
│   ├── adj_factor.parquet     # adj_factor 接口数据
│   └── daily_qfq.parquet      # 自动计算的前复权快照
├── daily_snapshots/          # 每个交易日一个快照（全市场）
└── intraday/                  # 每个 ts_code_频率 一个 Parquet 文件
```

## 指标数据规范（market_indicators）

指标数据统一存放在 `data/market_indicators`，采用“latest + 日期快照”的规范，方便页面直接读取与回溯：

```
data/market_indicators/
├── all_market_signal_latest.parquet            # 全市场逢源信号最新快照
├── all_market_signal_latest.json               # 元信息（最新日期、行数、更新时间）
├── all_market_signal_snapshots/                # 全市场逢源信号按日快照
│   ├── 20260123.parquet
│   └── ...
└── ...                                          # 其他指标（按各模块约定）
```

说明：
- `latest` 文件由 `update.py` 调度 `update_all_market_signal_monitor.py` 生成。
- 快照文件以交易日命名，便于回测/对比和 API 按日期读取。

## 编程接口

```python
from tushare.market_data import TushareDataManager

manager = TushareDataManager()
manager.fetch_stock_list(force_refresh=True)
manager.update_daily_bars(start_date="20100101")
manager.update_intraday_bars(freq="5min", start="20240101 09:30:00")
```

## 维护建议

- `metadata.json` 记录了日线、分钟的最新时间点，可用于断点续传。
- 日线数据会自动与复权因子合并并生成新的前复权快照，如遇到除权除息会整体重算，确保价格与最新交易日对齐。
- 默认使用 3 个线程与 0.2 秒调用间隔拉取日线，可通过命令行参数 `--workers`、`--min-interval` 或在代码中修改 `TushareSettings` 来调整速率。
- 日线快照会按交易日落地至 `data/market_data/daily_snapshots/`，方便后续增量比对或备份。
- `split_daily_to_pkl.py` 支持增量追加与除权重算，输出会自动按照通达信风格保留两位小数。
- 提供了 `tushare/run_daily_update.ps1` 方便在 Windows 任务计划中每日调度，可通过参数控制是否同步分钟数据。
- 建议结合 Windows 任务计划或其他调度器，分别为日线与盘中数据设置任务，减少接口压力。
