# 港股数据更新工具

`update_hk_stock_data.py` 负责通过 TinyShare 日线接口 `hk_daily_ts` 同步港股数据，并将结果存储在本目录下（默认 8 线程并发）。

- 支持从纯文本/CSV/Excel 文件读取股票列表，可用 `--limit N` 截取前 N 只代码（例如测试用的港股通名单，脚本会自动补齐为 `00001.HK` 形式）。
- 原始接口返回会写入 `hkdata/raw/{代码}_daily_raw.csv`，合并后的历史数据保存在 `hkdata/processed/{代码}_daily.pkl`。
- 运行示例：

```bash
python hkdata/update_hk_stock_data.py --code-file "hkdata/港股通(全部).xlsx" --limit 3 --start-date 20250801
```

更多参数可通过 `python hkdata/update_hk_stock_data.py --help` 查看。

---

## Tushare 对比脚本

`fetch_tushare_hk_adj.py` 使用 Tushare 接口 `hk_daily_adj` 拉取前复权行情，便于与 TinyShare 数据对照。

```bash
python hkdata/fetch_tushare_hk_adj.py --ts-code 00005.HK --start-date 20240101 --end-date 20240722
```

脚本默认从项目根目录 `.tushare_token` 读取 token，也可通过 `--token` 或环境变量 `TUSHARE_TOKEN` 指定。

---

## TuShare 全球指数（日线）

`fetch_tushare_global_index_daily.py` 使用 TuShare Pro 接口 `index_global` 拉取全球指数日线数据（默认恒生指数 `HSI`），并写入：

- 原始 CSV：`hkdata/raw/`
- 处理后 PKL：`hkdata/processed/`

```bash
python hkdata/fetch_tushare_global_index_daily.py --ts-code HSI
```
