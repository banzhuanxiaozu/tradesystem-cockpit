#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WorkBuddy 盘中自选股行情监控

策略：
- 从数据湖读取 latest_stock_signals.parquet 中的自选股代码
- 通过 WorkBuddy 腾讯自选股获取实时行情
- 存储结构化实时数据为 Parquet
- 可用 cron 每 5 分钟执行一次
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cockpit_core.pipeline.workbuddy_quote_bridge import (
    get_westock_quote,
    parse_markdown_quote,
)
from cockpit_core.utils.paths import MONITOR_DIR, SIGNALS_DIR
from cockpit_core.utils.io import read_parquet, write_parquet


def load_watchlist() -> pd.DataFrame:
    """优先使用最新自选股信号列表"""
    path = SIGNALS_DIR / "latest_stock_signals.parquet"
    if path.exists():
        return read_parquet(path)
    test_list = [
        {"code": "000001", "name": "平安银行"},
        {"code": "600519", "name": "贵州茅台"},
    ]
    return pd.DataFrame(test_list)


def fetch_quotes(codes: list[str]) -> pd.DataFrame:
    """获取实时行情，返回结构化 DataFrame"""
    if not codes:
        return pd.DataFrame()

    result = get_westock_quote(codes)
    now = datetime.now()
    rows = []
    if result.get("ok"):
        markdown = result.get("markdown", "")
        for code in codes:
            parsed = parse_markdown_quote(markdown, code)
            parsed.update({
                "code": code,
                "timestamp": now,
                "source": "workbuddy_westock",
                "raw_markdown": markdown,
            })
            rows.append(parsed)
    else:
        for code in codes:
            rows.append({
                "code": code,
                "timestamp": now,
                "source": "workbuddy_westock",
                "error": result.get("error"),
            })
    return pd.DataFrame(rows)


def save_quotes(df: pd.DataFrame, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y%m%d")
    path = out_dir / f"stock_quotes_{date_str}.parquet"

    if path.exists():
        existing = read_parquet(path)
        df = pd.concat([existing, df], ignore_index=True)
    df = df.drop_duplicates(subset=["code", "timestamp"], keep="last")
    write_parquet(df, path)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--codes", default=None, help="逗号分隔的股票代码，优先级高于自选股信号")
    parser.add_argument("--output", default=str(MONITOR_DIR), help="监控数据输出目录")
    args = parser.parse_args()

    if args.codes:
        codes = [c.strip() for c in args.codes.split(",")]
    else:
        watchlist = load_watchlist()
        codes = watchlist["code"].astype(str).tolist() if not watchlist.empty else []

    if not codes:
        print("[warn] 没有可监控的自选股")
        return

    df = fetch_quotes(codes)
    out_path = save_quotes(df, Path(args.output))
    print(f"[ok] 实时行情已保存: {out_path}, 记录数: {len(df)}")


if __name__ == "__main__":
    main()
