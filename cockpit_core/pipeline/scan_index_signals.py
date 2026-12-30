#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
每日盘后扫描指数策略信号，并导出结果到数据湖。

使用：
    cd ~/Desktop/TradeSystem_macOS20260119
    .venv/bin/python cockpit_core/pipeline/scan_index_signals.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cockpit_core.utils.paths import SIGNALS_DIR, index_enriched_parquet_path
from cockpit_core.utils.io import write_parquet, write_json
from cockpit_core.strategies.builtin_index_strategies import (
    BUILTIN_STRATEGIES,
    scan_signals,
    aggregate_latest_signals,
)


def scan_all_signals() -> None:
    path = index_enriched_parquet_path()
    if not path.exists():
        print(f"[error] 找不到数据: {path}")
        return

    print(f"[读取] {path}")
    df = pd.read_parquet(path)
    df = df.sort_values(["index_code", "trade_date"]).reset_index(drop=True)

    print(f"[扫描] {len(BUILTIN_STRATEGIES)} 个策略: {list(BUILTIN_STRATEGIES.keys())}")
    df_scanned = scan_signals(df)

    # 存储带信号的 enriched 数据
    enriched_out = path.parent / "index_daily_with_signals.parquet"
    write_parquet(df_scanned, enriched_out)
    print(f"[ok] 信号存储: {enriched_out}")

    # 最新日期各策略触发汇总
    latest_signals = aggregate_latest_signals(df_scanned)
    latest_out = SIGNALS_DIR / "latest_index_signals.parquet"
    write_parquet(latest_signals, latest_out)
    print(f"[ok] 最新信号: {len(latest_signals)} 条 -> {latest_out}")

    # JSON 汇总供前端使用
    summary = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "latest_trade_date": df["trade_date"].max().strftime("%Y-%m-%d"),
        "total_indices": df["index_code"].nunique(),
        "strategies": list(BUILTIN_STRATEGIES.keys()),
        "signal_counts": {
            name: int(df_scanned.groupby("index_code").tail(1)[f"signal_{name}"].sum())
            for name in BUILTIN_STRATEGIES.keys()
        },
    }
    write_json(summary, SIGNALS_DIR / "latest_index_signals_summary.json")
    print(f"[ok] 汇总: {SIGNALS_DIR / 'latest_index_signals_summary.json'}")


if __name__ == "__main__":
    scan_all_signals()
