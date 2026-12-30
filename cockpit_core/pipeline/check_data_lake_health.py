#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据湖底层数据健康检查
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cockpit_core.utils.paths import (
    ENRICHED_DIR, SIGNALS_DIR, BACKTEST_DIR, MONITOR_DIR, EXPORT_DIR, RAW_DIR
)


def check_parquet(path, date_col=None):
    if not path.exists():
        return {"exists": False, "rows": 0, "latest": None}
    df = pd.read_parquet(path)
    result = {"exists": True, "rows": len(df), "cols": list(df.columns), "latest": None}
    if date_col and date_col in df.columns:
        latest = df[date_col].max()
        if hasattr(latest, 'strftime'):
            result["latest"] = latest.strftime("%Y-%m-%d")
        else:
            result["latest"] = str(latest)
    return result


def main():
    checks = [
        (ENRICHED_DIR / "index_daily.parquet", "trade_date"),
        (RAW_DIR / "index_ohlc.parquet", "trade_date"),
        (SIGNALS_DIR / "latest_index_signals.parquet", "trade_date"),
        (SIGNALS_DIR / "latest_stock_signals.parquet", "date"),
        (SIGNALS_DIR / "index_rotation_summary.json", None),
        (BACKTEST_DIR / "index_rotation_portfolio.parquet", "date"),
        (BACKTEST_DIR / "index_rotation_trades.parquet", "date"),
        (MONITOR_DIR / "stock_realtime_quotes.parquet", "time"),
    ]

    print("=== 数据湖底层数据检查 ===")
    for path, date_col in checks:
        if path.suffix == ".parquet":
            info = check_parquet(path, date_col)
            print(f"{path.name}: exists={info['exists']}, rows={info['rows']}, latest={info.get('latest')}")
        elif path.suffix == ".json":
            exists = path.exists()
            print(f"{path.name}: exists={exists}")

    # 检查 index_dashboard 和 dashboard HTML
    print("\n=== 导出报告 ===")
    for html in [EXPORT_DIR / "index_dashboard.html", EXPORT_DIR / "dashboard.html"]:
        exists = html.exists()
        size = html.stat().st_size if exists else 0
        print(f"{html.name}: exists={exists}, size={size/1024:.1f}KB")


if __name__ == "__main__":
    main()
