#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行指数轮动回测，并将结果导出到数据湖。

使用：
    cd ~/Desktop/TradeSystem_macOS20260119
    .venv/bin/python cockpit_core/pipeline/export_index_rotation.py
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "指数策略"))

from cockpit_core.utils.paths import SIGNALS_DIR, BACKTEST_DIR, index_enriched_parquet_path
from cockpit_core.utils.io import write_parquet, write_json
from index_rotation_backtest import IndexRotationBacktest


DEFAULT_SELECTED_INDICES = [
    ("000300", "沪深300"),
    ("000905", "中证500"),
    ("000001", "上证综合指数"),
    ("399006", "创业板指"),
    ("000016", "上证50"),
    ("000010", "上证180"),
    ("000688", "上证科创板50成份指数"),
    ("399005", "中小板指"),
    ("000015", "上证红利指数"),
    ("000036", "上证主要消费行业指数"),
]


def export_rotation_backtest(
    selected_indices: list[tuple[str, str]] | None = None,
    start_date: str = "2020-01-01",
    end_date: str | None = None,
    initial_capital: float = 1_000_000,
    max_positions: int = 3,
    frequency: str = "monthly",
    allocation_method: str = "equal_weight",
) -> dict:
    if selected_indices is None:
        selected_indices = DEFAULT_SELECTED_INDICES

    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    bt = IndexRotationBacktest()
    bt.rotation_frequency = frequency
    bt.max_positions = max_positions
    bt.allocation_method = allocation_method
    bt.min_position_value = 0

    success = bt.load_index_data(selected_indices)
    if not success:
        print("[error] 加载指数数据失败")
        return {}

    result = bt.run_backtest(start_date, end_date, initial_capital)
    if not result:
        print("[error] 轮动回测失败")
        return {}

    # 导出净值曲线
    portfolio_df = pd.DataFrame(result.get("portfolio_history", []))
    if not portfolio_df.empty:
        write_parquet(portfolio_df, BACKTEST_DIR / "index_rotation_portfolio.parquet")
        print(f"[ok] 组合净值: {len(portfolio_df)} 行 -> {BACKTEST_DIR / 'index_rotation_portfolio.parquet'}")

    # 导出轮动记录
    records = result.get("rotation_records", [])
    if records:
        records_flat = []
        for rec in records:
            base = {
                "date": rec.get("date"),
                "old_codes": ",".join(rec.get("old_allocation", {}).keys()),
                "new_codes": ",".join(rec.get("new_allocation", {}).keys()),
            }
            # 展平交易明细
            for t in rec.get("trade_details", {}).get("sell_trades", []):
                records_flat.append({**base, "action": "sell", **t})
            for t in rec.get("trade_details", {}).get("buy_trades", []):
                records_flat.append({**base, "action": "buy", **t})
        if records_flat:
            records_df = pd.DataFrame(records_flat)
            write_parquet(records_df, BACKTEST_DIR / "index_rotation_trades.parquet")
            print(f"[ok] 轮动交易: {len(records_df)} 行 -> {BACKTEST_DIR / 'index_rotation_trades.parquet'}")

    # 最新持仓（基于回测最后一天）
    position_history = result.get("position_history", [])
    portfolio_history = result.get("portfolio_history", [])
    latest_position = {}
    if position_history:
        latest = position_history[-1]
        total_value = portfolio_history[-1].get("portfolio_value", 0) if portfolio_history else 0
        cash = latest.get("cash", 0)
        allocation = latest.get("allocation", {})
        positions = latest.get("positions", {})
        latest_position = {
            "date": latest.get("date"),
            "holdings": allocation,
            "cash_ratio": (cash / total_value) if total_value > 0 else 0,
            "positions": positions,
        }

    # 统计指标
    metrics = {
        "total_return": result.get("total_return", 0),
        "annual_return": result.get("annual_return", 0),
        "volatility": result.get("volatility", 0),
        "sharpe_ratio": result.get("sharpe_ratio", 0),
        "max_drawdown": result.get("max_drawdown", 0),
        "win_rate": result.get("win_rate", 0),
        "trading_days": result.get("trading_days", 0),
        "rotation_count": result.get("rotation_count", 0),
        "total_commission": result.get("total_commission", 0),
    }
    summary = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "start_date": start_date,
        "end_date": end_date,
        "initial_capital": initial_capital,
        "max_positions": max_positions,
        "frequency": frequency,
        "allocation_method": allocation_method,
        "metrics": metrics,
        "latest_position": latest_position,
    }
    write_json(summary, SIGNALS_DIR / "index_rotation_summary.json")
    print(f"[ok] 轮动汇总: {SIGNALS_DIR / 'index_rotation_summary.json'}")

    return result


def main():
    export_rotation_backtest()


if __name__ == "__main__":
    main()
