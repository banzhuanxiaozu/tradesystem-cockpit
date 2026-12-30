#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ETF 动量轮动系统 - 完整回测运行脚本

使用示例:
    python run_backtest.py
    python run_backtest.py --start 2020-01-01 --end 2024-12-31 --capital 1000000
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime

import pandas as pd
import yaml

from momentum_rotation_strategy_v2 import MomentumConfig, MomentumRotationStrategyV2
from momentum_rotation_backtest_v2 import MomentumRotationBacktestV2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def calculate_buy_and_hold_return(
    data_dir: str,
    code: str,
    start_date: str,
    end_date: str
) -> float:
    """计算某个指数在回测区间的简单持有收益"""
    file_path = os.path.join(data_dir, f"{code}_indicators.csv")
    if not os.path.exists(file_path):
        # 模糊匹配
        import glob
        matches = glob.glob(os.path.join(data_dir, f"{code}-*_indicators.csv"))
        if matches:
            file_path = matches[0]
        else:
            return float('nan')
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    mask = (df["date"] >= start_date) & (df["date"] <= end_date)
    df = df[mask]
    if df.empty:
        return float('nan')
    return df["close"].iloc[-1] / df["close"].iloc[0] - 1


def main():
    parser = argparse.ArgumentParser(description="ETF 动量轮动策略回测")
    parser.add_argument("--start", default="2020-01-01", help="回测开始日期")
    parser.add_argument("--end", default="2024-12-31", help="回测结束日期")
    parser.add_argument("--capital", type=int, default=1_000_000, help="初始资金")
    parser.add_argument("--output", default=None, help="结果输出 CSV 路径")
    args = parser.parse_args()

    base = "/Users/xuefengyuan/Desktop/TradeSystem_macOS20260119/指数策略"
    config_path = os.path.join(base, "momentum_rotation_config.yaml")
    universe_path = os.path.join(base, "etf_universe.csv")
    data_dir = os.path.join(base, "processed_data")

    with open(config_path, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)
    valid_keys = {k for k in MomentumConfig.__dataclass_fields__.keys()}
    config = MomentumConfig(**{k: v for k, v in config_dict.items() if k in valid_keys})
    universe = pd.read_csv(universe_path, encoding="utf-8-sig")

    bt = MomentumRotationBacktestV2(config, universe, data_dir)
    result = bt.run_backtest(args.start, args.end, args.capital)

    print("")
    print("=" * 60)
    print("ETF 动量轮动策略回测结果")
    print("=" * 60)
    print(f"回测区间: {args.start} 至 {args.end}")
    print(f"初始资金: {args.capital:,.2f}")
    print(f"最终凈值: {result.final_value:,.2f}")
    print(f"总收益: {result.total_return*100:.2f}%")
    print(f"年化收益: {result.annual_return*100:.2f}%")
    print(f"年化波动率: {result.volatility*100:.2f}%")
    print(f"Sharpe: {result.sharpe:.3f}")
    print(f"最大回撤: {result.max_drawdown*100:.2f}%")
    print(f"Calmar: {result.calmar:.3f}")
    print(f"换手率: {result.turnover:.2f}")
    print(f"交易次数: {result.num_trades}")
    print("=" * 60)

    # 基准比较
    benchmark_codes = ["000300", "000905", "399006"]
    print("简单持有基准:")
    for code in benchmark_codes:
        ret = calculate_buy_and_hold_return(data_dir, code, args.start, args.end)
        if not pd.isna(ret):
            print(f"  {code}: {ret*100:.2f}%")

    # 输出 CSV
    if args.output:
        output_path = args.output
    else:
        output_path = os.path.join(
            base,
            f"backtest_result_{args.start}_{args.end}.csv"
        )
    result.daily_portfolio.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"日度凈值已保存至: {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
