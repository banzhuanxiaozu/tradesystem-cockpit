#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ETF 动量轮动系统 - 数据与信号验证脚本

主要验证三大类安全性：
1. 基础数据质量（缺失、异常、日期连续性）
2. 信号生成过程无前瞧偏置
3. 回测边界条件处理
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml

from momentum_rotation_strategy_v2 import MomentumConfig, MomentumRotationStrategyV2
from momentum_rotation_backtest_v2 import MomentumRotationBacktestV2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ValidationReport:
    """验证报告"""
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.warnings = 0
        self.messages = []

    def ok(self, msg):
        self.passed += 1
        self.messages.append("[OK]   " + msg)

    def warn(self, msg):
        self.warnings += 1
        self.messages.append("[WARN] " + msg)

    def fail(self, msg):
        self.failed += 1
        self.messages.append("[FAIL] " + msg)

    def print(self):
        for m in self.messages:
            print(m)
        print("\n验证结果: %d 通过, %d 警告, %d 失败" % (self.passed, self.warnings, self.failed))
        return self.failed == 0


# ------------------------------------------------------------------
# 数据质量验证
# ------------------------------------------------------------------
def validate_data_quality(
    indices_data: Dict[str, pd.DataFrame],
    min_history_days: int = 252
) -> ValidationReport:
    report = ValidationReport()

    for code, df in indices_data.items():
        n = len(df)
        if n < min_history_days:
            report.fail("%s: 历史长度 %d < %d" % (code, n, min_history_days))
            continue
        else:
            report.ok("%s: 历史长度 %d >= %d" % (code, n, min_history_days))

        # 必需字段
        required = ["date", "open", "high", "low", "close", "volume"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            report.fail("%s: 缺少字段 %s" % (code, str(missing)))
        else:
            report.ok("%s: 字段完整" % code)

        # 日期稀疏
        df = df.sort_values("date").copy()
        df["date_diff"] = df["date"].diff().dt.days
        long_gaps = (df["date_diff"] > 10).sum()
        if long_gaps > 0:
            report.warn("%s: 存在 %d 处超过 10 天的日期间隔" % (code, long_gaps))
        else:
            report.ok("%s: 日期连续无超过 10 天间隔" % code)

        # 价格有效性
        for col in ["open", "high", "low", "close"]:
            if col in df.columns:
                invalid = (~np.isfinite(df[col])).sum()
                if invalid > 0:
                    report.fail("%s: %s 存在 %d 个无效值" % (code, col, invalid))
                else:
                    report.ok("%s: %s 无无效值" % (code, col))

        # 涨跌幅异常
        df["daily_return"] = df["close"].pct_change()
        extreme = (df["daily_return"].abs() > 0.2).sum()
        if extreme > 0:
            report.warn("%s: 存在 %d 天日收益率绝对值 > 20%%" % (code, extreme))
        else:
            report.ok("%s: 无极端日收益率" % code)

        # 高低价逻辑
        if (df["high"] < df["low"]).any():
            report.fail("%s: high < low 数据异常" % code)
        else:
            report.ok("%s: high/low 逻辑正常" % code)

        # 成交量
        if (df["volume"] < 0).any():
            report.fail("%s: 成交量存在负值" % code)
        else:
            report.ok("%s: 成交量无负值" % code)

    return report


# ------------------------------------------------------------------
# 信号无前瞧验证
# ------------------------------------------------------------------
def validate_signal_no_look_ahead(
    indices_data: Dict[str, pd.DataFrame],
    config: MomentumConfig
) -> ValidationReport:
    report = ValidationReport()
    strategy = MomentumRotationStrategyV2(config, {c: "a_share" for c in indices_data})

    # 随机选取几个日期
    dates = [df["date"].iloc[260] for df in indices_data.values()]
    if not dates:
        report.fail("没有可用数据")
        return report

    for current_date in dates[:3]:
        scores_t = strategy.calculate_momentum_scores(indices_data, current_date)
        for code, score in scores_t.items():
            df = indices_data[code]
            hist = df[df["date"] <= current_date]
            if len(hist) < config.momentum_lookback + 1:
                continue
            ret = hist["close"].iloc[-1] / hist["close"].iloc[-1 - config.momentum_lookback] - 1
            high_52w = hist["high"].tail(config.momentum_52w_lookback).max()
            dist = hist["close"].iloc[-1] / high_52w - 1
            expected = config.momentum_return_weight * ret + config.momentum_52w_weight * dist
            if abs(score - expected) > 1e-6:
                report.fail("%s@%s: 信号前瞧偏置, score=%.6f, expected=%.6f" % (code, current_date, score, expected))
            else:
                report.ok("%s@%s: 无前瞧偏置" % (code, current_date))

    return report


# ------------------------------------------------------------------
# 回测边界验证
# ------------------------------------------------------------------
def validate_backtest_edge_cases(
    config: MomentumConfig,
    universe: pd.DataFrame,
    data_dir: str
) -> ValidationReport:
    report = ValidationReport()

    bt = MomentumRotationBacktestV2(config, universe, data_dir)
    if not bt.load_data():
        report.fail("数据加载失败")
        return report
    report.ok("数据加载成功")

    # 边界 1: 回测起点过短
    result = bt.run_backtest("2024-01-01", "2024-01-05", initial_capital=1_000_000)
    if result.daily_portfolio.empty:
        report.ok("过短回测区间正确返回空结果")
    else:
        report.fail("过短回测区间不应该有结果")

    # 边界 2: 正常回测
    result = bt.run_backtest("2020-01-01", "2024-12-31", initial_capital=1_000_000)
    if result.final_value > 0:
        report.ok("正常回测执行成功, 最终凈值=%.2f" % result.final_value)
    else:
        report.fail("正常回测未能生成有效凈值")

    # 边界 3: 交易日和权重合理
    if result.positions_history:
        last_pos = result.positions_history[-1]
        weights = last_pos.get("weights", {})
        total_weight = sum(weights.values())
        if abs(total_weight - 1.0) < 1e-6:
            report.ok("最终持仓权重之和接近 1.0")
        else:
            report.fail("最终持仓权重之和为 %.6f" % total_weight)
    else:
        report.fail("没有持仓历史")

    return report


# ------------------------------------------------------------------
# 主函数
# ------------------------------------------------------------------
def main():
    base = "/Users/xuefengyuan/Desktop/TradeSystem_macOS20260119/\u6307\u6570\u7b56\u7565"
    config_path = os.path.join(base, "momentum_rotation_config.yaml")
    universe_path = os.path.join(base, "etf_universe.csv")
    data_dir = os.path.join(base, "processed_data")

    with open(config_path, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)
    valid_keys = {k for k in MomentumConfig.__dataclass_fields__.keys()}
    config = MomentumConfig(**{k: v for k, v in config_dict.items() if k in valid_keys})
    universe = pd.read_csv(universe_path, encoding="utf-8-sig")

    print("=" * 60)
    print("第一部分: 基础数据质量验证")
    print("=" * 60)
    bt = MomentumRotationBacktestV2(config, universe, data_dir)
    if not bt.load_data():
        print("数据加载失败，验证终止")
        return 1
    r1 = validate_data_quality(bt.indices_data, config.min_history_days)
    r1.print()

    print("\n" + "=" * 60)
    print("第二部分: 信号无前瞧验证")
    print("=" * 60)
    r2 = validate_signal_no_look_ahead(bt.indices_data, config)
    r2.print()

    print("\n" + "=" * 60)
    print("第三部分: 回测边界验证")
    print("=" * 60)
    r3 = validate_backtest_edge_cases(config, universe, data_dir)
    r3.print()

    total_failed = r1.failed + r2.failed + r3.failed
    total_warn = r1.warnings + r2.warnings + r3.warnings
    print("\n" + "=" * 60)
    print("总体: 失败=%d, 警告=%d" % (total_failed, total_warn))
    print("=" * 60)
    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
