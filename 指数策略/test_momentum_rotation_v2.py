#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ETF 动量轮动策略 v2 测试与验证脚本
"""

import logging
import os
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

from momentum_rotation_strategy_v2 import MomentumConfig, MomentumRotationStrategyV2
from momentum_rotation_backtest_v2 import MomentumRotationBacktestV2

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# 测试工具
# ------------------------------------------------------------------
class TestResult:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.messages = []

    def ok(self, msg):
        self.passed += 1
        self.messages.append(f"[PASS] {msg}")

    def fail(self, msg):
        self.failed += 1
        self.messages.append(f"[FAIL] {msg}")

    def report(self):
        for m in self.messages:
            print(m)
        print(f"\n测试结果: {self.passed} 通过, {self.failed} 失败")
        return self.failed == 0


def make_fake_index(n=400, seed=42, trend=0.0003):
    """生成模拟指数数据"""
    np.random.seed(seed)
    dates = pd.date_range(start="2020-01-02", periods=n, freq="B")
    close = 1000.0
    opens = []
    highs = []
    lows = []
    closes = []
    volumes = []
    for _ in range(n):
        ret = np.random.normal(trend, 0.015)
        open_p = close * (1 + np.random.normal(0, 0.005))
        close_p = open_p * (1 + ret)
        high_p = max(open_p, close_p) * (1 + abs(np.random.normal(0, 0.005)))
        low_p = min(open_p, close_p) * (1 - abs(np.random.normal(0, 0.005)))
        opens.append(open_p)
        highs.append(high_p)
        lows.append(low_p)
        closes.append(close_p)
        volumes.append(np.random.randint(1e6, 1e8))
        close = close_p
    return pd.DataFrame({
        "date": dates,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    })


# ------------------------------------------------------------------
# 测试用例
# ------------------------------------------------------------------
def test_config():
    tr = TestResult()
    try:
        c = MomentumConfig()
        tr.ok("默认配置创建成功")
    except Exception as e:
        tr.fail(f"默认配置创建失败: {e}")

    try:
        c = MomentumConfig(weight_method="inverse_vol")
        tr.ok("逆波动率配置合法")
    except Exception as e:
        tr.fail(f"逆波动率配置失败: {e}")

    try:
        c = MomentumConfig(weight_method="bad")
        tr.fail("非法 weight_method 应报错")
    except ValueError:
        tr.ok("非法 weight_method 正确报错")
    except Exception as e:
        tr.fail(f"非法 weight_method 异常: {e}")

    return tr


def test_momentum_scores():
    tr = TestResult()
    df = make_fake_index(n=300)
    data = {"TEST": df}
    config = MomentumConfig(min_history_days=252)
    strategy = MomentumRotationStrategyV2(config, {"TEST": "a_share"})
    date = df["date"].iloc[-1]
    scores = strategy.calculate_momentum_scores(data, date)

    if "TEST" in scores:
        tr.ok("动量得分计算成功")
    else:
        tr.fail("测试品种没有动量得分")

    # 检查趋势性
    if scores["TEST"] > -1 and scores["TEST"] < 1:
        tr.ok("动量得分在合理区间")
    else:
        tr.fail(f"动量得分不在合理区间: {scores['TEST']}")

    return tr


def test_no_look_ahead_bias():
    tr = TestResult()
    df = make_fake_index(n=300)
    data = {"TEST": df}
    config = MomentumConfig(min_history_days=252)
    strategy = MomentumRotationStrategyV2(config, {"TEST": "a_share"})

    date_t = df["date"].iloc[260]  # 确保有足够历史
    score_t = strategy.calculate_momentum_scores(data, date_t)["TEST"]

    # 人工验证 144 日收益率 + 52周高点距离
    close_hist = df[df["date"] <= date_t]["close"]
    expected_ret = close_hist.iloc[-1] / close_hist.iloc[-1 - 144] - 1
    high_52w = df[df["date"] <= date_t]["high"].tail(252).max()
    expected_dist = close_hist.iloc[-1] / high_52w - 1
    expected_score = 0.6 * expected_ret + 0.4 * expected_dist

    if abs(score_t - expected_score) < 1e-6:
        tr.ok("无前瞰偏置: 动量得分计算正确")
    else:
        tr.fail(f"前瞰偏置检查失败: 计算={score_t}, 期望={expected_score}")

    return tr


def test_correlation_filter():
    tr = TestResult()
    # 两个高度相关的品种
    df1 = make_fake_index(n=300, seed=1, trend=0.0003)
    df2 = df1.copy()
    df2["close"] = df1["close"] * (1 + np.random.normal(0, 0.001, len(df1)))
    df2["open"] = df1["open"] * (1 + np.random.normal(0, 0.001, len(df1)))
    df2["high"] = df1["high"] * (1 + np.random.normal(0, 0.001, len(df1)))
    df2["low"] = df1["low"] * (1 + np.random.normal(0, 0.001, len(df1)))
    df2["volume"] = df1["volume"]

    data = {"A": df1, "B": df2}
    category_map = {"A": "a_share", "B": "a_share"}
    config = MomentumConfig(max_positions=2, corr_threshold=0.9)
    strategy = MomentumRotationStrategyV2(config, category_map)

    date = df1["date"].iloc[-1]
    selected = strategy.select_candidates(data, date)

    if len(selected) <= 1:
        tr.ok("高相关品种被正确过滤")
    else:
        tr.fail(f"高相关品种未被过滤: {selected}")

    return tr


def test_diversification():
    tr = TestResult()
    # 5 个 A股品种
    data = {}
    category_map = {}
    for i in range(5):
        data[f"A{i}"] = make_fake_index(n=300, seed=i)
        category_map[f"A{i}"] = "a_share"
    data["HK"] = make_fake_index(n=300, seed=100)
    category_map["HK"] = "hk"
    data["OV"] = make_fake_index(n=300, seed=200)
    category_map["OV"] = "overseas"

    config = MomentumConfig(max_positions=5, max_a_share=2, max_hk=1, max_overseas=1)
    strategy = MomentumRotationStrategyV2(config, category_map)
    date = data["A0"]["date"].iloc[-1]
    selected = strategy.select_candidates(data, date)

    a_count = sum(1 for c in selected if category_map[c] == "a_share")
    hk_count = sum(1 for c in selected if category_map[c] == "hk")
    ov_count = sum(1 for c in selected if category_map[c] == "overseas")

    if a_count <= 2 and hk_count <= 1 and ov_count <= 1:
        tr.ok("地域分散约束生效")
    else:
        tr.fail(f"分散约束失败: A股={a_count}, 港股={hk_count}, 海外={ov_count}")

    return tr


def test_inverse_vol_weights():
    tr = TestResult()
    # 两个品种，一个波动率高，一个波动率低
    df_high = make_fake_index(n=300, seed=1, trend=0.0003)
    df_low = make_fake_index(n=300, seed=2, trend=0.0003)
    # 人工放大 df_low 的波动
    df_high["close"] = df_high["close"] * (1 + np.random.normal(0, 0.05, len(df_high)))
    df_high["open"] = df_high["open"] * (1 + np.random.normal(0, 0.05, len(df_high)))
    df_high["high"] = df_high["high"] * (1 + np.random.normal(0, 0.05, len(df_high)))
    df_high["low"] = df_high["low"] * (1 + np.random.normal(0, 0.05, len(df_high)))

    data = {"HIGH": df_high, "LOW": df_low}
    category_map = {"HIGH": "a_share", "LOW": "a_share"}
    config = MomentumConfig(weight_method="inverse_vol", vol_window=22, max_weight_cap=1.0)
    strategy = MomentumRotationStrategyV2(config, category_map)
    date = df_high["date"].iloc[-1]
    weights = strategy.calculate_weights(["HIGH", "LOW"], data, date)

    if weights["LOW"] > weights["HIGH"]:
        tr.ok("低波动率品种获得更高权重")
    else:
        # 打印波动率用于诊断
        for c in ["HIGH", "LOW"]:
            d = data[c]
            hist = d.tail(23)
            ret = hist["close"].pct_change().dropna()
            print(f"{c} vol={ret.std():.6f}")
        tr.fail(f"逆波动率加权失败: LOW={weights['LOW']:.4f}, HIGH={weights['HIGH']:.4f}")

    return tr


def test_stop_loss():
    tr = TestResult()
    # 构造一个最近 55 日持续下跌、跌破均线的序列
    n = 300
    dates = pd.date_range(start="2020-01-02", periods=n, freq="B")
    close = [1000.0]
    for i in range(1, n):
        # 最后 60 日人为下跌
        if i >= n - 60:
            close.append(close[-1] * (1 - 0.015))
        else:
            close.append(close[-1] * (1 + 0.0005))
    df = pd.DataFrame({
        "date": dates,
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "volume": [1e6] * n,
    })
    data = {"FALL": df, "RISE": make_fake_index(n=300, seed=1, trend=0.003)}
    category_map = {"FALL": "a_share", "RISE": "a_share"}
    config = MomentumConfig(stop_ma_window=55, stop_rank_percentile=0.30)
    strategy = MomentumRotationStrategyV2(config, category_map)
    date = df["date"].iloc[-1]
    scores = strategy.calculate_momentum_scores(data, date)
    stop, reason = strategy.check_stop_loss("FALL", data, date, scores)
    if stop:
        tr.ok("止损逻辑触发")
    else:
        ma = df["close"].tail(55).mean()
        last = df["close"].iloc[-1]
        tr.fail(f"止损逻辑未触发: last={last:.2f}, MA55={ma:.2f}, scores={scores}")
    return tr


def test_backtest_on_fake_data():
    tr = TestResult()
    # 使用模拟数据进行回测
    universe_data = []
    data = {}
    for i in range(5):
        code = f"IDX{i}"
        universe_data.append({"code": code, "name": code, "category": "a_share"})
        data[code] = make_fake_index(n=300, seed=i)

    universe = pd.DataFrame(universe_data)
    config = MomentumConfig(
        max_positions=3,
        min_history_days=252,
        min_momentum_score=-1.0,  # 降低门槛，确保模拟数据下有入选
        rebalance_freq="weekly",
        rebalance_day=4
    )
    bt = MomentumRotationBacktestV2(config, universe, "/tmp")
    bt.indices_data = data
    bt._build_trading_dates()
    # 找到一个周五且有足够历史的日期
    rebalance_dates = [d for d in bt.trading_dates if d.weekday() == config.rebalance_day and d >= bt.trading_dates[260]]
    if not rebalance_dates:
        tr.fail("模拟数据中找不到合适的调仓日")
        return tr
    date = rebalance_dates[0]
    weights = bt.strategy.rebalance(date, data, {})
    if weights:
        tr.ok("模拟数据下策略可以生成持仓")
    else:
        tr.fail(f"模拟数据下策略未生成持仓, date={date}, weekday={date.weekday()}")

    return tr


# ------------------------------------------------------------------
# 真实数据验证
# ------------------------------------------------------------------
def validate_real_data():
    tr = TestResult()
    base = "/Users/xuefengyuan/Desktop/TradeSystem_macOS20260119/指数策略"
    universe_path = os.path.join(base, "etf_universe.csv")
    config_path = os.path.join(base, "momentum_rotation_config.yaml")
    data_dir = os.path.join(base, "processed_data")

    if not os.path.exists(universe_path):
        tr.fail(f"缺少候选池文件: {universe_path}")
        return tr
    if not os.path.exists(config_path):
        tr.fail(f"缺少配置文件: {config_path}")
        return tr

    try:
        bt = MomentumRotationBacktestV2.from_config_file(config_path, universe_path, data_dir)
        tr.ok("配置和候选池加载成功")
    except Exception as e:
        tr.fail(f"配置加载失败: {e}")
        return tr

    try:
        ok = bt.load_data()
        if ok:
            tr.ok(f"数据加载成功: {len(bt.indices_data)} 个品种")
        else:
            tr.fail("数据加载失败")
            return tr
    except Exception as e:
        tr.fail(f"数据加载异常: {e}")
        return tr

    try:
        result = bt.run_backtest("2020-01-01", "2024-12-31", initial_capital=1_000_000)
        if result.final_value > 0:
            tr.ok(f"回测执行成功, 最终凈值={result.final_value:,.2f}")
        else:
            tr.fail("回测最终凈值异常")
    except Exception as e:
        tr.fail(f"回测异常: {e}")
        import traceback
        traceback.print_exc()
        return tr

    # 打印关键指标
    print("\n=== 回测结果 ===")
    print(f"总收益: {result.total_return:.2%}")
    print(f"年化收益: {result.annual_return:.2%}")
    print(f"年化波动率: {result.volatility:.2%}")
    print(f"Sharpe: {result.sharpe:.3f}")
    print(f"最大回撤: {result.max_drawdown:.2%}")
    print(f"Calmar: {result.calmar:.3f}")
    print(f"换手率: {result.turnover:.2f}")
    print(f"交易次数: {len(result.trades)}")

    return tr


# ------------------------------------------------------------------
# 主函数
# ------------------------------------------------------------------
def main():
    tr = TestResult()
    tr_total = TestResult()

    tests = [
        test_config,
        test_momentum_scores,
        test_no_look_ahead_bias,
        test_correlation_filter,
        test_diversification,
        test_inverse_vol_weights,
        test_stop_loss,
        test_backtest_on_fake_data,
        validate_real_data,
    ]

    for test in tests:
        print(f"\n=== {test.__name__} ===")
        result = test()
        tr_total.passed += result.passed
        tr_total.failed += result.failed
        tr_total.messages.extend(result.messages)
        result.report()

    print("\n" + "=" * 50)
    tr_total.report()
    return 0 if tr_total.report() else 1


if __name__ == "__main__":
    sys.exit(main())
