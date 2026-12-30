#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ETF 动量轮动回测 v2
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from momentum_rotation_strategy_v2 import MomentumConfig, MomentumRotationStrategyV2

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """回测结果"""
    daily_portfolio: pd.DataFrame = field(default_factory=pd.DataFrame)
    trades: List[Dict] = field(default_factory=list)
    positions_history: List[Dict] = field(default_factory=list)
    final_value: float = 0.0
    total_return: float = 0.0
    annual_return: float = 0.0
    volatility: float = 0.0
    sharpe: float = 0.0
    max_drawdown: float = 0.0
    calmar: float = 0.0
    turnover: float = 0.0


class MomentumRotationBacktestV2:
    """动量轮动回测引擎"""

    def __init__(
        self,
        config: MomentumConfig,
        universe: pd.DataFrame,
        data_dir: str
    ):
        self.config = config
        self.universe = universe
        self.data_dir = data_dir
        self.indices_data: Dict[str, pd.DataFrame] = {}
        self.trading_dates: List[pd.Timestamp] = []
        self.strategy = MomentumRotationStrategyV2(
            config=config,
            category_map=dict(zip(universe["code"], universe["category"]))
        )
        self._month_end_cache: Dict[pd.Timestamp, bool] = {}

    # ------------------------------------------------------------------
    # 数据加载
    # ------------------------------------------------------------------
    def load_data(self) -> bool:
        """加载候选指数数据"""
        import glob

        missing = []
        for _, row in self.universe.iterrows():
            code = row["code"]
            name = row.get("name", "")
            file_path = os.path.join(self.data_dir, f"{code}-{name}_indicators.csv")
            if not os.path.exists(file_path):
                # 尝试模糊匹配
                pattern = os.path.join(self.data_dir, f"{code}-*_indicators.csv")
                matches = glob.glob(pattern)
                if matches:
                    file_path = matches[0]
                else:
                    missing.append(code)
                    continue

            try:
                df = pd.read_csv(file_path, encoding="utf-8-sig")
                df["date"] = pd.to_datetime(df["date"])
                df = df.sort_values("date").reset_index(drop=True)
                required = ["date", "open", "high", "low", "close", "volume"]
                missing_cols = [c for c in required if c not in df.columns]
                if missing_cols:
                    logger.warning(f"{code} 缺少字段: {missing_cols}")
                    continue

                # 数据清洗：处理无穷、极端值，使用 close 填充缺失的 OHLC
                df = df.replace([np.inf, -np.inf], np.nan)
                for col in ["open", "high", "low"]:
                    df[col] = df[col].where(df[col].notna(), df["close"])
                # close 前向填充，如果仍为 NaN 则删除
                df["close"] = df["close"].ffill()
                df = df.dropna(subset=["date", "close"]).reset_index(drop=True)
                if df.empty:
                    logger.warning(f"{code} 数据异常，清洗后为空")
                    continue

                self.indices_data[code] = df
                logger.info(f"加载 {code} 成功, {len(df)} 行")
            except Exception as e:
                logger.error(f"加载 {code} 失败: {e}")
                continue

        if missing:
            logger.warning(f"缺失文件: {missing}")
        if not self.indices_data:
            logger.error("没有成功加载任何指数数据")
            return False

        self._build_trading_dates()
        return True

    def _build_trading_dates(self):
        """构建公共交易日列表"""
        all_dates = None
        for df in self.indices_data.values():
            dates = set(df["date"])
            if all_dates is None:
                all_dates = dates
            else:
                all_dates = all_dates.intersection(dates)
        self.trading_dates = sorted(all_dates)
        logger.info(f"公共交易日: {len(self.trading_dates)} 天")

    def get_trading_dates(self, start_date: str, end_date: str) -> List[pd.Timestamp]:
        """获取指定区间的交易日"""
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        return [d for d in self.trading_dates if start <= d <= end]

    # ------------------------------------------------------------------
    # 调仓
    # ------------------------------------------------------------------
    def _is_rebalance_day(self, date: pd.Timestamp) -> bool:
        """判断调仓日"""
        if self.config.rebalance_freq == "daily":
            return True
        if self.config.rebalance_freq == "weekly":
            return date.weekday() == self.config.rebalance_day
        if self.config.rebalance_freq == "monthly":
            # 每月最后一个交易日
            if date in self._month_end_cache:
                return self._month_end_cache[date]
            # 查找当月所有交易日
            month_dates = [d for d in self.trading_dates if d.year == date.year and d.month == date.month]
            is_end = date == month_dates[-1] if month_dates else False
            self._month_end_cache[date] = is_end
            return is_end
        return False

    # ------------------------------------------------------------------
    # 回测
    # ------------------------------------------------------------------
    def run_backtest(
        self,
        start_date: str,
        end_date: str,
        initial_capital: float = 1000000.0
    ) -> BacktestResult:
        """执行回测"""
        # 自成一体：如果数据未加载，自动加载
        if not self.indices_data:
            if not self.load_data():
                logger.error("数据加载失败，回测终止")
                return BacktestResult()

        dates = self.get_trading_dates(start_date, end_date)
        if len(dates) == 0:
            logger.error("指定回测区间没有交易日")
            return BacktestResult()

        # 过滤掉最早不满足历史长度的日期
        min_start = min(
            df["date"].iloc[self.config.min_history_days]
            for df in self.indices_data.values()
            if len(df) > self.config.min_history_days
        )
        dates = [d for d in dates if d >= min_start]
        if len(dates) == 0:
            logger.error("回测区间过短，无法满足历史长度要求")
            return BacktestResult()

        # 初始状态
        cash = initial_capital
        positions: Dict[str, float] = {}  # code -> shares
        portfolio_records = []
        trades = []
        positions_history = []
        last_weights: Dict[str, float] = {}

        for i, date in enumerate(dates):
            # 当日价格
            prices_today = {}
            for code, df in self.indices_data.items():
                row = df[df["date"] == date]
                if not row.empty:
                    prices_today[code] = float(row["close"].iloc[-1])

            # 计算当日组合价值
            total_value = cash + sum(
                positions.get(code, 0) * price
                for code, price in prices_today.items()
            )

            # 记录组合
            portfolio_records.append({
                "date": date,
                "total_value": total_value,
                "cash": cash,
            })

            # 每日止损检查（事中）
            if i > 0:
                scores = self.strategy.calculate_momentum_scores(self.indices_data, date)
                for code in list(positions.keys()):
                    stop, reason = self.strategy.check_stop_loss(
                        code, self.indices_data, date, scores
                    )
                    if stop:
                        price = prices_today.get(code)
                        if price is not None:
                            shares = positions.pop(code)
                            proceeds = shares * price * (1 - self.config.commission_rate)
                            cash += proceeds
                            trades.append({
                                "date": date,
                                "code": code,
                                "action": "STOP",
                                "shares": shares,
                                "price": price,
                                "reason": reason,
                            })
                            logger.info(f"{date}: 事中止损 {code}, {reason}")

            # 调仓日
            if self._is_rebalance_day(date):
                scores = self.strategy.calculate_momentum_scores(self.indices_data, date)
                new_weights = self.strategy.rebalance(
                    date, self.indices_data, last_weights
                )
                if new_weights is None:
                    new_weights = last_weights.copy()

                # 比较新旧权重，若变化达到阈值才执行
                if self._should_trade(last_weights, new_weights, threshold=0.01):
                    # 清仓：按当日价格卖出原有持仓
                    for code in list(positions.keys()):
                        price = prices_today.get(code)
                        if price is not None:
                            shares = positions.pop(code)
                            proceeds = shares * price * (1 - self.config.commission_rate)
                            cash += proceeds
                            trades.append({
                                "date": date,
                                "code": code,
                                "action": "SELL",
                                "shares": shares,
                                "price": price,
                            })

                    # 新仓
                    for code, weight in new_weights.items():
                        price = prices_today.get(code)
                        if price is None or price <= 0:
                            continue
                        target_value = total_value * weight
                        cost = target_value * (1 + self.config.commission_rate)
                        shares = target_value / price
                        if cash >= cost:
                            positions[code] = shares
                            cash -= cost
                            trades.append({
                                "date": date,
                                "code": code,
                                "action": "BUY",
                                "shares": shares,
                                "price": price,
                                "weight": weight,
                            })
                        else:
                            # 现金不足，等比缩减
                            affordable_value = cash / (1 + self.config.commission_rate)
                            shares = affordable_value / price
                            if shares > 0:
                                positions[code] = shares
                                cash -= affordable_value * (1 + self.config.commission_rate)
                                trades.append({
                                    "date": date,
                                    "code": code,
                                    "action": "BUY",
                                    "shares": shares,
                                    "price": price,
                                    "weight": weight,
                                })

                    last_weights = new_weights.copy()

                positions_history.append({
                    "date": date,
                    "positions": positions.copy(),
                    "weights": new_weights.copy() if new_weights else last_weights.copy(),
                })

        # 最终价值
        final_date = dates[-1]
        final_prices = {}
        for code, df in self.indices_data.items():
            row = df[df["date"] == final_date]
            if not row.empty:
                final_prices[code] = float(row["close"].iloc[-1])
        final_value = cash + sum(
            positions.get(code, 0) * price for code, price in final_prices.items()
        )

        return self._build_result(
            portfolio_records, trades, positions_history, initial_capital, final_value
        )

    def _should_trade(
        self,
        old_weights: Dict[str, float],
        new_weights: Dict[str, float],
        threshold: float = 0.01
    ) -> bool:
        """判断权重变化是否达到交易阈值"""
        all_codes = set(old_weights.keys()) | set(new_weights.keys())
        diff = sum(abs(old_weights.get(c, 0) - new_weights.get(c, 0)) for c in all_codes)
        return diff > threshold

    def _build_result(
        self,
        portfolio_records: List[Dict],
        trades: List[Dict],
        positions_history: List[Dict],
        initial_capital: float,
        final_value: float
    ) -> BacktestResult:
        """构建回测结果"""
        df = pd.DataFrame(portfolio_records)
        if df.empty:
            return BacktestResult()

        df["daily_return"] = df["total_value"].pct_change().fillna(0)
        df["cumulative_return"] = df["total_value"] / initial_capital - 1
        df["previous_peak"] = df["total_value"].cummax()
        df["drawdown"] = (df["total_value"] - df["previous_peak"]) / df["previous_peak"]

        total_days = len(df)
        total_return = final_value / initial_capital - 1
        annual_return = (1 + total_return) ** (252 / total_days) - 1 if total_days > 0 else 0
        daily_vol = df["daily_return"].std()
        annual_vol = daily_vol * np.sqrt(252)
        sharpe = annual_return / annual_vol if annual_vol > 0 else 0
        max_drawdown = df["drawdown"].min()
        calmar = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

        # 换手率
        turnover = 0.0
        if trades:
            buy_values = sum(
                t["shares"] * t["price"] for t in trades if t["action"] == "BUY"
            )
            avg_portfolio = df["total_value"].mean()
            if avg_portfolio > 0:
                turnover = buy_values / (avg_portfolio * (len(df) / 252))

        return BacktestResult(
            daily_portfolio=df,
            trades=trades,
            positions_history=positions_history,
            final_value=final_value,
            total_return=total_return,
            annual_return=annual_return,
            volatility=annual_vol,
            sharpe=sharpe,
            max_drawdown=max_drawdown,
            calmar=calmar,
            turnover=turnover,
        )

    # ------------------------------------------------------------------
    # 配置工厂
    # ------------------------------------------------------------------
    @classmethod
    def from_config_file(cls, config_path: str, universe_path: str, data_dir: str):
        """从配置文件加载"""
        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)
        # 移除非 MomentumConfig 字段（如 universe_file, data_dir）
        valid_keys = set(MomentumConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in config_dict.items() if k in valid_keys}
        config = MomentumConfig(**filtered)
        universe = pd.read_csv(universe_path, encoding="utf-8-sig")
        return cls(config=config, universe=universe, data_dir=data_dir)
