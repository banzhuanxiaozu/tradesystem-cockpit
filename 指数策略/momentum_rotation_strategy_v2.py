#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ETF 动量轮动策略 v2（纯权益结构）

基于 CICC 动量轮动思路优化：
1. 动量因子：144 日收益率 + 52 周高点距离
2. 去重与高相关过滤（相关系数 > 0.9）
3. 强制地域/行业分散
4. 逆波动率加权
5. 55 日均线 + 30% 动量分位止损补位

输入数据格式：
- DataFrame 必须包含 date, open, high, low, close, volume
- date 为 datetime64[ns] 或可转换
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class MomentumConfig:
    """策略配置"""
    # 动量
    momentum_lookback: int = 144              # 144 日收益率
    momentum_52w_lookback: int = 252          # 52 周高点
    momentum_return_weight: float = 0.6
    momentum_52w_weight: float = 0.4
    min_momentum_score: float = 0.0           # 最低动量得分

    # 筛选
    max_positions: int = 5
    corr_window: int = 60                     # 相关系数窗口
    corr_threshold: float = 0.9               # 高相关阈值

    # 地域分散
    max_a_share: int = 3
    max_hk: int = 1
    max_overseas: int = 1

    # 权重
    weight_method: str = "inverse_vol"        # equal_weight / inverse_vol
    vol_window: int = 22                      # 波动率窗口
    max_weight_cap: float = 0.5                 # 单个品种上限

    # 止损
    stop_ma_window: int = 55
    stop_rank_percentile: float = 0.30

    # 调仓
    rebalance_freq: str = "weekly"            # daily / weekly / monthly
    rebalance_day: int = 4                    # 0=周一, 4=周五

    # 手续费
    commission_rate: float = 0.0002             # 0.02%

    # 数据
    min_history_days: int = 252                 # 最低历史长度
    price_col: str = "close"

    def __post_init__(self):
        if self.weight_method not in ("equal_weight", "inverse_vol"):
            raise ValueError("weight_method 必须为 equal_weight 或 inverse_vol")
        if self.rebalance_freq not in ("daily", "weekly", "monthly"):
            raise ValueError("rebalance_freq 必须为 daily / weekly / monthly")
        if not (0.0 <= self.momentum_return_weight <= 1.0):
            raise ValueError("momentum_return_weight 必须在 0-1 之间")


class MomentumRotationStrategyV2:
    """ETF 动量轮动策略 v2"""

    def __init__(self, config: MomentumConfig, category_map: Dict[str, str]):
        """
        Args:
            config: 策略配置
            category_map: {code: category} 品种分类映射
        """
        self.config = config
        self.category_map = category_map

    # ------------------------------------------------------------------
    # 动量计算
    # ------------------------------------------------------------------
    def calculate_momentum_scores(
        self,
        indices_data: Dict[str, pd.DataFrame],
        current_date: pd.Timestamp
    ) -> Dict[str, float]:
        """
        计算每个品种在当前日期的动量得分

        Returns:
            {code: score} 只返回满足最低历史长度要求的品种
        """
        scores = {}
        for code, df in indices_data.items():
            try:
                df_hist = df[df["date"] <= current_date].copy()
                if len(df_hist) < self.config.min_history_days:
                    continue

                close = df_hist[self.config.price_col].astype(float)
                high = df_hist["high"].astype(float)

                ret_144 = close.iloc[-1] / close.iloc[-1 - self.config.momentum_lookback] - 1
                high_52w = high.tail(self.config.momentum_52w_lookback).max()
                dist_52w = close.iloc[-1] / high_52w - 1

                score = (
                    self.config.momentum_return_weight * ret_144
                    + self.config.momentum_52w_weight * dist_52w
                )
                scores[code] = score
            except Exception as e:
                logger.warning(f"计算 {code} 动量得分失败: {e}")
                continue

        return scores

    # ------------------------------------------------------------------
    # 相关性矩阵
    # ------------------------------------------------------------------
    def calculate_correlation_matrix(
        self,
        indices_data: Dict[str, pd.DataFrame],
        current_date: pd.Timestamp,
        codes: List[str]
    ) -> pd.DataFrame:
        """
        计算品种间 60 日滚动收益率相关系数
        """
        returns = {}
        for code in codes:
            df = indices_data[code]
            df_hist = df[df["date"] <= current_date].tail(
                self.config.corr_window + 1
            )
            if len(df_hist) < self.config.corr_window + 1:
                continue
            close = df_hist[self.config.price_col].astype(float)
            ret = close.pct_change().dropna()
            if len(ret) < self.config.corr_window:
                continue
            returns[code] = ret.values

        if len(returns) < 2:
            return pd.DataFrame()

        # 对齐长度，以最短为准
        min_len = min(len(v) for v in returns.values())
        aligned = {k: v[-min_len:] for k, v in returns.items()}
        ret_df = pd.DataFrame(aligned)
        return ret_df.corr()

    # ------------------------------------------------------------------
    # 候选筛选
    # ------------------------------------------------------------------
    def select_candidates(
        self,
        indices_data: Dict[str, pd.DataFrame],
        current_date: pd.Timestamp
    ) -> List[str]:
        """
        综合动量、去重、相关性、分散约束，选出最终持仓品种

        Returns:
            按动量从高到低排序的品种代码列表
        """
        scores = self.calculate_momentum_scores(indices_data, current_date)
        if not scores:
            logger.warning(f"{current_date}: 无法计算任何动量得分")
            return []

        # 筛选动量 > 阈值
        qualified = {k: v for k, v in scores.items() if v >= self.config.min_momentum_score}
        if not qualified:
            logger.warning(f"{current_date}: 没有品种满足最低动量得分 {self.config.min_momentum_score}")
            return []

        sorted_codes = sorted(qualified, key=lambda c: qualified[c], reverse=True)

        # 相关性矩阵
        corr_matrix = self.calculate_correlation_matrix(indices_data, current_date, sorted_codes)

        selected = []
        category_counts = {"a_share": 0, "hk": 0, "overseas": 0}

        for code in sorted_codes:
            if len(selected) >= self.config.max_positions:
                break

            category = self.category_map.get(code, "a_share")

            # 分类上限
            if category == "a_share" and category_counts["a_share"] >= self.config.max_a_share:
                continue
            if category == "hk" and category_counts["hk"] >= self.config.max_hk:
                continue
            if category == "overseas" and category_counts["overseas"] >= self.config.max_overseas:
                continue

            # 去重：同一指数多只 ETF 只保留一只（简化处理：类别内不再过滤，实际应在 universe 中精简）
            # 高相关跳过
            if not corr_matrix.empty:
                if any(
                    abs(corr_matrix.loc[code, s]) > self.config.corr_threshold
                    for s in selected if s in corr_matrix.columns
                ):
                    continue

            selected.append(code)
            category_counts[category] = category_counts.get(category, 0) + 1

        return selected

    # ------------------------------------------------------------------
    # 权重计算
    # ------------------------------------------------------------------
    def calculate_weights(
        self,
        selected: List[str],
        indices_data: Dict[str, pd.DataFrame],
        current_date: pd.Timestamp
    ) -> Dict[str, float]:
        """
        根据配置计算权重
        """
        if not selected:
            return {}

        if self.config.weight_method == "equal_weight":
            w = 1.0 / len(selected)
            return {code: w for code in selected}

        # inverse_vol
        inv_vols = {}
        for code in selected:
            df = indices_data[code]
            df_hist = df[df["date"] <= current_date].tail(self.config.vol_window + 1)
            if len(df_hist) < self.config.vol_window + 1:
                inv_vols[code] = 1.0
                continue
            close = df_hist[self.config.price_col].astype(float)
            ret = close.pct_change().dropna()
            if len(ret) < 2 or ret.std() == 0 or pd.isna(ret.std()):
                inv_vols[code] = 1.0
            else:
                inv_vols[code] = 1.0 / ret.std()

        total = sum(inv_vols.values())
        if total <= 0 or np.isnan(total):
            w = 1.0 / len(selected)
            return {code: w for code in selected}

        weights = {code: inv / total for code, inv in inv_vols.items()}
        return self._apply_weight_cap(weights)

    def _apply_weight_cap(self, weights: Dict[str, float]) -> Dict[str, float]:
        """应用单品种权重上限，并重新归一"""
        if not weights or self.config.max_weight_cap >= 1.0:
            return weights

        # 多轮剪刀与归一
        for _ in range(10):
            over = {k: v for k, v in weights.items() if v > self.config.max_weight_cap}
            if not over:
                break
            excess = sum(v - self.config.max_weight_cap for v in over.values())
            for k in over:
                weights[k] = self.config.max_weight_cap
            others = [k for k in weights if k not in over]
            if others:
                distribute = excess / len(others)
                for k in others:
                    weights[k] += distribute
            else:
                break

        total = sum(weights.values())
        if total > 0 and not np.isnan(total):
            weights = {k: v / total for k, v in weights.items()}
        return weights

    # ------------------------------------------------------------------
    # 止损
    # ------------------------------------------------------------------
    def check_stop_loss(
        self,
        code: str,
        indices_data: Dict[str, pd.DataFrame],
        current_date: pd.Timestamp,
        all_scores: Dict[str, float]
    ) -> Tuple[bool, str]:
        """
        检查单个持仓品种是否触发止损

        Returns:
            (is_stop, reason)
        """
        df = indices_data.get(code)
        if df is None or df.empty:
            return False, ""

        df_hist = df[df["date"] <= current_date]
        if len(df_hist) < self.config.stop_ma_window:
            return False, ""

        close = df_hist[self.config.price_col].astype(float)
        ma55 = close.tail(self.config.stop_ma_window).mean()
        current_price = close.iloc[-1]

        below_ma = current_price < ma55
        if not below_ma:
            return False, ""

        # 动量排名：低于 30% 分位数时触发止损
        if all_scores and code in all_scores:
            score = all_scores[code]
            pct_30 = np.percentile(list(all_scores.values()), self.config.stop_rank_percentile * 100)
            if score <= pct_30:
                return True, f"price<{ma55:.2f}(MA55) & momentum<=30th pct ({score:.3f}<={pct_30:.3f})"
            return False, ""

        return False, ""

    # ------------------------------------------------------------------
    # 调仓
    # ------------------------------------------------------------------
    def is_rebalance_day(self, date: pd.Timestamp) -> bool:
        """判断是否为调仓日"""
        if self.config.rebalance_freq == "daily":
            return True
        if self.config.rebalance_freq == "weekly":
            return date.weekday() == self.config.rebalance_day
        if self.config.rebalance_freq == "monthly":
            # 每月最后一个交易日
            return False  # 等待外部传入
        return False

    def rebalance(
        self,
        current_date: pd.Timestamp,
        indices_data: Dict[str, pd.DataFrame],
        current_positions: Optional[Dict[str, float]] = None
    ) -> Optional[Dict[str, float]]:
        """
        在调仓日根据当前动量信号全面刷新持仓

        注意：事中止损由回测引擎每日策略单独处理。

        Returns:
            新的 {code: weight}，若不是调仓日则返回 None
        """
        if not self.is_rebalance_day(current_date):
            return None

        # 全面重新选出动量前 N 名候选品种
        selected = self.select_candidates(indices_data, current_date)
        if not selected:
            logger.warning(f"{current_date}: 调仓日未选出任何品种，清空持仓")
            return {}

        weights = self.calculate_weights(selected, indices_data, current_date)
        return weights

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------
    def get_strategy_info(self) -> Dict:
        """获取策略信息"""
        return {
            "strategy_name": "ETF 动量轮动策略 v2 纯权益",
            "momentum_lookback": self.config.momentum_lookback,
            "momentum_52w_lookback": self.config.momentum_52w_lookback,
            "momentum_return_weight": self.config.momentum_return_weight,
            "momentum_52w_weight": self.config.momentum_52w_weight,
            "max_positions": self.config.max_positions,
            "corr_window": self.config.corr_window,
            "corr_threshold": self.config.corr_threshold,
            "max_a_share": self.config.max_a_share,
            "max_hk": self.config.max_hk,
            "max_overseas": self.config.max_overseas,
            "weight_method": self.config.weight_method,
            "vol_window": self.config.vol_window,
            "stop_ma_window": self.config.stop_ma_window,
            "stop_rank_percentile": self.config.stop_rank_percentile,
            "rebalance_freq": self.config.rebalance_freq,
            "rebalance_day": self.config.rebalance_day,
        }
