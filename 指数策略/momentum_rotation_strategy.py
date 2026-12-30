#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
动量轮动策略模块

策略规则：
- 每周五检查过去一个月各指数的收益率
- 选择排名前8且收益率>10%的指数作为下周交易标的
- 每周五调仓，触及卖出信号时正常卖出

作者：Claude
创建时间：2025年9月16日
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger(__name__)

class MomentumRotationStrategy:
    """动量轮动策略类"""

    def __init__(self):
        """初始化策略"""
        self.reset_state()

        # 策略参数
        self.lookback_days = 22  # 一个月交易日（约22天）
        self.max_positions = 8   # 最大持仓数量
        self.min_return_threshold = 0.10  # 最小收益率阈值（10%）
        self.rebalance_day = 4   # 调仓日（0=周一，4=周五）

    def reset_state(self):
        """重置策略状态"""
        self.current_positions = {}  # 当前持仓 {index_code: weight}
        self.last_rebalance_date = None  # 上次调仓日期
        self.position_history = []  # 持仓历史记录

    def is_rebalance_day(self, current_date: pd.Timestamp) -> bool:
        """
        判断是否为调仓日（周五）

        Args:
            current_date: 当前日期

        Returns:
            bool: 是否为调仓日
        """
        return current_date.weekday() == self.rebalance_day

    def calculate_monthly_returns(self, indices_data: Dict[str, pd.DataFrame],
                                 current_date: pd.Timestamp) -> Dict[str, float]:
        """
        计算过去一个月各指数的收益率

        Args:
            indices_data: 各指数数据字典 {code: DataFrame}
            current_date: 当前日期

        Returns:
            Dict[str, float]: 各指数的月度收益率
        """
        monthly_returns = {}

        # 计算一个月前的日期
        start_date = current_date - timedelta(days=self.lookback_days + 5)  # 多留几天余量

        for index_code, data in indices_data.items():
            try:
                # 筛选时间范围内的数据
                data_period = data[(data['date'] >= start_date) &
                                 (data['date'] <= current_date)].copy()

                if len(data_period) < 2:
                    logger.warning(f"指数 {index_code} 数据不足，跳过")
                    continue

                # 取最近的lookback_days天数据
                if len(data_period) > self.lookback_days:
                    data_period = data_period.tail(self.lookback_days)

                # 计算收益率
                start_price = data_period.iloc[0]['close']
                end_price = data_period.iloc[-1]['close']

                if start_price > 0:
                    monthly_return = (end_price - start_price) / start_price
                    monthly_returns[index_code] = monthly_return

                    logger.debug(f"指数 {index_code}: {start_price:.2f} -> {end_price:.2f}, "
                               f"收益率 {monthly_return:.2%}")

            except Exception as e:
                logger.error(f"计算指数 {index_code} 收益率时出错: {e}")
                continue

        return monthly_returns

    def select_momentum_indices(self, monthly_returns: Dict[str, float]) -> List[str]:
        """
        根据动量选择指数

        Args:
            monthly_returns: 各指数的月度收益率

        Returns:
            List[str]: 选中的指数代码列表
        """
        # 筛选收益率大于阈值的指数
        qualified_indices = {code: ret for code, ret in monthly_returns.items()
                           if ret > self.min_return_threshold}

        if not qualified_indices:
            logger.warning("没有指数满足最小收益率要求")
            return []

        # 按收益率排序，选择前N名
        sorted_indices = sorted(qualified_indices.items(), key=lambda x: x[1], reverse=True)
        selected_indices = [code for code, _ in sorted_indices[:self.max_positions]]

        logger.info(f"选中指数: {selected_indices}")
        for code in selected_indices:
            logger.info(f"  {code}: {qualified_indices[code]:.2%}")

        return selected_indices

    def should_rebalance(self, current_date: pd.Timestamp) -> bool:
        """
        判断是否需要调仓

        Args:
            current_date: 当前日期

        Returns:
            bool: 是否需要调仓
        """
        # 检查是否为周五
        if not self.is_rebalance_day(current_date):
            return False

        # 检查是否已经在这一周调仓过了
        if self.last_rebalance_date is not None:
            days_since_last = (current_date - self.last_rebalance_date).days
            if days_since_last < 7:  # 一周内已调仓
                return False

        return True

    def generate_rebalance_signal(self, indices_data: Dict[str, pd.DataFrame],
                                current_date: pd.Timestamp) -> Optional[Dict[str, float]]:
        """
        生成调仓信号

        Args:
            indices_data: 各指数数据字典
            current_date: 当前日期

        Returns:
            Optional[Dict[str, float]]: 新的持仓配置 {index_code: weight}，None表示不调仓
        """
        if not self.should_rebalance(current_date):
            return None

        # 计算各指数的月度收益率
        monthly_returns = self.calculate_monthly_returns(indices_data, current_date)

        if not monthly_returns:
            logger.warning("无法计算指数收益率，跳过调仓")
            return None

        # 选择动量指数
        selected_indices = self.select_momentum_indices(monthly_returns)

        if not selected_indices:
            logger.warning("没有选中的指数，清空持仓")
            return {}

        # 等权重分配
        weight_per_index = 1.0 / len(selected_indices)
        new_positions = {code: weight_per_index for code in selected_indices}

        # 记录调仓
        self.last_rebalance_date = current_date
        self.position_history.append({
            'date': current_date,
            'positions': new_positions.copy(),
            'monthly_returns': monthly_returns
        })

        logger.info(f"调仓日期: {current_date.strftime('%Y-%m-%d')}")
        logger.info(f"新持仓: {new_positions}")

        return new_positions

    def check_sell_signal(self, current_row: Dict, prev_row: Optional[Dict] = None) -> Tuple[bool, str]:
        """
        检查卖出信号（使用原有的卖出条件）

        Args:
            current_row: 当前行数据（字典格式）
            prev_row: 前一行数据（字典格式，可选）

        Returns:
            tuple: (bool, str) - (是否卖出, 卖出原因)
        """
        # 这里可以集成原有的卖出信号逻辑
        # 例如POSITION < 50等条件
        position = current_row.get('POSITION')
        if position is not None and position < 50:
            return True, "POSITION < 50"

        return False, ""

    def update_positions(self, new_positions: Dict[str, float]):
        """
        更新当前持仓

        Args:
            new_positions: 新的持仓配置
        """
        self.current_positions = new_positions.copy()

    def get_strategy_info(self) -> Dict:
        """
        获取策略信息

        Returns:
            Dict: 策略参数和状态信息
        """
        return {
            'strategy_name': '动量轮动策略',
            'lookback_days': self.lookback_days,
            'max_positions': self.max_positions,
            'min_return_threshold': self.min_return_threshold,
            'rebalance_day': '周五',
            'current_positions': self.current_positions,
            'last_rebalance_date': self.last_rebalance_date,
            'position_history_count': len(self.position_history)
        }

    def get_position_history(self) -> List[Dict]:
        """
        获取持仓历史

        Returns:
            List[Dict]: 持仓历史记录
        """
        return self.position_history.copy()