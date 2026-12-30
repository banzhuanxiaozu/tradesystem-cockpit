#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
STDBIAS策略模块

策略规则：
- 买入条件：STDBIAS < -1.5
- 卖出条件（满足任一）：
  1. STDBIAS > 0
  2. STDBIAS连续4天没有创新低（如果出现新低，重新计数）

作者：Claude
创建时间：2025年9月8日
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime

logger = logging.getLogger(__name__)

class STDBIASStrategy:
    """STDBIAS策略类"""
    
    def __init__(self):
        """初始化策略"""
        self.reset_state()
    
    def reset_state(self):
        """重置策略状态"""
        self.stdbias_min = None  # 持仓期间的STDBIAS最低值
        self.days_without_new_low = 0  # 连续没有创新低的天数
        self.is_position = False  # 当前是否持仓
        self.buy_date = None  # 买入日期
        self.buy_stdbias = None  # 买入时的STDBIAS值
        
    def check_buy_signal(self, current_row, prev_row=None):
        """
        检查买入信号
        
        Args:
            current_row: 当前行数据（字典格式）
            prev_row: 前一行数据（字典格式，可选）
            
        Returns:
            bool: True表示满足买入条件
        """
        if self.is_position:
            return False  # 已持仓，不能再买入
            
        stdbias = current_row.get('STDBIAS')
        if stdbias is None:
            logger.warning("STDBIAS指标不存在，无法判断买入信号")
            return False
            
        # 买入条件：STDBIAS < -1.5
        if stdbias < -1.5:
            logger.info(f"买入信号触发：STDBIAS={stdbias:.4f} < -1.5")
            return True
            
        return False
    
    def check_sell_signal(self, current_row, prev_row=None):
        """
        检查卖出信号
        
        Args:
            current_row: 当前行数据（字典格式）
            prev_row: 前一行数据（字典格式，可选）
            
        Returns:
            tuple: (bool, str) - (是否卖出, 卖出原因)
        """
        if not self.is_position:
            return False, ""  # 没有持仓，不需要卖出
            
        stdbias = current_row.get('STDBIAS')
        if stdbias is None:
            logger.warning("STDBIAS指标不存在，无法判断卖出信号")
            return False, ""
            
        date_str = "未知日期"
        if 'date' in current_row:
            date = current_row['date']
            if isinstance(date, pd.Timestamp):
                date_str = date.strftime('%Y-%m-%d')
            else:
                date_str = str(date)
        
        # 卖出条件1：STDBIAS > 0
        if stdbias > 0:
            logger.info(f"{date_str}: 卖出信号触发（条件1）：STDBIAS={stdbias:.4f} > 0")
            return True, "STDBIAS > 0"
        
        # 更新最低值和计数器
        if self.stdbias_min is None or stdbias < self.stdbias_min:
            # 出现新低，重置计数器
            self.stdbias_min = stdbias
            self.days_without_new_low = 0
            logger.debug(f"{date_str}: STDBIAS创新低={stdbias:.4f}，重置计数器")
        else:
            # 没有创新低，计数器加1
            self.days_without_new_low += 1
            logger.debug(f"{date_str}: STDBIAS={stdbias:.4f}，连续{self.days_without_new_low}天没有创新低")
        
        # 卖出条件2：连续4天没有创新低
        if self.days_without_new_low >= 4:
            logger.info(f"{date_str}: 卖出信号触发（条件2）：连续{self.days_without_new_low}天没有创新低")
            return True, f"连续{self.days_without_new_low}天没有创新低"
        
        return False, ""
    
    def execute_buy(self, current_row):
        """
        执行买入操作
        
        Args:
            current_row: 当前行数据（字典格式）
        """
        self.is_position = True
        self.buy_date = current_row.get('date')
        self.buy_stdbias = current_row.get('STDBIAS')
        self.stdbias_min = self.buy_stdbias
        self.days_without_new_low = 0
        
        date_str = "未知日期"
        if 'date' in current_row:
            date = current_row['date']
            if isinstance(date, pd.Timestamp):
                date_str = date.strftime('%Y-%m-%d')
            else:
                date_str = str(date)
                
        logger.info(f"{date_str}: 执行买入，STDBIAS={self.buy_stdbias:.4f}")
    
    def execute_sell(self, current_row, sell_reason=""):
        """
        执行卖出操作
        
        Args:
            current_row: 当前行数据（字典格式）
            sell_reason: 卖出原因
        """
        date_str = "未知日期"
        if 'date' in current_row:
            date = current_row['date']
            if isinstance(date, pd.Timestamp):
                date_str = date.strftime('%Y-%m-%d')
            else:
                date_str = str(date)
                
        sell_stdbias = current_row.get('STDBIAS', 0)
        
        logger.info(f"{date_str}: 执行卖出，STDBIAS={sell_stdbias:.4f}，原因：{sell_reason}")
        
        # 重置状态
        self.reset_state()
    
    def get_strategy_info(self):
        """
        获取策略信息
        
        Returns:
            dict: 策略信息字典
        """
        return {
            'name': 'STDBIAS策略',
            'description': '买入：STDBIAS < -1.5；卖出：STDBIAS > 0 或连续4天没有创新低',
            'buy_condition': 'STDBIAS < -1.5',
            'sell_conditions': ['STDBIAS > 0', '连续4天没有创新低'],
            'parameters': {
                'buy_threshold': -1.5,
                'sell_threshold': 0,
                'no_new_low_days': 4
            }
        }
    
    def get_current_state(self):
        """
        获取当前状态信息
        
        Returns:
            dict: 状态信息字典
        """
        return {
            'is_position': self.is_position,
            'buy_date': self.buy_date,
            'buy_stdbias': self.buy_stdbias,
            'stdbias_min': self.stdbias_min,
            'days_without_new_low': self.days_without_new_low
        }


def validate_data_columns(data):
    """
    验证数据是否包含必要的列
    
    Args:
        data: DataFrame数据
        
    Returns:
        bool: 是否包含必要列
    """
    required_columns = ['date', 'STDBIAS', 'close']
    missing_columns = [col for col in required_columns if col not in data.columns]
    
    if missing_columns:
        logger.error(f"数据缺少必要的列: {missing_columns}")
        return False
    
    return True


def run_stdbias_backtest(data, initial_capital=100000, position_size=1.0, commission_rate=0.001):
    """
    运行STDBIAS策略回测
    
    Args:
        data: 回测数据DataFrame
        initial_capital: 初始资金
        position_size: 持仓比例（0-1之间）
        commission_rate: 手续费率
        
    Returns:
        dict: 回测结果
    """
    if not validate_data_columns(data):
        raise ValueError("数据格式不正确")
    
    strategy = STDBIASStrategy()
    
    # 初始化变量
    cash = initial_capital
    position = 0  # 持仓股数
    portfolio_value = initial_capital
    
    trades = []
    buy_dates = []
    sell_dates = []
    portfolio_values = []
    
    logger.info(f"开始STDBIAS策略回测，数据量：{len(data)}行")
    
    for i, (index, row) in enumerate(data.iterrows()):
        current_row = row.to_dict()
        prev_row = data.iloc[i-1].to_dict() if i > 0 else None
        
        close_price = current_row['close']
        
        # 检查卖出信号（先检查卖出）
        if position > 0:
            should_sell, sell_reason = strategy.check_sell_signal(current_row, prev_row)
            if should_sell:
                # 执行卖出
                sell_value = position * close_price
                commission = sell_value * commission_rate
                cash += sell_value - commission
                
                # 记录交易
                if trades:
                    trades[-1].update({
                        'sell_date': current_row['date'],
                        'sell_price': close_price,
                        'sell_value': sell_value,
                        'sell_commission': commission,
                        'profit': sell_value - commission - trades[-1]['cost'],
                        'return': (sell_value - commission - trades[-1]['cost']) / trades[-1]['cost'],
                        'sell_reason': sell_reason
                    })
                
                sell_dates.append(current_row['date'])
                position = 0
                strategy.execute_sell(current_row, sell_reason)
        
        # 检查买入信号
        if position == 0 and strategy.check_buy_signal(current_row, prev_row):
            # 计算可买入股数
            available_cash = cash * position_size
            max_shares = int(available_cash * 0.99 / close_price)
            
            if max_shares > 0:
                position = max_shares
                buy_value = position * close_price
                commission = buy_value * commission_rate
                cash -= (buy_value + commission)
                
                # 记录交易
                trades.append({
                    'buy_date': current_row['date'],
                    'buy_price': close_price,
                    'shares': position,
                    'buy_value': buy_value,
                    'buy_commission': commission,
                    'cost': buy_value + commission
                })
                
                buy_dates.append(current_row['date'])
                strategy.execute_buy(current_row)
        
        # 计算当前组合价值
        current_position_value = position * close_price if position > 0 else 0
        portfolio_value = cash + current_position_value
        portfolio_values.append(portfolio_value)
    
    # 计算回测结果
    total_return = (portfolio_value - initial_capital) / initial_capital
    num_trades = len([t for t in trades if 'sell_date' in t])
    
    winning_trades = [t for t in trades if 'profit' in t and t['profit'] > 0]
    win_rate = len(winning_trades) / num_trades if num_trades > 0 else 0
    
    avg_profit = np.mean([t['profit'] for t in trades if 'profit' in t]) if winning_trades else 0
    
    results = {
        'strategy_name': 'STDBIAS策略',
        'initial_capital': initial_capital,
        'final_capital': portfolio_value,
        'total_return': total_return,
        'num_trades': num_trades,
        'win_rate': win_rate,
        'avg_profit': avg_profit,
        'trades': trades,
        'buy_dates': buy_dates,
        'sell_dates': sell_dates,
        'portfolio_values': portfolio_values,
        'max_drawdown': calculate_max_drawdown(portfolio_values),
        'sharpe_ratio': calculate_sharpe_ratio(portfolio_values, initial_capital)
    }
    
    logger.info(f"回测完成，总收益率：{total_return*100:.2f}%，交易次数：{num_trades}")
    
    return results


def calculate_max_drawdown(portfolio_values):
    """计算最大回撤"""
    if not portfolio_values:
        return 0
    
    peak = portfolio_values[0]
    max_dd = 0
    
    for value in portfolio_values:
        if value > peak:
            peak = value
        else:
            drawdown = (peak - value) / peak
            max_dd = max(max_dd, drawdown)
    
    return max_dd


def calculate_sharpe_ratio(portfolio_values, initial_capital, risk_free_rate=0.03):
    """计算夏普比率"""
    if len(portfolio_values) < 2:
        return 0
    
    returns = []
    for i in range(1, len(portfolio_values)):
        ret = (portfolio_values[i] - portfolio_values[i-1]) / portfolio_values[i-1]
        returns.append(ret)
    
    if not returns:
        return 0
    
    avg_return = np.mean(returns)
    std_return = np.std(returns)
    
    if std_return == 0:
        return 0
    
    # 年化
    annual_return = avg_return * 252  # 假设252个交易日
    annual_std = std_return * np.sqrt(252)
    
    sharpe = (annual_return - risk_free_rate) / annual_std
    return sharpe


if __name__ == "__main__":
    # 设置日志
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # 简单测试
    test_data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=100, freq='D'),
        'close': np.random.uniform(10, 20, 100),
        'STDBIAS': np.random.uniform(-5, 5, 100)
    })
    
    # 添加一些测试信号
    test_data.loc[10:15, 'STDBIAS'] = -2.5  # 买入信号
    test_data.loc[20:25, 'STDBIAS'] = 1.0   # 卖出信号
    
    try:
        results = run_stdbias_backtest(test_data, initial_capital=100000)
        print(f"测试完成，收益率：{results['total_return']*100:.2f}%")
        print(f"交易次数：{results['num_trades']}")
    except Exception as e:
        print(f"测试失败：{e}")