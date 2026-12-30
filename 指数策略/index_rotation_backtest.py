"""
指数轮动回测核心类
基于Position大小进行指数轮动策略回测

主要功能：
1. 根据各指数的POSITION值进行排序和资金分配
2. 支持日度/周度/月度轮动频率
3. 支持等权重和按POSITION值加权两种分配方式
4. 详细记录轮动交易明细和收益分析
"""

import os
import sys
import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class IndexRotationBacktest:
    """指数轮动回测核心类"""
    
    def __init__(self, data_dir: str = None):
        """
        初始化轮动回测系统
        
        Args:
            data_dir: 指数数据目录路径
        """
        if data_dir is None:
            # 默认使用当前脚本所在目录的processed_data文件夹
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.data_dir = os.path.join(script_dir, "processed_data")
        else:
            self.data_dir = data_dir
        self.indices_data = {}  # 存储各指数的数据
        self.rotation_frequency = 'monthly'  # 轮动频率: daily, weekly, monthly
        self.max_positions = 3  # 最大持仓指数数量
        self.allocation_method = 'equal_weight'  # 资金分配方式: equal_weight, position_weighted
        self.min_position_value = 0  # POSITION最小值要求
        self.commission_rate = 0.0015  # 交易手续费率
        self.max_position_weight = 1.0  # 单个持仓最大权重限制 (0.0-1.0)
        
        # 回测结果存储
        self.rotation_records = []  # 轮动记录
        self.portfolio_value = []  # 组合净值
        self.position_history = []  # 持仓历史
        
    def load_index_data(self, selected_indices: List[Tuple[str, str]]) -> bool:
        """
        加载选定指数的数据
        
        Args:
            selected_indices: 选定的指数列表 [(code, name), ...]
            
        Returns:
            bool: 是否成功加载数据
        """
        try:
            self.indices_data = {}
            missing_files = []
            
            for index_code, index_name in selected_indices:
                # 首先尝试精确匹配
                file_path = os.path.join(self.data_dir, f"{index_code}-{index_name}_indicators.csv")
                
                if not os.path.exists(file_path):
                    # 如果精确匹配失败，尝试查找以该代码开头的文件
                    import glob
                    pattern = os.path.join(self.data_dir, f"{index_code}-*_indicators.csv")
                    matching_files = glob.glob(pattern)
                    
                    if matching_files:
                        # 使用找到的第一个匹配文件
                        file_path = matching_files[0]
                        # 更新实际的文件名
                        actual_filename = os.path.basename(file_path)
                        actual_name = actual_filename.replace(f"{index_code}-", "").replace("_indicators.csv", "")
                        logger.info(f"找到指数 {index_code} 的匹配文件: {actual_filename}")
                    else:
                        missing_files.append(f"{index_code}-{index_name}")
                        continue
                    
                try:
                    df = pd.read_csv(file_path, encoding='utf-8-sig')
                    df['date'] = pd.to_datetime(df['date'])
                    
                    # 检查必要的列
                    required_columns = ['date', 'close', 'POSITION']
                    missing_columns = [col for col in required_columns if col not in df.columns]
                    
                    if missing_columns:
                        logger.warning(f"指数 {index_code} 缺失必要列: {missing_columns}")
                        continue
                    
                    # 处理缺失值
                    df['POSITION'] = df['POSITION'].fillna(0)
                    df = df.dropna(subset=['close'])
                    
                    self.indices_data[index_code] = {
                        'name': index_name,
                        'data': df.sort_values('date').reset_index(drop=True)
                    }
                    
                    logger.info(f"成功加载指数 {index_code}-{index_name}, 数据量: {len(df)}")
                    
                except Exception as e:
                    logger.error(f"加载指数 {index_code} 数据时出错: {str(e)}")
                    continue
            
            if missing_files:
                logger.warning(f"以下指数文件不存在: {missing_files}")
            
            if not self.indices_data:
                logger.error("没有成功加载任何指数数据")
                return False
                
            logger.info(f"总共成功加载了 {len(self.indices_data)} 个指数的数据")
            return True
            
        except Exception as e:
            logger.error(f"加载指数数据时出错: {str(e)}")
            return False
    
    def get_trading_dates(self, start_date: str, end_date: str) -> List[pd.Timestamp]:
        """
        获取交易日期列表
        
        Args:
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            List[pd.Timestamp]: 交易日期列表
        """
        if not self.indices_data:
            return []
        
        # 获取所有指数的交易日期交集
        all_dates = None
        for index_code, index_info in self.indices_data.items():
            df = index_info['data']
            index_dates = set(df['date'])
            
            if all_dates is None:
                all_dates = index_dates
            else:
                all_dates = all_dates.intersection(index_dates)
        
        if all_dates is None:
            return []
        
        # 筛选日期范围
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        
        valid_dates = [dt for dt in all_dates if start_dt <= dt <= end_dt]
        return sorted(valid_dates)
    
    def get_rebalance_dates(self, trading_dates: List[pd.Timestamp]) -> List[pd.Timestamp]:
        """
        根据轮动频率获取调仓日期
        
        Args:
            trading_dates: 所有交易日期
            
        Returns:
            List[pd.Timestamp]: 调仓日期列表
        """
        if not trading_dates:
            return []
        
        rebalance_dates = []
        
        if self.rotation_frequency == 'daily':
            rebalance_dates = trading_dates
        elif self.rotation_frequency == 'weekly':
            # 每周一调仓（或当周第一个交易日）
            current_week = None
            for date in trading_dates:
                week_key = (date.year, date.isocalendar()[1])
                if current_week != week_key:
                    rebalance_dates.append(date)
                    current_week = week_key
        elif self.rotation_frequency == 'monthly':
            # 每月第一个交易日调仓
            current_month = None
            for date in trading_dates:
                month_key = (date.year, date.month)
                if current_month != month_key:
                    rebalance_dates.append(date)
                    current_month = month_key
        
        return rebalance_dates
    
    def calculate_position_scores(self, date: pd.Timestamp) -> Dict[str, float]:
        """
        计算指定日期各指数的Position分数
        
        Args:
            date: 计算日期
            
        Returns:
            Dict[str, float]: {index_code: position_value}
        """
        position_scores = {}
        
        for index_code, index_info in self.indices_data.items():
            df = index_info['data']
            
            # 获取指定日期的数据
            date_data = df[df['date'] <= date]
            if date_data.empty:
                continue
            
            # 取最近一个交易日的POSITION值
            latest_data = date_data.iloc[-1]
            position_value = latest_data['POSITION']
            
            # 过滤掉低于最小值要求的指数
            if position_value >= self.min_position_value:
                position_scores[index_code] = position_value
        
        return position_scores
    
    def select_indices_for_rotation(self, position_scores: Dict[str, float]) -> List[Tuple[str, float]]:
        """
        根据Position分数选择轮动指数
        
        Args:
            position_scores: Position分数字典
            
        Returns:
            List[Tuple[str, float]]: [(index_code, position_value), ...]
        """
        if not position_scores:
            return []
        
        # 按Position值从高到低排序
        sorted_indices = sorted(position_scores.items(), key=lambda x: x[1], reverse=True)
        
        # 选择前N个指数
        selected = sorted_indices[:self.max_positions]
        
        return selected
    
    def calculate_allocation_weights(self, selected_indices: List[Tuple[str, float]]) -> Dict[str, float]:
        """
        计算资金分配权重
        
        Args:
            selected_indices: 选中的指数列表
            
        Returns:
            Dict[str, float]: {index_code: weight}
        """
        if not selected_indices:
            return {}
        
        allocation_weights = {}
        
        if self.allocation_method == 'equal_weight':
            # 等权重分配
            weight = 1.0 / len(selected_indices)
            for index_code, _ in selected_indices:
                allocation_weights[index_code] = weight
                
        elif self.allocation_method == 'position_weighted':
            # 按Position值加权分配
            total_position = sum(position_value for _, position_value in selected_indices)
            
            if total_position > 0:
                for index_code, position_value in selected_indices:
                    allocation_weights[index_code] = position_value / total_position
            else:
                # 如果总Position为0或负数，则等权重分配
                weight = 1.0 / len(selected_indices)
                for index_code, _ in selected_indices:
                    allocation_weights[index_code] = weight
        
        # 应用单个持仓权重上限约束
        allocation_weights = self._apply_position_weight_limit(allocation_weights)
        
        return allocation_weights
    
    def _apply_position_weight_limit(self, allocation_weights: Dict[str, float]) -> Dict[str, float]:
        """
        应用单个持仓权重上限约束
        
        Args:
            allocation_weights: 原始权重分配
            
        Returns:
            Dict[str, float]: 调整后的权重分配
        """
        if not allocation_weights:
            return allocation_weights
        
        # 如果权重上限为1.0（100%），不进行限制
        if self.max_position_weight >= 1.0:
            return allocation_weights
        
        adjusted_weights = allocation_weights.copy()
        max_iterations = 10  # 避免无限循环
        
        for iteration in range(max_iterations):
            # 找出超过上限的权重
            excess_indices = []
            valid_indices = []
            total_excess = 0
            
            for index_code, weight in adjusted_weights.items():
                if weight > self.max_position_weight:
                    excess_indices.append(index_code)
                    total_excess += weight - self.max_position_weight
                else:
                    valid_indices.append(index_code)
            
            # 如果没有超限情况，结束调整
            if not excess_indices:
                break
            
            # 将超限权重裁剪到上限
            for index_code in excess_indices:
                adjusted_weights[index_code] = self.max_position_weight
            
            # 如果有其他指数可以接收多余权重，按比例分配
            if valid_indices and total_excess > 0:
                valid_total = sum(adjusted_weights[idx] for idx in valid_indices)
                
                if valid_total > 0:
                    # 按现有权重比例分配多余权重
                    for index_code in valid_indices:
                        current_weight = adjusted_weights[index_code]
                        proportion = current_weight / valid_total
                        additional_weight = total_excess * proportion
                        adjusted_weights[index_code] = current_weight + additional_weight
                else:
                    # 如果所有有效指数权重为0，平均分配
                    additional_weight = total_excess / len(valid_indices)
                    for index_code in valid_indices:
                        adjusted_weights[index_code] += additional_weight
            else:
                # 如果没有其他指数可以接收权重，需要增加持仓数量或调整约束
                # 对于这种情况，我们按权重上限平均分配
                num_indices = len(adjusted_weights)
                remaining_weight = 1.0 - (num_indices * self.max_position_weight)
                
                if remaining_weight < 0:
                    # 无法满足约束条件，需要增加更多指数或调整上限
                    logger.warning(f"权重约束无法满足: {num_indices}只指数，每只最大{self.max_position_weight:.1%}，总和最大{num_indices * self.max_position_weight:.1%}")
                    # 强制按上限分配，权重总和可能小于1.0
                    for index_code in adjusted_weights.keys():
                        adjusted_weights[index_code] = self.max_position_weight
                break
        
        # 检查是否需要归一化
        total_weight = sum(adjusted_weights.values())
        num_indices = len(adjusted_weights)
        max_possible_weight = num_indices * self.max_position_weight
        
        # 只有在权重约束可满足的情况下才进行归一化
        if max_possible_weight >= 1.0 and total_weight > 0:
            # 可以满足约束，进行归一化
            for index_code in adjusted_weights.keys():
                adjusted_weights[index_code] = adjusted_weights[index_code] / total_weight
        else:
            # 无法满足约束，保持按上限分配的结果
            logger.warning(f"权重约束无法完全满足，权重总和: {total_weight:.3f}")
        
        # 检查是否还有权重超限（理论上不应该发生）
        has_violation = any(weight > self.max_position_weight + 0.001 for weight in adjusted_weights.values())
        if has_violation:
            logger.warning(f"权重约束调整后仍有超限: {adjusted_weights}")
        
        logger.debug(f"权重上限约束应用: 原始权重 {allocation_weights}, 调整后权重 {adjusted_weights}")
        return adjusted_weights
    
    def get_index_price(self, index_code: str, date: pd.Timestamp) -> Optional[float]:
        """
        获取指定日期的指数价格
        
        Args:
            index_code: 指数代码
            date: 日期
            
        Returns:
            Optional[float]: 指数价格
        """
        if index_code not in self.indices_data:
            return None
        
        df = self.indices_data[index_code]['data']
        date_data = df[df['date'] <= date]
        
        if date_data.empty:
            return None
        
        return float(date_data.iloc[-1]['close'])
    
    def run_backtest(self, start_date: str, end_date: str, initial_capital: float = 1000000) -> Dict:
        """
        执行轮动回测
        
        Args:
            start_date: 开始日期
            end_date: 结束日期
            initial_capital: 初始资金
            
        Returns:
            Dict: 回测结果
        """
        try:
            logger.info(f"开始轮动回测: {start_date} 到 {end_date}")
            
            # 初始化
            self.rotation_records = []
            self.portfolio_value = []
            self.position_history = []
            
            # 获取交易日期和调仓日期
            trading_dates = self.get_trading_dates(start_date, end_date)
            if not trading_dates:
                logger.error("没有找到有效的交易日期")
                return {}
            
            rebalance_dates = self.get_rebalance_dates(trading_dates)
            logger.info(f"交易日期数量: {len(trading_dates)}, 调仓日期数量: {len(rebalance_dates)}")
            
            # 初始化组合状态
            current_cash = initial_capital
            current_positions = {}  # {index_code: shares}
            current_allocation = {}  # {index_code: weight}
            
            # 开始回测循环
            for i, date in enumerate(trading_dates):
                is_rebalance_date = date in rebalance_dates
                
                # 计算当前组合价值
                portfolio_value = current_cash
                position_values = {}
                
                for index_code, shares in current_positions.items():
                    price = self.get_index_price(index_code, date)
                    if price is not None:
                        value = shares * price
                        portfolio_value += value
                        position_values[index_code] = value
                
                # 记录每日组合价值
                self.portfolio_value.append({
                    'date': date,
                    'portfolio_value': portfolio_value,
                    'cash': current_cash,
                    'positions': position_values.copy()
                })
                
                # 调仓日期执行轮动
                if is_rebalance_date:
                    logger.info(f"调仓日期: {date.strftime('%Y-%m-%d')}")
                    
                    # 计算Position分数
                    position_scores = self.calculate_position_scores(date)
                    
                    # 选择轮动指数
                    selected_indices = self.select_indices_for_rotation(position_scores)
                    
                    # 计算新的权重分配
                    new_allocation = self.calculate_allocation_weights(selected_indices)
                    
                    # 检查是否需要调仓 - 如果新配置与当前配置相同，跳过交易
                    if self._allocation_unchanged(current_allocation, new_allocation):
                        logger.info(f"  选中指数配置未变化，跳过交易")
                        # 记录无交易的轮动记录
                        self.rotation_records.append({
                            'date': date,
                            'old_allocation': current_allocation.copy(),
                            'new_allocation': new_allocation.copy(),
                            'position_scores': position_scores.copy(),
                            'trade_details': {
                                'sell_trades': [],
                                'buy_trades': [],
                                'new_cash': current_cash,
                                'new_positions': current_positions.copy(),
                                'total_commission': 0
                            }
                        })
                        continue
                    
                    logger.info(f"  配置发生变化，执行调仓交易")
                    
                    # 执行调仓交易 - 传入当前现金而不是组合价值
                    trade_details = self._execute_rebalance(
                        date, current_cash, current_positions, 
                        current_allocation, new_allocation, portfolio_value
                    )
                    
                    # 更新持仓状态 - 现金重新计算为剩余的流动资金
                    current_cash = max(0, trade_details['new_cash'])  # 确保现金不为负
                    current_positions = trade_details['new_positions']
                    old_allocation = current_allocation.copy()  # 保存旧配置
                    current_allocation = new_allocation
                    
                    # 记录轮动记录
                    self.rotation_records.append({
                        'date': date,
                        'old_allocation': old_allocation,  # 使用正确的旧配置
                        'new_allocation': new_allocation.copy(),
                        'position_scores': position_scores.copy(),
                        'trade_details': trade_details
                    })
                
                # 记录持仓历史
                self.position_history.append({
                    'date': date,
                    'allocation': current_allocation.copy(),
                    'positions': current_positions.copy(),
                    'cash': current_cash
                })
            
            # 计算回测结果
            result = self._calculate_backtest_results(initial_capital)
            
            logger.info("轮动回测完成")
            return result
            
        except Exception as e:
            logger.error(f"轮动回测时出错: {str(e)}")
            return {}
    
    def _execute_rebalance(self, date: pd.Timestamp, available_cash: float, 
                          current_positions: Dict[str, float], current_allocation: Dict[str, float],
                          new_allocation: Dict[str, float], total_value: float) -> Dict:
        """
        执行调仓交易 - 增量调整策略
        
        优化逻辑：
        1. 只卖出不在新配置中的持仓
        2. 只买入新增的指数
        3. 保持已有且仍需要的持仓不变
        
        Returns:
            Dict: 交易详情
        """
        trade_details = {
            'sell_trades': [],
            'buy_trades': [],
            'new_cash': available_cash,
            'new_positions': current_positions.copy(),
            'total_commission': 0
        }
        
        # 计算当前总的可用价值（现金 + 可卖出的持仓价值）
        total_available_value = available_cash
        current_position_values = {}
        
        # 计算当前每个持仓的价值
        for index_code, shares in current_positions.items():
            if shares > 0:
                price = self.get_index_price(index_code, date)
                if price is not None:
                    current_position_values[index_code] = shares * price
                    total_available_value += current_position_values[index_code]
        
        # 第一步：卖出不在新配置中的持仓
        for index_code in list(current_positions.keys()):
            if index_code not in new_allocation and index_code in current_position_values:
                shares = current_positions[index_code]
                price = self.get_index_price(index_code, date)
                
                if price is not None and shares > 0:
                    sell_value = shares * price
                    commission = sell_value * self.commission_rate
                    net_proceeds = sell_value - commission
                    
                    trade_details['sell_trades'].append({
                        'index_code': index_code,
                        'shares': shares,
                        'price': price,
                        'value': sell_value,
                        'commission': commission,
                        'net_proceeds': net_proceeds
                    })
                    
                    trade_details['new_cash'] += net_proceeds
                    trade_details['total_commission'] += commission
                    del trade_details['new_positions'][index_code]
                    logger.debug(f"卖出不需要的持仓: {index_code}, 获得现金 {net_proceeds:,.0f}")
        
        # 第二步：根据权重分配计算需要买入的指数
        if new_allocation:
            # 计算总的目标投资价值（考虑权重上限约束）
            total_target_weight = sum(new_allocation.values())
            total_target_value = total_available_value * total_target_weight
            
            for index_code, target_weight in new_allocation.items():
                if index_code not in current_positions:  # 只买入新增的指数
                    price = self.get_index_price(index_code, date)
                    
                    # 根据权重计算该指数的目标投资金额
                    target_value_for_index = total_available_value * target_weight
                    
                    if price is None or target_value_for_index <= 100:
                        continue
                    
                    # 计算实际投资金额（扣除手续费后）
                    actual_investment = target_value_for_index / (1 + self.commission_rate)
                    commission = actual_investment * self.commission_rate
                    total_cost = actual_investment + commission
                    shares_to_buy = actual_investment / price
                    
                    # 检查是否有足够现金，如果不足则调整投资金额
                    available_cash = trade_details['new_cash']
                    if total_cost <= available_cash:
                        trade_details['buy_trades'].append({
                            'index_code': index_code,
                            'shares': shares_to_buy,
                            'price': price,
                            'value': actual_investment,
                            'commission': commission,
                            'total_cost': total_cost
                        })
                        
                        trade_details['new_positions'][index_code] = shares_to_buy
                        trade_details['new_cash'] -= total_cost
                        trade_details['total_commission'] += commission
                        logger.debug(f"买入新指数: {index_code}, 花费 {total_cost:,.0f}")
                    elif available_cash > 100:  # 如果有少量现金，按实际可用现金投资
                        adjusted_investment = available_cash / (1 + self.commission_rate)
                        adjusted_commission = adjusted_investment * self.commission_rate
                        adjusted_total_cost = adjusted_investment + adjusted_commission
                        adjusted_shares = adjusted_investment / price
                        
                        trade_details['buy_trades'].append({
                            'index_code': index_code,
                            'shares': adjusted_shares,
                            'price': price,
                            'value': adjusted_investment,
                            'commission': adjusted_commission,
                            'total_cost': adjusted_total_cost
                        })
                        
                        trade_details['new_positions'][index_code] = adjusted_shares
                        trade_details['new_cash'] -= adjusted_total_cost
                        trade_details['total_commission'] += adjusted_commission
                        logger.debug(f"现金不足，调整买入 {index_code}: 目标 {total_cost:,.0f}, 实际 {adjusted_total_cost:,.0f}")
                    else:
                        logger.warning(f"现金不足买入 {index_code}: 需要 {total_cost:,.0f}, 剩余 {available_cash:,.0f}")
        
        logger.debug(f"增量调整完成: 卖出 {len(trade_details['sell_trades'])} 个, 买入 {len(trade_details['buy_trades'])} 个, 剩余现金 {trade_details['new_cash']:,.2f}")
        
        return trade_details
    
    def _allocation_unchanged(self, old_allocation: Dict[str, float], new_allocation: Dict[str, float]) -> bool:
        """
        检查配置是否没有变化
        
        Args:
            old_allocation: 旧的资金配置
            new_allocation: 新的资金配置
            
        Returns:
            bool: 如果配置没有变化返回True
        """
        # 如果指数数量不同，肯定有变化
        if len(old_allocation) != len(new_allocation):
            return False
        
        # 检查是否包含相同的指数
        if set(old_allocation.keys()) != set(new_allocation.keys()):
            return False
        
        # 对于等权重分配，如果指数相同就认为没有变化
        # 对于按Position加权，需要检查权重变化（但通常指数相同权重就相同）
        if self.allocation_method == 'equal_weight':
            return True  # 指数相同，等权重分配必然相同
        else:
            # 检查权重是否基本相同（允许小的数值误差）
            for index_code in old_allocation.keys():
                old_weight = old_allocation[index_code]
                new_weight = new_allocation[index_code]
                if abs(old_weight - new_weight) > 0.001:  # 0.1%的误差容忍
                    return False
            return True
    
    def _calculate_backtest_results(self, initial_capital: float) -> Dict:
        """
        计算回测结果统计
        
        Args:
            initial_capital: 初始资金
            
        Returns:
            Dict: 回测结果统计
        """
        if not self.portfolio_value:
            return {}
        
        # 转换为DataFrame便于计算
        df = pd.DataFrame(self.portfolio_value)
        
        # 基本统计
        final_value = df['portfolio_value'].iloc[-1]
        total_return = (final_value - initial_capital) / initial_capital
        
        # 计算日收益率
        df['daily_return'] = df['portfolio_value'].pct_change()
        
        # 年化收益率
        trading_days = len(df)
        if trading_days > 1:
            annual_return = (final_value / initial_capital) ** (252 / trading_days) - 1
        else:
            annual_return = 0
        
        # 波动率
        volatility = df['daily_return'].std() * np.sqrt(252) if len(df) > 1 else 0
        
        # 夏普比率
        sharpe_ratio = annual_return / volatility if volatility > 0 else 0
        
        # 最大回撤
        df['cummax'] = df['portfolio_value'].cummax()
        df['drawdown'] = (df['portfolio_value'] - df['cummax']) / df['cummax']
        max_drawdown = df['drawdown'].min()
        
        # 胜率
        win_rate = (df['daily_return'] > 0).sum() / len(df[df['daily_return'].notna()]) if len(df) > 1 else 0
        
        # 轮动统计
        rotation_count = len(self.rotation_records)
        total_commission = sum(record['trade_details']['total_commission'] for record in self.rotation_records)
        
        return {
            'initial_capital': initial_capital,
            'final_value': final_value,
            'total_return': total_return,
            'annual_return': annual_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'trading_days': trading_days,
            'rotation_count': rotation_count,
            'total_commission': total_commission,
            'commission_rate': total_commission / initial_capital if initial_capital > 0 else 0,
            'portfolio_history': df.to_dict('records'),
            'rotation_records': self.rotation_records,
            'position_history': self.position_history
        }
    
    def get_performance_summary(self) -> pd.DataFrame:
        """
        获取轮动表现汇总
        
        Returns:
            pd.DataFrame: 表现汇总表
        """
        if not self.rotation_records:
            return pd.DataFrame()
        
        summary_data = []
        
        for record in self.rotation_records:
            date = record['date']
            position_scores = record['position_scores']
            new_allocation = record['new_allocation']
            trade_details = record['trade_details']
            
            summary_data.append({
                '调仓日期': date.strftime('%Y-%m-%d'),
                '选中指数数量': len(new_allocation),
                '选中指数': ', '.join([f"{code}({new_allocation[code]:.1%})" for code in new_allocation.keys()]),
                'Position分数范围': f"{min(position_scores.values()):.2f} ~ {max(position_scores.values()):.2f}" if position_scores else "N/A",
                '交易手续费': trade_details['total_commission'],
                '买入交易数': len(trade_details['buy_trades']),
                '卖出交易数': len(trade_details['sell_trades'])
            })
        
        return pd.DataFrame(summary_data)