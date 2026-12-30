"""
高性能回测系统优化版本
主要优化点：
1. 数据预加载和缓存
2. 向量化计算
3. 内存优化
4. 多进程优化
5. 减少重复计算
"""

import os
import sys
import pandas as pd
import numpy as np
import multiprocessing
import concurrent.futures
from functools import lru_cache
import pickle
import logging
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HighPerformanceBacktester:
    """高性能回测系统"""
    
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.market_data_cache = None
        self.industry_data_cache = None
        self.technical_indicators_cache = {}
        
    @lru_cache(maxsize=128)
    def load_market_structure_data(self):
        """缓存的市场结构数据加载"""
        if self.market_data_cache is not None:
            return self.market_data_cache
            
        try:
            market_file = os.path.join(self.data_dir, "market_structure", "daily_market_structure.pkl")
            if os.path.exists(market_file):
                self.market_data_cache = pd.read_pickle(market_file)
                self.market_data_cache['date'] = pd.to_datetime(self.market_data_cache['date'])
                self.market_data_cache.set_index('date', inplace=True)
                logger.info(f"市场结构数据加载完成: {len(self.market_data_cache)} 条记录")
                return self.market_data_cache
        except Exception as e:
            logger.error(f"加载市场结构数据失败: {e}")
        return None
    
    @lru_cache(maxsize=64)
    def load_industry_data(self):
        """缓存的行业数据加载"""
        if self.industry_data_cache is not None:
            return self.industry_data_cache
            
        try:
            industry_file = os.path.join(self.data_dir, "industry_stocks.csv")
            if os.path.exists(industry_file):
                self.industry_data_cache = pd.read_csv(industry_file)
                logger.info(f"行业数据加载完成: {len(self.industry_data_cache)} 条记录")
                return self.industry_data_cache
        except Exception as e:
            logger.error(f"加载行业数据失败: {e}")
        return None
    
    def precompute_technical_indicators(self, data: pd.DataFrame, stock_code: str) -> pd.DataFrame:
        """预计算技术指标（向量化）"""
        if stock_code in self.technical_indicators_cache:
            return self.technical_indicators_cache[stock_code]
        
        # 复制数据以避免修改原始数据
        enhanced_data = data.copy()
        
        # 向量化计算所有常用技术指标
        close_prices = enhanced_data['收盘']
        high_prices = enhanced_data['最高']
        low_prices = enhanced_data['最低']
        volumes = enhanced_data['成交量']
        
        # 批量计算移动平均线
        for period in [5, 10, 20, 30, 60, 120]:
            if len(enhanced_data) >= period:
                enhanced_data[f'MA{period}'] = close_prices.rolling(period, min_periods=1).mean()
        
        # 批量计算成交量移动平均线
        for period in [5, 10, 20, 30]:
            if len(enhanced_data) >= period:
                enhanced_data[f'VOL_MA{period}'] = volumes.rolling(period, min_periods=1).mean()
        
        # 价格变动指标
        enhanced_data['日涨跌幅'] = close_prices.pct_change() * 100
        enhanced_data['累计涨跌幅'] = (close_prices / close_prices.iloc[0] - 1) * 100
        
        # 新高新低指标
        for period in [20, 60, 120]:
            if len(enhanced_data) >= period:
                enhanced_data[f'近{period}日最高'] = high_prices.rolling(period, min_periods=1).max()
                enhanced_data[f'近{period}日最低'] = low_prices.rolling(period, min_periods=1).min()
                enhanced_data[f'近{period}日新高'] = (high_prices == enhanced_data[f'近{period}日最高']).astype(int)
                enhanced_data[f'近{period}日新低'] = (low_prices == enhanced_data[f'近{period}日最低']).astype(int)
        
        # 成交额相关指标
        if '成交额' in enhanced_data.columns:
            amount = enhanced_data['成交额']
            for period in [5, 10, 20]:
                if len(enhanced_data) >= period:
                    enhanced_data[f'成交额MA{period}'] = amount.rolling(period, min_periods=1).mean()
                    enhanced_data[f'成交额比值_{period}'] = amount / enhanced_data[f'成交额MA{period}']
        
        # 价格位置指标
        for period in [20, 60]:
            if len(enhanced_data) >= period:
                period_high = high_prices.rolling(period, min_periods=1).max()
                period_low = low_prices.rolling(period, min_periods=1).min()
                enhanced_data[f'{period}日价格位置'] = (close_prices - period_low) / (period_high - period_low) * 100
        
        # 缓存结果
        self.technical_indicators_cache[stock_code] = enhanced_data
        
        return enhanced_data
    
    def vectorized_condition_check(self, data: pd.DataFrame, conditions: List[Dict], logic: str = "OR") -> pd.Series:
        """向量化条件检查"""
        if not conditions:
            return pd.Series(False, index=data.index)
        
        # 收集所有条件的结果
        condition_results = []
        
        for condition in conditions:
            indicator1 = condition.get('indicator1', '')
            condition_type = condition.get('condition', '')
            indicator2 = condition.get('indicator2', '')
            use_value = condition.get('use_value', False)
            value = condition.get('value', 0)
            
            # 获取指标数据
            if indicator1 in data.columns:
                left_values = data[indicator1]
            else:
                condition_results.append(pd.Series(False, index=data.index))
                continue
            
            # 获取比较值
            if use_value:
                right_values = value
            elif indicator2 in data.columns:
                right_values = data[indicator2]
            else:
                condition_results.append(pd.Series(False, index=data.index))
                continue
            
            # 向量化比较
            if condition_type == '大于':
                result = left_values > right_values
            elif condition_type == '小于':
                result = left_values < right_values
            elif condition_type == '等于':
                result = np.isclose(left_values, right_values, rtol=1e-5)
            elif condition_type == '大于等于':
                result = left_values >= right_values
            elif condition_type == '小于等于':
                result = left_values <= right_values
            else:
                result = pd.Series(False, index=data.index)
            
            condition_results.append(result.fillna(False))
        
        # 组合条件结果
        if logic.upper() == "AND":
            final_result = pd.Series(True, index=data.index)
            for result in condition_results:
                final_result &= result
        else:  # OR
            final_result = pd.Series(False, index=data.index)
            for result in condition_results:
                final_result |= result
        
        return final_result.fillna(False)
    
    def optimized_backtest_single_stock(self, stock_code: str, data: pd.DataFrame, 
                                      start_date: str, end_date: str,
                                      buy_conditions: List[Dict], buy_logic: str,
                                      sell_conditions: List[Dict], sell_logic: str,
                                      initial_capital: float, commission_rate: float,
                                      slippage: float, stamp_duty_rate: float) -> Tuple:
        """优化的单股票回测"""
        
        # 日期过滤
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        
        # 扩展数据范围以计算技术指标
        extended_start = start_dt - pd.Timedelta(days=200)
        extended_data = data[data.index >= extended_start].copy()
        
        if len(extended_data) == 0:
            return stock_code, None, "无数据"
        
        # 预计算技术指标
        enhanced_data = self.precompute_technical_indicators(extended_data, stock_code)
        
        # 过滤到回测期间
        backtest_data = enhanced_data[(enhanced_data.index >= start_dt) & 
                                    (enhanced_data.index <= end_dt)].copy()
        
        if len(backtest_data) == 0:
            return stock_code, None, "回测期间无数据"
        
        # 向量化生成交易信号
        buy_signals = self.vectorized_condition_check(backtest_data, buy_conditions, buy_logic)
        sell_signals = self.vectorized_condition_check(backtest_data, sell_conditions, sell_logic)
        
        # 执行回测计算（向量化）
        result = self.vectorized_backtest_execution(
            backtest_data, buy_signals, sell_signals,
            initial_capital, commission_rate, slippage, stamp_duty_rate
        )
        
        return stock_code, result, "成功"
    
    def vectorized_backtest_execution(self, data: pd.DataFrame, buy_signals: pd.Series, 
                                    sell_signals: pd.Series, initial_capital: float,
                                    commission_rate: float, slippage: float, 
                                    stamp_duty_rate: float) -> Dict:
        """向量化回测执行"""
        
        # 初始化数组（使用numpy提高性能）
        prices = data['收盘'].values
        n_days = len(data)
        
        # 使用numpy数组替代pandas Series以提高性能
        positions = np.zeros(n_days)
        cash = np.full(n_days, initial_capital, dtype=float)
        portfolio_values = np.full(n_days, initial_capital, dtype=float)
        
        # 交易记录
        trades = []
        current_position = 0
        current_shares = 0
        
        # 逐日处理（暂时保留循环，后续可进一步向量化）
        for i in range(n_days):
            current_price = prices[i]
            current_date = data.index[i]
            
            # 更新组合价值
            if i > 0:
                cash[i] = cash[i-1]
                
            portfolio_values[i] = cash[i] + current_shares * current_price
            
            # 买入信号处理
            if buy_signals.iloc[i] and current_position == 0:
                # 计算可买入股数（考虑手续费和滑点）
                available_cash = cash[i]
                effective_price = current_price * (1 + slippage)
                max_shares = int(available_cash / (effective_price * (1 + commission_rate))) // 100 * 100
                
                if max_shares >= 100:  # 至少一手
                    current_shares = max_shares
                    cost = current_shares * effective_price * (1 + commission_rate)
                    cash[i] -= cost
                    current_position = 1
                    
                    trades.append({
                        'date': current_date,
                        'action': 'buy',
                        'price': effective_price,
                        'shares': current_shares,
                        'cost': cost
                    })
            
            # 卖出信号处理
            elif sell_signals.iloc[i] and current_position == 1:
                effective_price = current_price * (1 - slippage)
                revenue = current_shares * effective_price * (1 - commission_rate - stamp_duty_rate)
                cash[i] += revenue
                
                trades.append({
                    'date': current_date,
                    'action': 'sell',
                    'price': effective_price,
                    'shares': current_shares,
                    'revenue': revenue
                })
                
                current_shares = 0
                current_position = 0
            
            positions[i] = current_position
        
        # 计算收益指标
        final_portfolio_value = portfolio_values[-1]
        total_return = (final_portfolio_value - initial_capital) / initial_capital * 100
        
        # 计算其他指标
        daily_returns = np.diff(portfolio_values) / portfolio_values[:-1]
        daily_returns = daily_returns[~np.isnan(daily_returns)]
        
        if len(daily_returns) > 0:
            sharpe_ratio = np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(252) if np.std(daily_returns) > 0 else 0
            max_drawdown = self.calculate_max_drawdown(portfolio_values)
        else:
            sharpe_ratio = 0
            max_drawdown = 0
        
        result = {
            'total_return': total_return,
            'final_value': final_portfolio_value,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'num_trades': len(trades),
            'trades': trades,
            'portfolio_values': portfolio_values,
            'positions': positions
        }
        
        return result
    
    def calculate_max_drawdown(self, portfolio_values: np.ndarray) -> float:
        """计算最大回撤"""
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - peak) / peak
        return abs(np.min(drawdown)) * 100
    
    def batch_backtest(self, stock_codes: List[str], start_date: str, end_date: str,
                      buy_conditions: List[Dict], buy_logic: str,
                      sell_conditions: List[Dict], sell_logic: str,
                      initial_capital: float = 100000, commission_rate: float = 0.0003,
                      slippage: float = 0.001, stamp_duty_rate: float = 0.001,
                      max_workers: int = None) -> Dict:
        """批量回测（多进程优化版）"""
        
        if max_workers is None:
            max_workers = min(8, os.cpu_count())
        
        logger.info(f"开始批量回测 {len(stock_codes)} 只股票，使用 {max_workers} 个进程")
        
        # 预加载所有数据（优先使用缓存文件）
        stock_data_cache = {}
        for stock_code in stock_codes:
            try:
                # 首先尝试加载缓存文件
                cache_file = os.path.join(self.data_dir, 'cache', f"{stock_code}_cache.pkl")
                csv_file = os.path.join(self.data_dir, f"{stock_code}.csv")
                
                if os.path.exists(cache_file):
                    data = pd.read_pickle(cache_file)
                    # 确保索引是datetime类型
                    if not isinstance(data.index, pd.DatetimeIndex):
                        data.index = pd.to_datetime(data.index)
                    stock_data_cache[stock_code] = data
                elif os.path.exists(csv_file):
                    data = pd.read_csv(csv_file, index_col=0, parse_dates=True)
                    stock_data_cache[stock_code] = data
                else:
                    logger.warning(f"股票数据文件不存在: {stock_code}")
            except Exception as e:
                logger.error(f"加载股票 {stock_code} 数据失败: {e}")
        
        logger.info(f"成功预加载 {len(stock_data_cache)} 只股票数据")
        
        # 准备任务参数
        task_params = []
        for stock_code in stock_codes:
            if stock_code in stock_data_cache:
                params = {
                    'stock_code': stock_code,
                    'data': stock_data_cache[stock_code],
                    'start_date': start_date,
                    'end_date': end_date,
                    'buy_conditions': buy_conditions,
                    'buy_logic': buy_logic,
                    'sell_conditions': sell_conditions,
                    'sell_logic': sell_logic,
                    'initial_capital': initial_capital,
                    'commission_rate': commission_rate,
                    'slippage': slippage,
                    'stamp_duty_rate': stamp_duty_rate
                }
                task_params.append(params)
        
        # 执行并行回测
        results = {}
        
        # 使用进程池进行并行计算
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_stock = {
                executor.submit(optimized_single_stock_backtest_task, params): params['stock_code'] 
                for params in task_params
            }
            
            for future in concurrent.futures.as_completed(future_to_stock):
                stock_code = future_to_stock[future]
                try:
                    result_code, result_data, status = future.result()
                    results[result_code] = {
                        'data': result_data,
                        'status': status
                    }
                    if len(results) % 10 == 0:
                        logger.info(f"已完成 {len(results)}/{len(task_params)} 只股票回测")
                except Exception as e:
                    logger.error(f"股票 {stock_code} 回测失败: {e}")
                    results[stock_code] = {
                        'data': None,
                        'status': f'失败: {e}'
                    }
        
        logger.info(f"批量回测完成，成功: {sum(1 for r in results.values() if r['status'] == '成功')}/{len(results)}")
        
        return results

def optimized_single_stock_backtest_task(params):
    """优化的单股票回测任务（用于多进程）"""
    try:
        # 在进程内创建回测器实例
        backtest_system = HighPerformanceBacktester(params.get('data_dir', ''))
        
        return backtest_system.optimized_backtest_single_stock(
            params['stock_code'],
            params['data'],
            params['start_date'],
            params['end_date'],
            params['buy_conditions'],
            params['buy_logic'],
            params['sell_conditions'],
            params['sell_logic'],
            params['initial_capital'],
            params['commission_rate'],
            params['slippage'],
            params['stamp_duty_rate']
        )
    except Exception as e:
        return params['stock_code'], None, f"失败: {e}"

# 性能测试函数
def performance_test():
    """性能测试"""
    data_dir = r"G:\交易系统V0.5-20250815\总量策略\data"
    backtest_system = HighPerformanceBacktester(data_dir)
    
    # 测试数据
    test_stocks = ['000001', '000002', '600000', '600036', '000858']
    buy_conditions = [
        {'indicator1': 'MA5', 'condition': '大于', 'indicator2': 'MA20', 'use_value': False}
    ]
    sell_conditions = [
        {'indicator1': '收盘', 'condition': '小于', 'indicator2': 'MA20', 'use_value': False}
    ]
    
    import time
    start_time = time.time()
    
    results = backtest_system.batch_backtest(
        test_stocks,
        '2024-01-01',
        '2024-12-31',
        buy_conditions,
        'OR',
        sell_conditions,
        'OR',
        max_workers=4
    )
    
    end_time = time.time()
    
    print(f"回测完成，耗时: {end_time - start_time:.2f} 秒")
    print(f"成功回测股票数: {sum(1 for r in results.values() if r['status'] == '成功')}")
    
    return results

if __name__ == "__main__":
    performance_test()