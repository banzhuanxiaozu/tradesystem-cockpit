"""
优化的回测工作进程模块
解决进程间数据传输瓶颈，大幅提升多进程回测效率

主要优化：
1. 最小化进程间数据传输
2. 工作进程内数据缓存
3. 全局数据的高效共享
4. 向量化回测计算
"""

import os
import sys
import pandas as pd
import numpy as np
import pickle
import logging
import time
from typing import Dict, List, Tuple, Optional, Any
import multiprocessing as mp
from functools import lru_cache
import warnings
warnings.filterwarnings('ignore')

# 导入全局数据管理器
from global_data_manager import get_global_data_manager, get_market_structure_data, get_stock_industry

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 全局变量，在工作进程中缓存数据
_worker_data_cache = {}
_worker_market_data = None
_worker_industry_data = None

def init_worker_process(data_dir: str):
    """
    初始化工作进程
    在每个工作进程启动时调用，预加载全局数据
    """
    global _worker_market_data, _worker_industry_data, _worker_data_cache
    
    try:
        logger.info(f"初始化工作进程 PID={os.getpid()}")
        
        # 在工作进程中获取全局数据管理器
        data_manager = get_global_data_manager(data_dir)
        
        # 预加载全局数据到工作进程
        _worker_market_data = data_manager.market_structure_data
        _worker_industry_data = data_manager.industry_data
        
        logger.info(f"工作进程初始化完成 - 市场数据: {len(_worker_market_data) if _worker_market_data is not None else 0} 条, "
                   f"行业数据: {len(_worker_industry_data) if _worker_industry_data is not None else 0} 条")
        
    except Exception as e:
        logger.error(f"工作进程初始化失败: {e}")
        _worker_market_data = pd.DataFrame()
        _worker_industry_data = pd.DataFrame()

def get_worker_market_data() -> pd.DataFrame:
    """获取工作进程中的市场数据"""
    global _worker_market_data
    if _worker_market_data is None:
        _worker_market_data = pd.DataFrame()
    return _worker_market_data

def get_worker_industry_data() -> pd.DataFrame:
    """获取工作进程中的行业数据"""
    global _worker_industry_data
    if _worker_industry_data is None:
        _worker_industry_data = pd.DataFrame()
    return _worker_industry_data

def get_worker_stock_industry(stock_code: str) -> str:
    """获取股票行业信息（工作进程缓存版）"""
    global _worker_data_cache
    
    cache_key = f"industry_{stock_code}"
    if cache_key in _worker_data_cache:
        return _worker_data_cache[cache_key]
    
    industry_data = get_worker_industry_data()
    if industry_data is None or len(industry_data) == 0:
        _worker_data_cache[cache_key] = "未知行业"
        return "未知行业"
    
    try:
        stock_code_normalized = str(stock_code).zfill(6)
        
        # 尝试不同的列名
        code_columns = ['代码', 'code', '股票代码', 'stock_code']
        industry_columns = ['行业', 'industry', '所属行业', 'sector']
        
        code_col = None
        industry_col = None
        
        for col in code_columns:
            if col in industry_data.columns:
                code_col = col
                break
        
        for col in industry_columns:
            if col in industry_data.columns:
                industry_col = col
                break
        
        if code_col and industry_col:
            row = industry_data[industry_data[code_col] == stock_code_normalized]
            if not row.empty:
                industry = str(row.iloc[0][industry_col])
                _worker_data_cache[cache_key] = industry
                return industry
        
    except Exception as e:
        logger.debug(f"获取股票 {stock_code} 行业信息失败: {e}")
    
    _worker_data_cache[cache_key] = "未知行业"
    return "未知行业"

def optimized_single_stock_backtest_worker(task_params: Dict[str, Any]) -> Tuple[str, Any, str]:
    """
    优化的单股票回测工作函数
    最小化数据传输，使用工作进程缓存
    """
    try:
        stock_code = task_params['stock_code']
        start_time = time.time()
        
        # 从参数中获取股票数据（这是唯一需要传输的大数据）
        stock_data = task_params['stock_data']
        
        # 获取其他回测参数
        start_date = task_params['start_date']
        end_date = task_params['end_date']
        buy_conditions = task_params['buy_conditions']
        buy_logic = task_params.get('buy_logic', 'OR')
        sell_conditions = task_params['sell_conditions']
        sell_logic = task_params.get('sell_logic', 'OR')
        market_conditions = task_params.get('market_conditions', [])
        industry_conditions = task_params.get('industry_conditions', [])
        initial_capital = task_params.get('initial_capital', 100000)
        commission_rate = task_params.get('commission_rate', 0.0003)
        slippage = task_params.get('slippage', 0.001)
        stamp_duty_rate = task_params.get('stamp_duty_rate', 0.001)
        strategy_type = task_params.get('strategy_type', 'default')
        
        # 使用工作进程缓存的全局数据
        market_data = get_worker_market_data()
        stock_industry = get_worker_stock_industry(stock_code)
        
        # 执行回测（使用优化的向量化方法）
        result = execute_optimized_backtest(
            stock_code=stock_code,
            stock_data=stock_data,
            market_data=market_data,
            stock_industry=stock_industry,
            start_date=start_date,
            end_date=end_date,
            buy_conditions=buy_conditions,
            sell_conditions=sell_conditions,
            buy_logic=buy_logic,
            sell_logic=sell_logic,
            market_conditions=market_conditions,
            industry_conditions=industry_conditions,
            initial_capital=initial_capital,
            commission_rate=commission_rate,
            slippage=slippage,
            stamp_duty_rate=stamp_duty_rate,
            strategy_type=strategy_type
        )
        
        execution_time = time.time() - start_time
        
        if result is not None:
            result['execution_time'] = execution_time
            return stock_code, result, "成功"
        else:
            return stock_code, None, "回测执行失败"
            
    except Exception as e:
        logger.error(f"工作进程回测股票 {task_params.get('stock_code', 'unknown')} 失败: {e}")
        return task_params.get('stock_code', 'unknown'), None, f"失败: {str(e)}"

def execute_optimized_backtest(stock_code: str, stock_data: pd.DataFrame,
                              market_data: pd.DataFrame, stock_industry: str,
                              start_date: str, end_date: str,
                              buy_conditions: List[Dict], sell_conditions: List[Dict],
                              buy_logic: str = 'OR', sell_logic: str = 'OR',
                              market_conditions: List[Dict] = None,
                              industry_conditions: List[Dict] = None,
                              initial_capital: float = 100000,
                              commission_rate: float = 0.0003,
                              slippage: float = 0.001,
                              stamp_duty_rate: float = 0.001,
                              strategy_type: str = 'default') -> Optional[Dict]:
    """
    执行优化的回测计算
    向量化计算，高效处理
    """
    try:
        # 日期过滤和数据准备
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        
        # 扩展数据范围以计算技术指标
        extended_start = start_dt - pd.Timedelta(days=200)
        extended_data = stock_data[stock_data.index >= extended_start].copy()
        
        if len(extended_data) == 0:
            return None
        
        # 预计算技术指标（向量化）
        enhanced_data = precompute_technical_indicators(extended_data)
        
        # 过滤到回测期间
        backtest_data = enhanced_data[(enhanced_data.index >= start_dt) & 
                                    (enhanced_data.index <= end_dt)].copy()
        
        if len(backtest_data) == 0:
            return None
        
        # 生成交易信号（向量化）
        buy_signals = generate_buy_signals_vectorized(
            backtest_data, market_data, stock_industry,
            buy_conditions, market_conditions, industry_conditions, buy_logic
        )
        
        sell_signals = generate_sell_signals_vectorized(
            backtest_data, sell_conditions, sell_logic
        )
        
        # 执行回测计算（向量化）
        result = execute_vectorized_backtest(
            backtest_data, buy_signals, sell_signals,
            initial_capital, commission_rate, slippage, stamp_duty_rate
        )
        
        return result
        
    except Exception as e:
        logger.error(f"执行回测计算失败 {stock_code}: {e}")
        return None

def precompute_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """预计算技术指标（向量化优化版）"""
    enhanced_data = data.copy()
    
    try:
        # 获取基础数据
        close_prices = enhanced_data['收盘']
        high_prices = enhanced_data['最高'] if '最高' in enhanced_data.columns else close_prices
        low_prices = enhanced_data['最低'] if '最低' in enhanced_data.columns else close_prices
        volumes = enhanced_data['成交量'] if '成交量' in enhanced_data.columns else pd.Series(0, index=enhanced_data.index)
        
        # 批量计算移动平均线（向量化）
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
        
    except Exception as e:
        logger.error(f"预计算技术指标失败: {e}")
    
    return enhanced_data

def generate_buy_signals_vectorized(data: pd.DataFrame, market_data: pd.DataFrame, 
                                  stock_industry: str, buy_conditions: List[Dict],
                                  market_conditions: List[Dict], industry_conditions: List[Dict],
                                  logic: str = 'OR') -> pd.Series:
    """生成买入信号（向量化）"""
    try:
        # 初始化信号为False
        buy_signals = pd.Series(False, index=data.index)
        
        # 检查市场条件（如果有）
        if market_conditions and len(market_data) > 0:
            market_ok = check_market_conditions_vectorized(data, market_data, market_conditions)
        else:
            market_ok = pd.Series(True, index=data.index)
        
        # 检查行业条件（如果有）
        if industry_conditions and len(market_data) > 0:
            industry_ok = check_industry_conditions_vectorized(data, market_data, stock_industry, industry_conditions)
        else:
            industry_ok = pd.Series(True, index=data.index)
        
        # 检查个股买入条件
        if buy_conditions:
            stock_conditions_result = check_conditions_vectorized(data, buy_conditions, logic)
        else:
            stock_conditions_result = pd.Series(False, index=data.index)
        
        # 综合所有条件
        buy_signals = market_ok & industry_ok & stock_conditions_result
        
        return buy_signals.fillna(False)
        
    except Exception as e:
        logger.error(f"生成买入信号失败: {e}")
        return pd.Series(False, index=data.index)

def generate_sell_signals_vectorized(data: pd.DataFrame, sell_conditions: List[Dict],
                                   logic: str = 'OR') -> pd.Series:
    """生成卖出信号（向量化）"""
    try:
        if not sell_conditions:
            return pd.Series(False, index=data.index)
        
        return check_conditions_vectorized(data, sell_conditions, logic)
        
    except Exception as e:
        logger.error(f"生成卖出信号失败: {e}")
        return pd.Series(False, index=data.index)

def check_conditions_vectorized(data: pd.DataFrame, conditions: List[Dict], 
                               logic: str = 'OR') -> pd.Series:
    """检查条件（向量化）"""
    if not conditions:
        return pd.Series(False, index=data.index)
    
    condition_results = []
    
    for condition in conditions:
        try:
            indicator1 = condition.get('indicator1', '')
            condition_type = condition.get('condition', '')
            indicator2 = condition.get('indicator2', '')
            use_value = condition.get('use_value', False)
            value = condition.get('value', 0)
            
            # 获取左侧数据
            if indicator1 in data.columns:
                left_values = data[indicator1]
            else:
                condition_results.append(pd.Series(False, index=data.index))
                continue
            
            # 获取右侧数据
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
            
        except Exception as e:
            logger.debug(f"条件检查失败: {e}")
            condition_results.append(pd.Series(False, index=data.index))
    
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

def check_market_conditions_vectorized(data: pd.DataFrame, market_data: pd.DataFrame,
                                     conditions: List[Dict]) -> pd.Series:
    """检查市场条件（向量化）"""
    # 简化实现，可以根据需要扩展
    return pd.Series(True, index=data.index)

def check_industry_conditions_vectorized(data: pd.DataFrame, market_data: pd.DataFrame,
                                       stock_industry: str, conditions: List[Dict]) -> pd.Series:
    """检查行业条件（向量化）"""
    # 简化实现，可以根据需要扩展
    return pd.Series(True, index=data.index)

def execute_vectorized_backtest(data: pd.DataFrame, buy_signals: pd.Series, 
                               sell_signals: pd.Series, initial_capital: float,
                               commission_rate: float, slippage: float, 
                               stamp_duty_rate: float) -> Dict:
    """执行向量化回测计算"""
    try:
        # 初始化数组
        prices = data['收盘'].values
        n_days = len(data)
        
        positions = np.zeros(n_days)
        cash = np.full(n_days, initial_capital, dtype=float)
        portfolio_values = np.full(n_days, initial_capital, dtype=float)
        
        # 交易记录
        trades = []
        current_position = 0
        current_shares = 0
        
        # 逐日处理（后续可进一步向量化）
        for i in range(n_days):
            current_price = prices[i]
            current_date = data.index[i]
            
            # 更新组合价值
            if i > 0:
                cash[i] = cash[i-1]
                
            portfolio_values[i] = cash[i] + current_shares * current_price
            
            # 买入信号处理
            if buy_signals.iloc[i] and current_position == 0:
                available_cash = cash[i]
                effective_price = current_price * (1 + slippage)
                max_shares = int(available_cash / (effective_price * (1 + commission_rate))) // 100 * 100
                
                if max_shares >= 100:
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
            max_drawdown = calculate_max_drawdown_vectorized(portfolio_values)
        else:
            sharpe_ratio = 0
            max_drawdown = 0
        
        return {
            'total_return': total_return,
            'final_value': final_portfolio_value,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'num_trades': len(trades),
            'trades': trades,
            'portfolio_values': portfolio_values.tolist(),
            'positions': positions.tolist()
        }
        
    except Exception as e:
        logger.error(f"向量化回测执行失败: {e}")
        return None

def calculate_max_drawdown_vectorized(portfolio_values: np.ndarray) -> float:
    """计算最大回撤（向量化）"""
    try:
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - peak) / peak
        return abs(np.min(drawdown)) * 100
    except:
        return 0.0

if __name__ == "__main__":
    # 测试优化的工作进程
    data_dir = r"G:\交易系统V0.5-20250815\总量策略\data"
    init_worker_process(data_dir)
    
    # 简单测试
    print("优化的回测工作进程模块测试完成")