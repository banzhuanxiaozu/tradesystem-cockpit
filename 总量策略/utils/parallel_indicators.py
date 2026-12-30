"""
并行计算市场指标模块
使用进程池和向量化计算优化性能
"""

import pandas as pd
import numpy as np
from typing import Dict
import logging

# 避免在并行环境中使用tqdm，可能导致死锁

def calculate_new_high_250_count_parallel(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
    """并行版250日新高数量计算 - 向量化批处理"""
    # 使用向量化方法预处理所有数据
    valid_stocks = [(code, df) for code, df in stock_data_dict.items() 
                   if df is not None and not df.empty and 'NEW_HIGH_250' in df.columns]
    
    if not valid_stocks:
        return pd.Series(dtype=int)
    
    # 批量提取日期和值
    dates_list = []
    
    for stock_code, df in valid_stocks:
        # 使用numpy向量化操作
        dates = pd.to_datetime(df.index)
        values = pd.to_numeric(df['NEW_HIGH_250'], errors='coerce').fillna(0)
        
        # 只保留值为1的记录，减少内存使用
        mask = values == 1
        if mask.any():
            dates_list.extend(dates[mask])
    
    if not dates_list:
        return pd.Series(dtype=int)
    
    # 使用numpy统计，比groupby更快
    unique_dates, counts = np.unique(dates_list, return_counts=True)
    daily_count = pd.Series(counts, index=unique_dates)
    
    return daily_count.sort_index()

def calculate_limit_up_count_parallel(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
    """并行版涨停数量计算 - 向量化批处理"""
    # 预先分类股票代码以减少字符串比较开销
    high_threshold_codes = set()  # 创业板/科创板
    normal_threshold_codes = set()  # 主板/中小板
    
    for stock_code in stock_data_dict.keys():
        if stock_code.startswith(('300', '688')):
            high_threshold_codes.add(stock_code)
        else:
            normal_threshold_codes.add(stock_code)
    
    # 批量处理不同阈值的股票
    dates_list = []
    limit_up_list = []
    
    # 处理高阈值股票 (20%)
    _process_limit_batch(stock_data_dict, high_threshold_codes, 19.8, 
                       dates_list, limit_up_list, is_up=True)
    
    # 处理普通阈值股票 (10%)
    _process_limit_batch(stock_data_dict, normal_threshold_codes, 9.8, 
                       dates_list, limit_up_list, is_up=True)
    
    if not dates_list:
        return pd.Series(dtype=int)
    
    # 使用numpy批量统计
    dates_array = np.array(dates_list)
    limit_up_array = np.array(limit_up_list)
    
    # 统计每日涨停数量
    unique_dates = np.unique(dates_array)
    daily_counts = []
    
    for date in unique_dates:
        mask = dates_array == date
        count = np.sum(limit_up_array[mask])
        daily_counts.append(count)
    
    daily_count = pd.Series(daily_counts, index=pd.to_datetime(unique_dates))
    
    return daily_count.sort_index()

def calculate_limit_down_count_parallel(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
    """并行版跌停数量计算 - 向量化批处理"""
    # 预先分类股票代码
    high_threshold_codes = set()
    normal_threshold_codes = set()
    
    for stock_code in stock_data_dict.keys():
        if stock_code.startswith(('300', '688')):
            high_threshold_codes.add(stock_code)
        else:
            normal_threshold_codes.add(stock_code)
    
    dates_list = []
    limit_down_list = []
    
    # 处理高阈值股票 (-20%)
    _process_limit_batch(stock_data_dict, high_threshold_codes, -19.8, 
                       dates_list, limit_down_list, is_up=False)
    
    # 处理普通阈值股票 (-10%)
    _process_limit_batch(stock_data_dict, normal_threshold_codes, -9.8, 
                       dates_list, limit_down_list, is_up=False)
    
    if not dates_list:
        return pd.Series(dtype=int)
    
    # 使用numpy批量统计
    dates_array = np.array(dates_list)
    limit_down_array = np.array(limit_down_list)
    
    unique_dates = np.unique(dates_array)
    daily_counts = []
    
    for date in unique_dates:
        mask = dates_array == date
        count = np.sum(limit_down_array[mask])
        daily_counts.append(count)
    
    daily_count = pd.Series(daily_counts, index=pd.to_datetime(unique_dates))
    
    return daily_count.sort_index()

def calculate_trend_stock_count_parallel(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
    """并行版趋势股票数量计算 - 向量化批处理"""
    # 使用向量化方法处理
    valid_stocks = [(code, df) for code, df in stock_data_dict.items() 
                   if df is not None and not df.empty and 'BASICTREND' in df.columns]
    
    if not valid_stocks:
        return pd.Series(dtype=int)
    
    dates_list = []
    
    for stock_code, df in valid_stocks:
        # 使用numpy向量化操作
        dates = pd.to_datetime(df.index)
        values = pd.to_numeric(df['BASICTREND'], errors='coerce').fillna(0)
        
        # 只保留值为1的记录
        mask = values == 1
        if mask.any():
            dates_list.extend(dates[mask])
    
    if not dates_list:
        return pd.Series(dtype=int)
    
    # 使用numpy统计
    unique_dates, counts = np.unique(dates_list, return_counts=True)
    daily_count = pd.Series(counts, index=unique_dates)
    
    return daily_count.sort_index()

def calculate_startup_breakthrough_stock_count_parallel(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
    """并行版启动突破股票数量计算 - 向量化批处理"""
    # 使用向量化方法处理
    valid_stocks = [(code, df) for code, df in stock_data_dict.items() 
                   if df is not None and not df.empty and '启动突破策略持有时间' in df.columns]
    
    if not valid_stocks:
        return pd.Series(dtype=int)
    
    dates_list = []
    
    for stock_code, df in valid_stocks:
        # 使用numpy向量化操作
        dates = pd.to_datetime(df.index)
        values = pd.to_numeric(df['启动突破策略持有时间'], errors='coerce').fillna(0)
        
        # 只保留值大于0的记录
        mask = values > 0
        if mask.any():
            dates_list.extend(dates[mask])
    
    if not dates_list:
        return pd.Series(dtype=int)
    
    # 使用numpy统计
    unique_dates, counts = np.unique(dates_list, return_counts=True)
    daily_count = pd.Series(counts, index=unique_dates)
    
    return daily_count.sort_index()

def _process_limit_batch(stock_data_dict, stock_codes, threshold, dates_list, limit_list, is_up=True):
    """批量处理涨跌停计算"""
    for stock_code in stock_codes:
        df = stock_data_dict.get(stock_code)
        if df is None or df.empty or '收盘' not in df.columns or len(df) < 2:
            continue
        
        # 向量化计算涨跌幅
        pct_change = df['收盘'].pct_change() * 100
        
        # 根据阈值和方向判断涨停或跌停
        if is_up:
            is_limit = pct_change >= threshold
        else:
            is_limit = pct_change <= threshold
        
        # 只添加符合条件的记录
        limit_mask = is_limit.fillna(False)
        if limit_mask.any():
            limit_dates = pd.to_datetime(df.index[limit_mask])
            dates_list.extend(limit_dates)
            limit_list.extend([1] * len(limit_dates))

# 计算函数映射表
PARALLEL_CALCULATION_FUNCTIONS = {
    'NEW_HIGH_250_COUNT': calculate_new_high_250_count_parallel,
    'LIMIT_UP_COUNT': calculate_limit_up_count_parallel,
    'LIMIT_DOWN_COUNT': calculate_limit_down_count_parallel,
    'TREND_STOCK_COUNT': calculate_trend_stock_count_parallel,
    'STARTUP_BREAKTHROUGH_STOCK_COUNT': calculate_startup_breakthrough_stock_count_parallel
}