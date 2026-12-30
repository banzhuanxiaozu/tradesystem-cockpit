"""
简化版并行计算市场指标模块
避免复杂的并行操作，重点优化计算逻辑
"""

import pandas as pd
import numpy as np
from typing import Dict

def calculate_new_high_250_count_fast(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
    """快速版250日新高数量计算"""
    try:
        # 收集所有有效数据
        all_dates = []
        
        for stock_code, df in stock_data_dict.items():
            if df is None or df.empty or 'NEW_HIGH_250' not in df.columns:
                continue
                
            # 向量化操作
            values = df['NEW_HIGH_250'].fillna(0)
            mask = values == 1
            
            if mask.any():
                dates = pd.to_datetime(df.index[mask])
                all_dates.extend(dates)
        
        if not all_dates:
            return pd.Series(dtype=int)
        
        # 快速统计
        unique_dates, counts = np.unique(all_dates, return_counts=True)
        return pd.Series(counts, index=unique_dates).sort_index()
        
    except Exception as e:
        print(f"NEW_HIGH_250_COUNT 计算出错: {e}")
        return pd.Series(dtype=int)

def calculate_limit_up_count_fast(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
    """快速版涨停数量计算"""
    try:
        all_dates = []
        
        for stock_code, df in stock_data_dict.items():
            if df is None or df.empty or '收盘' not in df.columns or len(df) < 2:
                continue
            
            # 计算涨跌幅
            pct_change = df['收盘'].pct_change() * 100
            
            # 判断涨停阈值
            if stock_code.startswith(('300', '688')):
                threshold = 19.8
            else:
                threshold = 9.8
            
            # 找到涨停日期
            mask = pct_change >= threshold
            mask = mask.fillna(False)
            
            if mask.any():
                dates = pd.to_datetime(df.index[mask])
                all_dates.extend(dates)
        
        if not all_dates:
            return pd.Series(dtype=int)
        
        # 快速统计
        unique_dates, counts = np.unique(all_dates, return_counts=True)
        return pd.Series(counts, index=unique_dates).sort_index()
        
    except Exception as e:
        print(f"LIMIT_UP_COUNT 计算出错: {e}")
        return pd.Series(dtype=int)

def calculate_limit_down_count_fast(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
    """快速版跌停数量计算"""
    try:
        all_dates = []
        
        for stock_code, df in stock_data_dict.items():
            if df is None or df.empty or '收盘' not in df.columns or len(df) < 2:
                continue
            
            # 计算涨跌幅
            pct_change = df['收盘'].pct_change() * 100
            
            # 判断跌停阈值
            if stock_code.startswith(('300', '688')):
                threshold = -19.8
            else:
                threshold = -9.8
            
            # 找到跌停日期
            mask = pct_change <= threshold
            mask = mask.fillna(False)
            
            if mask.any():
                dates = pd.to_datetime(df.index[mask])
                all_dates.extend(dates)
        
        if not all_dates:
            return pd.Series(dtype=int)
        
        # 快速统计
        unique_dates, counts = np.unique(all_dates, return_counts=True)
        return pd.Series(counts, index=unique_dates).sort_index()
        
    except Exception as e:
        print(f"LIMIT_DOWN_COUNT 计算出错: {e}")
        return pd.Series(dtype=int)

def calculate_trend_stock_count_fast(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
    """快速版趋势股票数量计算"""
    try:
        all_dates = []
        
        for stock_code, df in stock_data_dict.items():
            if df is None or df.empty or 'BASICTREND' not in df.columns:
                continue
                
            # 向量化操作
            values = df['BASICTREND'].fillna(0)
            mask = values == 1
            
            if mask.any():
                dates = pd.to_datetime(df.index[mask])
                all_dates.extend(dates)
        
        if not all_dates:
            return pd.Series(dtype=int)
        
        # 快速统计
        unique_dates, counts = np.unique(all_dates, return_counts=True)
        return pd.Series(counts, index=unique_dates).sort_index()
        
    except Exception as e:
        print(f"TREND_STOCK_COUNT 计算出错: {e}")
        return pd.Series(dtype=int)

def calculate_startup_breakthrough_stock_count_fast(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
    """快速版启动突破股票数量计算"""
    try:
        all_dates = []
        
        for stock_code, df in stock_data_dict.items():
            if df is None or df.empty or '启动突破策略持有时间' not in df.columns:
                continue
                
            # 向量化操作
            values = df['启动突破策略持有时间'].fillna(0)
            mask = values > 0
            
            if mask.any():
                dates = pd.to_datetime(df.index[mask])
                all_dates.extend(dates)
        
        if not all_dates:
            return pd.Series(dtype=int)
        
        # 快速统计
        unique_dates, counts = np.unique(all_dates, return_counts=True)
        return pd.Series(counts, index=unique_dates).sort_index()
        
    except Exception as e:
        print(f"STARTUP_BREAKTHROUGH_STOCK_COUNT 计算出错: {e}")
        return pd.Series(dtype=int)

# 简化的计算函数映射表
FAST_CALCULATION_FUNCTIONS = {
    'NEW_HIGH_250_COUNT': calculate_new_high_250_count_fast,
    'LIMIT_UP_COUNT': calculate_limit_up_count_fast,
    'LIMIT_DOWN_COUNT': calculate_limit_down_count_fast,
    'TREND_STOCK_COUNT': calculate_trend_stock_count_fast,
    'STARTUP_BREAKTHROUGH_STOCK_COUNT': calculate_startup_breakthrough_stock_count_fast
}