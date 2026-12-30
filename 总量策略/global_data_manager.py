"""
全局数据管理器 - 性能优化核心模块
解决重复数据加载的核心瓶颈问题

主要功能:
1. 全局单例数据管理，避免重复加载
2. 内存高效的数据缓存策略
3. 线程安全的数据访问
4. 智能的数据生命周期管理
"""

import os
import sys
import pandas as pd
import numpy as np
import threading
import time
import logging
from typing import Dict, Optional, Any
import weakref
import pickle
from functools import lru_cache

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GlobalDataManager:
    """全局数据管理器单例类"""
    
    _instance = None
    _lock = threading.RLock()
    
    def __new__(cls, data_dir: str = None):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance
    
    def __init__(self, data_dir: str = None):
        if self._initialized:
            return
            
        with self._lock:
            if self._initialized:
                return
                
            self.data_dir = data_dir
            self._market_structure_data = None
            self._industry_data = None
            self._market_indicators_cache = {}
            self._stock_industry_cache = {}
            self._load_times = {}
            self._access_counts = {}
            
            # 线程安全锁
            self._data_lock = threading.RLock()
            
            logger.info(f"全局数据管理器初始化完成 - 数据目录: {data_dir}")
            self._initialized = True
    
    @property
    def market_structure_data(self) -> Optional[pd.DataFrame]:
        """获取市场结构数据（线程安全、懒加载）"""
        if self._market_structure_data is None:
            with self._data_lock:
                if self._market_structure_data is None:  # 双重检查
                    self._load_market_structure_data()
        
        # 记录访问统计
        self._access_counts['market_structure'] = self._access_counts.get('market_structure', 0) + 1
        return self._market_structure_data
    
    @property 
    def industry_data(self) -> Optional[pd.DataFrame]:
        """获取行业数据（线程安全、懒加载）"""
        if self._industry_data is None:
            with self._data_lock:
                if self._industry_data is None:  # 双重检查
                    self._load_industry_data()
        
        # 记录访问统计        
        self._access_counts['industry'] = self._access_counts.get('industry', 0) + 1
        return self._industry_data
    
    def _load_market_structure_data(self):
        """加载市场结构数据（内部方法）"""
        try:
            start_time = time.time()
            market_structure_file = os.path.join(
                self.data_dir, "market_structure", "daily_market_structure.pkl"
            )
            
            if os.path.exists(market_structure_file):
                self._market_structure_data = pd.read_pickle(market_structure_file)
                self._market_structure_data['date'] = pd.to_datetime(self._market_structure_data['date'])
                self._market_structure_data.set_index('date', inplace=True)
                
                load_time = time.time() - start_time
                self._load_times['market_structure'] = load_time
                
                logger.info(f"市场结构数据加载完成: {len(self._market_structure_data)} 条记录, "
                           f"耗时: {load_time:.3f}秒")
            else:
                logger.warning(f"市场结构数据文件不存在: {market_structure_file}")
                self._market_structure_data = pd.DataFrame()
                
        except Exception as e:
            logger.error(f"加载市场结构数据失败: {e}")
            self._market_structure_data = pd.DataFrame()
    
    def _load_industry_data(self):
        """加载行业数据（内部方法）"""
        try:
            start_time = time.time()
            
            # 尝试多个可能的行业数据文件
            industry_files = [
                os.path.join(self.data_dir, "industry_stocks.csv"),
                os.path.join(self.data_dir, "industry_stocks.pkl"),
                os.path.join(self.data_dir, "industry", "industry_stocks.pkl"),
            ]
            
            for industry_file in industry_files:
                if os.path.exists(industry_file):
                    if industry_file.endswith('.csv'):
                        self._industry_data = pd.read_csv(industry_file)
                    else:
                        self._industry_data = pd.read_pickle(industry_file)
                    
                    load_time = time.time() - start_time
                    self._load_times['industry'] = load_time
                    
                    logger.info(f"行业数据加载完成: {len(self._industry_data)} 条记录, "
                               f"耗时: {load_time:.3f}秒, 文件: {industry_file}")
                    return
            
            logger.warning("未找到行业数据文件")
            self._industry_data = pd.DataFrame()
            
        except Exception as e:
            logger.error(f"加载行业数据失败: {e}")
            self._industry_data = pd.DataFrame()
    
    def get_stock_industry(self, stock_code: str) -> str:
        """获取股票行业信息（带缓存）"""
        if stock_code in self._stock_industry_cache:
            return self._stock_industry_cache[stock_code]
        
        industry_data = self.industry_data
        if industry_data is None or len(industry_data) == 0:
            return "未知行业"
        
        try:
            stock_code_normalized = str(stock_code).zfill(6)
            
            # 尝试不同的列名
            code_columns = ['代码', 'code', '股票代码', 'stock_code']
            industry_columns = ['行业', 'industry', '所属行业', 'sector']
            
            code_col = None
            industry_col = None
            
            # 找到对应的列名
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
                    self._stock_industry_cache[stock_code] = industry
                    return industry
            
        except Exception as e:
            logger.debug(f"获取股票 {stock_code} 行业信息失败: {e}")
        
        # 默认返回值
        self._stock_industry_cache[stock_code] = "未知行业"
        return "未知行业"
    
    def cache_market_indicator(self, indicator_name: str, data: Any):
        """缓存市场指标数据"""
        with self._data_lock:
            self._market_indicators_cache[indicator_name] = {
                'data': data,
                'timestamp': time.time()
            }
    
    def get_market_indicator(self, indicator_name: str, max_age_seconds: int = 3600) -> Optional[Any]:
        """获取缓存的市场指标数据"""
        with self._data_lock:
            if indicator_name in self._market_indicators_cache:
                cache_entry = self._market_indicators_cache[indicator_name]
                age = time.time() - cache_entry['timestamp']
                
                if age <= max_age_seconds:
                    return cache_entry['data']
                else:
                    # 过期数据删除
                    del self._market_indicators_cache[indicator_name]
        
        return None
    
    def clear_cache(self):
        """清理缓存数据"""
        with self._data_lock:
            self._market_indicators_cache.clear()
            self._stock_industry_cache.clear()
            logger.info("数据缓存已清理")
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取数据管理器统计信息"""
        return {
            'market_structure_loaded': self._market_structure_data is not None,
            'industry_data_loaded': self._industry_data is not None,
            'market_structure_size': len(self._market_structure_data) if self._market_structure_data is not None else 0,
            'industry_data_size': len(self._industry_data) if self._industry_data is not None else 0,
            'cached_indicators': len(self._market_indicators_cache),
            'cached_industries': len(self._stock_industry_cache),
            'load_times': self._load_times.copy(),
            'access_counts': self._access_counts.copy()
        }
    
    def preload_all_data(self):
        """预加载所有数据"""
        logger.info("开始预加载所有全局数据...")
        start_time = time.time()
        
        # 触发懒加载
        _ = self.market_structure_data
        _ = self.industry_data
        
        total_time = time.time() - start_time
        stats = self.get_statistics()
        
        logger.info(f"全局数据预加载完成，总耗时: {total_time:.3f}秒")
        logger.info(f"统计信息: {stats}")

# 全局实例获取函数
_global_data_manager = None

def get_global_data_manager(data_dir: str = None) -> GlobalDataManager:
    """获取全局数据管理器实例"""
    global _global_data_manager
    if _global_data_manager is None:
        _global_data_manager = GlobalDataManager(data_dir)
    return _global_data_manager

# 便捷函数
def get_market_structure_data(data_dir: str = None) -> Optional[pd.DataFrame]:
    """便捷函数：获取市场结构数据"""
    manager = get_global_data_manager(data_dir)
    return manager.market_structure_data

def get_industry_data(data_dir: str = None) -> Optional[pd.DataFrame]:
    """便捷函数：获取行业数据"""
    manager = get_global_data_manager(data_dir)
    return manager.industry_data

def get_stock_industry(stock_code: str, data_dir: str = None) -> str:
    """便捷函数：获取股票行业"""
    manager = get_global_data_manager(data_dir)
    return manager.get_stock_industry(stock_code)

if __name__ == "__main__":
    # 测试代码
    data_dir = r"G:\交易系统V0.5-20250815\总量策略\data"
    
    # 测试全局数据管理器
    manager = get_global_data_manager(data_dir)
    
    # 预加载所有数据
    manager.preload_all_data()
    
    # 测试数据访问
    market_data = manager.market_structure_data
    industry_data = manager.industry_data
    
    # 测试股票行业查询
    test_stocks = ['000001', '000002', '600000', '600036']
    for stock in test_stocks:
        industry = manager.get_stock_industry(stock)
        print(f"股票 {stock} 行业: {industry}")
    
    # 显示统计信息
    stats = manager.get_statistics()
    print(f"统计信息: {stats}")