"""
超高性能预加载系统
主要优化：
1. 并行数据加载
2. 内存映射文件
3. 延迟计算技术指标
4. 异步I/O操作
5. 数据压缩和缓存策略
"""

import os
import sys
import concurrent.futures
import multiprocessing
import pandas as pd
import numpy as np
import pickle
import time
import logging
from typing import Dict, List, Optional, Tuple
from functools import lru_cache
import threading
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

# 尝试导入psutil，如果没有则使用替代方案
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class UltraFastPreloader:
    """超高性能数据预加载器"""
    
    def __init__(self, data_dir: str, enable_compression: bool = True):
        self.data_dir = data_dir
        self.cache_dir = os.path.join(data_dir, 'cache')
        self.enable_compression = enable_compression
        self.memory_cache = {}
        self.lock = threading.RLock()
        
        # 检测系统资源
        self.cpu_count = os.cpu_count() or 4
        if HAS_PSUTIL:
            self.memory_gb = psutil.virtual_memory().total / (1024**3)
        else:
            self.memory_gb = 8.0  # 默认假设8GB内存
        
        # 动态调整并行参数
        self.io_workers = min(16, self.cpu_count * 2)  # I/O密集型任务
        self.cpu_workers = min(8, self.cpu_count)      # CPU密集型任务
        
        logger.info(f"预加载器初始化 - CPU: {self.cpu_count}核, 内存: {self.memory_gb:.1f}GB")
        logger.info(f"I/O工作线程: {self.io_workers}, CPU工作进程: {self.cpu_workers}")
    
    def parallel_file_loader(self, stock_codes: List[str]) -> Dict[str, pd.DataFrame]:
        """并行加载文件数据"""
        logger.info(f"开始并行加载 {len(stock_codes)} 只股票数据...")
        start_time = time.time()
        
        # 使用线程池进行I/O密集的文件加载
        with ThreadPoolExecutor(max_workers=self.io_workers) as executor:
            future_to_stock = {
                executor.submit(self._load_single_stock_fast, stock_code): stock_code 
                for stock_code in stock_codes
            }
            
            stock_data_cache = {}
            completed = 0
            
            for future in concurrent.futures.as_completed(future_to_stock):
                stock_code = future_to_stock[future]
                try:
                    data = future.result()
                    if data is not None:
                        stock_data_cache[stock_code] = data
                    completed += 1
                    
                    if completed % 10 == 0:
                        elapsed = time.time() - start_time
                        rate = completed / elapsed
                        eta = (len(stock_codes) - completed) / rate if rate > 0 else 0
                        logger.info(f"并行加载进度: {completed}/{len(stock_codes)} "
                                  f"({rate:.1f}股/秒, 预计剩余: {eta:.1f}秒)")
                        
                except Exception as e:
                    logger.error(f"加载股票 {stock_code} 失败: {e}")
        
        elapsed = time.time() - start_time
        logger.info(f"并行加载完成: {len(stock_data_cache)}/{len(stock_codes)} 只股票, "
                   f"耗时: {elapsed:.2f}秒, 速度: {len(stock_codes)/elapsed:.1f}股/秒")
        
        return stock_data_cache
    
    def _load_single_stock_fast(self, stock_code: str) -> Optional[pd.DataFrame]:
        """快速加载单只股票数据"""
        try:
            # 优先使用内存缓存
            if stock_code in self.memory_cache:
                return self.memory_cache[stock_code]
            
            # 尝试多种文件格式，按速度优先级排序
            file_paths = [
                os.path.join(self.cache_dir, f"{stock_code}_cache.pkl"),
                os.path.join(self.data_dir, f"{stock_code}.pkl"),
                os.path.join(self.data_dir, f"{stock_code}.csv"),
                os.path.join(self.data_dir, f"{stock_code}.parquet")  # parquet最快
            ]
            
            for file_path in file_paths:
                if os.path.exists(file_path):
                    data = self._load_file_optimized(file_path)
                    if data is not None:
                        # 缓存到内存（如果内存足够）
                        if self._can_cache_to_memory():
                            with self.lock:
                                self.memory_cache[stock_code] = data
                        return data
            
            return None
            
        except Exception as e:
            logger.error(f"快速加载股票 {stock_code} 失败: {e}")
            return None
    
    def _load_file_optimized(self, file_path: str) -> Optional[pd.DataFrame]:
        """优化的文件加载方法"""
        try:
            if file_path.endswith('.parquet'):
                # Parquet格式最快
                return pd.read_parquet(file_path)
                
            elif file_path.endswith('.pkl'):
                # 直接加载pickle文件（简化版本）
                data = pd.read_pickle(file_path)
                        
                # 确保索引是datetime类型
                if not isinstance(data.index, pd.DatetimeIndex):
                    data.index = pd.to_datetime(data.index)
                return data
                
            elif file_path.endswith('.csv'):
                # 优化的CSV加载
                return pd.read_csv(
                    file_path, 
                    index_col=0, 
                    parse_dates=True,
                    engine='c',  # 使用C引擎更快
                    low_memory=False
                )
            
            return None
            
        except Exception as e:
            logger.debug(f"加载文件 {file_path} 失败: {e}")
            return None
    
    def _can_cache_to_memory(self) -> bool:
        """检查是否可以缓存到内存（优化版）"""
        if HAS_PSUTIL:
            available_memory = psutil.virtual_memory().available / (1024**3)  # GB
            total_memory = psutil.virtual_memory().total / (1024**3)  # GB
        else:
            available_memory = 8.0  # 提高默认假设到8GB可用内存
            total_memory = 16.0     # 假设16GB总内存
            
        cache_size = len(self.memory_cache)
        
        # 动态调整缓存策略：
        # 1. 如果总内存>16GB，可以缓存更多股票
        # 2. 如果可用内存>4GB，允许缓存更多数据
        # 3. 对于5000只股票的场景，适当提高缓存限制
        
        if total_memory >= 32:  # 32GB+内存
            max_cache_stocks = 2000
            min_available = 8.0
        elif total_memory >= 16:  # 16GB+内存
            max_cache_stocks = 1000
            min_available = 4.0
        else:  # 小于16GB内存
            max_cache_stocks = 500
            min_available = 2.0
        
        return available_memory > min_available and cache_size < max_cache_stocks
    
    def lazy_indicator_precompute(self, stock_data: Dict[str, pd.DataFrame], 
                                indicators_needed: List[str] = None) -> Dict[str, pd.DataFrame]:
        """延迟计算技术指标（只计算需要的指标）"""
        if indicators_needed is None:
            indicators_needed = ['MA5', 'MA10', 'MA20', 'MA30', 'VOL_MA20']
        
        logger.info(f"开始延迟计算技术指标: {indicators_needed}")
        start_time = time.time()
        
        # 使用进程池并行计算技术指标
        with ProcessPoolExecutor(max_workers=self.cpu_workers) as executor:
            tasks = []
            for stock_code, data in stock_data.items():
                task = executor.submit(
                    self._compute_indicators_batch, 
                    stock_code, data, indicators_needed
                )
                tasks.append((stock_code, task))
            
            enhanced_data = {}
            completed = 0
            
            for stock_code, task in tasks:
                try:
                    result = task.result()
                    if result is not None:
                        enhanced_data[stock_code] = result
                    completed += 1
                    
                    if completed % 20 == 0:
                        elapsed = time.time() - start_time
                        rate = completed / elapsed
                        eta = (len(tasks) - completed) / rate if rate > 0 else 0
                        logger.info(f"指标计算进度: {completed}/{len(tasks)} "
                                  f"({rate:.1f}股/秒, 预计剩余: {eta:.1f}秒)")
                        
                except Exception as e:
                    logger.error(f"计算股票 {stock_code} 指标失败: {e}")
        
        elapsed = time.time() - start_time
        logger.info(f"技术指标计算完成: {len(enhanced_data)} 只股票, "
                   f"耗时: {elapsed:.2f}秒")
        
        return enhanced_data
    
    @staticmethod
    def _compute_indicators_batch(stock_code: str, data: pd.DataFrame, 
                                indicators_needed: List[str]) -> Optional[pd.DataFrame]:
        """批量计算技术指标（优化版本）"""
        try:
            enhanced_data = data.copy()
            
            # 获取价格和成交量数据
            close_prices = enhanced_data['收盘']
            volumes = enhanced_data['成交量'] if '成交量' in enhanced_data.columns else None
            
            # 只计算需要的指标
            for indicator in indicators_needed:
                if indicator.startswith('MA') and indicator[2:].isdigit():
                    period = int(indicator[2:])
                    if len(enhanced_data) >= period:
                        enhanced_data[indicator] = close_prices.rolling(
                            period, min_periods=1
                        ).mean()
                        
                elif indicator.startswith('VOL_MA') and volumes is not None:
                    period = int(indicator[6:])
                    if len(enhanced_data) >= period:
                        enhanced_data[indicator] = volumes.rolling(
                            period, min_periods=1
                        ).mean()
                        
                elif indicator == '日涨跌幅':
                    enhanced_data[indicator] = close_prices.pct_change() * 100
                    
                elif indicator == '累计涨跌幅':
                    enhanced_data[indicator] = (close_prices / close_prices.iloc[0] - 1) * 100
            
            return enhanced_data
            
        except Exception as e:
            logger.error(f"计算股票 {stock_code} 指标时出错: {e}")
            return None
    
    def smart_preload(self, stock_codes: List[str], 
                     precompute_indicators: bool = True,
                     indicators_needed: List[str] = None,
                     batch_size: int = None) -> Dict[str, pd.DataFrame]:
        """智能预加载（综合优化方案 - 大规模数据集优化版）"""
        logger.info(f"开始智能预加载 {len(stock_codes)} 只股票...")
        total_start = time.time()
        
        # 动态调整批处理大小
        if batch_size is None:
            # 根据可用内存和股票数量智能调整批处理大小
            if HAS_PSUTIL:
                available_memory = psutil.virtual_memory().available / (1024**3)
                if available_memory > 16:
                    batch_size = 1000  # 大内存：1000股票/批次
                elif available_memory > 8:
                    batch_size = 500   # 中内存：500股票/批次  
                else:
                    batch_size = 200   # 小内存：200股票/批次
            else:
                batch_size = 500       # 默认批次大小
        
        # 如果股票数量较少，不使用批处理
        if len(stock_codes) <= batch_size:
            return self._single_batch_preload(stock_codes, precompute_indicators, indicators_needed)
        
        # 大规模数据集使用批处理策略
        logger.info(f"使用批处理策略，批次大小: {batch_size}")
        all_data = {}
        
        for i in range(0, len(stock_codes), batch_size):
            batch_stocks = stock_codes[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (len(stock_codes) + batch_size - 1) // batch_size
            
            logger.info(f"处理批次 {batch_num}/{total_batches}: {len(batch_stocks)} 只股票")
            
            # 处理当前批次
            batch_data = self._single_batch_preload(batch_stocks, precompute_indicators, indicators_needed)
            all_data.update(batch_data)
            
            # 内存管理：如果内存使用过高，清理部分缓存
            if HAS_PSUTIL and psutil.virtual_memory().percent > 85:
                logger.warning("内存使用率过高，清理部分缓存...")
                self._partial_cache_cleanup()
        
        total_elapsed = time.time() - total_start
        logger.info(f"批处理智能预加载完成: {len(all_data)} 只股票, "
                   f"总耗时: {total_elapsed:.2f}秒, "
                   f"平均速度: {len(stock_codes)/total_elapsed:.1f}股/秒")
        
        return all_data
    
    def _single_batch_preload(self, stock_codes: List[str], 
                             precompute_indicators: bool = True,
                             indicators_needed: List[str] = None) -> Dict[str, pd.DataFrame]:
        """单批次预加载"""
        # 第一阶段：并行加载数据文件
        stock_data = self.parallel_file_loader(stock_codes)
        
        if not stock_data:
            logger.warning("没有成功加载任何股票数据")
            return {}
        
        # 第二阶段：延迟计算技术指标（可选）
        if precompute_indicators:
            enhanced_data = self.lazy_indicator_precompute(stock_data, indicators_needed)
        else:
            enhanced_data = stock_data
        
        return enhanced_data
    
    def _partial_cache_cleanup(self):
        """部分缓存清理"""
        with self.lock:
            cache_size = len(self.memory_cache)
            if cache_size > 100:  # 只有缓存较多时才清理
                # 清理最老的50%缓存（简化版LRU）
                items_to_remove = cache_size // 2
                keys_to_remove = list(self.memory_cache.keys())[:items_to_remove]
                
                for key in keys_to_remove:
                    del self.memory_cache[key]
                
                logger.info(f"清理了 {items_to_remove} 个缓存项，剩余: {len(self.memory_cache)}")
    
    def adaptive_preload(self, stock_codes: List[str], 
                        max_memory_usage_percent: float = 80.0) -> Dict[str, pd.DataFrame]:
        """自适应预加载 - 根据内存使用情况动态调整"""
        logger.info(f"开始自适应预加载 {len(stock_codes)} 只股票，内存限制: {max_memory_usage_percent}%")
        
        all_data = {}
        remaining_stocks = stock_codes.copy()
        
        while remaining_stocks:
            # 检查当前内存使用情况
            if HAS_PSUTIL:
                memory_percent = psutil.virtual_memory().percent
                if memory_percent > max_memory_usage_percent:
                    logger.warning(f"内存使用率 {memory_percent:.1f}% 超过限制，暂停加载")
                    break
                
                # 根据内存使用情况动态调整批次大小
                if memory_percent < 50:
                    batch_size = 500
                elif memory_percent < 70:
                    batch_size = 200
                else:
                    batch_size = 100
            else:
                batch_size = 200
            
            # 处理当前批次
            current_batch = remaining_stocks[:batch_size]
            remaining_stocks = remaining_stocks[batch_size:]
            
            batch_data = self._single_batch_preload(current_batch, True, None)
            all_data.update(batch_data)
            
            logger.info(f"已加载 {len(all_data)} 只股票，剩余 {len(remaining_stocks)} 只")
        
        logger.info(f"自适应预加载完成: {len(all_data)} 只股票")
        return all_data
    
    def clear_cache(self):
        """清理内存缓存"""
        with self.lock:
            self.memory_cache.clear()
        logger.info("内存缓存已清理")
    
    def get_cache_info(self):
        """获取缓存信息"""
        with self.lock:
            cache_count = len(self.memory_cache)
            
        if HAS_PSUTIL:
            available_memory = psutil.virtual_memory().available / (1024**3)
            used_memory = psutil.virtual_memory().used / (1024**3)
        else:
            available_memory = 4.0
            used_memory = 4.0
        
        return {
            'cached_stocks': cache_count,
            'available_memory_gb': available_memory,
            'used_memory_gb': used_memory,
            'can_cache_more': self._can_cache_to_memory()
        }

# 全局预加载器实例
_global_preloader = None

def get_global_preloader(data_dir: str = None) -> UltraFastPreloader:
    """获取全局预加载器实例"""
    global _global_preloader
    if _global_preloader is None and data_dir:
        _global_preloader = UltraFastPreloader(data_dir)
    return _global_preloader

# 简化版本，移除异步相关代码以减少依赖

if __name__ == "__main__":
    # 测试预加载性能
    data_dir = r"G:\交易系统V0.5-20250815\总量策略\data"
    
    # 获取测试股票列表
    cache_dir = os.path.join(data_dir, 'cache')
    test_stocks = []
    
    if os.path.exists(cache_dir):
        for file in os.listdir(cache_dir):
            if file.endswith('_cache.pkl'):
                stock_code = file.replace('_cache.pkl', '')
                test_stocks.append(stock_code)
                if len(test_stocks) >= 50:  # 测试50只股票
                    break
    
    if test_stocks:
        print(f"开始测试预加载性能，股票数量: {len(test_stocks)}")
        
        # 测试超高性能预加载器
        preloader = UltraFastPreloader(data_dir)
        
        start_time = time.time()
        results = preloader.smart_preload(test_stocks, precompute_indicators=True)
        end_time = time.time()
        
        print(f"超高性能预加载完成:")
        print(f"- 加载股票数: {len(results)}")
        print(f"- 总耗时: {end_time - start_time:.2f} 秒")
        print(f"- 平均速度: {len(test_stocks)/(end_time - start_time):.1f} 股/秒")
        
        # 显示缓存信息
        cache_info = preloader.get_cache_info()
        print(f"- 缓存状态: {cache_info}")
        
        print("\n超高性能预加载测试完成！")
    else:
        print("未找到测试数据")