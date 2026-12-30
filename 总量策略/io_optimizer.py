"""
I/O性能优化模块
专门解决数据加载瓶颈问题，提高CPU利用率
"""

import os
import threading
import asyncio
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import pickle
import logging
from typing import Dict, List, Optional, Any, Tuple
import time
from pathlib import Path

logger = logging.getLogger(__name__)

class AsyncDataLoader:
    """
    异步数据加载器
    使用多线程预加载和缓存机制
    """
    
    def __init__(self, data_dir: str, max_io_threads: int = 8):
        self.data_dir = Path(data_dir)
        self.cache_dir = self.data_dir / "cache"
        self.max_io_threads = max_io_threads
        self.memory_cache = {}  # 内存缓存
        self.cache_lock = threading.RLock()
        self.io_executor = ThreadPoolExecutor(max_workers=max_io_threads, thread_name_prefix="DataLoader")
        
    def preload_stock_data_batch(self, stock_codes: List[str]) -> Dict[str, pd.DataFrame]:
        """
        批量预加载股票数据
        
        Args:
            stock_codes: 股票代码列表
            
        Returns:
            股票数据字典
        """
        start_time = time.time()
        
        # 分批处理以避免内存过载
        batch_size = min(20, len(stock_codes))
        results = {}
        
        for i in range(0, len(stock_codes), batch_size):
            batch_codes = stock_codes[i:i + batch_size]
            batch_results = self._load_batch_parallel(batch_codes)
            results.update(batch_results)
            
            # 记录进度
            loaded_count = len(results)
            logger.info(f"已预加载 {loaded_count}/{len(stock_codes)} 只股票数据")
        
        load_time = time.time() - start_time
        logger.info(f"批量预加载完成: {len(results)}/{len(stock_codes)} 只股票, "
                   f"耗时 {load_time:.2f}秒, 速度 {len(stock_codes)/load_time:.1f} 股/秒")
        
        return results
    
    def _load_batch_parallel(self, stock_codes: List[str]) -> Dict[str, pd.DataFrame]:
        """并行加载一批股票数据"""
        futures = []
        
        # 提交所有加载任务
        for stock_code in stock_codes:
            future = self.io_executor.submit(self._load_single_stock, stock_code)
            futures.append((stock_code, future))
        
        # 收集结果
        results = {}
        for stock_code, future in futures:
            try:
                data = future.result(timeout=10)  # 10秒超时
                if data is not None:
                    results[stock_code] = data
            except Exception as e:
                logger.warning(f"加载股票 {stock_code} 数据失败: {e}")
        
        return results
    
    def _load_single_stock(self, stock_code: str) -> Optional[pd.DataFrame]:
        """加载单只股票数据"""
        # 先检查内存缓存
        with self.cache_lock:
            if stock_code in self.memory_cache:
                return self.memory_cache[stock_code]
        
        # 从磁盘加载
        cache_file = self.cache_dir / f"{stock_code}_cache.pkl"
        
        if not cache_file.exists():
            logger.warning(f"股票 {stock_code} 缓存文件不存在: {cache_file}")
            return None
        
        try:
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            
            # 加入内存缓存（限制缓存大小）
            with self.cache_lock:
                if len(self.memory_cache) < 100:  # 最多缓存100只股票
                    self.memory_cache[stock_code] = data
            
            return data
            
        except Exception as e:
            logger.error(f"加载股票 {stock_code} 数据失败: {e}")
            return None
    
    def clear_cache(self):
        """清理内存缓存"""
        with self.cache_lock:
            self.memory_cache.clear()
        logger.info("内存缓存已清理")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        with self.cache_lock:
            return {
                'memory_cache_size': len(self.memory_cache),
                'io_threads': self.max_io_threads,
                'cache_hit_ratio': len(self.memory_cache) / max(1, len(self.memory_cache))
            }

class BatchTaskScheduler:
    """
    批量任务调度器
    优化任务分配以提高CPU利用率
    """
    
    def __init__(self, total_stocks: int, max_workers: int):
        self.total_stocks = total_stocks
        self.max_workers = max_workers
        self.optimal_batch_size = self._calculate_optimal_batch_size()
        
    def _calculate_optimal_batch_size(self) -> int:
        """计算最优批处理大小"""
        # 基于CPU核心数和总股票数计算
        if self.total_stocks <= 100:
            return max(5, self.total_stocks // self.max_workers)
        elif self.total_stocks <= 500:
            return max(10, self.total_stocks // (self.max_workers * 2))
        else:
            return max(20, self.total_stocks // (self.max_workers * 4))
    
    def create_balanced_batches(self, stock_codes: List[str]) -> List[List[str]]:
        """
        创建平衡的任务批次
        
        Args:
            stock_codes: 股票代码列表
            
        Returns:
            批次列表
        """
        batches = []
        batch_size = self.optimal_batch_size
        
        for i in range(0, len(stock_codes), batch_size):
            batch = stock_codes[i:i + batch_size]
            batches.append(batch)
        
        logger.info(f"创建了 {len(batches)} 个批次，每批 {batch_size} 只股票")
        return batches

def optimize_data_loading_for_backtest(data_dir: str, stock_codes: List[str], 
                                     max_workers: int) -> Tuple[AsyncDataLoader, Dict[str, pd.DataFrame]]:
    """
    为回测优化数据加载
    
    Args:
        data_dir: 数据目录
        stock_codes: 股票代码列表
        max_workers: 最大工作进程数
        
    Returns:
        (数据加载器, 预加载的数据)
    """
    # 创建数据加载器
    io_threads = min(max_workers * 2, 16)  # I/O线程数是CPU进程数的2倍
    loader = AsyncDataLoader(data_dir, max_io_threads=io_threads)
    
    # 预加载数据
    preloaded_data = loader.preload_stock_data_batch(stock_codes)
    
    return loader, preloaded_data