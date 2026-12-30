# -*- coding: utf-8 -*-
"""
批量文件管理器 - 高性能I/O优化
专门用于大规模股票数据文件的批量读写操作
"""

import os
import pandas as pd
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import OrderedDict
import time
from functools import lru_cache
import gc

class BatchFileManager:
    """批量文件管理器 - 针对SSD优化的高性能文件读写"""
    
    def __init__(self, batch_size=100, max_workers=16, cache_size=500):
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.cache_size = cache_size
        self._cache = OrderedDict()
        self._cache_lock = threading.Lock()
        
    def _manage_cache(self, key, data):
        """智能缓存管理"""
        with self._cache_lock:
            if len(self._cache) >= self.cache_size:
                # 移除最老的缓存项
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
            
            self._cache[key] = data
            # 移动到末尾（最近使用）
            self._cache.move_to_end(key)
    
    def get_from_cache(self, key):
        """从缓存获取数据"""
        with self._cache_lock:
            if key in self._cache:
                # 移动到末尾（最近使用）
                self._cache.move_to_end(key)
                return self._cache[key]
        return None
    
    def batch_read_pickle_files(self, file_paths):
        """批量读取pickle文件"""
        results = {}
        
        # 检查缓存
        uncached_paths = []
        for path in file_paths:
            cached_data = self.get_from_cache(path)
            if cached_data is not None:
                results[path] = cached_data
            else:
                uncached_paths.append(path)
        
        if not uncached_paths:
            return results
        
        # 批量读取未缓存的文件
        def read_single_file(file_path):
            try:
                if os.path.exists(file_path):
                    with open(file_path, 'rb') as f:
                        data = pickle.load(f)
                    # 缓存数据
                    self._manage_cache(file_path, data)
                    return file_path, data
                else:
                    return file_path, None
            except Exception as e:
                print(f"读取文件失败 {file_path}: {e}")
                return file_path, None
        
        # 使用线程池并行读取
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_path = {executor.submit(read_single_file, path): path 
                            for path in uncached_paths}
            
            for future in as_completed(future_to_path):
                path, data = future.result()
                results[path] = data
        
        return results
    
    def batch_save_pickle_files(self, data_dict):
        """批量保存pickle文件"""
        def save_single_file(file_path, data):
            try:
                # 确保目录存在
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                
                with open(file_path, 'wb') as f:
                    pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
                
                # 更新缓存
                self._manage_cache(file_path, data)
                return file_path, True
            except Exception as e:
                print(f"保存文件失败 {file_path}: {e}")
                return file_path, False
        
        results = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_path = {executor.submit(save_single_file, path, data): path 
                            for path, data in data_dict.items()}
            
            for future in as_completed(future_to_path):
                path, success = future.result()
                results[path] = success
        
        return results
    
    def clear_cache(self):
        """清理缓存"""
        with self._cache_lock:
            self._cache.clear()
        gc.collect()


class StreamingAmountRankCalculator:
    """流式成交额排名计算器"""
    
    def __init__(self, batch_manager=None):
        self.batch_manager = batch_manager or BatchFileManager()
    
    def calculate_batch_rankings(self, stock_files, date_column='date', amount_column='成交额'):
        """批量计算成交额排名"""
        # 分批处理文件
        all_rankings = {}
        
        for i in range(0, len(stock_files), self.batch_manager.batch_size):
            batch_files = stock_files[i:i + self.batch_manager.batch_size]
            
            # 批量读取数据
            batch_data = self.batch_manager.batch_read_pickle_files(batch_files)
            
            # 计算这批数据的排名
            batch_rankings = self._calculate_rankings_for_batch(batch_data, date_column, amount_column)
            all_rankings.update(batch_rankings)
            
            # 定期清理内存
            if i % (self.batch_manager.batch_size * 5) == 0:
                gc.collect()
        
        return all_rankings
    
    def _calculate_rankings_for_batch(self, batch_data, date_column, amount_column):
        """计算单批数据的排名"""
        rankings = {}
        
        # 按日期组织所有数据
        date_amount_data = {}
        
        for file_path, data in batch_data.items():
            if data is None:
                continue
            
            stock_code = os.path.basename(file_path).replace('_daily.pkl', '')
            
            for idx, row in data.iterrows():
                date = pd.to_datetime(idx).strftime('%Y-%m-%d') if hasattr(idx, 'strftime') else str(idx)
                
                if date not in date_amount_data:
                    date_amount_data[date] = []
                
                amount = row.get(amount_column, 0)
                if pd.notna(amount) and amount > 0:
                    date_amount_data[date].append((stock_code, amount))
        
        # 计算每日排名
        for date, stock_amounts in date_amount_data.items():
            # 按成交额排序
            sorted_stocks = sorted(stock_amounts, key=lambda x: x[1], reverse=True)
            
            # 分配排名
            for rank, (stock_code, amount) in enumerate(sorted_stocks, 1):
                if stock_code not in rankings:
                    rankings[stock_code] = {}
                rankings[stock_code][date] = rank
        
        return rankings


# 便捷函数
def create_optimized_file_manager(data_size_estimate=1000):
    """根据数据规模创建优化的文件管理器"""
    if data_size_estimate < 500:
        return BatchFileManager(batch_size=50, max_workers=8, cache_size=200)
    elif data_size_estimate < 2000:
        return BatchFileManager(batch_size=100, max_workers=12, cache_size=300)
    else:
        return BatchFileManager(batch_size=200, max_workers=16, cache_size=500)


# 单例模式的全局文件管理器
_global_file_manager = None

def get_global_file_manager():
    """获取全局文件管理器实例"""
    global _global_file_manager
    if _global_file_manager is None:
        _global_file_manager = BatchFileManager()
    return _global_file_manager


if __name__ == "__main__":
    # 测试代码
    print("批量文件管理器测试")
    manager = BatchFileManager(batch_size=10, max_workers=4)
    print(f"配置: 批大小={manager.batch_size}, 工作线程={manager.max_workers}, 缓存大小={manager.cache_size}")