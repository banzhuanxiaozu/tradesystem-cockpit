"""
大规模回测性能优化模块
解决前面快后面慢的性能问题
"""

import os
import gc
import psutil
import threading
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging

logger = logging.getLogger(__name__)

class BacktestPerformanceOptimizer:
    """
    回测性能优化器
    主要解决以下问题：
    1. 内存累积导致的性能下降
    2. GUI频繁更新造成的阻塞
    3. 数据处理效率问题
    4. 进程管理优化
    """
    
    def __init__(self, max_memory_mb: int = 8192, ui_update_interval: float = 2.0):
        self.max_memory_mb = max_memory_mb
        self.ui_update_interval = ui_update_interval
        self.last_ui_update = datetime.now()
        self.memory_monitor = MemoryMonitor(max_memory_mb)
        self.batch_processor = BatchProcessor()
        
    def optimize_process_pool_config(self, total_stocks: int) -> Tuple[int, int]:
        """
        根据股票数量和系统资源动态配置进程池 - 优化版
        
        Args:
            total_stocks: 总股票数量
            
        Returns:
            (max_workers, batch_size): 最大工作进程数和批处理大小
        """
        # 获取系统信息
        cpu_count = os.cpu_count() or 4
        available_memory_gb = psutil.virtual_memory().available / (1024**3)
        
        # 基础配置：更激进地利用CPU资源
        base_workers = max(cpu_count - 2, 4)  # 保留2个核心给系统和UI
        
        # 根据股票数量和内存动态调整
        if total_stocks <= 50:
            max_workers = min(base_workers, 8)
            batch_size = 10
        elif total_stocks <= 200:
            max_workers = min(base_workers, 12)
            batch_size = 20
        elif total_stocks <= 1000:
            max_workers = min(base_workers, 16)
            batch_size = 50
        else:
            # 大规模回测：充分利用多核优势
            max_workers = min(base_workers, 20)
            batch_size = 100
        
        # 高性能机器特殊优化（32核以上）- 更保守的配置
        if cpu_count >= 32:
            if total_stocks > 1000:
                max_workers = min(cpu_count - 8, 16)  # 大规模回测，保守使用16核
            elif total_stocks > 500:
                max_workers = min(cpu_count - 6, 12)  # 中大规模，使用12核
            else:
                max_workers = min(cpu_count // 3, 10)  # 小规模，使用10核
        
        # 根据可用内存调整（更严格的内存要求）
        if available_memory_gb < 16:
            max_workers = min(max_workers, 4)
            batch_size = min(batch_size, 20)
        elif available_memory_gb < 32:
            max_workers = min(max_workers, 8)
            batch_size = min(batch_size, 30)
        # 移除大内存的激进配置，保持稳定
        
        # 确保最小配置
        max_workers = max(max_workers, 4)
        
        logger.info(f"高性能配置: 股票数量={total_stocks}, 工作进程={max_workers}, "
                   f"批处理大小={batch_size}, 可用内存={available_memory_gb:.1f}GB, "
                   f"CPU核心={cpu_count}, CPU利用率目标={(max_workers/cpu_count)*100:.1f}%")
        
        return max_workers, batch_size
    
    def should_update_ui(self, completed_count: int, total_count: int, force: bool = False) -> bool:
        """
        智能判断是否需要更新UI
        
        Args:
            completed_count: 已完成数量
            total_count: 总数量
            force: 强制更新
            
        Returns:
            是否应该更新UI
        """
        if force or completed_count == total_count:
            return True
            
        now = datetime.now()
        time_elapsed = (now - self.last_ui_update).total_seconds()
        
        # 根据完成进度动态调整更新频率
        progress_ratio = completed_count / total_count
        
        if progress_ratio < 0.1:
            # 前10%，每5个更新一次
            return completed_count % 5 == 0 and time_elapsed > 1.0
        elif progress_ratio < 0.5:
            # 10%-50%，每10个更新一次
            return completed_count % 10 == 0 and time_elapsed > self.ui_update_interval
        else:
            # 50%以后，每20个更新一次
            return completed_count % 20 == 0 and time_elapsed > self.ui_update_interval * 1.5
    
    def update_ui_timestamp(self):
        """更新UI更新时间戳"""
        self.last_ui_update = datetime.now()
    
    def cleanup_batch_results(self, batch_results: Dict) -> None:
        """清理批次结果，释放内存"""
        for key in list(batch_results.keys()):
            result = batch_results[key]
            if isinstance(result, dict):
                # 清理大数据对象
                if 'equity_curve' in result:
                    del result['equity_curve']
                if 'trade_log' in result:
                    result['trade_log'] = None
        batch_results.clear()
        gc.collect()


class MemoryMonitor:
    """内存监控器"""
    
    def __init__(self, max_memory_mb: int):
        self.max_memory_mb = max_memory_mb
        self.process = psutil.Process()
        
    def get_memory_usage_mb(self) -> float:
        """获取当前内存使用量(MB)"""
        return self.process.memory_info().rss / 1024 / 1024
    
    def is_memory_critical(self) -> bool:
        """检查内存是否达到临界值"""
        current_memory = self.get_memory_usage_mb()
        return current_memory > self.max_memory_mb * 0.8
    
    def force_garbage_collection(self) -> float:
        """强制垃圾回收"""
        before_memory = self.get_memory_usage_mb()
        gc.collect()
        after_memory = self.get_memory_usage_mb()
        freed_memory = before_memory - after_memory
        
        if freed_memory > 0:
            logger.info(f"垃圾回收释放内存: {freed_memory:.1f}MB")
        
        return freed_memory


class BatchProcessor:
    """批处理器"""
    
    def __init__(self):
        self.batch_cache = {}
        self.processing_queue = []
        
    def add_to_batch(self, key: str, data: any) -> None:
        """添加数据到批处理缓存"""
        self.batch_cache[key] = data
        
    def process_batch(self, processor_func, batch_size: int = 50) -> List:
        """处理批次数据"""
        results = []
        batch_items = list(self.batch_cache.items())
        
        for i in range(0, len(batch_items), batch_size):
            batch = dict(batch_items[i:i + batch_size])
            try:
                batch_result = processor_func(batch)
                if batch_result:
                    results.extend(batch_result)
            except Exception as e:
                logger.error(f"批处理第{i//batch_size + 1}批时出错: {e}")
                continue
                
        self.batch_cache.clear()
        return results
    
    def clear_cache(self) -> None:
        """清空缓存"""
        self.batch_cache.clear()
        gc.collect()


class ChartOptimizer:
    """图表绘制优化器"""
    
    @staticmethod
    def optimize_data_for_chart(equity_curves: Dict, max_points: int = 1000) -> Dict:
        """
        优化图表数据，减少绘制点数
        
        Args:
            equity_curves: 股票权益曲线数据
            max_points: 最大绘制点数
            
        Returns:
            优化后的数据
        """
        optimized_data = {}
        
        for stock_code, curve_data in equity_curves.items():
            try:
                if isinstance(curve_data, pd.DataFrame) and len(curve_data) > max_points:
                    # 使用均匀采样减少数据点
                    step = len(curve_data) // max_points
                    if step > 1:
                        sampled_data = curve_data.iloc[::step].copy()
                        # 确保包含最后一个点
                        if curve_data.index[-1] not in sampled_data.index:
                            sampled_data = pd.concat([sampled_data, curve_data.iloc[[-1]]])
                        optimized_data[stock_code] = sampled_data
                    else:
                        optimized_data[stock_code] = curve_data
                else:
                    optimized_data[stock_code] = curve_data
                    
            except Exception as e:
                logger.warning(f"优化股票 {stock_code} 图表数据时出错: {e}")
                optimized_data[stock_code] = curve_data
                
        return optimized_data
    
    @staticmethod
    def limit_chart_curves(results: Dict, max_curves: int = 50) -> Dict:
        """
        限制图表显示的曲线数量
        
        Args:
            results: 回测结果
            max_curves: 最大曲线数量
            
        Returns:
            限制后的结果
        """
        if len(results) <= max_curves:
            return results
            
        # 按收益率排序，取前N个
        sorted_results = sorted(
            results.items(),
            key=lambda x: x[1].get('total_return', 0),
            reverse=True
        )
        
        limited_results = dict(sorted_results[:max_curves])
        
        logger.info(f"图表显示限制: 从{len(results)}只股票中选择收益率前{max_curves}名")
        
        return limited_results


class DataFrameOptimizer:
    """DataFrame优化器"""
    
    @staticmethod
    def optimize_memory_usage(df: pd.DataFrame) -> pd.DataFrame:
        """
        优化DataFrame的内存使用
        
        Args:
            df: 原始DataFrame
            
        Returns:
            优化后的DataFrame
        """
        df_optimized = df.copy()
        
        # 优化数值列
        for col in df_optimized.select_dtypes(include=[np.number]).columns:
            col_min = df_optimized[col].min()
            col_max = df_optimized[col].max()
            
            if df_optimized[col].dtype == np.int64:
                if col_min > np.iinfo(np.int8).min and col_max < np.iinfo(np.int8).max:
                    df_optimized[col] = df_optimized[col].astype(np.int8)
                elif col_min > np.iinfo(np.int16).min and col_max < np.iinfo(np.int16).max:
                    df_optimized[col] = df_optimized[col].astype(np.int16)
                elif col_min > np.iinfo(np.int32).min and col_max < np.iinfo(np.int32).max:
                    df_optimized[col] = df_optimized[col].astype(np.int32)
            
            elif df_optimized[col].dtype == np.float64:
                if col_min > np.finfo(np.float32).min and col_max < np.finfo(np.float32).max:
                    df_optimized[col] = df_optimized[col].astype(np.float32)
        
        # 优化字符串列
        for col in df_optimized.select_dtypes(include=['object']).columns:
            if df_optimized[col].nunique() / len(df_optimized) < 0.5:
                df_optimized[col] = df_optimized[col].astype('category')
        
        return df_optimized
    
    @staticmethod
    def compress_trade_log(trade_log: pd.DataFrame) -> pd.DataFrame:
        """
        压缩交易日志，保留关键信息
        
        Args:
            trade_log: 原始交易日志
            
        Returns:
            压缩后的交易日志
        """
        if trade_log is None or len(trade_log) == 0:
            return trade_log
            
        # 【修复】保留正确的字段名，确保与策略对比分析器兼容
        essential_columns = [
            '股票代码', '买入日期', '卖出日期', '买入价格', '卖出价格', 
            '持股数量', '交易收益率(%)', '收益金额', '持仓天数',
            '保盈天数', '清仓天数', '最大浮盈(%)', '交易回撤(%)', '卖出原因'
        ]
        
        # 向后兼容：如果有旧字段名，也保留
        legacy_columns = ['收益率', '收益', 'return_pct']
        
        all_possible_columns = essential_columns + legacy_columns
        available_columns = [col for col in all_possible_columns if col in trade_log.columns]
        
        if available_columns:
            compressed_log = trade_log[available_columns].copy()
            
            # 【新增】字段名标准化：将旧字段名映射到标准字段名
            if '收益率' in compressed_log.columns and '交易收益率(%)' not in compressed_log.columns:
                compressed_log['交易收益率(%)'] = compressed_log['收益率']
                compressed_log = compressed_log.drop('收益率', axis=1)
                
            if 'return_pct' in compressed_log.columns and '交易收益率(%)' not in compressed_log.columns:
                compressed_log['交易收益率(%)'] = compressed_log['return_pct']
                compressed_log = compressed_log.drop('return_pct', axis=1)
            
            return DataFrameOptimizer.optimize_memory_usage(compressed_log)
        else:
            # 如果没有找到任何预期字段，返回原始数据（保持兼容性）
            logger.warning(f"压缩交易日志时未找到预期字段，保留原始数据。可用字段: {list(trade_log.columns)}")
            return trade_log


def create_optimized_executor_manager():
    """创建优化的执行器管理器"""
    
    class OptimizedExecutorManager:
        def __init__(self, max_workers: int):
            self.max_workers = max_workers
            self.executor = None
            self.active_futures = []
            
        def __enter__(self):
            self.executor = ProcessPoolExecutor(max_workers=self.max_workers)
            return self
            
        def __exit__(self, exc_type, exc_val, exc_tb):
            if self.executor:
                # 优雅关闭
                self.executor.shutdown(wait=False)
                
        def submit(self, fn, *args, **kwargs):
            future = self.executor.submit(fn, *args, **kwargs)
            self.active_futures.append(future)
            return future
            
        def as_completed(self):
            return as_completed(self.active_futures)
            
        def cancel_remaining(self):
            """取消剩余任务"""
            cancelled_count = 0
            for future in self.active_futures:
                if not future.done() and future.cancel():
                    cancelled_count += 1
            
            if cancelled_count > 0:
                logger.info(f"取消了 {cancelled_count} 个未完成的任务")
    
    return OptimizedExecutorManager


# 使用示例配置
PERFORMANCE_CONFIG = {
    'max_memory_mb': 8192,  # 最大内存使用量(MB)
    'ui_update_interval': 2.0,  # UI更新间隔(秒)
    'max_chart_curves': 50,  # 最大图表曲线数
    'max_chart_points': 1000,  # 最大图表点数
    'batch_size_small': 20,  # 小批次大小
    'batch_size_large': 100,  # 大批次大小
    'memory_cleanup_threshold': 0.8,  # 内存清理阈值
    'gc_frequency': 50,  # 垃圾回收频率
} 