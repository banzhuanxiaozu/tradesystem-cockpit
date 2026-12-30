"""
安全的并行执行器
提供更稳定的进程池管理和错误恢复
"""

import os
import time
import logging
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed, TimeoutError
from concurrent.futures.process import BrokenProcessPool
from typing import List, Dict, Any, Callable, Optional

logger = logging.getLogger(__name__)

class SafeProcessExecutor:
    """
    安全的进程池执行器
    提供错误恢复、重试机制和资源监控
    """
    
    def __init__(self, max_workers: int = 4, timeout: int = 300):
        self.max_workers = max_workers
        self.timeout = timeout
        self.executor = None
        self.retry_count = 0
        self.max_retries = 2
        
    def __enter__(self):
        self._create_executor()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self._cleanup_executor()
        
    def _create_executor(self):
        """创建新的进程池"""
        try:
            if self.executor:
                self.executor.shutdown(wait=False)
            
            self.executor = ProcessPoolExecutor(max_workers=self.max_workers)
            logger.info(f"创建进程池，工作进程数: {self.max_workers}")
            
        except Exception as e:
            logger.error(f"创建进程池失败: {e}")
            raise
    
    def _cleanup_executor(self):
        """清理进程池"""
        if self.executor:
            try:
                self.executor.shutdown(wait=True)
                logger.info("进程池已安全关闭")
            except Exception as e:
                logger.warning(f"关闭进程池时出现警告: {e}")
            finally:
                self.executor = None
    
    def execute_batch(self, func: Callable, tasks: List[Any], 
                     progress_callback: Optional[Callable] = None) -> Dict[str, Any]:
        """
        批量执行任务，带错误恢复
        
        Args:
            func: 要执行的函数
            tasks: 任务参数列表
            progress_callback: 进度回调函数
            
        Returns:
            结果字典
        """
        results = {}
        completed_count = 0
        total_tasks = len(tasks)
        
        while self.retry_count <= self.max_retries:
            try:
                return self._execute_tasks(func, tasks, progress_callback)
                
            except BrokenProcessPool as e:
                logger.error(f"进程池崩溃 (重试 {self.retry_count}/{self.max_retries}): {e}")
                
                if self.retry_count >= self.max_retries:
                    logger.error("达到最大重试次数，切换到单进程模式")
                    return self._execute_fallback(func, tasks, progress_callback)
                
                # 重新创建进程池
                self.retry_count += 1
                time.sleep(2)  # 等待系统恢复
                self._create_executor()
                
            except Exception as e:
                logger.error(f"执行任务时发生未预期错误: {e}")
                if self.retry_count >= self.max_retries:
                    raise
                self.retry_count += 1
        
        return results
    
    def _execute_tasks(self, func: Callable, tasks: List[Any], 
                      progress_callback: Optional[Callable] = None) -> Dict[str, Any]:
        """执行任务的核心逻辑"""
        results = {}
        completed_count = 0
        
        # 提交所有任务
        futures = []
        for task in tasks:
            try:
                future = self.executor.submit(func, task)
                futures.append((future, task))
            except Exception as e:
                logger.error(f"提交任务失败: {e}")
                # 继续处理其他任务
        
        # 处理完成的任务
        for future, task in futures:
            try:
                result = future.result(timeout=self.timeout)
                
                # 解析结果
                if isinstance(result, tuple) and len(result) == 2:
                    key, value = result
                    if isinstance(value, dict):
                        results[key] = value
                    else:
                        logger.warning(f"任务 {key} 失败: {value}")
                else:
                    logger.warning(f"任务返回格式异常: {result}")
                
            except TimeoutError:
                logger.warning(f"任务超时，跳过...")
                future.cancel()
                
            except Exception as e:
                logger.warning(f"处理任务结果时出错: {e}")
            
            completed_count += 1
            
            # 更新进度
            if progress_callback:
                try:
                    progress_callback(completed_count, len(tasks), len(results))
                except Exception as e:
                    logger.warning(f"进度回调失败: {e}")
        
        return results
    
    def _execute_fallback(self, func: Callable, tasks: List[Any], 
                         progress_callback: Optional[Callable] = None) -> Dict[str, Any]:
        """单进程回退模式"""
        logger.info("使用单进程回退模式执行任务")
        results = {}
        
        for i, task in enumerate(tasks):
            try:
                result = func(task)
                
                if isinstance(result, tuple) and len(result) == 2:
                    key, value = result
                    if isinstance(value, dict):
                        results[key] = value
                    else:
                        logger.warning(f"任务 {key} 失败: {value}")
                
                # 更新进度
                if progress_callback:
                    try:
                        progress_callback(i + 1, len(tasks), len(results))
                    except Exception as e:
                        logger.warning(f"进度回调失败: {e}")
                        
            except Exception as e:
                logger.error(f"单进程模式执行任务失败: {e}")
                # 继续处理下一个任务
        
        return results

def create_safe_executor(total_tasks: int) -> SafeProcessExecutor:
    """
    创建安全的执行器，根据任务数量自动配置
    
    Args:
        total_tasks: 总任务数
        
    Returns:
        配置好的安全执行器
    """
    import psutil
    
    cpu_count = os.cpu_count() or 4
    available_memory_gb = psutil.virtual_memory().available / (1024**3)
    
    # 保守的配置策略
    if total_tasks <= 50:
        max_workers = min(cpu_count, 4)
    elif total_tasks <= 200:
        max_workers = min(cpu_count, 6)
    elif total_tasks <= 500:
        max_workers = min(cpu_count, 8)
    else:
        max_workers = min(cpu_count, 10)  # 最多10个进程
    
    # 根据内存调整
    if available_memory_gb < 16:
        max_workers = min(max_workers, 4)
    elif available_memory_gb < 32:
        max_workers = min(max_workers, 6)
    
    # 确保至少有2个进程
    max_workers = max(max_workers, 2)
    
    logger.info(f"创建安全执行器: {max_workers} 个进程, 内存: {available_memory_gb:.1f}GB")
    
    return SafeProcessExecutor(max_workers=max_workers)