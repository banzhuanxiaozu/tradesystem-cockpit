#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
日志配置管理模块 - 统一管理整个交易系统的日志输出
优化系统运行时的信息输出，提供可配置的日志级别控制
"""

import logging
import os
import sys
from datetime import datetime

class LogManager:
    """日志管理器 - 统一控制系统的日志输出"""
    
    def __init__(self, log_level='INFO', enable_console=True, enable_file=False):
        """
        初始化日志管理器
        
        Args:
            log_level: 日志级别 ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')
            enable_console: 是否启用控制台输出
            enable_file: 是否启用文件输出
        """
        self.log_level = getattr(logging, log_level.upper(), logging.INFO)
        self.enable_console = enable_console
        self.enable_file = enable_file
        
        # 配置根日志记录器
        self.setup_logging()
        
        # 创建专门的logger
        self.system_logger = logging.getLogger('system')
        self.ui_logger = logging.getLogger('ui')
        self.data_logger = logging.getLogger('data')
        self.debug_logger = logging.getLogger('debug')
        
    def setup_logging(self):
        """设置日志配置"""
        # 清除现有的处理器
        root_logger = logging.getLogger()
        root_logger.handlers.clear()
        
        # 设置日志级别
        root_logger.setLevel(self.log_level)
        
        # 创建格式器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%H:%M:%S'
        )
        
        # 控制台处理器
        if self.enable_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self.log_level)
            console_handler.setFormatter(formatter)
            root_logger.addHandler(console_handler)
        
        # 文件处理器
        if self.enable_file:
            log_dir = os.path.join(os.path.dirname(__file__), 'logs')
            os.makedirs(log_dir, exist_ok=True)
            
            log_file = os.path.join(log_dir, f'system_{datetime.now().strftime("%Y%m%d")}.log')
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(logging.DEBUG)  # 文件总是记录所有级别
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
    
    def set_level(self, level):
        """动态设置日志级别"""
        self.log_level = getattr(logging, level.upper(), logging.INFO)
        logging.getLogger().setLevel(self.log_level)
        
        for handler in logging.getLogger().handlers:
            if isinstance(handler, logging.StreamHandler) and handler.stream == sys.stdout:
                handler.setLevel(self.log_level)
    
    def disable_console_output(self):
        """完全禁用控制台输出"""
        root_logger = logging.getLogger()
        for handler in root_logger.handlers[:]:
            if isinstance(handler, logging.StreamHandler) and handler.stream == sys.stdout:
                root_logger.removeHandler(handler)
    
    def enable_console_output(self):
        """重新启用控制台输出"""
        if not any(isinstance(h, logging.StreamHandler) and h.stream == sys.stdout 
                  for h in logging.getLogger().handlers):
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self.log_level)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%H:%M:%S'
            )
            console_handler.setFormatter(formatter)
            logging.getLogger().addHandler(console_handler)

# 全局日志管理器实例
_log_manager = None

def get_log_manager():
    """获取全局日志管理器"""
    global _log_manager
    if _log_manager is None:
        # 默认配置：WARNING级别，只在控制台输出
        _log_manager = LogManager(log_level='WARNING', enable_console=True, enable_file=False)
    return _log_manager

def init_logging(log_level='WARNING', enable_console=True, enable_file=False):
    """初始化日志系统"""
    global _log_manager
    _log_manager = LogManager(log_level, enable_console, enable_file)
    return _log_manager

# 便捷的日志函数
def log_info(message, logger_name='system'):
    """记录信息日志"""
    logging.getLogger(logger_name).info(message)

def log_warning(message, logger_name='system'):
    """记录警告日志"""
    logging.getLogger(logger_name).warning(message)

def log_error(message, logger_name='system'):
    """记录错误日志"""
    logging.getLogger(logger_name).error(message)

def log_debug(message, logger_name='debug'):
    """记录调试日志"""
    logging.getLogger(logger_name).debug(message)

# 替换print的装饰器
def suppress_print(func):
    """装饰器：抑制函数内的print输出"""
    def wrapper(*args, **kwargs):
        # 保存原始的stdout
        original_stdout = sys.stdout
        # 重定向到空设备
        if os.name == 'nt':  # Windows
            sys.stdout = open('nul', 'w')
        else:  # Unix/Linux
            sys.stdout = open('/dev/null', 'w')
        
        try:
            result = func(*args, **kwargs)
        finally:
            # 恢复原始的stdout
            sys.stdout.close()
            sys.stdout = original_stdout
        
        return result
    return wrapper

# 上下文管理器：临时抑制输出
class SuppressOutput:
    """上下文管理器：临时抑制print输出"""
    
    def __init__(self, suppress_stdout=True, suppress_stderr=False):
        self.suppress_stdout = suppress_stdout
        self.suppress_stderr = suppress_stderr
        self.original_stdout = None
        self.original_stderr = None
    
    def __enter__(self):
        if self.suppress_stdout:
            self.original_stdout = sys.stdout
            if os.name == 'nt':
                sys.stdout = open('nul', 'w')
            else:
                sys.stdout = open('/dev/null', 'w')
        
        if self.suppress_stderr:
            self.original_stderr = sys.stderr
            if os.name == 'nt':
                sys.stderr = open('nul', 'w')
            else:
                sys.stderr = open('/dev/null', 'w')
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.suppress_stdout and self.original_stdout:
            sys.stdout.close()
            sys.stdout = self.original_stdout
        
        if self.suppress_stderr and self.original_stderr:
            sys.stderr.close()
            sys.stderr = self.original_stderr

# 静默导入装饰器
def silent_import(module_name):
    """静默导入模块，抑制导入时的输出"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            with SuppressOutput(suppress_stdout=True, suppress_stderr=True):
                return func(*args, **kwargs)
        return wrapper
    return decorator