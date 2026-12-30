"""
市场数据抓取与维护模块。

目前提供了面向 TuShare Pro 接口的封装，负责日线前复权与盘中分钟级数据的增量更新。
"""

from .tushare_data_manager import TushareDataManager, TushareSettings

__all__ = ["TushareSettings", "TushareDataManager"]
