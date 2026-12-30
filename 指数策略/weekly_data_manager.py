#!/usr/bin/env python
# coding: utf-8

"""
周线数据管理器

功能：
1. 加载和缓存周线数据
2. 同步周线和日线数据的时间对齐
3. 提供周线指标查询接口
4. 集成周线技术指标计算结果
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from threading import Lock
from typing import Dict, Optional, Tuple

class WeeklyDataManager:
    """周线数据管理器"""
    
    def __init__(self, base_dir=None):
        """
        初始化周线数据管理器
        
        参数:
            base_dir: 基础目录路径
        """
        if base_dir is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
        
        self.base_dir = base_dir
        # 新旧目录兼容：保留 csi_weekly/processed_weekly，同时支持 legacy weekly 目录
        self.weekly_dir = os.path.join(base_dir, "csi_weekly")
        self.processed_weekly_dir = os.path.join(base_dir, "processed_weekly")
        self.legacy_weekly_dir = os.path.join(base_dir, "weekly")
        # 搜索顺序：优先带指标的目录，其次原始周线目录
        self.processed_candidates = self._unique_paths([
            self.processed_weekly_dir,
            self.legacy_weekly_dir,  # 现有数据就在这里
            self.weekly_dir,         # 某些环境会把带指标的文件也放在这里
        ])
        self.raw_candidates = self._unique_paths([
            self.weekly_dir,
            self.legacy_weekly_dir,
        ])
        
        # 数据缓存
        self._weekly_data_cache: Dict[str, pd.DataFrame] = {}
        self._weekly_indicators_cache: Dict[str, pd.DataFrame] = {}
        self._cache_lock = Lock()
        
        # 配置日志
        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
        # 避免向root logger重复传播，导致日志重复输出
        self.logger.propagate = False
        
        # 启动时输出目录探测结果，便于定位路径问题
        try:
            status = self._collect_dir_status()
            self.logger.info(
                "周线目录状态: processed=%s, raw=%s, files=%s",
                status["processed_dirs"], status["raw_dirs"], status["file_counts"],
            )
        except Exception as e:
            self.logger.warning(f"记录周线目录状态时出错: {e}")

    def _unique_paths(self, paths):
        """去重并保持顺序，返回绝对路径列表"""
        seen = set()
        unique_list = []
        for p in paths:
            if not p:
                continue
            abs_path = os.path.abspath(p)
            if abs_path in seen:
                continue
            seen.add(abs_path)
            unique_list.append(abs_path)
        return unique_list

    def _collect_dir_status(self):
        """收集目录与文件数量，便于日志输出"""
        def _count_files(dir_path):
            if not os.path.isdir(dir_path):
                return 0
            try:
                return len([f for f in os.listdir(dir_path) if f.endswith(".csv")])
            except Exception:
                return 0

        return {
            "processed_dirs": [d for d in self.processed_candidates if os.path.isdir(d)],
            "raw_dirs": [d for d in self.raw_candidates if os.path.isdir(d)],
            "file_counts": {
                d: _count_files(d) for d in self.processed_candidates + self.raw_candidates
                if os.path.isdir(d)
            },
        }
    
    def is_weekly_data_available(self) -> bool:
        """检查周线数据是否可用"""
        candidate_dirs = self.processed_candidates + self.raw_candidates
        for d in candidate_dirs:
            if not os.path.isdir(d):
                continue
            try:
                for f in os.listdir(d):
                    if f.endswith("_weekly.csv") or f.endswith("_weekly_indicators.csv"):
                        return True
            except Exception:
                continue
        return False
    
    def get_available_weekly_indices(self) -> list:
        """获取可用的周线指数列表"""
        indices = []
        seen = set()
        
        # 优先从带指标的目录查找
        for dir_path in self.processed_candidates:
            if not os.path.isdir(dir_path):
                continue
            for file in os.listdir(dir_path):
                if file.endswith('_weekly_indicators.csv'):
                    base_name = file.replace('_weekly_indicators.csv', '')
                elif file.endswith('_weekly.csv'):
                    base_name = file.replace('_weekly.csv', '')
                else:
                    continue

                if '-' in base_name:
                    code, name = base_name.split('-', 1)
                else:
                    code, name = base_name, base_name

                if code not in seen:
                    indices.append((code, name))
                    seen.add(code)
        
        # 如果还没有找到，再从原始周线目录查找
        for dir_path in self.raw_candidates:
            if not os.path.isdir(dir_path):
                continue
            for file in os.listdir(dir_path):
                if not file.endswith('_weekly.csv'):
                    continue
                base_name = file.replace('_weekly.csv', '')
                if '-' in base_name:
                    code, name = base_name.split('-', 1)
                else:
                    code, name = base_name, base_name
                if code not in seen:
                    indices.append((code, name))
                    seen.add(code)
        
        return sorted(indices, key=lambda x: x[0])
    
    def load_weekly_data(self, index_code: str, index_name: str = None, 
                        start_date: str = None, end_date: str = None,
                        use_indicators: bool = True) -> Optional[pd.DataFrame]:
        """
        加载周线数据
        
        参数:
            index_code: 指数代码
            index_name: 指数名称
            start_date: 开始日期 (YYYY-MM-DD)
            end_date: 结束日期 (YYYY-MM-DD)
            use_indicators: 是否优先使用技术指标数据
            
        返回:
            周线数据DataFrame
        """
        cache_key = f"{index_code}_{use_indicators}"
        
        with self._cache_lock:
            # 检查缓存
            if cache_key in self._weekly_data_cache:
                cached_data = self._weekly_data_cache[cache_key]
            else:
                cached_data = self._load_weekly_data_from_file(
                    index_code, index_name, use_indicators
                )
                if cached_data is not None:
                    self._weekly_data_cache[cache_key] = cached_data.copy()
        
        if cached_data is None:
            return None
        
        # 应用日期过滤
        filtered_data = self._filter_data_by_date(cached_data, start_date, end_date)
        return filtered_data
    
    def _load_weekly_data_from_file(self, index_code: str, index_name: str = None,
                                   use_indicators: bool = True) -> Optional[pd.DataFrame]:
        """从文件加载周线数据"""
        data = None
        
        # 优先尝试加载技术指标数据
        if use_indicators:
            indicator_files = [
                f"{index_code}-{index_name}_weekly_indicators.csv" if index_name else None,
                f"{index_code}_weekly_indicators.csv",
                # 部分环境把带指标的文件直接命名为 _weekly.csv
                f"{index_code}-{index_name}_weekly.csv" if index_name else None,
                f"{index_code}_weekly.csv",
            ]
            
            for dir_path in self.processed_candidates:
                if not os.path.isdir(dir_path):
                    continue
                for filename in indicator_files:
                    if filename is None:
                        continue
                    filepath = os.path.join(dir_path, filename)
                    if os.path.exists(filepath):
                        try:
                            data = self._read_csv_with_encoding(filepath)
                            self.logger.info(f"成功加载周线指标数据: {filepath}")
                            break
                        except Exception as e:
                            self.logger.warning(f"加载周线指标数据失败 {filepath}: {e}")
                if data is not None:
                    break
        
        # 如果没有指标数据，尝试加载原始周线数据
        if data is None:
            weekly_files = [
                f"{index_code}-{index_name}_weekly.csv" if index_name else None,
                f"{index_code}_weekly.csv"
            ]
            
            for dir_path in self.raw_candidates:
                if not os.path.isdir(dir_path):
                    continue
                for filename in weekly_files:
                    if filename is None:
                        continue
                    
                    filepath = os.path.join(dir_path, filename)
                    if os.path.exists(filepath):
                        try:
                            data = self._read_csv_with_encoding(filepath)
                            self.logger.info(f"成功加载周线原始数据: {filepath}")
                            break
                        except Exception as e:
                            self.logger.warning(f"加载周线原始数据失败 {filepath}: {e}")
                if data is not None:
                    break
        
        if data is not None:
            # 处理数据格式
            data = self._process_weekly_data_format(data)
        
        return data
    
    def _read_csv_with_encoding(self, filepath: str) -> pd.DataFrame:
        """使用多种编码尝试读取CSV文件"""
        encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312']
        
        for encoding in encodings:
            try:
                data = pd.read_csv(filepath, encoding=encoding)
                return data
            except UnicodeDecodeError:
                continue
        
        raise ValueError(f"无法使用任何编码读取文件: {filepath}")
    
    def _process_weekly_data_format(self, data: pd.DataFrame) -> pd.DataFrame:
        """处理周线数据格式，确保列名和数据类型正确"""
        if data is None or data.empty:
            return data
        
        # 确保有日期列
        date_columns = ['date', 'Date', '日期', 'index']  # 添加 'index' 列
        date_col = None
        for col in date_columns:
            if col in data.columns:
                date_col = col
                break
        
        if date_col is None:
            self.logger.warning("周线数据中未找到日期列")
            return data
        
        # 转换日期列
        try:
            data[date_col] = pd.to_datetime(data[date_col])
            if date_col != 'date':
                data = data.rename(columns={date_col: 'date'})
        except Exception as e:
            self.logger.warning(f"转换日期列失败: {e}")
        
        # 确保数据按日期排序
        if 'date' in data.columns:
            data = data.sort_values('date').reset_index(drop=True)
        
        return data
    
    def _filter_data_by_date(self, data: pd.DataFrame, 
                           start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """根据日期范围过滤数据"""
        if data is None or data.empty:
            return data
        
        if 'date' not in data.columns:
            return data
        
        filtered_data = data.copy()
        
        try:
            if start_date:
                start_dt = pd.to_datetime(start_date)
                filtered_data = filtered_data[filtered_data['date'] >= start_dt]
            
            if end_date:
                end_dt = pd.to_datetime(end_date)
                filtered_data = filtered_data[filtered_data['date'] <= end_dt]
        except Exception as e:
            self.logger.warning(f"日期过滤失败: {e}")
            return data
        
        return filtered_data.reset_index(drop=True)
    
    def get_weekly_indicators(self, index_code: str, date: pd.Timestamp, 
                            weekly_data: pd.DataFrame = None) -> Dict:
        """
        获取特定日期对应的周线指标
        
        参数:
            index_code: 指数代码
            date: 查询日期
            weekly_data: 周线数据（可选，如果不提供会自动加载）
            
        返回:
            包含周线指标的字典
        """
        if weekly_data is None:
            weekly_data = self.load_weekly_data(index_code, use_indicators=True)
        
        if weekly_data is None or weekly_data.empty:
            return {}
        
        if 'date' not in weekly_data.columns:
            return {}
        
        # 找到对应的周线记录
        week_row = self._find_corresponding_week(date, weekly_data)
        
        if week_row is None:
            return {}
        
        # 将所有指标转换为字典，添加WEEKLY_前缀
        indicators = {}
        for col, value in week_row.items():
            if col not in ['date', 'index_code', 'index_name']:
                # 为周线指标添加前缀
                weekly_col_name = f"WEEKLY_{col.upper()}"
                indicators[weekly_col_name] = value
        
        return indicators
    
    def _find_corresponding_week(self, date: pd.Timestamp, 
                               weekly_data: pd.DataFrame) -> Optional[pd.Series]:
        """找到指定日期对应的周线记录"""
        if weekly_data.empty:
            return None
        
        # 找到小于等于指定日期的最近的周线记录
        suitable_weeks = weekly_data[weekly_data['date'] <= date]
        
        if suitable_weeks.empty:
            return None
        
        # 返回最近的一周数据
        return suitable_weeks.iloc[-1]
    
    def align_daily_weekly_data(self, daily_data: pd.DataFrame, 
                              weekly_data: pd.DataFrame) -> pd.DataFrame:
        """
        将周线数据对齐到日线数据
        
        参数:
            daily_data: 日线数据
            weekly_data: 周线数据
            
        返回:
            合并了周线指标的日线数据
        """
        if daily_data is None or daily_data.empty:
            return daily_data
        
        if weekly_data is None or weekly_data.empty:
            self.logger.warning("周线数据为空，无法对齐")
            return daily_data
        
        if 'date' not in daily_data.columns or 'date' not in weekly_data.columns:
            self.logger.warning("数据缺少日期列，无法对齐")
            return daily_data
        
        # 创建结果数据框
        aligned_data = daily_data.copy()
        
        # 获取周线指标列（排除基础列）
        base_columns = ['date', 'open', 'high', 'low', 'close', 'volume', 
                       'amount', 'index_code', 'index_name']
        weekly_indicator_columns = [col for col in weekly_data.columns 
                                  if col not in base_columns]
        
        # 使用向量化操作优化数据对齐性能
        # 确保周线数据按日期排序
        weekly_data = weekly_data.sort_values('date').reset_index(drop=True)
        
        # 使用merge_asof进行高效的时间对齐
        # 首先准备周线数据，添加WEEKLY_前缀
        weekly_aligned = weekly_data.copy()
        for col in weekly_indicator_columns:
            weekly_col_name = f"WEEKLY_{col.upper()}"
            weekly_aligned[weekly_col_name] = weekly_aligned[col]
        
        # 选择需要的列（原始列用于删除，WEEKLY_列用于保留）
        columns_to_keep = ['date'] + [f"WEEKLY_{col.upper()}" for col in weekly_indicator_columns]
        weekly_for_merge = weekly_aligned[columns_to_keep].copy()
        
        # 使用merge_asof进行高效的向后查找对齐
        # direction='backward' 表示找到小于等于目标日期的最近记录
        aligned_data = pd.merge_asof(
            aligned_data.sort_values('date'),
            weekly_for_merge.sort_values('date'), 
            on='date',
            direction='backward',
            suffixes=('', '_weekly')
        )
        
        self.logger.info(f"成功对齐数据，添加了 {len(weekly_indicator_columns)} 个周线指标")
        return aligned_data
    
    def get_week_index(self, date: pd.Timestamp, weekly_data: pd.DataFrame) -> Optional[int]:
        """获取指定日期在周线数据中的索引"""
        if weekly_data is None or weekly_data.empty:
            return None
        
        if 'date' not in weekly_data.columns:
            return None
        
        # 找到小于等于指定日期的最近的周线记录
        suitable_weeks = weekly_data[weekly_data['date'] <= date]
        
        if suitable_weeks.empty:
            return None
        
        return suitable_weeks.index[-1]
    
    def clear_cache(self):
        """清空缓存"""
        with self._cache_lock:
            self._weekly_data_cache.clear()
            self._weekly_indicators_cache.clear()
            self.logger.info("周线数据缓存已清空")
    
    def get_cache_info(self) -> Dict:
        """获取缓存信息"""
        with self._cache_lock:
            return {
                'weekly_data_cached': len(self._weekly_data_cache),
                'weekly_indicators_cached': len(self._weekly_indicators_cache),
                'cache_keys': list(self._weekly_data_cache.keys())
            }

# 全局单例实例
_weekly_manager_instance = None

def get_weekly_data_manager(base_dir=None) -> WeeklyDataManager:
    """获取周线数据管理器单例实例"""
    global _weekly_manager_instance
    
    if _weekly_manager_instance is None:
        _weekly_manager_instance = WeeklyDataManager(base_dir)
    
    return _weekly_manager_instance
