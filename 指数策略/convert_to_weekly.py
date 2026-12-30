#!/usr/bin/env python
# coding: utf-8

"""
指数日线转周线数据转换器

功能：
1. 读取csi_data文件夹中的指数日线CSV文件
2. 将日线数据转换为周线数据
3. 保存周线数据到csi_weekly文件夹
4. 支持增量更新和批量处理
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from tqdm import tqdm
import logging
import time
import argparse
import glob

class IndexWeeklyConverter:
    """指数周线数据转换器"""
    
    def __init__(self, data_dir=None, weekly_dir=None):
        """
        初始化转换器
        
        参数:
            data_dir: 日线数据文件夹路径
            weekly_dir: 周线数据输出文件夹路径
        """
        # 获取当前脚本所在目录
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        if data_dir is None:
            self.data_dir = os.path.join(script_dir, "csi_data")
        else:
            self.data_dir = data_dir
            
        if weekly_dir is None:
            self.weekly_dir = os.path.join(script_dir, "csi_weekly")
        else:
            self.weekly_dir = weekly_dir
        
        # 创建周线数据目录
        if not os.path.exists(self.weekly_dir):
            os.makedirs(self.weekly_dir)
            print(f"[INFO] 创建周线数据目录: {self.weekly_dir}")
        
        # 设置日志
        self.setup_logger()
        
    def setup_logger(self):
        """设置日志配置"""
        log_dir = os.path.join(os.path.dirname(self.weekly_dir), 'logs')
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
            
        log_file = os.path.join(log_dir, f'weekly_convert_{datetime.now().strftime("%Y%m%d")}.log')
        
        # 创建logger
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        
        # 清除已有处理器
        if self.logger.hasHandlers():
            self.logger.handlers.clear()
        
        # 文件处理器
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        
        # 控制台处理器
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter('%(message)s')
        console_handler.setFormatter(console_formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def get_available_indices(self):
        """获取可用的指数文件列表"""
        indices = []
        
        if not os.path.exists(self.data_dir):
            self.logger.error(f"数据目录不存在: {self.data_dir}")
            return indices
        
        # 查找所有CSV文件，排除映射文件和汇总文件
        for file in os.listdir(self.data_dir):
            if (file.endswith('.csv') and 
                not file.startswith('all_') and 
                file != 'index_names_mapping.csv'):
                
                # 处理新的文件命名格式：代码-名称.csv
                if '-' in file:
                    parts = file.split('-', 1)
                    index_code = parts[0]
                    index_name = parts[1].replace('.csv', '')
                else:
                    # 兼容旧格式
                    parts = file.split('_')
                    index_code = parts[0]
                    index_name = '_'.join(parts[1:]).replace('.csv', '') if len(parts) > 1 else index_code
                
                indices.append((index_code, index_name, file))
        
        return sorted(indices, key=lambda x: x[1])
    
    def convert_to_weekly(self, daily_data):
        """
        将日线数据转换为周线数据
        
        参数:
            daily_data: 日线数据DataFrame
            
        返回:
            周线数据DataFrame
        """
        if daily_data is None or daily_data.empty:
            return None
            
        try:
            # 确保数据副本
            daily_data = daily_data.copy()
            
            # 确保日期列存在并转换为datetime
            if 'date' not in daily_data.columns:
                self.logger.error("数据中缺少'date'列")
                return None
            
            daily_data['date'] = pd.to_datetime(daily_data['date'])
            daily_data.set_index('date', inplace=True)
            
            # 检查必需的列
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            missing_cols = [col for col in required_cols if col not in daily_data.columns]
            if missing_cols:
                self.logger.error(f"数据中缺少必需的列: {missing_cols}")
                return None
            
            # 如果没有amount列，创建一个默认值
            if 'amount' not in daily_data.columns:
                daily_data['amount'] = daily_data['volume'] * daily_data['close']

            # 部分指数历史数据可能缺失 open/high/low（但 close/volume/amount 存在）。
            # 若直接 resample 再 dropna，会导致整段周线被删除，从而出现“跨多年不成交/不触发卖出”的假象。
            # 这里用 close 对缺失 OHLC 做回填，确保周线序列连续（对没有开高低的数据属于近似）。
            if daily_data[['open', 'high', 'low']].isna().any().any():
                for col in ['open', 'high', 'low']:
                    daily_data[col] = daily_data[col].fillna(daily_data['close'])
            
            # 使用resample方法，W-FRI表示以周五为周末
            weekly_data = daily_data.resample('W-FRI').agg({
                'open': 'first',
                'high': 'max', 
                'low': 'min',
                'close': 'last',
                'volume': 'sum',
                'amount': 'sum'
            })
            
            # 删除没有交易数据的周（全为NaN的行）
            weekly_data = weekly_data.dropna(subset=['close'])
            
            if not weekly_data.empty:
                # 调整当前周的日期标签
                weekly_data = self._adjust_current_week_date(weekly_data, daily_data)
                # 确保索引名称存在，避免 reset_index() 生成 "index" 列
                if weekly_data.index.name != "date":
                    weekly_data.index.name = "date"
                
                # 重置索引，将日期作为列
                weekly_data.reset_index(inplace=True)
                # 兼容：部分情况下 reset_index 会生成 "index" 列名
                if 'date' not in weekly_data.columns and 'index' in weekly_data.columns:
                    weekly_data.rename(columns={'index': 'date'}, inplace=True)
                
                # 计算周线指标
                weekly_data['change_pct'] = weekly_data['close'].pct_change() * 100
                weekly_data['amplitude'] = ((weekly_data['high'] - weekly_data['low']) / 
                                         weekly_data['close'].shift(1) * 100)
            
            return weekly_data
            
        except Exception as e:
            self.logger.error(f"转换周线数据失败: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return None
    
    def _adjust_current_week_date(self, weekly_data, daily_data):
        """
        调整当前周的日期标签，确保一致性
        
        参数:
            weekly_data: 周线数据
            daily_data: 原始日线数据
            
        返回:
            调整日期后的周线数据
        """
        try:
            if weekly_data.empty:
                return weekly_data
            
            # 获取今天的日期
            today = pd.Timestamp.now().normalize()
            current_weekday = today.weekday()  # 0=周一, 4=周五
            
            # 获取最后一条记录的日期
            last_weekly_date = weekly_data.index[-1]
            last_daily_date = daily_data.index[-1]
            
            # 计算当前周的周一和周五
            days_since_monday = current_weekday
            current_week_monday = today - pd.Timedelta(days=days_since_monday)
            current_week_friday = current_week_monday + pd.Timedelta(days=4)
            
            # 检查是否为当前周数据
            is_current_week = (last_weekly_date >= current_week_monday and 
                             last_weekly_date <= current_week_friday)
            
            has_current_week_data = (last_daily_date >= current_week_monday and 
                                   last_daily_date <= today)
            
            # 如果是当前周且有数据，统一使用当前周五作为标签
            if is_current_week and has_current_week_data:
                target_date = current_week_friday
                
                # 如果还没到周五，使用最新交易日作为标签
                if today < current_week_friday:
                    target_date = min(last_daily_date, current_week_friday)
                
                # 更新最后一条记录的日期
                new_index = weekly_data.index[:-1].tolist() + [target_date]
                weekly_data.index = new_index
            
            return weekly_data
            
        except Exception as e:
            self.logger.warning(f"调整当前周日期标签失败: {e}")
            return weekly_data
    
    def process_single_index(self, index_code, index_name, file_name):
        """
        处理单个指数的周线转换
        
        参数:
            index_code: 指数代码
            index_name: 指数名称  
            file_name: 文件名
            
        返回:
            (success, message): 处理结果
        """
        try:
            # 构建文件路径
            daily_file = os.path.join(self.data_dir, file_name)
            weekly_file = os.path.join(self.weekly_dir, f"{index_code}-{index_name}_weekly.csv")
            
            # 检查是否需要更新
            if os.path.exists(weekly_file) and os.path.exists(daily_file):
                daily_mtime = os.path.getmtime(daily_file)
                weekly_mtime = os.path.getmtime(weekly_file)
                if weekly_mtime >= daily_mtime:
                    return True, f"跳过处理: {index_name}({index_code}), 周线数据已是最新"
            
            # 读取日线数据
            try:
                # 尝试多种编码方式读取CSV
                encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']
                daily_data = None
                
                for encoding in encodings:
                    try:
                        daily_data = pd.read_csv(daily_file, encoding=encoding)
                        break
                    except UnicodeDecodeError:
                        continue
                
                if daily_data is None:
                    return False, f"无法读取文件: {file_name}, 尝试的编码: {encodings}"
                
            except Exception as e:
                return False, f"读取日线数据失败: {e}"
            
            # 检查数据是否为空
            if daily_data.empty:
                return False, f"日线数据为空: {file_name}"
            
            # 转换为周线数据
            weekly_data = self.convert_to_weekly(daily_data)
            
            if weekly_data is None or weekly_data.empty:
                return False, f"周线转换失败或结果为空"
            
            # 添加指数信息
            weekly_data['index_code'] = index_code
            weekly_data['index_name'] = index_name
            
            # 保存周线数据
            weekly_data.to_csv(weekly_file, index=False, encoding='utf-8-sig')
            
            return True, f"成功处理 {index_name}({index_code}), 共{len(weekly_data)}周"
            
        except Exception as e:
            return False, f"处理指数 {index_name}({index_code}) 时出错: {str(e)}"
    
    def convert_all_indices(self, test_mode=False):
        """
        批量转换所有指数的周线数据
        
        参数:
            test_mode: 测试模式，只处理前几个指数
        """
        self.logger.info("=== 开始指数日线转周线数据转换 ===")
        start_time = time.time()
        
        # 获取所有可用指数
        available_indices = self.get_available_indices()
        
        if not available_indices:
            self.logger.error("未找到可用的指数数据文件")
            return False
        
        if test_mode:
            available_indices = available_indices[:5]
            self.logger.info(f"测试模式: 只处理前{len(available_indices)}个指数")
        
        self.logger.info(f"找到 {len(available_indices)} 个指数数据文件")
        
        # 处理统计
        success_count = 0
        error_count = 0
        skipped_count = 0
        error_indices = []
        
        # 逐个处理指数
        for index_code, index_name, file_name in tqdm(available_indices, desc="转换周线数据"):
            success, message = self.process_single_index(index_code, index_name, file_name)
            
            if success:
                if "跳过处理" in message:
                    skipped_count += 1
                else:
                    success_count += 1
            else:
                error_count += 1
                error_indices.append((index_code, index_name, message))
                self.logger.warning(f"处理失败: {message}")
        
        # 处理完成统计
        end_time = time.time()
        duration = end_time - start_time
        
        self.logger.info("\n=== 周线数据转换完成 ===")
        self.logger.info(f"总处理时间: {duration:.2f}秒")
        self.logger.info(f"总指数数: {len(available_indices)}")
        self.logger.info(f"成功转换: {success_count} 个指数")
        self.logger.info(f"跳过处理: {skipped_count} 个指数 (已是最新)")
        self.logger.info(f"处理失败: {error_count} 个指数")
        
        if error_indices:
            self.logger.info("\n失败指数详情:")
            for index_code, index_name, error_msg in error_indices[:10]:
                self.logger.info(f"  {index_name}({index_code}): {error_msg}")
            if len(error_indices) > 10:
                self.logger.info(f"  ... 还有 {len(error_indices)-10} 个指数")
        
        # 统计周线文件数量
        weekly_files = [f for f in os.listdir(self.weekly_dir) if f.endswith('_weekly.csv')]
        self.logger.info(f"\n周线目录现有 {len(weekly_files)} 个文件")
        
        return error_count == 0

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='指数日线转周线数据转换器')
    parser.add_argument('--test', action='store_true', help='测试模式 (只处理少数指数)')
    parser.add_argument('--data-dir', help='日线数据文件夹路径')
    parser.add_argument('--weekly-dir', help='周线数据输出文件夹路径')
    
    args = parser.parse_args()
    
    try:
        print("指数日线转周线数据转换器启动")
        print(f"开始时间: {datetime.now()}")
        
        converter = IndexWeeklyConverter(
            data_dir=args.data_dir,
            weekly_dir=args.weekly_dir
        )
        
        success = converter.convert_all_indices(test_mode=args.test)
        
        if success:
            print("周线数据转换成功完成")
            return 0
        else:
            print("周线数据转换包含失败项")
            return 1
            
    except KeyboardInterrupt:
        print("用户中断程序")
        return 1
    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
        print(traceback.format_exc())
        return 1

if __name__ == "__main__":
    sys.exit(main())
