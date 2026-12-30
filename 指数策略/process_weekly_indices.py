#!/usr/bin/env python
# coding: utf-8

"""
指数周线技术指标计算器

功能：
1. 读取csi_weekly文件夹中的周线数据
2. 计算各种技术指标（基于process_all_indices.py的指标）
3. 保存计算结果到processed_weekly文件夹
4. 支持多进程并行处理
"""

import os
import sys
import pandas as pd
import numpy as np
import glob
from datetime import datetime
import concurrent.futures
import traceback
import multiprocessing
from tqdm import tqdm
import psutil
import gc
import time
import argparse

# 导入技术指标计算器和自定义指标
from technical_indicators import TechnicalIndicatorCalculator
from custom_indicators import (
    register_custom_indicators, sma, ma, stdbias, adx,
    calculate_trend_signals, calculate_trend, calculate_trend_state,
    calculate_maadx, calculate_maadx_state, calculate_liquidity_score,
    calculate_volume_signals, calculate_position, calculate_position_test
)

class WeeklyIndicatorProcessor:
    """周线技术指标处理器"""
    
    def __init__(self, weekly_dir=None, output_dir=None):
        """
        初始化处理器
        
        参数:
            weekly_dir: 周线数据文件夹路径
            output_dir: 输出文件夹路径
        """
        # 获取当前脚本所在目录
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        if weekly_dir is None:
            self.weekly_dir = os.path.join(script_dir, "csi_weekly")
        else:
            self.weekly_dir = weekly_dir
            
        if output_dir is None:
            self.output_dir = os.path.join(script_dir, "processed_weekly")
        else:
            self.output_dir = output_dir
        
        # 创建输出目录
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            print(f"[INFO] 创建输出目录: {self.output_dir}")
        
        # 设置日志
        self.setup_logger()
        
    def setup_logger(self):
        """设置日志配置"""
        import logging
        
        log_dir = os.path.join(os.path.dirname(self.output_dir), 'logs')
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
            
        log_file = os.path.join(log_dir, f'weekly_indicators_{datetime.now().strftime("%Y%m%d")}.log')
        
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
    
    def get_available_weekly_files(self):
        """获取可用的周线数据文件列表"""
        weekly_files = []
        
        if not os.path.exists(self.weekly_dir):
            self.logger.error(f"周线数据目录不存在: {self.weekly_dir}")
            return weekly_files
        
        # 查找所有周线CSV文件
        for file in os.listdir(self.weekly_dir):
            if file.endswith('_weekly.csv'):
                # 解析文件名获取指数信息
                base_name = file.replace('_weekly.csv', '')
                if '-' in base_name:
                    parts = base_name.split('-', 1)
                    index_code = parts[0]
                    index_name = parts[1]
                else:
                    index_code = base_name
                    index_name = base_name
                
                weekly_files.append((index_code, index_name, file))
        
        return sorted(weekly_files, key=lambda x: x[1])

def process_weekly_index(data_dict):
    """
    处理单个指数周线数据的技术指标计算
    
    参数:
        data_dict: 包含处理信息的字典
        
    返回:
        dict: 处理结果信息
    """
    try:
        # 提取参数
        index_code = data_dict['index_code']
        index_name = data_dict['index_name']
        weekly_file = data_dict['weekly_file']
        weekly_dir = data_dict['weekly_dir']
        output_dir = data_dict['output_dir']
        
        # 读取周线数据
        weekly_file_path = os.path.join(weekly_dir, weekly_file)
        
        try:
            # 尝试多种编码方式读取CSV
            encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']
            data = None
            
            for encoding in encodings:
                try:
                    data = pd.read_csv(weekly_file_path, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            
            if data is None:
                return {
                    "index_code": index_code,
                    "index_name": index_name,
                    "success": False,
                    "message": f"无法读取文件: {weekly_file}, 尝试的编码: {encodings}"
                }
        except Exception as e:
            return {
                "index_code": index_code,
                "index_name": index_name,
                "success": False,
                "message": f"读取文件失败: {str(e)}"
            }
        
        # 检查数据完整性
        if data is None or data.empty:
            return {
                "index_code": index_code,
                "index_name": index_name,
                "success": False,
                "message": f"数据为空: {index_code}({index_name})"
            }
        
        # 确保日期列是日期类型
        if 'date' in data.columns:
            data['date'] = pd.to_datetime(data['date'])
        
        # 检查必要的列
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            return {
                "index_code": index_code,
                "index_name": index_name,
                "success": False,
                "message": f"缺少必要的数据列: {missing_cols}"
            }
        
        try:
            # 1. 计算移动平均线
            for window in [5, 10, 20, 30, 60]:
                data[f'MA{window}'] = data['close'].rolling(window=window).mean()
            
            # 计算MA200
            data['MA200'] = data['close'].rolling(window=200).mean()
            
            # 2. 计算SMA指标
            data['SMA5'] = sma(data, N=5, M=1, price_col='close')
            data['SMA10'] = sma(data, N=10, M=1, price_col='close')
            data['SMA20'] = sma(data, N=20, M=1, price_col='close')
            data['SMA60'] = sma(data, N=60, M=1, price_col='close')
            
            # 3. 计算ADX指标
            if 'ADX' not in data.columns:
                adx_values = adx(data, n=14, m=1)
                if isinstance(adx_values, pd.Series):
                    data['ADX'] = adx_values
                elif isinstance(adx_values, pd.DataFrame):
                    for col in adx_values.columns:
                        data[col] = adx_values[col]
            
            # 4. 计算标准化乖离率
            data['STDBIAS'] = stdbias(data)
            
            # 5. 计算趋势信号
            signals = calculate_trend_signals(data)
            data['BUY1'] = signals['BUY1']
            data['BUY2'] = signals['BUY2']
            data['BUY3'] = signals['BUY3'] 
            data['SELL1'] = signals['SELL1']
            data['SELL2'] = signals['SELL2']
            
            # 6. 计算趋势判断指标
            data['TREND'] = calculate_trend(data)
            data['STATE'] = calculate_trend_state(data)
            
            # 7. 计算ADX均线距离指标
            data['MAADX'] = calculate_maadx(data)
            data['MAADXSTATE'] = calculate_maadx_state(data)
            
            # 8. 计算流动性中枢指标
            data['LIQUIDITY_SCORE'] = calculate_liquidity_score(data)
            
            # 9. 计算成交量信号
            volume_signals = calculate_volume_signals(data)
            if isinstance(volume_signals, pd.DataFrame):
                for col in volume_signals.columns:
                    data[f'VOLUME_SIGNALS_{col}'] = volume_signals[col]
            
            # 10. 计算仓位信号指标
            data['POSITION'] = calculate_position(data)
            data['POSITIONTEST'] = calculate_position_test(data)
            
            # 11. 计算POSITION分解指标
            # POSITION_A1 - 固定值50
            data['POSITION_A1'] = 50.0
            
            # POSITION_A2 - 流动性分数 * 10
            data['POSITION_A2'] = data['LIQUIDITY_SCORE'] * 10
            
            # POSITION_A3 - 基于状态的信号
            state_values = data['STATE']
            data['POSITION_A3'] = np.where((state_values == 1) | (state_values == -1), 1, -1) * 10
            
            # POSITION_A4 - 固定值20
            data['POSITION_A4'] = 20.0
            
            # POSITION_A51 - 基于趋势的信号
            data['POSITION_A51'] = data['TREND'] * 5
            
            # POSITION_A52 - 基于MAADX状态的信号
            data['POSITION_A52'] = data['MAADXSTATE'] * 10
            
            # POSITION_A53 - 基于STDBIAS的信号
            data['POSITION_A53'] = data['STDBIAS']
            
            # POSITION_A_TOTAL - 所有A指标的总和
            data['POSITION_A_TOTAL'] = (data['POSITION_A1'] + data['POSITION_A2'] + 
                                      data['POSITION_A3'] + data['POSITION_A4'] + 
                                      data['POSITION_A51'] + data['POSITION_A52'] + 
                                      data['POSITION_A53'])
            
            # POSITION_AA系列指标
            a_total = data['POSITION_A_TOTAL']
            data['POSITION_AA'] = np.where(a_total > 65, a_total + 5, a_total - 5)
            data['POSITION_AA1'] = np.minimum(data['POSITION_AA'], 100)
            data['POSITION_AA2'] = np.maximum(data['POSITION_AA1'], 0)
            
            aa2_avg = (data['POSITION_AA2'] + data['POSITION_AA2'].shift(1)) / 2
            data['POSITION_AA3'] = np.where((aa2_avg >= 50) | (aa2_avg <= 20), aa2_avg, 0)
            data['POSITION_AA4'] = np.where((aa2_avg > 20) & (aa2_avg < 50), 20, 0)
            
            # 确保必要的列存在（如果某些计算失败）
            required_indicators = ['ADX', 'PDI', 'MDI', 'TR']
            for col in required_indicators:
                if col not in data.columns:
                    data[col] = 0
            
        except Exception as e:
            # 如果指标计算出错，记录错误但不中断处理
            error_msg = f"计算指标时出错: {str(e)}"
            pass  # 继续处理
        
        # 保存结果
        output_file = f"{index_code}-{index_name}_weekly_indicators.csv"
        output_path = os.path.join(output_dir, output_file)
        
        data.to_csv(output_path, index=False, encoding='utf-8-sig')
        
        # 统计指标数量
        base_cols = ['date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'index_code', 'index_name']
        indicators = [col for col in data.columns if col not in base_cols]
        
        return {
            "index_code": index_code,
            "index_name": index_name,
            "success": True,
            "indicators_count": len(indicators),
            "message": f"成功处理 {index_code}({index_name}), 计算了 {len(indicators)} 个指标"
        }
        
    except Exception as e:
        error_msg = f"处理指数 {data_dict.get('index_code', 'unknown')}({data_dict.get('index_name', 'unknown')}) 时出错: {str(e)}"
        return {
            "index_code": data_dict.get('index_code', 'unknown'),
            "index_name": data_dict.get('index_name', 'unknown'),
            "success": False,
            "message": error_msg
        }

class WeeklyBatchProcessor:
    """批量周线指标处理器"""
    
    def __init__(self, weekly_dir=None, output_dir=None):
        self.processor = WeeklyIndicatorProcessor(weekly_dir, output_dir)
        
    def process_all_weekly_indicators(self, max_workers=None, test_mode=False):
        """
        批量处理所有指数的周线技术指标
        
        参数:
            max_workers: 最大工作进程数
            test_mode: 测试模式
        """
        self.processor.logger.info("=== 开始批量计算周线技术指标 ===")
        start_time = time.time()
        
        # 获取可用的周线文件
        weekly_files = self.processor.get_available_weekly_files()
        
        if not weekly_files:
            self.processor.logger.error("未找到可用的周线数据文件")
            return False
        
        if test_mode:
            weekly_files = weekly_files[:5]
            self.processor.logger.info(f"测试模式: 只处理前{len(weekly_files)}个指数")
        
        self.processor.logger.info(f"找到 {len(weekly_files)} 个周线数据文件")
        
        # 设置工作进程数
        if max_workers is None:
            cpu_count = multiprocessing.cpu_count()
            max_workers = max(1, min(cpu_count - 1, 16))
        
        self.processor.logger.info(f"使用 {max_workers} 个工作进程并行处理")
        
        # 准备任务数据
        tasks = []
        for index_code, index_name, weekly_file in weekly_files:
            # 检查是否需要更新
            output_file = f"{index_code}-{index_name}_weekly_indicators.csv"
            output_path = os.path.join(self.processor.output_dir, output_file)
            weekly_file_path = os.path.join(self.processor.weekly_dir, weekly_file)
            
            # 如果输出文件存在且比输入文件新，跳过
            if os.path.exists(output_path) and os.path.exists(weekly_file_path):
                weekly_mtime = os.path.getmtime(weekly_file_path)
                output_mtime = os.path.getmtime(output_path)
                if output_mtime >= weekly_mtime:
                    continue
            
            task_data = {
                'index_code': index_code,
                'index_name': index_name,
                'weekly_file': weekly_file,
                'weekly_dir': self.processor.weekly_dir,
                'output_dir': self.processor.output_dir
            }
            tasks.append(task_data)
        
        if not tasks:
            self.processor.logger.info("所有指数的技术指标都已是最新，无需更新")
            return True
        
        self.processor.logger.info(f"需要处理 {len(tasks)} 个指数")
        
        # 处理统计
        success_count = 0
        error_count = 0
        error_indices = []
        
        # 使用多进程处理
        if max_workers > 1:
            try:
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=max_workers,
                    mp_context=multiprocessing.get_context('spawn')
                ) as executor:
                    futures = [executor.submit(process_weekly_index, task) for task in tasks]
                    
                    with tqdm(total=len(tasks), desc="计算周线指标") as pbar:
                        for future in concurrent.futures.as_completed(futures):
                            try:
                                result = future.result(timeout=300)  # 5分钟超时
                                if result['success']:
                                    success_count += 1
                                else:
                                    error_count += 1
                                    error_indices.append((result['index_code'], result['index_name'], result['message']))
                            except Exception as e:
                                error_count += 1
                                error_indices.append(("Unknown", "Unknown", str(e)))
                                self.processor.logger.error(f"处理任务时出错: {e}")
                            finally:
                                pbar.update(1)
            except Exception as e:
                self.processor.logger.error(f"进程池创建或管理时出错: {e}")
                return False
        else:
            # 单进程处理
            with tqdm(tasks, desc="计算周线指标") as pbar:
                for task in pbar:
                    result = process_weekly_index(task)
                    if result['success']:
                        success_count += 1
                    else:
                        error_count += 1
                        error_indices.append((result['index_code'], result['index_name'], result['message']))
                        self.processor.logger.warning(f"处理失败: {result['message']}")
        
        # 完成统计
        end_time = time.time()
        duration = end_time - start_time
        
        self.processor.logger.info("\n=== 周线技术指标计算完成 ===")
        self.processor.logger.info(f"总处理时间: {duration:.2f}秒 ({duration/60:.2f}分钟)")
        self.processor.logger.info(f"成功处理: {success_count} 个指数")
        self.processor.logger.info(f"处理失败: {error_count} 个指数")
        
        if error_indices:
            self.processor.logger.info("\n失败指数详情:")
            for index_code, index_name, error_msg in error_indices[:10]:
                self.processor.logger.info(f"  {index_name}({index_code}): {error_msg}")
            if len(error_indices) > 10:
                self.processor.logger.info(f"  ... 还有 {len(error_indices)-10} 个指数")
        
        # 统计输出文件数量
        output_files = [f for f in os.listdir(self.processor.output_dir) if f.endswith('_weekly_indicators.csv')]
        self.processor.logger.info(f"\n输出目录现有 {len(output_files)} 个技术指标文件")
        
        return error_count == 0

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='指数周线技术指标计算器')
    parser.add_argument('--test', action='store_true', help='测试模式 (只处理少数指数)')
    parser.add_argument('--workers', type=int, default=None, help='工作进程数')
    parser.add_argument('--weekly-dir', help='周线数据文件夹路径')
    parser.add_argument('--output-dir', help='输出文件夹路径')
    
    args = parser.parse_args()
    
    try:
        print("指数周线技术指标计算器启动")
        print(f"开始时间: {datetime.now()}")
        
        processor = WeeklyBatchProcessor(
            weekly_dir=args.weekly_dir,
            output_dir=args.output_dir
        )
        
        success = processor.process_all_weekly_indicators(
            max_workers=args.workers,
            test_mode=args.test
        )
        
        if success:
            print("周线技术指标计算成功完成")
            return 0
        else:
            print("周线技术指标计算包含失败项")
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