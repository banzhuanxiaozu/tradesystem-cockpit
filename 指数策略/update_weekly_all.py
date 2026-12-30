#!/usr/bin/env python
# coding: utf-8

"""
指数策略周线数据统一更新器

功能：
1. 整合日线转周线数据转换和技术指标计算
2. 支持完整流程一键更新
3. 支持增量更新和多进程并行处理
4. 提供详细的进度显示和统计信息
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
import time
import argparse
import logging
from tqdm import tqdm

# 导入自定义模块
from convert_to_weekly import IndexWeeklyConverter
from process_weekly_indices import WeeklyBatchProcessor

class WeeklyUpdateManager:
    """周线数据更新管理器"""
    
    def __init__(self, data_dir=None, weekly_dir=None, output_dir=None):
        """
        初始化更新管理器
        
        参数:
            data_dir: 日线数据文件夹路径
            weekly_dir: 周线数据文件夹路径
            output_dir: 技术指标输出文件夹路径
        """
        # 获取当前脚本所在目录
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 设置默认路径
        if data_dir is None:
            self.data_dir = os.path.join(script_dir, "csi_data")
        else:
            self.data_dir = data_dir
            
        if weekly_dir is None:
            self.weekly_dir = os.path.join(script_dir, "csi_weekly")
        else:
            self.weekly_dir = weekly_dir
            
        if output_dir is None:
            self.output_dir = os.path.join(script_dir, "processed_weekly")
        else:
            self.output_dir = output_dir
        
        # 创建必要的目录
        for dir_path in [self.weekly_dir, self.output_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
                print(f"[INFO] 创建目录: {dir_path}")
        
        # 设置日志
        self.setup_logger()
        
        # 初始化子组件
        self.weekly_converter = IndexWeeklyConverter(
            data_dir=self.data_dir,
            weekly_dir=self.weekly_dir
        )
        
        self.indicator_processor = WeeklyBatchProcessor(
            weekly_dir=self.weekly_dir,
            output_dir=self.output_dir
        )
        
    def setup_logger(self):
        """设置日志配置"""
        log_dir = os.path.join(os.path.dirname(self.output_dir), 'logs')
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
            
        log_file = os.path.join(log_dir, f'weekly_update_all_{datetime.now().strftime("%Y%m%d")}.log')
        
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
    
    def check_data_availability(self):
        """检查数据文件的可用性"""
        self.logger.info("=== 检查数据文件可用性 ===")
        
        # 检查日线数据目录
        if not os.path.exists(self.data_dir):
            self.logger.error(f"日线数据目录不存在: {self.data_dir}")
            return False
        
        # 统计日线文件数量
        daily_files = [f for f in os.listdir(self.data_dir) 
                      if f.endswith('.csv') and 
                      not f.startswith('all_') and 
                      f != 'index_names_mapping.csv']
        
        self.logger.info(f"找到 {len(daily_files)} 个日线数据文件")
        
        if len(daily_files) == 0:
            self.logger.error("未找到可用的日线数据文件")
            return False
        
        # 统计周线文件数量
        weekly_files = [f for f in os.listdir(self.weekly_dir) 
                       if f.endswith('_weekly.csv')] if os.path.exists(self.weekly_dir) else []
        
        self.logger.info(f"现有 {len(weekly_files)} 个周线数据文件")
        
        # 统计技术指标文件数量
        indicator_files = [f for f in os.listdir(self.output_dir) 
                          if f.endswith('_weekly_indicators.csv')] if os.path.exists(self.output_dir) else []
        
        self.logger.info(f"现有 {len(indicator_files)} 个技术指标文件")
        
        return True
    
    def update_weekly_data(self, test_mode=False):
        """
        更新周线数据
        
        参数:
            test_mode: 测试模式
            
        返回:
            bool: 更新是否成功
        """
        self.logger.info("\n" + "="*50)
        self.logger.info("第1步: 更新周线数据 (日线 -> 周线)")
        self.logger.info("="*50)
        
        start_time = time.time()
        
        try:
            success = self.weekly_converter.convert_all_indices(test_mode=test_mode)
            
            end_time = time.time()
            duration = end_time - start_time
            
            if success:
                self.logger.info(f"周线数据更新成功完成，耗时: {duration:.2f}秒")
            else:
                self.logger.warning(f"周线数据更新包含失败项，耗时: {duration:.2f}秒")
                
            return success
            
        except Exception as e:
            self.logger.error(f"周线数据更新失败: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return False
    
    def calculate_technical_indicators(self, max_workers=None, test_mode=False):
        """
        计算技术指标
        
        参数:
            max_workers: 最大工作进程数
            test_mode: 测试模式
            
        返回:
            bool: 计算是否成功
        """
        self.logger.info("\n" + "="*50)
        self.logger.info("第2步: 计算周线技术指标")
        self.logger.info("="*50)
        
        start_time = time.time()
        
        try:
            success = self.indicator_processor.process_all_weekly_indicators(
                max_workers=max_workers,
                test_mode=test_mode
            )
            
            end_time = time.time()
            duration = end_time - start_time
            
            if success:
                self.logger.info(f"技术指标计算成功完成，耗时: {duration:.2f}秒")
            else:
                self.logger.warning(f"技术指标计算包含失败项，耗时: {duration:.2f}秒")
                
            return success
            
        except Exception as e:
            self.logger.error(f"技术指标计算失败: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return False
    
    def generate_summary_report(self):
        """生成汇总报告"""
        self.logger.info("\n" + "="*50)
        self.logger.info("生成汇总报告")
        self.logger.info("="*50)
        
        try:
            # 统计各类文件数量
            daily_files = [f for f in os.listdir(self.data_dir) 
                          if f.endswith('.csv') and 
                          not f.startswith('all_') and 
                          f != 'index_names_mapping.csv'] if os.path.exists(self.data_dir) else []
            
            weekly_files = [f for f in os.listdir(self.weekly_dir) 
                           if f.endswith('_weekly.csv')] if os.path.exists(self.weekly_dir) else []
            
            indicator_files = [f for f in os.listdir(self.output_dir) 
                              if f.endswith('_weekly_indicators.csv')] if os.path.exists(self.output_dir) else []
            
            self.logger.info("文件统计:")
            self.logger.info(f"  日线数据文件: {len(daily_files)} 个")
            self.logger.info(f"  周线数据文件: {len(weekly_files)} 个")
            self.logger.info(f"  技术指标文件: {len(indicator_files)} 个")
            
            # 计算覆盖率
            if len(daily_files) > 0:
                weekly_coverage = len(weekly_files) / len(daily_files) * 100
                indicator_coverage = len(indicator_files) / len(daily_files) * 100
                
                self.logger.info(f"\n数据覆盖率:")
                self.logger.info(f"  周线数据覆盖率: {weekly_coverage:.1f}% ({len(weekly_files)}/{len(daily_files)})")
                self.logger.info(f"  技术指标覆盖率: {indicator_coverage:.1f}% ({len(indicator_files)}/{len(daily_files)})")
            
            # 检查最新文件的日期
            if weekly_files:
                try:
                    latest_weekly_file = max([os.path.join(self.weekly_dir, f) for f in weekly_files], 
                                           key=os.path.getmtime)
                    latest_weekly_time = datetime.fromtimestamp(os.path.getmtime(latest_weekly_file))
                    self.logger.info(f"  最新周线文件时间: {latest_weekly_time.strftime('%Y-%m-%d %H:%M:%S')}")
                except:
                    pass
            
            if indicator_files:
                try:
                    latest_indicator_file = max([os.path.join(self.output_dir, f) for f in indicator_files], 
                                              key=os.path.getmtime)
                    latest_indicator_time = datetime.fromtimestamp(os.path.getmtime(latest_indicator_file))
                    self.logger.info(f"  最新指标文件时间: {latest_indicator_time.strftime('%Y-%m-%d %H:%M:%S')}")
                except:
                    pass
            
        except Exception as e:
            self.logger.error(f"生成汇总报告失败: {e}")
    
    def run_full_update(self, max_workers=None, test_mode=False):
        """
        运行完整的更新流程
        
        参数:
            max_workers: 最大工作进程数
            test_mode: 测试模式
            
        返回:
            bool: 整个流程是否成功
        """
        self.logger.info("指数策略周线数据统一更新器")
        self.logger.info(f"开始时间: {datetime.now()}")
        self.logger.info(f"测试模式: {'是' if test_mode else '否'}")
        self.logger.info(f"工作进程数: {max_workers if max_workers else '自动'}")
        
        overall_start_time = time.time()
        
        # 检查数据可用性
        if not self.check_data_availability():
            return False
        
        step_results = []
        
        # 第1步: 更新周线数据
        step1_success = self.update_weekly_data(test_mode=test_mode)
        step_results.append(("周线数据转换", step1_success))
        
        # 第2步: 计算技术指标
        if step1_success or not test_mode:  # 即使第1步失败，也尝试第2步（可能已有部分数据）
            step2_success = self.calculate_technical_indicators(max_workers=max_workers, test_mode=test_mode)
            step_results.append(("技术指标计算", step2_success))
        else:
            step2_success = False
            step_results.append(("技术指标计算", False))
        
        # 生成汇总报告
        self.generate_summary_report()
        
        # 整体结果统计
        overall_end_time = time.time()
        total_duration = overall_end_time - overall_start_time
        
        self.logger.info("\n" + "="*50)
        self.logger.info("整体更新结果汇总")
        self.logger.info("="*50)
        
        for step_name, success in step_results:
            status = "[OK] 成功" if success else "[ERROR] 失败"
            self.logger.info(f"{step_name}: {status}")
        
        self.logger.info(f"\n总更新时间: {total_duration:.2f}秒 ({total_duration/60:.2f}分钟)")
        
        # 判断整体是否成功
        overall_success = all(success for _, success in step_results)
        
        if overall_success:
            self.logger.info("[OK] 整体更新流程成功完成")
        else:
            self.logger.warning("[ERROR] 整体更新流程包含失败步骤")
        
        return overall_success

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='指数策略周线数据统一更新器')
    parser.add_argument('--test', action='store_true', help='测试模式 (只处理少数指数)')
    parser.add_argument('--workers', type=int, default=None, help='工作进程数')
    parser.add_argument('--data-dir', help='日线数据文件夹路径')
    parser.add_argument('--weekly-dir', help='周线数据文件夹路径')
    parser.add_argument('--output-dir', help='技术指标输出文件夹路径')
    parser.add_argument('--step', choices=['convert', 'indicators', 'all'], default='all',
                       help='执行步骤: convert(仅转换), indicators(仅计算指标), all(全部)')
    
    args = parser.parse_args()
    
    try:
        # 创建更新管理器
        manager = WeeklyUpdateManager(
            data_dir=args.data_dir,
            weekly_dir=args.weekly_dir,
            output_dir=args.output_dir
        )
        
        # 根据参数执行不同步骤
        if args.step == 'convert':
            # 仅执行周线数据转换
            success = manager.update_weekly_data(test_mode=args.test)
        elif args.step == 'indicators':
            # 仅执行技术指标计算
            success = manager.calculate_technical_indicators(max_workers=args.workers, test_mode=args.test)
        else:
            # 执行完整流程
            success = manager.run_full_update(max_workers=args.workers, test_mode=args.test)
        
        return 0 if success else 1
        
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