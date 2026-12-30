#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
行业内持有时间排名更新脚本 - 分批处理版本
优化大数据量处理，支持断点续传和内存管理

功能特点：
1. 分批处理日期，避免内存溢出
2. 支持断点续传，中断后可继续
3. 动态调整批处理大小
4. 详细的进度追踪和性能监控
5. 自动错误恢复
"""

import os
import sys
import pandas as pd
from datetime import datetime, timedelta
import logging
import pickle
from tqdm import tqdm
import argparse
import traceback
import gc
import psutil
import time
import json
from collections import defaultdict

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from strategy_signals import calculate_industry_holding_time_rank
from analyze_market_structure import get_industry_data

class BatchIndustryRankUpdater:
    """分批处理行业排名更新器"""
    
    def __init__(self, batch_size=30, checkpoint_file=None):
        self.batch_size = batch_size  # 每批处理的天数
        self.checkpoint_file = checkpoint_file or os.path.join(BASE_DIR, 'logs', 'industry_rank_checkpoint.json')
        self.logger = self.setup_logger()
        self.progress_data = self.load_checkpoint()
        
        # 性能监控
        self.start_time = time.time()
        self.processed_dates = 0
        self.total_records_saved = 0
        
    def setup_logger(self):
        """配置日志"""
        log_dir = os.path.join(BASE_DIR, 'logs')
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

        log_file = os.path.join(log_dir, f'update_industry_holding_rank_batch_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')

        # 创建logger
        logger = logging.getLogger('batch_industry_rank_updater')
        logger.setLevel(logging.INFO)
        
        # 清除现有handlers
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)

        # 文件handler
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)

        # 控制台handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)

        # 格式化器
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

        return logger
    
    def load_checkpoint(self):
        """加载检查点数据"""
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                self.logger.info(f"加载检查点: {data.get('last_completed_date', 'None')}")
                return data
            except Exception as e:
                self.logger.warning(f"加载检查点失败: {e}")
        return {}
    
    def save_checkpoint(self, completed_date, batch_info):
        """保存检查点"""
        try:
            checkpoint_data = {
                'last_completed_date': completed_date,
                'last_update_time': datetime.now().isoformat(),
                'batch_info': batch_info,
                'processed_dates': self.processed_dates,
                'total_records': self.total_records_saved
            }
            
            os.makedirs(os.path.dirname(self.checkpoint_file), exist_ok=True)
            with open(self.checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            self.logger.error(f"保存检查点失败: {e}")
    
    def get_memory_usage(self):
        """获取当前内存使用率"""
        return psutil.Process().memory_percent()
    
    def get_system_memory(self):
        """获取系统内存信息"""
        mem = psutil.virtual_memory()
        return {
            'total_gb': mem.total / (1024**3),
            'available_gb': mem.available / (1024**3),
            'used_percent': mem.percent
        }
    
    def optimize_batch_size(self, current_memory_usage):
        """根据内存使用情况动态调整批处理大小"""
        if current_memory_usage > 80:
            self.batch_size = max(5, self.batch_size // 2)
            self.logger.warning(f"内存使用率高({current_memory_usage:.1f}%)，减少批处理大小到 {self.batch_size}")
        elif current_memory_usage < 30 and self.batch_size < 60:
            self.batch_size = min(60, self.batch_size + 10)
            self.logger.info(f"内存使用率低({current_memory_usage:.1f}%)，增加批处理大小到 {self.batch_size}")
    
    def load_stock_data_batch(self, stock_files, date_range):
        """分批加载股票数据"""
        stock_data_dict = {}
        memory_before = self.get_memory_usage()
        
        self.logger.info(f"加载 {len(stock_files)} 个股票文件的数据 (日期范围: {date_range[0]} 到 {date_range[-1]})")
        
        for i, stock_file in enumerate(tqdm(stock_files, desc="加载股票数据")):
            try:
                stock_code = stock_file.replace('_daily.pkl', '')
                file_path = os.path.join(self.data_dir, stock_file)
                
                # 读取数据
                df = pd.read_pickle(file_path)
                if df is None or df.empty:
                    continue
                
                # 检查必要字段
                if '策略持有时间' not in df.columns:
                    continue
                
                # 只保留指定日期范围的数据
                if not isinstance(df.index, pd.DatetimeIndex):
                    df.index = pd.to_datetime(df.index)
                
                # 筛选日期范围
                start_date = pd.to_datetime(date_range[0])
                end_date = pd.to_datetime(date_range[-1])
                df_filtered = df[(df.index >= start_date) & (df.index <= end_date)]
                
                if not df_filtered.empty and df_filtered['策略持有时间'].sum() > 0:
                    stock_data_dict[stock_code] = df_filtered
                
                # 每处理100个文件检查一次内存
                if (i + 1) % 100 == 0:
                    current_memory = self.get_memory_usage()
                    if current_memory > 85:
                        self.logger.warning(f"内存使用率达到 {current_memory:.1f}%，暂停加载")
                        break
                        
            except Exception as e:
                self.logger.warning(f"加载股票 {stock_file} 失败: {e}")
                continue
        
        memory_after = self.get_memory_usage()
        self.logger.info(f"数据加载完成，内存使用率: {memory_before:.1f}% → {memory_after:.1f}%")
        self.logger.info(f"成功加载 {len(stock_data_dict)} 个股票的数据")
        
        return stock_data_dict
    
    def process_date_batch(self, date_batch, stock_data_dict, industry_data):
        """处理一批日期的排名计算"""
        batch_results = defaultdict(dict)
        
        self.logger.info(f"处理日期批次: {date_batch[0]} 到 {date_batch[-1]} (共 {len(date_batch)} 天)")
        
        for date in tqdm(date_batch, desc="计算排名"):
            try:
                date_str = date.strftime('%Y-%m-%d') if isinstance(date, pd.Timestamp) else str(date)
                
                # 收集当日有持有时间的股票数据
                daily_data = []
                for stock_code, df in stock_data_dict.items():
                    if date in df.index:
                        holding_time = df.loc[date, '策略持有时间']
                        if pd.notna(holding_time) and holding_time > 0:
                            # 获取行业信息
                            industry = industry_data.get(stock_code, '其他')
                            daily_data.append({
                                'stock_code': stock_code,
                                'industry': industry,
                                'holding_time': holding_time
                            })
                
                if not daily_data:
                    continue
                
                # 转换为DataFrame
                daily_df = pd.DataFrame(daily_data)
                
                # 按行业分组计算排名
                for industry, group in daily_df.groupby('industry'):
                    # 按持有时间降序排名
                    group = group.sort_values('holding_time', ascending=False)
                    group['rank'] = range(1, len(group) + 1)
                    
                    # 保存排名结果
                    for _, row in group.iterrows():
                        batch_results[row['stock_code']][date_str] = row['rank']
                
                self.processed_dates += 1
                
            except Exception as e:
                self.logger.error(f"处理日期 {date} 时出错: {e}")
                continue
        
        return batch_results
    
    def save_batch_results(self, batch_results):
        """保存批次结果到股票文件"""
        saved_count = 0
        error_count = 0
        
        self.logger.info(f"保存 {len(batch_results)} 个股票的排名数据...")
        
        for stock_code, date_ranks in tqdm(batch_results.items(), desc="保存数据"):
            try:
                file_path = os.path.join(self.data_dir, f"{stock_code}_daily.pkl")
                if not os.path.exists(file_path):
                    continue
                
                # 读取原始数据
                df = pd.read_pickle(file_path)
                if df is None or df.empty:
                    continue
                
                # 初始化排名列
                if '行业持有时间排名' not in df.columns:
                    df['行业持有时间排名'] = 0
                
                # 更新排名数据
                update_count = 0
                for date_str, rank in date_ranks.items():
                    try:
                        date_obj = pd.to_datetime(date_str)
                        if date_obj in df.index:
                            df.loc[date_obj, '行业持有时间排名'] = rank
                            update_count += 1
                    except Exception:
                        continue
                
                if update_count > 0:
                    # 保存数据
                    df.to_pickle(file_path)
                    saved_count += 1
                    self.total_records_saved += update_count
                
            except Exception as e:
                self.logger.warning(f"保存股票 {stock_code} 数据失败: {e}")
                error_count += 1
                continue
        
        self.logger.info(f"批次保存完成: 成功 {saved_count} 个，失败 {error_count} 个")
        return saved_count, error_count
    
    def update_industry_holding_rank(self, start_date=None, end_date=None, resume=True):
        """主更新函数 - 分批处理版本"""
        try:
            # 获取数据目录
            from config.config import Config
            config = Config()
            self.data_dir = os.path.join(config.DATA_PATH, 'processed')
            
            if not os.path.exists(self.data_dir):
                self.logger.error(f"数据目录不存在: {self.data_dir}")
                return False
            
            # 获取股票文件列表
            stock_files = [f for f in os.listdir(self.data_dir) if f.endswith('_daily.pkl')]
            if not stock_files:
                self.logger.error("没有找到股票数据文件")
                return False
            
            self.logger.info(f"找到 {len(stock_files)} 个股票文件")
            
            # 获取行业数据
            self.logger.info("加载行业分类数据...")
            industry_data = get_industry_data()
            
            # 确定日期范围
            if not start_date or not end_date:
                # 从第一个股票文件获取日期范围
                sample_df = pd.read_pickle(os.path.join(self.data_dir, stock_files[0]))
                if start_date is None:
                    start_date = sample_df.index.min().strftime('%Y-%m-%d')
                if end_date is None:
                    end_date = sample_df.index.max().strftime('%Y-%m-%d')
            
            # 检查是否需要从检查点恢复
            if resume and self.progress_data.get('last_completed_date'):
                checkpoint_date = self.progress_data['last_completed_date']
                if checkpoint_date >= start_date:
                    # 从检查点继续
                    start_date = (pd.to_datetime(checkpoint_date) + timedelta(days=1)).strftime('%Y-%m-%d')
                    self.logger.info(f"从检查点恢复，开始日期: {start_date}")
            
            # 生成日期范围
            date_range = pd.date_range(start=start_date, end=end_date, freq='D')
            total_days = len(date_range)
            
            self.logger.info(f"处理日期范围: {start_date} 到 {end_date} (共 {total_days} 天)")
            self.logger.info(f"初始批处理大小: {self.batch_size} 天")
            
            # 显示系统信息
            sys_mem = self.get_system_memory()
            self.logger.info(f"系统内存: {sys_mem['total_gb']:.1f}GB 总计, {sys_mem['available_gb']:.1f}GB 可用, {sys_mem['used_percent']:.1f}% 使用率")
            
            # 分批处理
            batch_count = 0
            total_saved = 0
            total_errors = 0
            
            for i in range(0, total_days, self.batch_size):
                batch_count += 1
                batch_start_time = time.time()
                
                # 获取当前批次的日期
                batch_dates = date_range[i:i + self.batch_size]
                
                self.logger.info(f"=" * 60)
                self.logger.info(f"开始处理第 {batch_count} 批 (日期: {batch_dates[0].strftime('%Y-%m-%d')} 到 {batch_dates[-1].strftime('%Y-%m-%d')})")
                
                # 内存检查和优化
                current_memory = self.get_memory_usage()
                self.optimize_batch_size(current_memory)
                
                try:
                    # 1. 加载当前批次需要的股票数据
                    stock_data_dict = self.load_stock_data_batch(stock_files, batch_dates)
                    
                    if not stock_data_dict:
                        self.logger.warning(f"批次 {batch_count} 没有有效数据，跳过")
                        continue
                    
                    # 2. 计算排名
                    batch_results = self.process_date_batch(batch_dates, stock_data_dict, industry_data)
                    
                    # 3. 保存结果
                    saved_count, error_count = self.save_batch_results(batch_results)
                    total_saved += saved_count
                    total_errors += error_count
                    
                    # 4. 保存检查点
                    last_date = batch_dates[-1].strftime('%Y-%m-%d')
                    self.save_checkpoint(last_date, {
                        'batch_number': batch_count,
                        'date_range': f"{batch_dates[0].strftime('%Y-%m-%d')} 到 {batch_dates[-1].strftime('%Y-%m-%d')}",
                        'saved_count': saved_count
                    })
                    
                    # 5. 性能统计
                    batch_time = time.time() - batch_start_time
                    total_time = time.time() - self.start_time
                    
                    self.logger.info(f"批次 {batch_count} 完成:")
                    self.logger.info(f"  - 处理时间: {batch_time:.1f}秒")
                    self.logger.info(f"  - 保存股票: {saved_count} 个")
                    self.logger.info(f"  - 内存使用: {self.get_memory_usage():.1f}%")
                    self.logger.info(f"  - 总进度: {i + len(batch_dates)}/{total_days} 天 ({(i + len(batch_dates))/total_days*100:.1f}%)")
                    
                    # 6. 清理内存
                    del stock_data_dict, batch_results
                    gc.collect()
                    
                    # 7. 如果内存使用率过高，暂停一下
                    if current_memory > 70:
                        self.logger.info("内存使用率较高，暂停2秒...")
                        time.sleep(2)
                
                except Exception as e:
                    self.logger.error(f"处理批次 {batch_count} 时出错: {e}")
                    self.logger.error(traceback.format_exc())
                    continue
            
            # 最终统计
            total_time = time.time() - self.start_time
            self.logger.info("=" * 60)
            self.logger.info("分批处理完成!")
            self.logger.info(f"总处理时间: {total_time:.1f}秒 ({total_time/60:.1f}分钟)")
            self.logger.info(f"处理批次数: {batch_count}")
            self.logger.info(f"处理日期数: {self.processed_dates}")
            self.logger.info(f"成功更新: {total_saved} 个股票文件")
            self.logger.info(f"更新记录数: {self.total_records_saved} 条")
            self.logger.info(f"错误数量: {total_errors}")
            
            # 清理检查点文件
            if os.path.exists(self.checkpoint_file):
                os.remove(self.checkpoint_file)
                self.logger.info("清理检查点文件")
            
            return True
            
        except Exception as e:
            self.logger.error(f"分批处理主流程出错: {e}")
            self.logger.error(traceback.format_exc())
            return False

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='行业内持有时间排名更新 - 分批处理版本')
    parser.add_argument('--start-date', type=str, help='开始日期 (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, help='结束日期 (YYYY-MM-DD)')
    parser.add_argument('--batch-size', type=int, default=30, help='批处理大小（天数），默认30天')
    parser.add_argument('--no-resume', action='store_true', help='不使用断点续传，从头开始')
    parser.add_argument('--recent-days', type=int, help='只处理最近N天的数据')
    
    args = parser.parse_args()
    
    # 如果指定了最近天数
    if args.recent_days:
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=args.recent_days)).strftime('%Y-%m-%d')
        args.start_date = start_date
        args.end_date = end_date
        print(f"处理最近 {args.recent_days} 天数据: {start_date} 到 {end_date}")
    
    # 创建更新器
    updater = BatchIndustryRankUpdater(batch_size=args.batch_size)
    
    # 执行更新
    success = updater.update_industry_holding_rank(
        start_date=args.start_date,
        end_date=args.end_date,
        resume=not args.no_resume
    )
    
    if success:
        print("✅ 分批处理完成!")
    else:
        print("❌ 分批处理失败!")
        sys.exit(1)

if __name__ == "__main__":
    main()