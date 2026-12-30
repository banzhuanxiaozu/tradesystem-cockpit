#!/usr/bin/env python
# coding: utf-8

"""
批量生成所有股票的周线数据
"""

import os
import sys
import pandas as pd
from datetime import datetime
from tqdm import tqdm

# 添加项目根目录到路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from config.config import Config
from utils.data_processor import DataProcessor

def generate_all_weekly_data():
    """为所有日线数据生成周线数据"""
    print("=== 批量生成周线数据 ===")
    print(f"开始时间: {datetime.now()}")
    
    # 初始化配置和处理器
    config = Config()
    data_processor = DataProcessor(config.DATA_PATH)
    
    # 获取所有日线数据文件
    processed_dir = os.path.join(config.DATA_PATH, 'processed')
    if not os.path.exists(processed_dir):
        print("[ERROR] processed目录不存在")
        return False
    
    daily_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
    
    if not daily_files:
        print("[ERROR] 没有找到日线数据文件")
        return False
    
    print(f"[INFO] 找到{len(daily_files)}个日线数据文件")
    
    success_count = 0
    error_count = 0
    error_stocks = []
    
    # 批量处理所有股票
    for daily_file in tqdm(daily_files, desc="生成周线数据"):
        stock_code = daily_file.replace('_daily.pkl', '')
        
        try:
            # 加载日线数据
            daily_file_path = os.path.join(processed_dir, daily_file)
            daily_data = pd.read_pickle(daily_file_path)
            
            if daily_data is None or daily_data.empty:
                print(f"[WARNING] 股票{stock_code}日线数据为空")
                error_count += 1
                error_stocks.append(stock_code)
                continue
            
            # 生成周线数据
            weekly_data = data_processor.update_weekly_incremental(stock_code, daily_data)
            
            if weekly_data is not None and not weekly_data.empty:
                # 保存周线数据
                if data_processor.save_weekly_data(stock_code, weekly_data):
                    success_count += 1
                else:
                    error_count += 1
                    error_stocks.append(stock_code)
            else:
                print(f"[WARNING] 股票{stock_code}周线数据生成失败")
                error_count += 1
                error_stocks.append(stock_code)
                
        except Exception as e:
            print(f"[ERROR] 处理股票{stock_code}时出错: {e}")
            error_count += 1
            error_stocks.append(stock_code)
    
    # 统计结果
    print(f"\n=== 生成结果统计 ===")
    print(f"成功处理: {success_count}只股票")
    print(f"失败股票: {error_count}只股票")
    
    if error_stocks:
        print(f"失败股票列表: {error_stocks[:10]}")  # 只显示前10个
        if len(error_stocks) > 10:
            print(f"... 还有{len(error_stocks)-10}只股票")
    
    # 检查生成的周线文件
    weekly_dir = os.path.join(config.DATA_PATH, 'weekly')
    weekly_files = [f for f in os.listdir(weekly_dir) if f.endswith('_weekly.pkl')]
    print(f"[INFO] weekly目录现有{len(weekly_files)}个周线文件")
    
    print(f"完成时间: {datetime.now()}")
    
    return success_count > 0

def check_weekly_data_samples():
    """检查部分周线数据的质量"""
    print("\n=== 周线数据质量检查 ===")
    
    config = Config()
    weekly_dir = os.path.join(config.DATA_PATH, 'weekly')
    
    if not os.path.exists(weekly_dir):
        print("[ERROR] weekly目录不存在")
        return False
    
    weekly_files = [f for f in os.listdir(weekly_dir) if f.endswith('_weekly.pkl')]
    
    if not weekly_files:
        print("[WARNING] 没有周线数据文件")
        return False
    
    # 随机检查几个文件
    import random
    sample_files = random.sample(weekly_files, min(3, len(weekly_files)))
    
    for weekly_file in sample_files:
        stock_code = weekly_file.replace('_weekly.pkl', '')
        weekly_path = os.path.join(weekly_dir, weekly_file)
        
        try:
            weekly_data = pd.read_pickle(weekly_path)
            
            print(f"\n--- {stock_code} ---")
            print(f"周线数据: {len(weekly_data)}周")
            print(f"日期范围: {weekly_data.index.min().date()} 到 {weekly_data.index.max().date()}")
            print(f"最近一周数据:")
            latest = weekly_data.tail(1)
            for col in ['开盘', '最高', '最低', '收盘', '成交量']:
                if col in latest.columns:
                    value = latest[col].iloc[0]
                    print(f"  {col}: {value:.2f}" if col != '成交量' else f"  {col}: {int(value):,}")
                    
        except Exception as e:
            print(f"[ERROR] 检查{stock_code}时出错: {e}")
    
    return True

def main():
    """主函数"""
    print("周线数据批量生成工具")
    print("=" * 40)
    
    # 生成周线数据
    result = generate_all_weekly_data()
    
    if result:
        # 检查数据质量
        check_weekly_data_samples()
        print("\n[SUCCESS] 周线数据生成完成！")
        return True
    else:
        print("\n[FAILED] 周线数据生成失败")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)