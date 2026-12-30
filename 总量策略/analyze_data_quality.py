#!/usr/bin/env python
"""
分析指定日期的股票数据质量，检查是否存在NaN或异常值
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import argparse
import logging

# 添加当前目录到路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from utils.market_indicators import MarketIndicators
from utils.data_loader import DataLoader
from config.config import Config

def setup_logger():
    """配置日志"""
    log_dir = os.path.join(BASE_DIR, 'logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_file = os.path.join(log_dir, f'data_quality_{datetime.now().strftime("%Y%m%d")}.log')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def analyze_date_data_quality(date_str=None):
    """
    分析指定日期的数据质量
    
    参数:
    date_str: 日期字符串，格式为YYYY-MM-DD，如果为None则分析最新交易日
    """
    logger = setup_logger()
    
    try:
        logger.info(f"开始分析股票数据质量...")
        
        # 初始化工具类
        config = Config()
        data_loader = DataLoader(config)
        market_indicators = MarketIndicators(os.path.join(BASE_DIR, "data"))
        
        # 获取日期
        if date_str is None:
            target_date = data_loader.get_last_valid_trading_date()
            date_str = target_date.strftime("%Y-%m-%d") if target_date else None
            
        if not date_str:
            logger.error("无法获取有效日期")
            return False
            
        logger.info(f"分析日期: {date_str}")
        target_date = pd.to_datetime(date_str)
        
        # 获取前一天作为对比
        previous_date = target_date - timedelta(days=1)
        while previous_date.weekday() >= 5:  # 如果是周末，再往前推
            previous_date = previous_date - timedelta(days=1)
        previous_date_str = previous_date.strftime("%Y-%m-%d")
        logger.info(f"对比日期: {previous_date_str}")
        
        # 加载所有股票数据
        logger.info("加载股票数据...")
        processed_dir = os.path.join(BASE_DIR, "data", "processed")
        stock_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
        
        # 统计变量
        total_stocks = 0
        stocks_with_target_date = 0
        stocks_with_target_amount = 0
        stocks_with_nan_amount = 0
        stocks_with_zero_amount = 0
        stocks_with_prev_date = 0
        
        problematic_stocks = []
        
        # 分析每只股票
        for file in stock_files:
            stock_code = file.replace('_daily.pkl', '')
            file_path = os.path.join(processed_dir, file)
            
            try:
                df = pd.read_pickle(file_path)
                if df is None or df.empty:
                    continue
                    
                total_stocks += 1
                
                # 检查目标日期是否存在
                if target_date in df.index:
                    stocks_with_target_date += 1
                    
                    # 检查成交额
                    if '成交额' in df.columns:
                        amount = df.loc[target_date, '成交额']
                        if pd.isna(amount):
                            stocks_with_nan_amount += 1
                            problematic_stocks.append((stock_code, "NaN成交额"))
                        elif amount == 0:
                            stocks_with_zero_amount += 1
                        else:
                            stocks_with_target_amount += 1
                            
                # 检查前一天是否存在
                if previous_date in df.index:
                    stocks_with_prev_date += 1
                    
            except Exception as e:
                logger.warning(f"处理股票 {stock_code} 时出错: {e}")
                problematic_stocks.append((stock_code, f"处理错误: {e}"))
        
        # 输出统计结果
        logger.info("\n=== 数据质量统计 ===")
        logger.info(f"总股票数: {total_stocks}")
        logger.info(f"包含{date_str}数据的股票: {stocks_with_target_date} ({stocks_with_target_date/total_stocks*100:.2f}%)")
        logger.info(f"包含{date_str}有效成交额的股票: {stocks_with_target_amount} ({stocks_with_target_amount/total_stocks*100:.2f}%)")
        logger.info(f"包含{date_str}但成交额为NaN的股票: {stocks_with_nan_amount} ({stocks_with_nan_amount/total_stocks*100:.2f}%)")
        logger.info(f"包含{date_str}但成交额为0的股票: {stocks_with_zero_amount} ({stocks_with_zero_amount/total_stocks*100:.2f}%)")
        logger.info(f"包含{previous_date_str}数据的股票: {stocks_with_prev_date} ({stocks_with_prev_date/total_stocks*100:.2f}%)")
        
        # 输出前10个有问题的股票
        if problematic_stocks:
            logger.info("\n=== 问题股票示例（前10个） ===")
            for i, (code, issue) in enumerate(problematic_stocks[:10]):
                logger.info(f"{i+1}. {code}: {issue}")
            
            logger.info(f"共有 {len(problematic_stocks)} 只问题股票")
        
        # 分析总成交额和趋势流动性
        logger.info("\n=== 市场指标分析 ===")
        
        # 加载趋势流动性比例数据
        ratio_data = market_indicators.load_trend_liquidity_ratio()
        if ratio_data is not None and not ratio_data.empty:
            # 查找目标日期
            if target_date in ratio_data.index:
                ratio_value = ratio_data[target_date]
                logger.info(f"{date_str}的趋势流动性比例: {ratio_value:.2f}% ({'有效' if not pd.isna(ratio_value) else 'NaN!'})")
            else:
                logger.info(f"{date_str}在趋势流动性比例数据中不存在")
                
            # 查找前一天
            if previous_date in ratio_data.index:
                prev_ratio = ratio_data[previous_date]
                logger.info(f"{previous_date_str}的趋势流动性比例: {prev_ratio:.2f}% ({'有效' if not pd.isna(prev_ratio) else 'NaN!'})")
            else:
                logger.info(f"{previous_date_str}在趋势流动性比例数据中不存在")
        else:
            logger.info("未能加载趋势流动性比例数据")
        
        # 手动计算当天总成交额
        total_amount = 0
        total_trend_amount = 0
        stocks_analyzed = 0
        
        for file in stock_files[:100]:  # 只分析部分股票以加快速度
            stock_code = file.replace('_daily.pkl', '')
            file_path = os.path.join(processed_dir, file)
            
            try:
                df = pd.read_pickle(file_path)
                if df is None or df.empty or target_date not in df.index:
                    continue
                    
                stocks_analyzed += 1
                
                # 累加成交额
                if '成交额' in df.columns:
                    amount = df.loc[target_date, '成交额']
                    if not pd.isna(amount):
                        total_amount += amount
                        
                        # 检查是否为趋势股票
                        if 'BASICTREND' in df.columns and df.loc[target_date, 'BASICTREND'] == 1:
                            total_trend_amount += amount
            except:
                continue
        
        logger.info(f"分析了 {stocks_analyzed} 只股票的成交额")
        logger.info(f"{date_str}的总成交额(样本): {total_amount:.2f}")
        logger.info(f"{date_str}的趋势成交额(样本): {total_trend_amount:.2f}")
        if total_amount > 0:
            logger.info(f"{date_str}的趋势比例(样本): {total_trend_amount/total_amount*100:.2f}%")
        
        logger.info("数据质量分析完成")
        return True
        
    except Exception as e:
        import traceback
        logger.error(f"分析数据质量时出错: {e}")
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="分析指定日期股票数据质量")
    parser.add_argument("-d", "--date", help="要分析的日期，格式为YYYY-MM-DD")
    args = parser.parse_args()
    
    analyze_date_data_quality(args.date) 