#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
行业内持有时间排名更新脚本
计算个股的策略持有时间在行业内的排序，并保存到股票数据中
"""

import os
import sys
import pandas as pd
from datetime import datetime
import logging
from tqdm import tqdm
import argparse
import traceback

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from strategy_signals import calculate_industry_holding_time_rank, add_industry_holding_time_rank_to_data
from analyze_market_structure import get_industry_data

def setup_logger():
    """配置日志"""
    log_dir = os.path.join(BASE_DIR, 'logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_file = os.path.join(log_dir, f'update_industry_holding_rank_{datetime.now().strftime("%Y%m%d")}.log')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def update_industry_holding_rank(target_date=None, force_update=False):
    """
    更新行业内持有时间排名
    
    Args:
        target_date: 目标日期(YYYY-MM-DD格式)，如果为None则更新所有日期
        force_update: 是否强制更新，如果为True则重新计算所有排名
    
    Returns:
        bool: 更新是否成功
    """
    logger = setup_logger()
    
    try:
        logger.info("开始更新行业内持有时间排名...")
        if target_date:
            logger.info(f"目标日期: {target_date}")
        if force_update:
            logger.info("强制更新模式：将重新计算所有排名")
        
        # 获取数据目录
        data_dir = os.path.join(BASE_DIR, "data")
        processed_dir = os.path.join(data_dir, "processed")
        
        if not os.path.exists(processed_dir):
            logger.error(f"处理数据目录不存在: {processed_dir}")
            return False
        
        # 获取行业分类数据
        logger.info("正在加载行业分类数据...")
        industry_data_df = get_industry_data()
        if industry_data_df is None:
            logger.error("无法获取行业分类数据")
            return False
        
        logger.info(f"成功加载行业分类数据，包含 {len(industry_data_df)} 只股票")
        
        # 加载所有股票数据
        logger.info("正在加载股票数据...")
        stock_data_dict = {}
        stock_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
        
        loaded_count = 0
        error_count = 0
        
        for file in tqdm(stock_files, desc="加载股票数据"):
            stock_code = file.replace('_daily.pkl', '')
            file_path = os.path.join(processed_dir, file)
            try:
                df = pd.read_pickle(file_path)
                if df is not None and not df.empty:
                    # 检查是否已有排名列，如果有且不是强制更新，则跳过已有排名的数据
                    if not force_update and '行业持有时间排名' in df.columns:
                        # 检查是否有非零排名数据
                        has_existing_rank = (df['行业持有时间排名'] > 0).any()
                        if has_existing_rank and not target_date:
                            # 如果已有排名数据且不是指定日期更新，则跳过
                            continue
                    
                    stock_data_dict[stock_code] = df
                    loaded_count += 1
            except Exception as e:
                logger.warning(f"加载股票 {stock_code} 数据失败: {e}")
                error_count += 1
        
        logger.info(f"成功加载 {loaded_count} 只股票的数据")
        if error_count > 0:
            logger.warning(f"加载失败 {error_count} 只股票")
        
        if not stock_data_dict:
            logger.error("没有加载到任何股票数据")
            return False
        
        # 分析数据规模和范围
        logger.info("分析数据规模...")
        all_dates = set()
        stocks_with_holding_time = 0
        total_holding_records = 0
        
        for stock_code, df in stock_data_dict.items():
            if df is not None and not df.empty:
                all_dates.update(df.index)
                if '策略持有时间' in df.columns:
                    holding_time_records = (df['策略持有时间'] > 0).sum()
                    if holding_time_records > 0:
                        stocks_with_holding_time += 1
                        total_holding_records += holding_time_records
        
        if target_date:
            date_info = f"目标日期: {target_date}"
        else:
            all_dates = sorted(list(all_dates))
            date_info = f"日期范围: {all_dates[0].strftime('%Y-%m-%d')} 至 {all_dates[-1].strftime('%Y-%m-%d')} (共{len(all_dates)}个交易日)"
        
        logger.info(f"数据规模统计:")
        logger.info(f"  {date_info}")
        logger.info(f"  有策略持有时间数据的股票: {stocks_with_holding_time}/{len(stock_data_dict)} 只")
        logger.info(f"  总持有时间记录数: {total_holding_records} 条")
        
        # 计算行业内持有时间排名
        logger.info("正在计算行业内持有时间排名...")
        rank_results = calculate_industry_holding_time_rank(
            stock_data_dict, 
            industry_data_df, 
            target_date=target_date
        )
        
        if not rank_results:
            logger.warning("没有计算出任何排名数据")
            return False
        
        # 统计排名结果
        total_rankings = sum(len(dates) for dates in rank_results.values())
        logger.info(f"计算出 {len(rank_results)} 只股票的排名数据，总计 {total_rankings} 条排名记录")
        
        # 统计有排名数据的行业数量
        industry_with_ranks = set()
        for stock_code in rank_results.keys():
            industry = None
            for _, row in industry_data_df.iterrows():
                if str(row['代码']).strip() == stock_code:
                    industry = str(row['行业']).strip()
                    break
            if industry:
                industry_with_ranks.add(industry)
        
        logger.info(f"涉及 {len(industry_with_ranks)} 个行业有持有时间排名数据")
        
        # 将排名添加到股票数据中并保存
        logger.info("正在保存更新后的股票数据...")
        saved_count = 0
        updated_count = 0
        
        for stock_code, df in tqdm(stock_data_dict.items(), desc="保存股票数据"):
            # 初始化排名列
            if '行业持有时间排名' not in df.columns:
                df['行业持有时间排名'] = 0
            
            # 更新排名数据
            has_update = False
            if stock_code in rank_results:
                for date, rank in rank_results[stock_code].items():
                    if date in df.index:
                        df.loc[date, '行业持有时间排名'] = rank
                        has_update = True
                
                if has_update:
                    updated_count += 1
            
            # 保存文件
            file_path = os.path.join(processed_dir, f"{stock_code}_daily.pkl")
            try:
                df.to_pickle(file_path)
                saved_count += 1
            except Exception as e:
                logger.error(f"保存股票 {stock_code} 数据失败: {e}")
        
        logger.info(f"成功保存 {saved_count} 只股票的数据")
        logger.info(f"其中 {updated_count} 只股票有排名更新")
        
        # 显示一些统计信息
        logger.info("正在生成统计报告...")
        show_ranking_statistics(rank_results, industry_data_df, logger)
        
        logger.info("行业内持有时间排名更新完成！")
        return True
        
    except Exception as e:
        logger.error(f"更新行业内持有时间排名时发生错误: {e}")
        logger.error(traceback.format_exc())
        return False

def show_ranking_statistics(rank_results, industry_data_df, logger):
    """显示排名统计信息"""
    try:
        # 创建股票到行业的映射
        stock_industry_map = {}
        for _, row in industry_data_df.iterrows():
            stock_code = str(row['代码']).strip()
            industry = str(row['行业']).strip()
            stock_industry_map[stock_code] = industry
        
        # 统计各行业的排名分布
        industry_rank_stats = {}
        
        for stock_code, date_ranks in rank_results.items():
            industry = stock_industry_map.get(stock_code, '未知')
            if industry not in industry_rank_stats:
                industry_rank_stats[industry] = []
            
            # 收集该股票的所有排名
            industry_rank_stats[industry].extend(date_ranks.values())
        
        # 显示统计结果
        logger.info("\n=== 行业排名统计 ===")
        for industry, ranks in industry_rank_stats.items():
            if ranks:
                avg_rank = sum(ranks) / len(ranks)
                max_rank = max(ranks)
                min_rank = min(ranks)
                stock_count = len(set([k for k, v in rank_results.items() 
                                     if stock_industry_map.get(k) == industry]))
                
                logger.info(f"{industry}: {stock_count}只股票, 平均排名{avg_rank:.1f}, "
                           f"最高排名{min_rank}, 最低排名{max_rank}")
        
        # 找出一些排名第一的例子
        logger.info("\n=== 排名第一的股票示例 ===")
        first_rank_examples = []
        for stock_code, date_ranks in rank_results.items():
            for date, rank in date_ranks.items():
                if rank == 1:
                    industry = stock_industry_map.get(stock_code, '未知')
                    first_rank_examples.append((stock_code, industry, date.strftime('%Y-%m-%d')))
                    if len(first_rank_examples) >= 10:  # 只显示前10个例子
                        break
            if len(first_rank_examples) >= 10:
                break
        
        for stock_code, industry, date in first_rank_examples:
            logger.info(f"{date}: {stock_code} 在 {industry} 行业排名第1")
                
    except Exception as e:
        logger.warning(f"生成统计报告时出错: {e}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="更新行业内持有时间排名")
    parser.add_argument(
        '-d', '--date',
        type=str,
        help="目标日期 (YYYY-MM-DD格式)，如不指定则更新所有日期"
    )
    parser.add_argument(
        '-f', '--force',
        action='store_true',
        help="强制更新，重新计算所有排名"
    )
    
    args = parser.parse_args()
    
    try:
        success = update_industry_holding_rank(
            target_date=args.date,
            force_update=args.force
        )
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n程序被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"程序启动或参数解析时发生错误: {e}")
        print(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main() 