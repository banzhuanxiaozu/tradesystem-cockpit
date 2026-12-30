#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
技术评分更新脚本
负责计算和更新所有股票的技术评分
"""

import os
import sys
import pandas as pd
import numpy as np
from tqdm import tqdm
import logging
from datetime import datetime
import pickle

# 添加当前目录到sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# 导入配置类
from config.config import Config

# 导入技术指标计算模块
from utils.technical_indicators import TechnicalIndicators

def setup_logger():
    """配置日志"""
    log_dir = os.path.join(current_dir, 'logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    log_file = os.path.join(log_dir, f'technical_score_{datetime.now().strftime("%Y%m%d")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def load_stock_data(file_path, logger):
    """
    加载股票数据文件
    
    Args:
        file_path: 文件路径
        logger: 日志记录器
        
    Returns:
        DataFrame or None: 加载的数据
    """
    try:
        # 使用更快的读取方式
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
        except:
            data = pd.read_pickle(file_path)
            
        if data is None or data.empty:
            return None
            
        # 确保索引是DatetimeIndex
        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index)
            
        return data
        
    except Exception as e:
        logger.warning(f"加载数据失败 {file_path}: {e}")
        return None

def save_stock_data(data, file_path, logger):
    """
    保存股票数据文件
    
    Args:
        data: DataFrame数据
        file_path: 文件路径
        logger: 日志记录器
        
    Returns:
        bool: 是否保存成功
    """
    try:
        # 使用更快的保存方式
        try:
            with open(file_path, 'wb') as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        except:
            data.to_pickle(file_path)
            
        return True
        
    except Exception as e:
        logger.error(f"保存数据失败 {file_path}: {e}")
        return False

def update_single_stock_technical_score(args):
    """
    更新单个股票的技术评分
    
    Args:
        args: (daily_file, weekly_file, processed_dir, weekly_dir, logger_config)
        
    Returns:
        str: 处理结果消息
    """
    daily_file, weekly_file, processed_dir, weekly_dir, stock_code = args
    
    try:
        # 重新创建logger（多进程环境）
        logger = logging.getLogger(f'technical_score_{stock_code}')
        
        # 加载日线数据
        daily_path = os.path.join(processed_dir, daily_file)
        daily_data = load_stock_data(daily_path, logger)
        
        if daily_data is None:
            return f"跳过: {stock_code} - 日线数据为空"
        
        # 加载周线数据（可选）
        weekly_data = None
        if weekly_file and weekly_dir:
            weekly_path = os.path.join(weekly_dir, weekly_file)
            if os.path.exists(weekly_path):
                weekly_data = load_stock_data(weekly_path, logger)
        
        # 计算技术评分
        updated_data = TechnicalIndicators.calculate_technical_score(daily_data, weekly_data)
        
        # 保存更新后的数据
        success = save_stock_data(updated_data, daily_path, logger)
        
        if success:
            # 统计有多少条记录有技术评分
            score_count = updated_data['TECHNICAL_SCORE'].dropna().shape[0]
            return f"成功: {stock_code} ({score_count}条记录)"
        else:
            return f"失败: {stock_code} - 保存失败"
            
    except Exception as e:
        return f"失败: {stock_code} - {str(e)}"

def update_technical_scores_batch(processed_dir, weekly_dir, logger, max_workers=None):
    """
    批量更新技术评分
    
    Args:
        processed_dir: 日线数据目录
        weekly_dir: 周线数据目录
        logger: 日志记录器
        max_workers: 最大工作进程数
    """
    try:
        # 获取所有日线股票文件
        daily_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
        logger.info(f"找到 {len(daily_files)} 个日线数据文件")
        
        if not daily_files:
            logger.warning("没有找到日线数据文件")
            return
        
        # 检查周线数据目录
        weekly_files_dict = {}
        if weekly_dir and os.path.exists(weekly_dir):
            weekly_files = [f for f in os.listdir(weekly_dir) if f.endswith('_weekly.pkl')]
            logger.info(f"找到 {len(weekly_files)} 个周线数据文件")
            
            # 创建周线文件映射
            for weekly_file in weekly_files:
                stock_code = weekly_file.replace('_weekly.pkl', '')
                weekly_files_dict[stock_code] = weekly_file
        else:
            logger.info("未找到周线数据目录，只使用日线数据计算技术评分")
        
        # 准备任务参数
        tasks = []
        for daily_file in daily_files:
            stock_code = daily_file.replace('_daily.pkl', '')
            weekly_file = weekly_files_dict.get(stock_code, None)
            
            tasks.append((daily_file, weekly_file, processed_dir, weekly_dir, stock_code))
        
        logger.info(f"开始批量更新技术评分...")
        
        # 使用多进程处理
        if max_workers is None:
            import multiprocessing
            max_workers = min(multiprocessing.cpu_count(), 8)  # 限制最大进程数
        
        from concurrent.futures import ProcessPoolExecutor
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(tqdm(
                executor.map(update_single_stock_technical_score, tasks),
                total=len(tasks),
                desc="更新技术评分"
            ))
        
        # 统计结果
        success_count = sum(1 for r in results if r.startswith("成功"))
        failed_count = sum(1 for r in results if r.startswith("失败"))
        skip_count = sum(1 for r in results if r.startswith("跳过"))
        
        # 计算实际更新的记录数
        total_records_updated = 0
        for result in results:
            if result.startswith("成功") and "(" in result:
                try:
                    count_str = result.split("(")[1].split("条记录")[0]
                    total_records_updated += int(count_str)
                except:
                    continue
        
        logger.info(f"技术评分更新完成:")
        logger.info(f"  成功: {success_count} 个文件")
        logger.info(f"  失败: {failed_count} 个文件")
        logger.info(f"  跳过: {skip_count} 个文件")
        logger.info(f"  更新记录总数: {total_records_updated:,} 条")
        
        # 显示失败的文件
        if failed_count > 0:
            failed_results = [r for r in results if r.startswith("失败")]
            logger.warning(f"失败的文件:")
            for failed in failed_results[:10]:  # 只显示前10个失败
                logger.warning(f"  {failed}")
            if len(failed_results) > 10:
                logger.warning(f"  ... 还有 {len(failed_results) - 10} 个失败文件")
        
    except Exception as e:
        logger.error(f"批量更新技术评分时出错: {e}")
        import traceback
        logger.error(traceback.format_exc())

def main():
    """主函数"""
    logger = setup_logger()
    
    try:
        logger.info("开始技术评分更新流程")
        
        # 创建配置实例
        config = Config()
        processed_dir = os.path.join(config.DATA_PATH, 'processed')
        weekly_dir = os.path.join(config.DATA_PATH, 'weekly')
        
        logger.info(f"日线数据目录: {processed_dir}")
        logger.info(f"周线数据目录: {weekly_dir}")
        
        # 检查目录是否存在
        if not os.path.exists(processed_dir):
            logger.error(f"日线数据目录不存在: {processed_dir}")
            return False
        
        # 批量更新技术评分
        update_technical_scores_batch(processed_dir, weekly_dir, logger)
        
        logger.info("技术评分更新流程完成")
        return True
        
    except Exception as e:
        logger.error(f"技术评分更新流程出错: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    try:
        success = main()
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n程序被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"程序发生错误: {e}")
        sys.exit(1)