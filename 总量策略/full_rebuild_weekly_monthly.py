#!/usr/bin/env python
# coding: utf-8

"""
全量重建周线和月线数据脚本

功能：
1. 删除所有现有的周线数据文件
2. 删除所有现有的月线数据文件
3. 重新从日线数据生成所有周线数据
4. 重新从日线数据生成所有月线数据
5. 重新计算周线技术指标
6. 重新计算月线技术指标
"""

import os
import sys
import shutil
import subprocess
import time
import logging
from datetime import datetime

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from config.config import Config


def setup_logger():
    """配置日志"""
    log_dir = os.path.join(BASE_DIR, 'logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    log_file = os.path.join(log_dir, f'full_rebuild_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def clear_directory(dir_path, logger, file_pattern='*.pkl'):
    """清空目录中的指定文件"""
    if not os.path.exists(dir_path):
        logger.warning(f"目录不存在: {dir_path}")
        return 0
    
    import glob
    files = glob.glob(os.path.join(dir_path, file_pattern))
    count = len(files)
    
    if count > 0:
        logger.info(f"正在删除 {dir_path} 中的 {count} 个文件...")
        for f in files:
            try:
                os.remove(f)
            except Exception as e:
                logger.warning(f"删除文件失败 {f}: {e}")
        logger.info(f"删除完成")
    else:
        logger.info(f"目录 {dir_path} 中没有需要删除的文件")
    
    return count


def run_script(script_name, logger):
    """运行指定的脚本"""
    logger.info(f"开始运行 {script_name}...")
    start_time = time.time()
    
    script_path = os.path.join(BASE_DIR, script_name)
    
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            check=True,
            cwd=BASE_DIR
        )
        
        end_time = time.time()
        logger.info(f"{script_name} 运行完成，耗时: {end_time - start_time:.2f}秒")
        return True
    
    except subprocess.CalledProcessError as e:
        end_time = time.time()
        logger.error(f"{script_name} 运行失败，退出码: {e.returncode}，耗时: {end_time - start_time:.2f}秒")
        return False
    
    except Exception as e:
        end_time = time.time()
        logger.error(f"{script_name} 运行出错: {e}，耗时: {end_time - start_time:.2f}秒")
        return False


def main():
    """主函数"""
    logger = setup_logger()
    
    logger.info("=" * 60)
    logger.info("开始全量重建周线和月线数据")
    logger.info("=" * 60)
    
    total_start_time = time.time()
    
    try:
        config = Config()
        weekly_dir = os.path.join(config.DATA_PATH, 'weekly')
        monthly_dir = os.path.join(config.DATA_PATH, 'monthly')
        
        # 步骤1: 清空周线数据
        logger.info("\n=== 步骤 1/6: 清空周线数据 ===")
        weekly_count = clear_directory(weekly_dir, logger)
        
        # 步骤2: 清空月线数据
        logger.info("\n=== 步骤 2/6: 清空月线数据 ===")
        monthly_count = clear_directory(monthly_dir, logger)
        
        # 步骤3: 重新生成周线数据
        logger.info("\n=== 步骤 3/6: 重新生成周线数据 ===")
        if not run_script('update_weekly_data.py', logger):
            logger.error("周线数据生成失败，中止流程")
            return 1
        
        # 步骤4: 重新计算周线指标
        logger.info("\n=== 步骤 4/6: 重新计算周线指标 ===")
        if not run_script('update_weekly_indicators.py', logger):
            logger.error("周线指标计算失败，中止流程")
            return 1
        
        # 步骤5: 重新生成月线数据
        logger.info("\n=== 步骤 5/6: 重新生成月线数据 ===")
        if not run_script('update_monthly_data.py', logger):
            logger.error("月线数据生成失败，中止流程")
            return 1
        
        # 步骤6: 重新计算月线指标
        logger.info("\n=== 步骤 6/6: 重新计算月线指标 ===")
        if not run_script('update_monthly_indicators.py', logger):
            logger.error("月线指标计算失败，中止流程")
            return 1
        
        total_end_time = time.time()
        total_time = total_end_time - total_start_time
        hours, remainder = divmod(total_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        
        logger.info("\n" + "=" * 60)
        logger.info("全量重建完成！")
        logger.info(f"删除周线文件: {weekly_count} 个")
        logger.info(f"删除月线文件: {monthly_count} 个")
        logger.info(f"总耗时: {int(hours)}小时{int(minutes)}分钟{seconds:.2f}秒")
        logger.info("=" * 60)
        
        return 0
        
    except Exception as e:
        logger.error(f"执行过程中出错: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())

