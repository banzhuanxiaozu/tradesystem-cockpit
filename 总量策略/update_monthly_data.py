#!/usr/bin/env python
# coding: utf-8

"""
独立的月线数据更新模块 (v2.1 除权修复版)

流程：
1. 批量读取所有日线数据
2. 增量更新月线数据（按当月最后一个交易日作为标签）
3. 检测除权变更，对受影响股票强制全量重新生成
4. 生成统计报告
5. 支持多进程并行处理
6. 处理完成后清空除权重写列表
"""

import os
import sys
import pandas as pd
from datetime import datetime
from tqdm import tqdm
import logging
import time
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
from pathlib import Path

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
sys.path.append(BASE_DIR)

from config.config import Config
from utils.data_processor import DataProcessor

# metadata.json 路径
METADATA_PATH = os.path.join(PROJECT_ROOT, "data", "market_data", "metadata.json")


def load_adj_factor_rewritten():
    """读取因除权而需要全量重写的股票列表"""
    try:
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            rewritten = metadata.get("daily_summary", {}).get("adj_factor_rewritten", [])
            # 将 ts_code 格式 (如 000001.SZ) 转换为股票代码 (如 000001)
            return set(code.split('.')[0] for code in rewritten)
    except Exception as e:
        logging.warning(f"读取 metadata.json 失败: {e}")
    return set()


def clear_adj_factor_rewritten(logger):
    """清空除权重写列表（月线更新是最后一个使用此列表的脚本）"""
    try:
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            
            rewritten = metadata.get("daily_summary", {}).get("adj_factor_rewritten", [])
            if rewritten:
                metadata["daily_summary"]["adj_factor_rewritten"] = []
                with open(METADATA_PATH, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, ensure_ascii=False, indent=2)
                logger.info(f"已清空除权重写列表 (共 {len(rewritten)} 支股票)")
    except Exception as e:
        logger.warning(f"清空除权重写列表失败: {e}")


def setup_logger(verbose=False):
    """设置日志配置"""
    log_dir = os.path.join(BASE_DIR, 'logs')
    os.makedirs(log_dir, exist_ok=True)

    log_file = os.path.join(log_dir, f'monthly_update_{datetime.now().strftime("%Y%m%d")}.log')

    console_level = logging.DEBUG if verbose else logging.INFO

    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(logging.Formatter('%(message)s'))

    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    return logging.getLogger(__name__)


def process_single_stock(stock_code, daily_file_path, data_path, force_rewrite=False):
    """处理单只股票的月线转换（子进程中使用）
    
    Args:
        stock_code: 股票代码
        daily_file_path: 日线数据文件路径
        data_path: 数据根目录
        force_rewrite: 是否强制全量重写（用于除权后重新生成历史数据）
    """
    logging.getLogger().setLevel(logging.WARNING)
    data_processor = DataProcessor(data_path)

    try:
        daily_data = pd.read_pickle(daily_file_path)
        if daily_data is None or daily_data.empty:
            return stock_code, False, "日线数据为空", force_rewrite

        if force_rewrite:
            # 强制全量重写：直接从日线数据生成完整月线
            monthly_data = data_processor.convert_to_monthly(daily_data)
            msg_suffix = "(除权重写)"
        else:
            # 增量更新
            monthly_data = data_processor.update_monthly_incremental(stock_code, daily_data)
            msg_suffix = ""
        
        if monthly_data is None or monthly_data.empty:
            return stock_code, False, "月线转换失败", force_rewrite

        if data_processor.save_monthly_data(stock_code, monthly_data):
            return stock_code, True, f"成功,共{len(monthly_data)}月{msg_suffix}", force_rewrite
        else:
            return stock_code, False, "保存失败", force_rewrite
    except Exception as e:
        return stock_code, False, f"处理出错: {str(e)}", force_rewrite


def save_update_report(config, report_data):
    """保存更新报告"""
    try:
        reports_dir = os.path.join(config.DATA_PATH, 'reports')
        os.makedirs(reports_dir, exist_ok=True)

        report_file = os.path.join(
            reports_dir,
            f'monthly_update_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        )

        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logging.getLogger(__name__).warning(f"保存报告失败: {e}")


def update_monthly_data_batch(config, logger, max_workers=4, test_mode=False):
    """批量更新月线数据"""
    logger.info("=== 开始批量更新月线数据 ===")
    start_time = time.time()

    processed_dir = os.path.join(config.DATA_PATH, 'processed')
    monthly_dir = os.path.join(config.DATA_PATH, 'monthly')
    os.makedirs(monthly_dir, exist_ok=True)

    if not os.path.exists(processed_dir):
        logger.error("processed目录不存在,请先运行日线数据更新")
        return False

    daily_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
    if not daily_files:
        logger.error("没有找到日线数据文件")
        return False

    if test_mode:
        daily_files = daily_files[:10]
        logger.info(f"测试模式: 只处理前{len(daily_files)}只股票")

    # 读取因除权需要全量重写的股票列表
    adj_rewritten_stocks = load_adj_factor_rewritten()
    if adj_rewritten_stocks:
        logger.info(f"检测到 {len(adj_rewritten_stocks)} 只股票因除权需要全量重写月线数据")

    logger.info(f"发现 {len(daily_files)} 个日线数据文件,开始检查更新...")

    tasks_to_process = []
    skipped_count = 0
    rewrite_count = 0
    
    for daily_file in tqdm(daily_files, desc="检查文件状态"):
        stock_code = daily_file.replace('_daily.pkl', '')
        daily_file_path = os.path.join(processed_dir, daily_file)
        monthly_file_path = os.path.join(monthly_dir, f"{stock_code}_monthly.pkl")

        # 检查是否需要因除权强制重写
        force_rewrite = stock_code in adj_rewritten_stocks
        
        if force_rewrite:
            # 除权股票：删除现有月线文件，强制全量重写
            if os.path.exists(monthly_file_path):
                os.remove(monthly_file_path)
                logger.info(f"股票 {stock_code} 因除权删除旧月线文件，将全量重写")
            rewrite_count += 1
            tasks_to_process.append((stock_code, daily_file_path, config.DATA_PATH, True))
        elif os.path.exists(monthly_file_path):
            daily_mtime = os.path.getmtime(daily_file_path)
            monthly_mtime = os.path.getmtime(monthly_file_path)
            if monthly_mtime >= daily_mtime:
                skipped_count += 1
                continue
            tasks_to_process.append((stock_code, daily_file_path, config.DATA_PATH, False))
        else:
            tasks_to_process.append((stock_code, daily_file_path, config.DATA_PATH, False))

    logger.info(f"检查完成: {skipped_count} 个文件已是最新, {len(tasks_to_process)} 个文件需要更新 (其中 {rewrite_count} 个因除权全量重写).")

    if not tasks_to_process:
        logger.info("所有月线数据都已是最新,无需更新.")
        duration = time.time() - start_time
        logger.info(f"总耗时: {duration:.2f}秒")
        return True

    success_count = 0
    error_count = 0
    error_stocks = []
    adj_rewrite_success = 0  # 除权重写成功计数

    executor_type = "多进程" if max_workers > 1 else "单线程"
    logger.info(f"使用 {max_workers} 个worker ({executor_type}) 并行处理")

    pbar_desc = f"转换月线 (成:{success_count},败:{error_count})"

    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_stock = {executor.submit(process_single_stock, *task): task[0] for task in tasks_to_process}

            with tqdm(total=len(tasks_to_process), desc=pbar_desc) as pbar:
                for future in as_completed(future_to_stock):
                    stock_code, success, message, was_rewrite = future.result()
                    if success:
                        success_count += 1
                        if was_rewrite:
                            adj_rewrite_success += 1
                    else:
                        error_count += 1
                        error_stocks.append((stock_code, message))
                        logger.warning(f"股票 {stock_code} 处理失败: {message}")
                    pbar.set_description(f"转换月线 (成:{success_count},败:{error_count})")
                    pbar.update(1)
    else:
        with tqdm(tasks_to_process, desc=pbar_desc) as pbar:
            for task in pbar:
                stock_code, success, message, was_rewrite = process_single_stock(*task)
                if success:
                    success_count += 1
                    if was_rewrite:
                        adj_rewrite_success += 1
                else:
                    error_count += 1
                    error_stocks.append((stock_code, message))
                    logger.warning(f"股票 {stock_code} 处理失败: {message}")
                pbar.set_description(f"转换月线 (成:{success_count},败:{error_count})")

    duration = time.time() - start_time

    logger.info("\n=== 月线数据更新完成 ===")
    logger.info("总处理时间: %.2f秒" % duration)
    logger.info("总文件数: %d" % len(daily_files))
    logger.info("跳过文件: %d (已是最新)" % skipped_count)
    logger.info("成功处理: %d 只股票" % success_count)
    if adj_rewrite_success > 0:
        logger.info("除权重写: %d 只股票 (已全量重新生成)" % adj_rewrite_success)
    logger.info("失败股票: %d 只股票" % error_count)

    if error_stocks:
        logger.info("\n失败股票详情:")
        for stock_code, error_msg in error_stocks[:10]:
            logger.info(f"  {stock_code}: {error_msg}")
        if len(error_stocks) > 10:
            logger.info(f"  ... 还有 {len(error_stocks)-10} 只股票")

    final_monthly_files = [f for f in os.listdir(monthly_dir) if f.endswith('_monthly.pkl')]
    logger.info(f"\n月线目录现有 {len(final_monthly_files)} 个文件")

    save_update_report(config, {
        'update_time': datetime.now().isoformat(),
        'total_daily_files': len(daily_files),
        'tasks_processed': len(tasks_to_process),
        'skipped_count': skipped_count,
        'success_count': success_count,
        'adj_rewrite_count': adj_rewrite_success,
        'error_count': error_count,
        'duration_seconds': duration,
        'error_stocks': error_stocks,
    })

    # 月线是最后一个使用除权重写列表的脚本，处理完成后清空列表
    clear_adj_factor_rewritten(logger)

    return error_count == 0


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='月线数据更新工具')
    parser.add_argument('--verbose', '-v', action='store_true', help='详细输出')
    parser.add_argument('--test', action='store_true', help='测试模式 (只处理少数股票)')
    parser.add_argument('--workers', '-w', type=int, default=os.cpu_count(), help=f'并行进程数 (默认: {os.cpu_count()})')

    args = parser.parse_args()

    logger = setup_logger(args.verbose)

    try:
        logger.info("月线数据更新工具启动")
        logger.info(f"开始时间: {datetime.now()}")

        config = Config()
        logger.info(f"数据路径: {config.DATA_PATH}")

        success = update_monthly_data_batch(
            config=config,
            logger=logger,
            max_workers=args.workers,
            test_mode=args.test
        )

        if success:
            logger.info("月线数据更新成功完成")
            return 0
        else:
            logger.error("月线数据更新包含失败项")
            return 1
    except KeyboardInterrupt:
        logger.info("用户中断程序")
        return 1
    except Exception as e:
        logger.error(f"程序执行出错: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
