import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm
import datetime
import logging
from datetime import datetime
import pickle
import multiprocessing
import psutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# 兼容 numpy 2.x pickle 在 numpy 1.x 环境下的加载
from utils.numpy_pickle_compat import install_numpy_pickle_compat

install_numpy_pickle_compat()

# 添加当前目录到sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from config.config import Config
from utils.market_ranking import calculate_monthly_amount_ranking
from utils.technical_indicators import TechnicalIndicators

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH_ENV = os.environ.get('DATA_PATH')


def get_config():
    """获取配置实例，优先使用环境变量中的数据路径"""
    config = Config()
    if DATA_PATH_ENV:
        config.DATA_PATH = DATA_PATH_ENV
    return config


def setup_logger():
    """配置日志"""
    log_dir = os.path.join(BASE_DIR, 'logs')
    os.makedirs(log_dir, exist_ok=True)

    log_file = os.path.join(log_dir, f'update_monthly_indicators_{datetime.now().strftime("%Y%m%d")}.log')

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    if logger.hasHandlers():
        logger.handlers.clear()

    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter('%(message)s'))

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def calculate_future_max_gains_cpu(close_prices):
    """使用numpy向量化操作计算未来最大涨幅（保持与周线一致，窗口60周期）"""
    length = len(close_prices)
    future_max_gains = np.zeros(length)

    max_prices = np.zeros(length)
    shifted = np.zeros(length)

    for i in range(1, 61):
        np.copyto(shifted, close_prices)
        shifted = np.roll(shifted, -i)
        shifted[-i:] = -np.inf
        np.maximum(max_prices, shifted, out=max_prices)

    np.divide(max_prices - close_prices, close_prices, out=future_max_gains, where=close_prices > 0)
    future_max_gains *= 100
    future_max_gains[-1] = 0

    return future_max_gains


def process_stock(args):
    """处理单个股票的月线指标计算"""
    file_path, monthly_dir = args
    try:
        stock_code = os.path.basename(file_path).replace('_monthly.pkl', '')

        try:
            data = pd.read_pickle(file_path)
        except Exception as e:
            return (False, stock_code, f"读取文件失败: {str(e)}")

        if data is not None and not data.empty:
            required_base_cols = ['开盘', '最高', '最低', '收盘', '成交量', '成交额']
            if not all(col in data.columns for col in required_base_cols):
                return (False, stock_code, "缺少必要的数据列")

            try:
                close_prices = data['收盘'].values
                data.loc[:, 'FUTURE_MAX_GAIN'] = calculate_future_max_gains_cpu(close_prices)

                data.loc[:, 'AMOUNT_CHANGE'] = data['成交额'].pct_change(periods=1, fill_method=None) * 100
                data.loc[:, 'AMOUNT_CHANGE_MA5'] = data['AMOUNT_CHANGE'].rolling(window=5).mean()

                if 'AMOUNT_RANK' not in data.columns:
                    data.loc[:, 'AMOUNT_RANK'] = 0

                ti = TechnicalIndicators()
                data = ti.calculate_all(data)

                required_columns = ['ADX', 'DMP', 'DMN', 'TR']
                for col in required_columns:
                    if col not in data.columns:
                        data[col] = 0

                data.to_pickle(file_path)

                return (True, stock_code, None)
            except Exception as e:
                return (False, stock_code, f"计算指标时出错: {str(e)}")

        return (False, stock_code, "数据为空")
    except Exception as e:
        return (False, None, str(e))


def update_monthly_indicators(initial_max_workers=None):
    """更新所有股票的月线技术指标"""
    logger = setup_logger()

    try:
        config = get_config()
        monthly_dir = os.path.join(config.DATA_PATH, 'monthly')

        if not os.path.exists(monthly_dir):
            logger.error(f"月线数据目录不存在: {monthly_dir}")
            logger.error("请先运行 update_monthly_data.py 生成月线数据")
            return False

        stock_files = [f for f in os.listdir(monthly_dir) if f.endswith('_monthly.pkl')]
        total_stocks = len(stock_files)
        if total_stocks == 0:
            logger.info("没有找到月线股票数据文件，无需处理。")
            return True
        logger.info(f"找到 {total_stocks} 个月线股票数据文件")

        cpu_count = multiprocessing.cpu_count()
        total_memory_gb = psutil.virtual_memory().total / (1024**3)
        current_max_workers = initial_max_workers if initial_max_workers else max(1, min(cpu_count - 1, 16))

        logger.info(f"系统资源: CPU核心={cpu_count}, 总内存={total_memory_gb:.1f}GB")
        logger.info(f"设定: 工作进程数={current_max_workers}, 一次性处理所有月线股票")

        success_count = 0
        error_count = 0
        error_stocks = []

        batch_paths = [(os.path.join(monthly_dir, f), monthly_dir) for f in stock_files]

        start_time = time.time()
        logger.info(f"--- 开始处理全部 {total_stocks} 只月线股票 ---")

        with ProcessPoolExecutor(
            max_workers=current_max_workers,
            mp_context=multiprocessing.get_context('spawn'),
        ) as executor:
            futures = [executor.submit(process_stock, args) for args in batch_paths]

            with tqdm(total=len(batch_paths), desc="月线指标计算进度") as pbar:
                for future in as_completed(futures):
                    try:
                        success, stock_code, error = future.result(timeout=180)
                        if success:
                            success_count += 1
                        else:
                            error_count += 1
                            if stock_code:
                                error_stocks.append(f"{stock_code}({error})")
                            else:
                                error_stocks.append(f"未知股票({error})")
                    except Exception as exc:
                        error_count += 1
                        error_stocks.append(f"未知股票(Timeout/Error: {exc})")
                    finally:
                        pbar.update(1)

        # 计算月线成交额排名
        logger.info("开始计算月线成交额排名...")
        force_update_days = int(os.getenv('FORCE_UPDATE_DAYS', '1'))
        calculate_monthly_amount_ranking(monthly_dir, logger, force_update_days=force_update_days)

        total_duration = time.time() - start_time
        logger.info(f"--- 月线指标处理完成，耗时: {total_duration:.2f}秒 ({total_duration/60:.2f}分钟) ---")
        logger.info("月线指标更新统计:")
        logger.info(f"成功更新: {success_count} 只股票")
        logger.info(f"更新失败: {error_count} 只股票")
        if error_stocks:
            logger.info("失败股票代码 (最多显示10个):")
            logger.info(', '.join(error_stocks[:10]) + ('...' if len(error_stocks) > 10 else ''))

        return True

    except Exception as e:
        logger.error(f"更新月线技术指标主流程出错: {e}", exc_info=True)
        return False


def main():
    import argparse
    parser = argparse.ArgumentParser(description='更新股票月线技术指标')
    parser.add_argument('--workers', type=int, default=None, help='工作进程数')
    args = parser.parse_args()

    try:
        success = update_monthly_indicators(initial_max_workers=args.workers)
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n程序被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"程序发生错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
