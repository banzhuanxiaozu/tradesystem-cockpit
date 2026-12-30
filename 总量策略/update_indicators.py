import os
import sys
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
import datetime
import logging
from datetime import datetime
import mmap
import pickle
import multiprocessing
import concurrent.futures

# 兼容 numpy 2.x pickle 在 numpy 1.x 环境下的加载
from utils.numpy_pickle_compat import install_numpy_pickle_compat

install_numpy_pickle_compat()

# 全局变量设置
HAS_CUPY = False
USE_GPU_IN_SUBPROCESS = False

# 添加当前目录到sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# 导入配置类
from config.config import Config

# 导入市场排名计算模块
from utils.market_ranking import calculate_amount_ranking, calculate_rps_ranking

# 获取当前脚本所在目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 检查是否有环境变量的DATA_PATH
DATA_PATH = os.environ.get('DATA_PATH')

# 更新配置类实现
def get_config():
    """获取配置实例，优先使用环境变量中的数据路径"""
    config = Config()
    if DATA_PATH:
        config.DATA_PATH = DATA_PATH
    return config

def setup_cuda_env():
    """设置CUDA环境，仅在主进程中调用"""
    global HAS_CUPY
    
    try:
        # 检查CUDA是否已经在系统环境变量中
        if 'CUDA_PATH' not in os.environ:
            # 优先检查CUDA 11.x (适合GTX 1060Ti)
            cuda_paths = [
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.7',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.6',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.5',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.4',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.3',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.1',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.0',
                # 也检查10.x版本
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.2',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.1',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.0',
                # 最后尝试12.x版本
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.7',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0',
            ]
            
            cuda_path = None
            for path in cuda_paths:
                if os.path.exists(path):
                    cuda_path = path
                    break
            
            if cuda_path:
                # 静默设置CUDA环境
                os.environ['CUDA_PATH'] = cuda_path
                os.environ['CUDA_HOME'] = cuda_path
                os.environ['PATH'] = cuda_path + r'\bin;' + os.environ['PATH']
                if os.path.exists(os.path.join(cuda_path, 'extras', 'CUPTI', 'lib64')):
                    os.environ['LD_LIBRARY_PATH'] = os.path.join(cuda_path, 'extras', 'CUPTI', 'lib64')
            else:
                return False
    except Exception as e:
        return False
    
    # 尝试导入和测试cupy
    try:
        import cupy as cp
        # 测试GPU内存分配
        try:
            test_array = cp.zeros(10)
            del test_array
            HAS_CUPY = True
            return True
        except Exception as e:
            return False
    except ImportError:
        return False

# 导入基础库（非GPU相关）
from tqdm import tqdm
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import psutil
import time
from functools import lru_cache

# 导入批量文件管理器
try:
    from batch_file_manager import BatchFileManager, StreamingAmountRankCalculator
    BATCH_FILE_MANAGER_AVAILABLE = True
except ImportError as e:
    BATCH_FILE_MANAGER_AVAILABLE = False
    BatchFileManager = None
    StreamingAmountRankCalculator = None

# 确保numba可用
try:
    from numba import jit
except ImportError:
    print("正在安装numba...")
    try:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "numba", 
                             "-i", "https://mirrors.aliyun.com/pypi/simple/", 
                             "--trusted-host", "mirrors.aliyun.com"])
        from numba import jit
    except Exception as e:
        print(f"安装numba失败: {e}")
        sys.exit(1)

# 获取当前文件的路径信息
current_file = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file)
project_root = current_dir

# 添加项目路径
if project_root not in sys.path:
    sys.path.insert(0, project_root)


# 初始化进程时的函数
def init_worker():
    """初始化子进程，设置GPU/CPU使用"""
    pass

def main():
    """主函数，程序入口，支持批处理和初始工作进程数控制"""
    start_time = time.time()
    
    # 检查命令行参数
    import argparse
    parser = argparse.ArgumentParser(description='更新股票技术指标')
    parser.add_argument('--batch', type=int, default=0, 
                        help='初始批处理大小，0表示一次处理所有，不指定则自动决定')
    parser.add_argument('--workers', type=int, default=None, 
                        help='初始工作进程数，不指定则自动决定')
    parser.add_argument('--max-workers', type=int, default=None,
                        help='最大工作进程数，优先级高于--workers，适用于高性能CPU')
    parser.add_argument('--cpu-only', action='store_true', 
                        help='强制使用CPU模式，不使用GPU')
    args = parser.parse_args()
    
    # 静默检查系统内存情况
    mem = psutil.virtual_memory()
    
    # 处理max-workers参数
    if args.max_workers is not None:
        args.workers = args.max_workers
    
    # 只在用户不强制使用CPU时检测GPU
    has_gpu = False
    if not args.cpu_only:
        has_gpu = setup_cuda_env()
        if has_gpu:
            print("使用GPU加速")
        else:
            print("使用CPU计算")
    
    # 设置进程启动方法
    if sys.platform.startswith('win'):
        multiprocessing.set_start_method('spawn', force=True)
    
    # 运行指标更新
    try:
        # 传递批处理大小和初始工作进程数参数
        update_indicators(batch_size=args.batch, initial_max_workers=args.workers)
        elapsed_time = time.time() - start_time
        print(f"\n总运行时间: {elapsed_time:.2f}秒 ({elapsed_time/60:.2f}分钟)")
    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"主程序发生错误: {e}", exc_info=True)

from utils.technical_indicators import TechnicalIndicators

def setup_logger():
    """配置日志，简化控制台输出"""
    log_dir = os.path.join(BASE_DIR, 'logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    log_file = os.path.join(log_dir, f'update_indicators_{datetime.now().strftime("%Y%m%d")}.log')
    
    # 创建主 logger
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    # 清除既有的处理器
    if logger.hasHandlers():
        logger.handlers.clear()
    
    # 文件处理器（详细日志）
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    
    # 控制台处理器（只显示重要信息）
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(message)s')  # 简化格式
    console_handler.setFormatter(console_formatter)
    
    # 添加处理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def get_memory_usage():
    """获取当前内存使用率"""
    return psutil.Process().memory_percent()

@lru_cache(maxsize=128)
def get_technical_indicators():
    """缓存技术指标计算器实例"""
    from utils.technical_indicators import TechnicalIndicators
    return TechnicalIndicators()

# 使用函数缓存来避免重复计算
@lru_cache(maxsize=32)
def memoized_calculate_period(period):
    """缓存特定周期的计算结果"""
    return period

# 使用hash值缓存股票数据计算结果
_calculation_cache = {}
def cached_calculation(data_array, calculation_type):
    """使用数据哈希值缓存计算结果"""
    # 生成数据的哈希值
    data_hash = hash(data_array.tobytes())
    cache_key = (data_hash, calculation_type)
    
    # 检查缓存
    if cache_key in _calculation_cache:
        return _calculation_cache[cache_key]
    
    # 进行计算
    if calculation_type == 'future_max_gains':
        result = calculate_future_max_gains(data_array)
    else:
        # 其他类型的计算可以在这里添加
        result = None
    
    # 存入缓存
    _calculation_cache[cache_key] = result
    
    # 保持缓存大小合理
    if len(_calculation_cache) > 1000:
        # 删除最早的100个缓存项
        keys_to_delete = list(_calculation_cache.keys())[:100]
        for key in keys_to_delete:
            del _calculation_cache[key]
    
    return result

def process_stock(args):
    """处理单个股票的函数，优化内存使用但避免过度管理"""
    file_path, processed_dir, _ = args  # 第三个参数现在总是None
    try:
        stock_code = os.path.basename(file_path).replace('_daily.pkl', '')
        
        # 直接使用标准读取方式（避免多进程序列化问题）
        try:
            data = pd.read_pickle(file_path)
        except Exception as e:
            return (False, stock_code, f"读取文件失败: {str(e)}")
        
        if data is not None and not data.empty:
            # 检查必要的基础列是否存在
            required_base_cols = ['开盘', '最高', '最低', '收盘', '成交量', '成交额']
            if not all(col in data.columns for col in required_base_cols):
                return (False, stock_code, "缺少必要的数据列")
                
            # 不删除现有列，采用覆盖更新的方式
            try:
                # 计算自由流通市值：自由流通股本占比 * 流通市值
                free_mv_cols = ['circ_mv', 'float_share', 'free_share']
                if all(col in data.columns for col in free_mv_cols):
                    circ_mv = pd.to_numeric(data['circ_mv'], errors='coerce')
                    float_share = pd.to_numeric(data['float_share'], errors='coerce')
                    free_share = pd.to_numeric(data['free_share'], errors='coerce')
                    valid_mask = (float_share > 0) & free_share.notna() & circ_mv.notna()
                    share_ratio = pd.Series(np.nan, index=data.index)
                    share_ratio.loc[valid_mask] = free_share.loc[valid_mask] / float_share.loc[valid_mask]
                    free_float_mv = circ_mv * share_ratio
                    free_float_mv = free_float_mv.replace([np.inf, -np.inf], np.nan)
                    data.loc[:, 'free_float_mv'] = free_float_mv
            except Exception:
                # 自由流通市值计算失败时不中断其他指标计算
                pass
            
            try:
                # 计算成交额相关指标
                data.loc[:, 'AMOUNT_CHANGE'] = data['成交额'].pct_change(periods=1, fill_method=None) * 100
                data.loc[:, 'AMOUNT_CHANGE_MA5'] = data['AMOUNT_CHANGE'].rolling(window=5).mean()
                
                # 初始化成交额排名列（如果不存在的话）
                if 'AMOUNT_RANK' not in data.columns:
                    data.loc[:, 'AMOUNT_RANK'] = 0
                
                # 初始化RPS排名列（如果不存在的话）
                if 'RPS_RANK' not in data.columns:
                    data.loc[:, 'RPS_RANK'] = 0.0  # 使用浮点数存储0-100的分值
                
                # 计算技术指标
                ti = TechnicalIndicators()
                data = ti.calculate_all(data)
                
                # 确保所有必需的列都存在
                required_columns = ['ADX', 'DMP', 'DMN', 'TR']
                for col in required_columns:
                    if col not in data.columns:
                        data[col] = 0
                
                # 直接保存文件
                data.to_pickle(file_path)
                
                return (True, stock_code, None)
            except Exception as e:
                return (False, stock_code, f"计算指标时出错: {str(e)}")
        
        return (False, stock_code, "数据为空")
    except Exception as e:
        return (False, stock_code, str(e))

def update_indicators(batch_size=None, initial_max_workers=None):
    """更新所有股票的技术指标，支持动态资源监控和调整
    
    参数:
        batch_size: 初始批处理大小。None表示自动确定，0表示一次处理所有。
        initial_max_workers: 初始工作进程数。None表示自动确定。
    """
    logger = setup_logger()
    
    try:
        config = get_config()
        processed_dir = os.path.join(config.DATA_PATH, 'processed')
        
        if not os.path.exists(processed_dir):
            logger.error(f"处理后的数据目录不存在: {processed_dir}")
            return False
        
        # 获取所有股票文件
        stock_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
        total_stocks = len(stock_files)
        if total_stocks == 0:
            logger.info("没有找到股票数据文件，无需处理。")
            return True
        logger.info(f"找到 {total_stocks} 个股票数据文件")
        
        # --- 资源评估和参数设定 ---
        cpu_count = multiprocessing.cpu_count()
        total_memory_gb = psutil.virtual_memory().total / (1024**3)
        
        # 设定工作进程数
        if initial_max_workers is None:
            # 自动确定: 对于高性能CPU (如i9)可使用更多核心
            cpu_name = ""
            try:
                import platform
                import re
                cpu_info = platform.processor()
                # 检测是否为高性能CPU
                cpu_name = cpu_info
                is_high_performance = re.search(r'i[7-9]|Ryzen|Threadripper|EPYC|Xeon', cpu_info, re.IGNORECASE) is not None
                
                if is_high_performance:
                    # 高性能CPU使用更多进程
                    current_max_workers = max(1, min(cpu_count - 2, 24))  # 最多24个进程
                else:
                    current_max_workers = max(1, min(cpu_count - 1, 16))
            except:
                # 出错时使用默认值
                current_max_workers = max(1, min(cpu_count - 1, 16))  # 默认提高到16
            
            logger.info(f"CPU型号: {cpu_name}")
        else:
            current_max_workers = max(1, min(initial_max_workers, cpu_count))
            
        logger.info(f"系统资源: CPU核心={cpu_count}, 总内存={total_memory_gb:.1f}GB")
        logger.info(f"设定: 工作进程数={current_max_workers}, 一次性处理所有股票")
        
        # 初始化计数器
        success_count = 0
        error_count = 0
        error_stocks = []
        
        # 初始化批量文件管理器（如果可用）
        batch_manager = None
        if BATCH_FILE_MANAGER_AVAILABLE:
            try:
                # 根据系统资源调整批量文件管理器参数
                cache_size = min(200, total_stocks // 5)  # 缓存大小为总股票数的1/5，最大200
                batch_manager = BatchFileManager(
                    batch_size=50,
                    max_workers=min(16, current_max_workers),  # I/O线程数不超过处理线程数
                    cache_size=cache_size
                )
                # 静默初始化批量文件管理器
                
                # 预加载重要文件（最新的股票数据）
                priority_files = stock_files[-min(50, len(stock_files)):]  # 最新50个文件
                priority_paths = [os.path.join(processed_dir, f) for f in priority_files]
                batch_manager.preload_files([os.path.join(processed_dir, f) for f in stock_files], priority_paths)
                
            except Exception as e:
                batch_manager = None
        
        # 准备所有股票的处理任务
        # 注意：不能将批量文件管理器传递给子进程，因为它包含不可序列化的锁对象
        batch_paths = [(os.path.join(processed_dir, f), processed_dir, None) for f in stock_files]
        
        # 处理所有股票
        start_time = time.time()
        io_mode = "优化I/O模式" if batch_manager else "标准I/O模式"
        logger.info(f"--- 开始处理全部 {total_stocks} 只股票 (进程数: {current_max_workers}, {io_mode}) ---")
        
        try:
            with ProcessPoolExecutor(
                max_workers=current_max_workers,
                mp_context=multiprocessing.get_context('spawn'),
                initializer=init_worker
            ) as executor:
                futures = [executor.submit(process_stock, args) for args in batch_paths]
                
                with tqdm(total=len(batch_paths), desc="处理进度") as pbar:
                    for future in as_completed(futures):
                        try:
                            success, stock_code, error = future.result(timeout=180) 
                            if success:
                                success_count += 1
                            else:
                                error_count += 1
                                if stock_code: error_stocks.append(f"{stock_code}({error})")
                                else: error_stocks.append(f"未知股票({error})")
                        except Exception as exc:
                            logger.error(f"处理任务时发生错误: {exc}")
                            error_count += 1
                            # 尝试从future中获取关联的stock_code
                            try:
                                task_args = future._args[0] 
                                failed_path = task_args[0]
                                failed_code = os.path.basename(failed_path).replace('_daily.pkl', '')
                                error_stocks.append(f"{failed_code}(Timeout/Error: {exc})")
                            except Exception as ie:
                                error_stocks.append(f"未知股票(Timeout/Error: {exc} / ArgError: {ie})")
                        finally:
                            pbar.update(1)
            
            # 静默记录批量文件管理器统计（如果需要的话）
        except Exception as pool_exc:
            logger.error(f"进程池创建或管理时出错: {pool_exc}")
            # 将未处理的文件标记为错误
            error_count += len(batch_paths) - success_count - error_count
            for path_args in batch_paths:
                try:
                    err_code = os.path.basename(path_args[0]).replace('_daily.pkl', '')
                    if not any(err_code in s for s in error_stocks):
                        error_stocks.append(f"{err_code}(Pool Error: {pool_exc})")
                except:
                    error_stocks.append(f"未知股票(Pool Error: {pool_exc})")
        
        # 清理内存
        gc.collect()
        
        # 计算成交额排名
        logger.info("开始计算成交额排名...")
        # 盘中运行时确保当天数据被更新，可以根据需要调整force_update_days参数
        # 支持环境变量FORCE_UPDATE_DAYS来配置强制更新天数
        force_update_days = int(os.getenv('FORCE_UPDATE_DAYS', '1'))
        
        # 使用优化的成交额排名计算器（如果可用）
        if BATCH_FILE_MANAGER_AVAILABLE and batch_manager:
            try:
                ranking_calculator = StreamingAmountRankCalculator(processed_dir, batch_manager)
                ranking_success = ranking_calculator.calculate_ranking_optimized(stock_files, force_update_days)
                if not ranking_success:
                    calculate_amount_ranking(processed_dir, logger, force_update_days=force_update_days)
            except Exception as e:
                calculate_amount_ranking(processed_dir, logger, force_update_days=force_update_days)
        else:
            # 使用标准方式
            calculate_amount_ranking(processed_dir, logger, force_update_days=force_update_days)
        
        # 计算RPS股价相对强度排名（22日周期，0-100分值）
        logger.info("开始计算RPS排名...")
        calculate_rps_ranking(processed_dir, logger, force_update_days=force_update_days, period=22)
        
        # 完成后的统计信息
        end_time = time.time()
        total_duration = end_time - start_time
        logger.info(f"--- 全部处理完成，耗时: {total_duration:.2f}秒 ({total_duration/60:.2f}分钟) ---")
        logger.info("更新完成统计:")
        logger.info(f"成功更新: {success_count} 只股票")
        logger.info(f"更新失败: {error_count} 只股票")
        if error_stocks:
            logger.info("失败股票代码 (最多显示10个):")
            logger.info(', '.join(error_stocks[:10]) + ('...' if len(error_stocks) > 10 else ''))

        # 静默清理批量文件管理器
        if batch_manager:
            try:
                batch_manager.clear_cache()
                batch_manager.executor.shutdown(wait=True)
            except Exception as e:
                pass

        return True
        
    except Exception as e:
        logger.error(f"更新技术指标主流程出错: {e}", exc_info=True)
        return False

# 使用numba加速技术指标计算
@jit(nopython=True)
def calculate_adx_numba(high, low, close, period=14):
    """使用numba加速ADX计算"""
    length = len(high)
    tr = np.zeros(length)
    dm_plus = np.zeros(length)
    dm_minus = np.zeros(length)
    
    # 计算True Range和Directional Movement
    for i in range(1, length):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i-1])
        lc = abs(low[i] - close[i-1])
        tr[i] = max(hl, hc, lc)
        
        up_move = high[i] - high[i-1]
        down_move = low[i-1] - low[i]
        
        if up_move > down_move and up_move > 0:
            dm_plus[i] = up_move
        else:
            dm_plus[i] = 0
        
        if down_move > up_move and down_move > 0:
            dm_minus[i] = down_move
        else:
            dm_minus[i] = 0
    
    # 初始化平滑值
    tr_period = np.zeros(length)
    dm_plus_period = np.zeros(length)
    dm_minus_period = np.zeros(length)
    
    # 计算第一个period周期的总和
    for i in range(1, period+1):
        tr_period[period] += tr[i]
        dm_plus_period[period] += dm_plus[i]
        dm_minus_period[period] += dm_minus[i]
    
    # 计算后续周期的平滑值
    for i in range(period+1, length):
        tr_period[i] = tr_period[i-1] - (tr_period[i-1]/period) + tr[i]
        dm_plus_period[i] = dm_plus_period[i-1] - (dm_plus_period[i-1]/period) + dm_plus[i]
        dm_minus_period[i] = dm_minus_period[i-1] - (dm_minus_period[i-1]/period) + dm_minus[i]
    
    # 计算方向指标
    di_plus = np.zeros(length)
    di_minus = np.zeros(length)
    dx = np.zeros(length)
    adx = np.zeros(length)
    
    for i in range(period, length):
        if tr_period[i] > 0:
            di_plus[i] = 100 * dm_plus_period[i] / tr_period[i]
            di_minus[i] = 100 * dm_minus_period[i] / tr_period[i]
            
            if di_plus[i] + di_minus[i] > 0:
                dx[i] = 100 * abs(di_plus[i] - di_minus[i]) / (di_plus[i] + di_minus[i])
    
    # 计算ADX（DX的平滑值）
    adx[2*period-1] = np.mean(dx[period:2*period])
    
    for i in range(2*period, length):
        adx[i] = (adx[i-1] * (period-1) + dx[i]) / period
    
    return adx, di_plus, di_minus, tr

# 使用mmap读取大文件的辅助函数
def read_large_pickle(file_path):
    """使用内存映射读取大型pickle文件，减少内存使用"""
    try:
        # 打开文件以获取文件大小
        file_size = os.path.getsize(file_path)
        
        # 如果文件太小，使用常规方式读取
        if file_size < 100 * 1024 * 1024:  # 100MB
            with open(file_path, 'rb') as f:
                return pd.read_pickle(f)
        
        # 对大文件使用内存映射
        with open(file_path, 'rb') as f:
            # 创建内存映射
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            data = pd.read_pickle(mm)
            mm.close()
            return data
    except Exception as e:
        print(f"读取文件失败 {file_path}: {e}")
        # 回退到标准方法
        return pd.read_pickle(file_path)


if __name__ == "__main__":
    main() 
