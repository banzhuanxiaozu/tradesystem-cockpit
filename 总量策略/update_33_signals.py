import os
import sys
import pandas as pd
import numpy as np
import logging
import json
import pickle
from datetime import datetime, timedelta
import concurrent.futures
from tqdm import tqdm

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

# 导入配置
try:
    from config.config import Config
    config = Config()
    DATA_PATH = config.DATA_PATH
except ImportError:
    # 如果config不存在，使用默认路径
    DATA_PATH = os.path.join(BASE_DIR, 'data')

# 导入技术指标
try:
    from utils.technical_indicators import TechnicalIndicators
    INDICATORS_AVAILABLE = True
except ImportError:
    print("警告：无法导入 TechnicalIndicators，33信号计算将被跳过")
    INDICATORS_AVAILABLE = False

def setup_logger():
    """设置日志"""
    log_dir = os.path.join(BASE_DIR, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, f'33_signals_{datetime.now().strftime("%Y%m%d")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def get_stock_list():
    """获取股票列表"""
    processed_path = os.path.join(DATA_PATH, 'processed')
    if not os.path.exists(processed_path):
        return []
    
    stock_files = [f for f in os.listdir(processed_path) if f.endswith('_daily.pkl')]
    stock_codes = [f.replace('_daily.pkl', '') for f in stock_files]
    return sorted(stock_codes)

def calculate_33_signal_for_stock(stock_code):
    """为单个股票计算33信号"""
    try:
        # 在子进程中重新导入必要的模块
        import os
        import sys
        import pandas as pd
        import numpy as np
        
        # 设置路径（在子进程中可能需要重新设置）
        base_dir = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, base_dir)
        
        # 尝试导入技术指标模块
        try:
            from utils.technical_indicators import TechnicalIndicators
            indicators_available = True
        except ImportError:
            return stock_code, None, "子进程中无法导入 TechnicalIndicators"
        
        # 导入配置
        try:
            from config.config import Config
            config = Config()
            data_path = config.DATA_PATH
        except ImportError:
            data_path = os.path.join(base_dir, 'data')
        
        # 加载股票数据
        file_path = os.path.join(data_path, 'processed', f'{stock_code}_daily.pkl')
        if not os.path.exists(file_path):
            return stock_code, None, f"数据文件不存在: {file_path}"
        
        data = pd.read_pickle(file_path)
        if data.empty:
            return stock_code, None, "数据为空"
        
        # 确保数据有正确的索引
        if not isinstance(data.index, pd.DatetimeIndex):
            try:
                data.index = pd.to_datetime(data.index)
            except:
                return stock_code, None, "无法转换日期索引"
        
        # 使用TechnicalIndicators计算所有指标，包括33信号
        data_with_indicators = TechnicalIndicators.calculate_all(data.copy())
        
        # 检查是否有33信号列
        if '33信号' not in data_with_indicators.columns:
            return stock_code, None, "33信号未被计算"
        
        # 提取33信号数据，只保留有效数据（非NaN）
        signal_data = data_with_indicators['33信号'].dropna()
        
        if signal_data.empty:
            return stock_code, None, "33信号全部为NaN"
        
        # 转换为字典格式，日期作为字符串
        result = {}
        for date, value in signal_data.items():
            if pd.notna(value):
                result[date.strftime('%Y-%m-%d')] = int(value)
        
        return stock_code, result, "成功"
        
    except Exception as e:
        import traceback
        error_msg = f"计算33信号出错: {e}\n{traceback.format_exc()}"
        return stock_code, None, error_msg

def update_33_signals():
    """更新全市场33信号"""
    logger = setup_logger()
    logger.info("开始更新全市场33信号...")
    
    if not INDICATORS_AVAILABLE:
        logger.error("技术指标模块不可用，无法计算33信号")
        return False
    
    # 获取股票列表
    stock_list = get_stock_list()
    if not stock_list:
        logger.error("未找到股票数据文件")
        return False
    
    logger.info(f"找到 {len(stock_list)} 只股票，开始计算33信号...")
    
    # 准备结果存储
    all_signals = {}
    success_count = 0
    error_count = 0
    
    # 使用多进程计算
    max_workers = min(os.cpu_count() or 4, 8)  # 最多8个进程
    logger.info(f"使用 {max_workers} 个进程进行并行计算")
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_stock = {executor.submit(calculate_33_signal_for_stock, stock): stock 
                          for stock in stock_list}
        
        # 使用tqdm显示进度
        with tqdm(total=len(stock_list), desc="计算33信号") as pbar:
            for future in concurrent.futures.as_completed(future_to_stock):
                stock_code = future_to_stock[future]
                try:
                    stock_code_result, signals, status = future.result()
                    
                    if signals is not None:
                        all_signals[stock_code] = signals
                        success_count += 1
                        logger.debug(f"成功计算 {stock_code} 的33信号，共 {len(signals)} 个数据点")
                    else:
                        error_count += 1
                        logger.warning(f"计算 {stock_code} 的33信号失败: {status}")
                        
                except Exception as e:
                    error_count += 1
                    logger.error(f"处理 {stock_code} 时出错: {e}")
                
                pbar.update(1)
    
    logger.info(f"33信号计算完成: 成功 {success_count} 只，失败 {error_count} 只")
    
    if not all_signals:
        logger.error("没有成功计算出任何33信号数据")
        return False
    
    # 保存结果到多种格式
    cache_dir = os.path.join(DATA_PATH, 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    
    # 1. 保存为pickle文件（快速加载）
    pickle_file = os.path.join(cache_dir, '33_signals_all_stocks.pkl')
    try:
        with open(pickle_file, 'wb') as f:
            pickle.dump(all_signals, f)
        logger.info(f"33信号数据已保存到: {pickle_file}")
    except Exception as e:
        logger.error(f"保存pickle文件失败: {e}")
    
    # 2. 保存为JSON文件（可读性好）
    json_file = os.path.join(cache_dir, '33_signals_all_stocks.json')
    try:
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(all_signals, f, ensure_ascii=False, indent=2)
        logger.info(f"33信号数据已保存到: {json_file}")
    except Exception as e:
        logger.error(f"保存JSON文件失败: {e}")
    
    # 3. 保存元数据
    metadata = {
        'update_time': datetime.now().isoformat(),
        'total_stocks': len(stock_list),
        'success_count': success_count,
        'error_count': error_count,
        'data_file': pickle_file,
        'json_file': json_file
    }
    
    metadata_file = os.path.join(cache_dir, '33_signals_metadata.json')
    try:
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        logger.info(f"元数据已保存到: {metadata_file}")
    except Exception as e:
        logger.error(f"保存元数据失败: {e}")
    
    # 4. 生成最新日期的33信号快照（用于快速选股）
    try:
        latest_signals = {}
        for stock_code, signals in all_signals.items():
            if signals:
                # 获取最新日期的信号
                latest_date = max(signals.keys())
                latest_signals[stock_code] = {
                    'date': latest_date,
                    'signal': signals[latest_date]
                }
        
        latest_file = os.path.join(cache_dir, '33_signals_latest.json')
        with open(latest_file, 'w', encoding='utf-8') as f:
            json.dump(latest_signals, f, ensure_ascii=False, indent=2)
        logger.info(f"最新33信号快照已保存到: {latest_file} (共 {len(latest_signals)} 只股票)")
        
    except Exception as e:
        logger.error(f"生成最新信号快照失败: {e}")
    
    logger.info("全市场33信号更新完成！")
    return True

def main():
    """主函数"""
    try:
        success = update_33_signals()
        if success:
            print("33信号更新成功！")
            return 0
        else:
            print("33信号更新失败！")
            return 1
    except KeyboardInterrupt:
        print("\n程序被用户中断")
        return 1
    except Exception as e:
        print(f"程序发生错误: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main()) 