"""
33信号更新脚本（优化版本）
使用向量化和多线程提高性能
"""

import os
import sys
import pandas as pd
import numpy as np
import logging
import json
import pickle
from datetime import datetime
# from concurrent.futures import ThreadPoolExecutor, as_completed  # 不再使用多线程批处理
from tqdm import tqdm
import gc
import warnings
warnings.filterwarnings('ignore')

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

# 导入配置
try:
    from config.config import Config
    config = Config()
    DATA_PATH = config.DATA_PATH
except ImportError:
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
    
    log_file = os.path.join(log_dir, f'33_signals_optimized_{datetime.now().strftime("%Y%m%d")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def get_stock_files():
    """获取所有股票文件"""
    processed_path = os.path.join(DATA_PATH, 'processed')
    if not os.path.exists(processed_path):
        return []
    
    stock_files = [f for f in os.listdir(processed_path) if f.endswith('_daily.pkl')]
    return sorted(stock_files)

def calculate_adx_optimized(data):
    """
    优化版本的ADX计算
    """
    result = data.copy()
    
    try:
        high = result['最高']
        low = result['最低']
        close = result['收盘']
        
        # 计算TR
        h_l = high - low
        h_c = abs(high - close.shift(1))
        l_c = abs(low - close.shift(1))
        tr = pd.concat([h_l, h_c, l_c], axis=1).max(axis=1)
        
        # 计算方向变动
        hd = high - high.shift(1)
        ld = low.shift(1) - low
        
        dmp = pd.Series(0, index=result.index)
        dmp[(hd > 0) & (hd > ld)] = hd[(hd > 0) & (hd > ld)]
        
        dmn = pd.Series(0, index=result.index)
        dmn[(ld > 0) & (ld > hd)] = ld[(ld > 0) & (ld > hd)]
        
        # 使用EWM计算平滑值（更快）
        n = 14
        alpha = 1.0 / n
        
        atr = tr.ewm(alpha=alpha, adjust=False, min_periods=n).mean()
        smooth_dmp = dmp.ewm(alpha=alpha, adjust=False, min_periods=n).mean()
        smooth_dmn = dmn.ewm(alpha=alpha, adjust=False, min_periods=n).mean()
        
        # 计算DI
        with np.errstate(divide='ignore', invalid='ignore'):
            pdi = (smooth_dmp / atr) * 100
            mdi = (smooth_dmn / atr) * 100
            
            # 计算DX
            dx = abs(pdi - mdi) / (pdi + mdi) * 100
            
        # 计算ADX
        adx = dx.ewm(alpha=alpha, adjust=False, min_periods=n).mean()
        
        result['ADX'] = adx.fillna(0)
        result['DMP'] = pdi.fillna(0)
        result['DMN'] = mdi.fillna(0)
        result['ATR'] = atr.fillna(0)
        
    except Exception as e:
        print(f"ADX计算失败: {e}")
        result['ADX'] = 0
        result['DMP'] = 0
        result['DMN'] = 0
        result['ATR'] = 0
    
    return result

def calculate_33_signal_optimized(data):
    """
    优化版本的33信号计算
    """
    result = data.copy()
    
    try:
        # 检查必需列
        required_cols = ['ADX', 'ADX_CHANGE', 'NEW_HIGH_200', '近期新高次数']
        if not all(col in result.columns for col in required_cols):
            result['33信号'] = 0
            return result
        
        # 向量化计算33信号条件
        a1 = result['ADX'] < 50
        a2 = result['ADX_CHANGE'] == 1
        a3 = result['NEW_HIGH_200'] == 1
        a4 = result['近期新高次数'] != 0
        
        # AA: 所有条件都满足
        aa = (a1 & a2 & a3 & a4).astype(int)
        
        # 计算过去7天AA的最高值并前移1天
        aa_hhv_7_shifted = aa.rolling(window=7, min_periods=1).max().shift(1).fillna(0)
        
        # 最终33信号
        signal_33 = pd.Series(0, index=result.index)
        mask = (aa_hhv_7_shifted == 0) & (aa == 1)
        signal_33[mask] = 1
        
        result['33信号'] = signal_33.astype(int)
        
    except Exception as e:
        print(f"33信号计算失败: {e}")
        result['33信号'] = 0
    
    return result

def get_stock_board_limits(stock_code):
    """
    根据股票代码判断板块和测试涨幅
    
    Args:
        stock_code: 股票代码
    Returns:
        list: 测试涨幅列表（小数形式）
    """
    if stock_code is None:
        return [0.10]  # 默认10%
    
    code = str(stock_code)
    
    # 创业板(300开头)和科创板(688开头): 20%
    if code.startswith('300') or code.startswith('688'):
        return [0.20]
    
    # 北交所(8开头或9开头): 30%
    elif code.startswith('8') or code.startswith('9'):
        return [0.30]
    
    # 主板: 10%
    else:
        return [0.10]

def calculate_33_preselect_optimized(data, stock_code=None):
    """
    优化版本的33条件预选计算 - 向量化处理
    判断如果第二天上涨指定幅度能否触发33信号
    
    Args:
        data: DataFrame, 包含股票价格数据
        stock_code: str, 股票代码，用于判断板块和涨幅
    Returns:
        添加了'33条件预选'列的DataFrame
    """
    result = data.copy()
    
    try:
        # 初始化结果列
        result['33条件预选'] = 0
        
        if len(result) < 200:  # 需要足够的数据计算200日新高
            return result
        
        # 获取测试涨幅
        test_ratios = get_stock_board_limits(stock_code)
        
        # 确保有必要的列
        required_cols = ['ADX', 'ADX_CHANGE', 'NEW_HIGH_200', '近期新高次数', '33信号']
        if not all(col in result.columns for col in required_cols):
            return result
        
        # 向量化计算所有可能的预选条件
        for ratio in test_ratios:
            # 模拟第二天价格
            simulated_close = result['收盘'] * (1 + ratio)
            simulated_high = np.maximum(result['收盘'], simulated_close)
            
            # 检查是否创200日新高（向量化）
            historical_high_200 = result['最高'].rolling(200, min_periods=1).max()
            simulated_new_high_200 = (simulated_high >= historical_high_200).astype(int)
            
            # 模拟近期新高次数（当前NEW_HIGH_200在滚动窗口中的影响）
            # 获取过去6天的NEW_HIGH_200，加上当前模拟的新高
            past_6_days_new_high = result['NEW_HIGH_200'].rolling(7, min_periods=1).sum() - result['NEW_HIGH_200']
            simulated_recent_count = past_6_days_new_high + simulated_new_high_200
            
            # 简化ADX预测：假设ADX和ADX_CHANGE保持不变（大幅提升性能）
            # 在实际情况下，一天的价格变化对ADX的影响很小
            simulated_adx = result['ADX']
            simulated_adx_change = result['ADX_CHANGE']
            
            # 向量化计算33信号条件
            cond_a1 = simulated_adx < 50
            cond_a2 = simulated_adx_change == 1  
            cond_a3 = simulated_new_high_200 == 1
            cond_a4 = simulated_recent_count != 0
            
            # 所有条件都满足
            aa_condition = cond_a1 & cond_a2 & cond_a3 & cond_a4
            
            # 检查过去7天是否有33信号
            past_7_days_signal = result['33信号'].rolling(7, min_periods=1).max().shift(1).fillna(0)
            
            # 最终预选条件：能触发33信号且过去7天无33信号
            preselect_condition = aa_condition & (past_7_days_signal == 0)
            
            # 更新结果（如果任何涨幅能触发，就标记为1）
            result.loc[preselect_condition, '33条件预选'] = 1
        
        # 确保前199行为0（数据不足）
        result.iloc[:199, result.columns.get_loc('33条件预选')] = 0
        
    except Exception as e:
        print(f"33条件预选计算失败: {e}")
        result['33条件预选'] = 0
    
    return result

def calculate_minimal_indicators_for_33_signal(data, stock_code=None, use_existing=True):
    """
    只计算33信号和33条件预选必需的指标（优化版本）
    
    Args:
        data: 股票数据
        stock_code: 股票代码
        use_existing: 是否使用已存在的指标，默认True
    """
    result = data.copy()
    
    try:
        # 检查哪些指标已经存在
        required_indicators = ['ADX', 'ADX_CHANGE', 'NEW_HIGH_200', '近期新高次数', '33信号']
        existing_indicators = [col for col in required_indicators if col in result.columns]
        missing_indicators = [col for col in required_indicators if col not in result.columns]
        
                 # 移除print语句避免多线程输出混乱
         # if use_existing and existing_indicators:
         #     print(f"使用已存在的指标: {existing_indicators}")
         # 
         # if missing_indicators:
         #     print(f"需要计算的指标: {missing_indicators}")
        
        # 只计算缺失的指标
        
        # 1. MA200（如果ADX计算需要或其他指标需要）
        if 'MA200' not in result.columns and ('ADX' in missing_indicators or not use_existing):
            close_prices = result['收盘']
            result['MA200'] = close_prices.rolling(200, min_periods=1).mean()
        
        # 2. ADX系列指标
        if 'ADX' in missing_indicators or not use_existing:
            result = calculate_adx_optimized(result)
        
        # 3. ADX变化
        if 'ADX_CHANGE' in missing_indicators or not use_existing:
            if 'ADX' in result.columns:
                result['ADX_CHANGE'] = (result['ADX'] > result['ADX'].shift(1)).astype(int)
            else:
                result['ADX_CHANGE'] = 0
        
        # 4. NEW_HIGH_200
        if 'NEW_HIGH_200' in missing_indicators or not use_existing:
            result['NEW_HIGH_200'] = (result['最高'] >= result['最高'].rolling(200, min_periods=1).max()).astype(int)
        
        # 5. 近期新高次数
        if '近期新高次数' in missing_indicators or not use_existing:
            if 'NEW_HIGH_200' in result.columns:
                result['近期新高次数'] = result['NEW_HIGH_200'].rolling(7, min_periods=1).sum()
            else:
                result['近期新高次数'] = 0
        
        # 6. 33信号（只有缺失时才计算，否则使用已存在的）
        if '33信号' in missing_indicators:
            result = calculate_33_signal_optimized(result)
        # 如果use_existing=True且33信号已存在，直接使用，不重新计算
        
        # 7. 33条件预选（使用优化版本）
        result = calculate_33_preselect_optimized(result, stock_code)
        
    except Exception as e:
        print(f"计算指标失败: {e}")
        # 确保关键列存在
        if '33信号' not in result.columns:
            result['33信号'] = 0
        if '33条件预选' not in result.columns:
            result['33条件预选'] = 0
    
    return result

# process_stock_batch函数已删除，不再使用分批处理

def update_33_signals_optimized(force_recalculate=False):
    """
    优化版本的33信号和33条件预选更新
    
    Args:
        force_recalculate: 是否强制重新计算所有指标，默认False（使用已存在的指标）
    """
    logger = setup_logger()
    
    if force_recalculate:
        logger.info("开始33信号和33条件预选更新（强制重新计算所有指标）...")
    else:
        logger.info("开始33信号和33条件预选更新（使用已存在的33信号）...")
        logger.info("说明：33信号直接使用已计算好的数据，33条件预选使用优化算法计算")
    
    if not INDICATORS_AVAILABLE:
        logger.error("技术指标模块不可用，无法计算33信号和33条件预选")
        return False
    
    # 获取股票文件
    stock_files = get_stock_files()
    if not stock_files:
        logger.error("未找到股票数据文件")
        return False
    
    logger.info(f"找到 {len(stock_files)} 个股票文件")
    
    # 准备结果
    all_signals = {}
    success_count = 0
    error_count = 0
    
    # 一次性处理所有股票
    logger.info("开始一次性处理所有股票...")
    
    processed_path = os.path.join(DATA_PATH, 'processed')
    use_existing = not force_recalculate
    
    # 使用进度条遍历所有股票
    with tqdm(total=len(stock_files), desc="处理股票") as pbar:
        for filename in stock_files:
            try:
                filepath = os.path.join(processed_path, filename)
                
                # 检查文件大小
                if os.path.getsize(filepath) < 1024:
                    pbar.update(1)
                    continue
                
                data = pd.read_pickle(filepath)
                if len(data) < 100:
                    pbar.update(1)
                    continue
                
                stock_code = filename.replace('_daily.pkl', '')
                
                # 计算33信号和33条件预选
                data_with_signals = calculate_minimal_indicators_for_33_signal(data, stock_code, use_existing=use_existing)
                
                # 提取结果
                stock_result = {}
                
                # 提取33信号
                if '33信号' in data_with_signals.columns:
                    signal_data = data_with_signals['33信号'].dropna()
                    if not signal_data.empty:
                        signal_dict = {}
                        for date, value in signal_data.items():
                            if pd.notna(value):
                                signal_dict[date.strftime('%Y-%m-%d')] = int(value)
                        if signal_dict:
                            stock_result['33信号'] = signal_dict
                
                # 提取33条件预选
                if '33条件预选' in data_with_signals.columns:
                    preselect_data = data_with_signals['33条件预选'].dropna()
                    if not preselect_data.empty:
                        preselect_dict = {}
                        for date, value in preselect_data.items():
                            if pd.notna(value):
                                preselect_dict[date.strftime('%Y-%m-%d')] = int(value)
                        if preselect_dict:
                            stock_result['33条件预选'] = preselect_dict
                
                # 保存结果
                if stock_result:
                    all_signals[stock_code] = stock_result
                    success_count += 1
                else:
                    error_count += 1
                
            except Exception as e:
                logger.warning(f"处理 {filename} 失败: {e}")
                error_count += 1
            
            pbar.update(1)
            
            # 定期清理内存
            if pbar.n % 100 == 0:
                gc.collect()
    
    logger.info(f"33信号和33条件预选计算完成: 成功 {success_count} 只，失败 {error_count} 只")
    
    if not all_signals:
        logger.error("没有成功计算出任何数据")
        return False
    
    # 保存结果
    save_results(all_signals, logger)
    
    logger.info("33信号和33条件预选更新完成！")
    return True

def save_results(all_signals, logger):
    """保存计算结果，包括33信号和33条件预选"""
    cache_dir = os.path.join(DATA_PATH, 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    
    try:
        # 保存完整数据的pickle文件
        pickle_file = os.path.join(cache_dir, '33_signals_and_preselect_all_stocks.pkl')
        with open(pickle_file, 'wb') as f:
            pickle.dump(all_signals, f)
        logger.info(f"33信号和33条件预选数据已保存到: {pickle_file}")
        
        # 保存完整数据的JSON文件
        json_file = os.path.join(cache_dir, '33_signals_and_preselect_all_stocks.json')
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(all_signals, f, ensure_ascii=False, indent=2)
        logger.info(f"33信号和33条件预选数据已保存到: {json_file}")
        
        # 分别提取33信号和33条件预选数据
        signals_only = {}
        preselect_only = {}
        
        for stock_code, stock_data in all_signals.items():
            if '33信号' in stock_data:
                signals_only[stock_code] = stock_data['33信号']
            if '33条件预选' in stock_data:
                preselect_only[stock_code] = stock_data['33条件预选']
        
        # 保存33信号单独文件（保持向后兼容）
        if signals_only:
            signals_pickle_file = os.path.join(cache_dir, '33_signals_all_stocks.pkl')
            with open(signals_pickle_file, 'wb') as f:
                pickle.dump(signals_only, f)
            logger.info(f"33信号数据已保存到: {signals_pickle_file}")
            
            signals_json_file = os.path.join(cache_dir, '33_signals_all_stocks.json')
            with open(signals_json_file, 'w', encoding='utf-8') as f:
                json.dump(signals_only, f, ensure_ascii=False, indent=2)
            logger.info(f"33信号数据已保存到: {signals_json_file}")
        
        # 保存33条件预选单独文件
        if preselect_only:
            preselect_pickle_file = os.path.join(cache_dir, '33_preselect_all_stocks.pkl')
            with open(preselect_pickle_file, 'wb') as f:
                pickle.dump(preselect_only, f)
            logger.info(f"33条件预选数据已保存到: {preselect_pickle_file}")
            
            preselect_json_file = os.path.join(cache_dir, '33_preselect_all_stocks.json')
            with open(preselect_json_file, 'w', encoding='utf-8') as f:
                json.dump(preselect_only, f, ensure_ascii=False, indent=2)
            logger.info(f"33条件预选数据已保存到: {preselect_json_file}")
        
        # 保存最新信号快照
        latest_signals = {}
        for stock_code, stock_data in all_signals.items():
            stock_latest = {}
            
            # 处理33信号
            if '33信号' in stock_data and stock_data['33信号']:
                latest_date = max(stock_data['33信号'].keys())
                stock_latest['33信号'] = {
                    'date': latest_date,
                    'signal': stock_data['33信号'][latest_date]
                }
            
            # 处理33条件预选
            if '33条件预选' in stock_data and stock_data['33条件预选']:
                latest_date = max(stock_data['33条件预选'].keys())
                stock_latest['33条件预选'] = {
                    'date': latest_date,
                    'signal': stock_data['33条件预选'][latest_date]
                }
            
            if stock_latest:
                latest_signals[stock_code] = stock_latest
        
        latest_file = os.path.join(cache_dir, '33_signals_latest.json')
        with open(latest_file, 'w', encoding='utf-8') as f:
            json.dump(latest_signals, f, ensure_ascii=False, indent=2)
        logger.info(f"最新信号快照已保存到: {latest_file}")
        
    except Exception as e:
        logger.error(f"保存结果失败: {e}")

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='更新33信号和33条件预选')
    parser.add_argument('--force-recalc', action='store_true', 
                       help='强制重新计算所有指标，不使用已存在的指标')
    args = parser.parse_args()
    
    try:
        success = update_33_signals_optimized(force_recalculate=args.force_recalc)
        if success:
            print("优化版本33信号和33条件预选更新成功！")
            return 0
        else:
            print("优化版本33信号和33条件预选更新失败！")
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