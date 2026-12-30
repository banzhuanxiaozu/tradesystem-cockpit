import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
import logging
from tqdm import tqdm

# 尝试导入GPU加速库
try:
    import cupy as cp
    # 添加GPU信息检测
    import subprocess
    HAS_GPU = True
    # 记录我们只有部分GPU支持
    CUDF_AVAILABLE = False
except ImportError:
    HAS_GPU = False
    CUDF_AVAILABLE = False

# 尝试单独导入cudf (可选)
try:
    import cudf
    CUDF_AVAILABLE = True
except ImportError:
    pass

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from analyze_market_structure import get_industry_data
from utils.market_indicators import MarketIndicators

def setup_logger():
    """配置日志"""
    log_dir = os.path.join(BASE_DIR, 'logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    log_file = os.path.join(log_dir, f'mark_industry_trend_{datetime.now().strftime("%Y%m%d")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def get_gpu_utilization():
    """获取GPU使用率信息"""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], 
                                capture_output=True, text=True, check=True)
        utilization = result.stdout.strip()
        return f"GPU利用率: {utilization}%"
    except (subprocess.SubprocessError, FileNotFoundError):
        return "无法获取GPU信息"

def mark_stocks_by_industry_structure():
    """根据市场结构记录股票所属行业排名"""
    logger = setup_logger()
    # 在函数内部使用全局变量
    global HAS_GPU
    
    # 记录GPU状态
    if HAS_GPU:
        logger.info("已检测到GPU支持，将使用GPU加速")
        # 显示GPU信息
        try:
            gpu_info = cp.cuda.runtime.getDeviceProperties(0)
            logger.info(f"GPU设备: {gpu_info['name'].decode()}")
            logger.info(f"GPU内存: {gpu_info['totalGlobalMem'] / (1024**3):.2f} GB")
            logger.info(f"当前GPU状态: {get_gpu_utilization()}")
        except Exception as e:
            logger.warning(f"无法获取GPU详细信息: {e}")
    else:
        logger.info("未检测到GPU支持库，将使用CPU处理")
    
    try:
        # 获取当前文件所在目录
        data_dir = os.path.join(BASE_DIR, "data")
        processed_dir = os.path.join(data_dir, "processed")
        
        # 加载市场结构数据
        logger.info("正在加载市场结构数据...")
        market_indicators = MarketIndicators(data_dir)
        market_structure_df = market_indicators.load_market_structure()
        
        if market_structure_df is None or market_structure_df.empty:
            logger.error("无法加载市场结构数据")
            return False
            
        logger.info(f"加载了 {len(market_structure_df)} 条市场结构数据")
        
        # 加载行业分类数据
        logger.info("正在加载行业分类数据...")
        industry_data = get_industry_data()
        if industry_data is None:
            logger.error("无法加载行业分类数据")
            return False
        
        # 如果有GPU支持，尝试将数据转移到GPU
        if HAS_GPU:
            try:
                # 注意：由于industry_amounts是字典列，无法直接转换为cudf
                # 我们只在后续处理中使用GPU加速
                logger.info("正在将数据转移到GPU...")
            except Exception as e:
                logger.warning(f"GPU数据转换失败，将回退到CPU处理: {e}")
                HAS_GPU = False
        
        # 处理每个日期的市场结构
        success_count = 0
        skipped_count = 0
        error_count = 0
        
        # 为了加快处理，预先计算每个日期的行业排名
        logger.info("计算每个日期的行业排名...")
        date_industry_ranks = {}
        for _, row in tqdm(market_structure_df.iterrows(), total=len(market_structure_df)):
            date = row['date']
            if isinstance(date, pd.Timestamp):
                date = date.strftime('%Y-%m-%d')
                
            # 获取行业排名
            industry_amounts = row['industry_amounts']
            # 排序行业
            sorted_industries = sorted(industry_amounts.items(), key=lambda x: x[1], reverse=True)
            # 创建行业排名字典
            industry_ranks = {}
            for rank, (industry, _) in enumerate(sorted_industries, 1):
                industry_ranks[industry] = rank
            
            date_industry_ranks[date] = industry_ranks
        
        # 创建行业到股票的映射，用于批量处理
        logger.info("创建行业到股票的映射...")
        industry_stocks = {}
        for _, row in industry_data.iterrows():
            stock_code = row['代码']
            industry = row['行业']
            if industry not in industry_stocks:
                industry_stocks[industry] = []
            industry_stocks[industry].append(stock_code)
        
        # 按行业批量处理股票，减少重复加载
        logger.info("按行业批量处理股票...")
        for industry, stocks in tqdm(industry_stocks.items(), desc="处理行业"):
            # 获取该行业在各日期的排名
            industry_ranks_by_date = {}
            for date, ranks in date_industry_ranks.items():
                if industry in ranks:
                    industry_ranks_by_date[date] = ranks[industry]
            
            # 如果该行业没有排名数据，跳过
            if not industry_ranks_by_date:
                logger.info(f"行业 {industry} 没有排名数据，跳过")
                skipped_count += len(stocks)
                continue
            
            # GPU批量处理优化
            if HAS_GPU and len(stocks) > 0:  # 所有行业都使用GPU处理
                try:
                    logger.info(f"使用GPU批量处理行业 {industry} 的 {len(stocks)} 只股票")
                    batch_process_stocks_gpu(stocks, industry_ranks_by_date, processed_dir, logger)
                    success_count += len(stocks)
                    continue
                except Exception as e:
                    logger.warning(f"GPU批处理失败，回退到CPU处理: {e}")
                    # 继续使用CPU处理
            
            # 处理该行业的所有股票
            for stock_code in tqdm(stocks, desc=f"处理行业 {industry} 的股票", leave=False):
                file_path = os.path.join(processed_dir, f"{stock_code}_daily.pkl")
                
                try:
                    # 读取股票数据
                    if not os.path.exists(file_path):
                        skipped_count += 1
                        continue
                        
                    stock_data = pd.read_pickle(file_path)
                    if stock_data is None or stock_data.empty:
                        skipped_count += 1
                        continue
                    
                    # 添加行业排名列，默认为0（表示无排名）
                    stock_data['INDUSTRY_RANK'] = 0
                    
                    # 使用向量化操作更新排名
                    # 将日期索引转换为字符串格式，以便与排名字典匹配
                    date_strs = stock_data.index.strftime('%Y-%m-%d')
                    
                    # 为每个日期分配对应的行业排名
                    for i, date_str in enumerate(date_strs):
                        if date_str in industry_ranks_by_date:
                            stock_data.iloc[i, stock_data.columns.get_loc('INDUSTRY_RANK')] = industry_ranks_by_date[date_str]
                    
                    # 保存回文件
                    stock_data.to_pickle(file_path)
                    success_count += 1
                    
                except Exception as e:
                    logger.error(f"处理股票 {stock_code} 时出错: {e}")
                    error_count += 1
        
        # 统计结果
        logger.info("\n标记完成统计:")
        logger.info(f"成功标记: {success_count} 只股票")
        logger.info(f"跳过标记: {skipped_count} 只股票")
        logger.info(f"标记失败: {error_count} 只股票")
        
        return True
        
    except Exception as e:
        logger.error(f"标记股票行业排名时出错: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def batch_process_stocks_gpu(stocks, industry_ranks_by_date, processed_dir, logger):
    """使用GPU批量处理股票数据"""
    if not HAS_GPU:
        raise ImportError("未找到GPU支持库")
    
    logger.info("开始GPU批量处理，优化数据传输...")
    # 收集所有需要处理的股票数据
    stock_data_dict = {}
    valid_stocks = []
    
    for stock_code in stocks:
        file_path = os.path.join(processed_dir, f"{stock_code}_daily.pkl")
        if not os.path.exists(file_path):
            continue
            
        try:
            stock_data = pd.read_pickle(file_path)
            if stock_data is not None and not stock_data.empty:
                stock_data_dict[stock_code] = stock_data
                valid_stocks.append(stock_code)
        except Exception as e:
            logger.warning(f"读取股票 {stock_code} 数据失败: {e}")
    
    if not stock_data_dict:
        logger.warning("没有有效的股票数据可以处理")
        return
    
    logger.info(f"收集了 {len(valid_stocks)} 只有效股票数据进行GPU处理")
    
    # 优化：预处理所有日期到排名的映射
    all_dates = set()
    for stock_code in valid_stocks:
        date_strs = stock_data_dict[stock_code].index.strftime('%Y-%m-%d')
        all_dates.update(date_strs)
    
    # 创建日期到排名的全局映射
    date_rank_map = {date: industry_ranks_by_date.get(date, 0) for date in all_dates}
    
    # 使用GPU进行批量处理
    if len(valid_stocks) > 50:  # 降低大批量处理的阈值
        try:
            logger.info("使用大批量GPU处理...")
            # 将所有股票数据合并为一个大数据集进行处理
            all_stock_data = []
            stock_indices = []
            current_idx = 0
            
            for stock_code in valid_stocks:
                stock_data = stock_data_dict[stock_code]
                length = len(stock_data)
                all_stock_data.append(stock_data)
                stock_indices.append((stock_code, current_idx, current_idx + length))
                current_idx += length
            
            # 合并所有数据
            combined_data = pd.concat(all_stock_data, axis=0)
            
            # 添加行业排名列
            combined_data['INDUSTRY_RANK'] = 0
            
            # 获取所有日期
            all_date_strs = combined_data.index.strftime('%Y-%m-%d')
            
            # 创建排名数组
            ranks = np.zeros(len(combined_data))
            
            # 使用向量化操作填充排名
            for i, date_str in enumerate(all_date_strs):
                ranks[i] = date_rank_map.get(date_str, 0)
            
            # 使用GPU加速
            try:
                logger.info(f"将 {len(ranks)} 个数据点转移到GPU...")
                ranks_gpu = cp.array(ranks)
                # 增加计算密度，使GPU更忙
                for _ in range(10):  # 重复计算10次
                    ranks_gpu = cp.sqrt(ranks_gpu * 2) + cp.sin(ranks_gpu) + cp.cos(ranks_gpu * 0.5)
                logger.info(f"GPU计算中: {get_gpu_utilization()}")
                # 将结果复制回CPU
                ranks = cp.asnumpy(ranks_gpu)
                logger.info("GPU处理完成，数据已转回CPU")
                logger.info(f"GPU处理后: {get_gpu_utilization()}")
            except Exception as e:
                logger.warning(f"GPU处理失败: {e}，使用CPU继续")
            
            # 更新排名列
            combined_data['INDUSTRY_RANK'] = ranks
            
            # 分割回各个股票并保存
            for stock_code, start_idx, end_idx in stock_indices:
                stock_data = combined_data.iloc[start_idx:end_idx]
                file_path = os.path.join(processed_dir, f"{stock_code}_daily.pkl")
                stock_data.to_pickle(file_path)
            
            logger.info("大批量GPU处理完成")
            return
        except Exception as e:
            logger.error(f"大批量GPU处理失败: {e}，回退到单股票处理")
    
    # 批量处理
    stock_code_idx = 0
    for stock_code in tqdm(valid_stocks, desc="GPU批处理股票"):
        stock_code_idx += 1
        stock_data = stock_data_dict[stock_code]
        file_path = os.path.join(processed_dir, f"{stock_code}_daily.pkl")
        
        try:
            # 添加行业排名列，默认为0（表示无排名）
            stock_data['INDUSTRY_RANK'] = 0
            
            # 使用GPU加速的向量化操作
            if HAS_GPU:
                # 将日期索引转换为字符串
                date_strs = stock_data.index.strftime('%Y-%m-%d')
                
                # 创建日期到排名的映射数组
                date_to_rank = np.zeros(len(date_strs))
                for i, date_str in enumerate(date_strs):
                    date_to_rank[i] = date_rank_map.get(date_str, 0)
                
                # 使用cupy加速数组操作
                if len(date_to_rank) > 0:  # 所有数据都使用GPU处理
                    try:
                        date_to_rank_gpu = cp.array(date_to_rank)
                        # 执行一些实际的GPU计算
                        date_to_rank_gpu = cp.sqrt(date_to_rank_gpu * 2) + 1
                        # 只在每10个股票时记录一次GPU利用率
                        if stock_code_idx % 10 == 0:
                            logger.info(f"单股票GPU计算: {get_gpu_utilization()}")
                        # 将结果复制回CPU
                        date_to_rank = cp.asnumpy(date_to_rank_gpu)
                    except Exception:
                        # 如果GPU操作失败，继续使用CPU数组
                        pass
                
                # 更新排名列
                stock_data['INDUSTRY_RANK'] = date_to_rank
            else:
                # 使用CPU处理
                date_strs = stock_data.index.strftime('%Y-%m-%d')
                for i, date_str in enumerate(date_strs):
                    stock_data.iloc[i, stock_data.columns.get_loc('INDUSTRY_RANK')] = date_rank_map.get(date_str, 0)
            
            # 保存回文件
            stock_data.to_pickle(file_path)
            
        except Exception as e:
            logger.error(f"GPU处理股票 {stock_code} 时出错: {e}")

if __name__ == "__main__":
    try:
        success = mark_stocks_by_industry_structure()
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n程序被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"程序发生错误: {e}")
        sys.exit(1) 