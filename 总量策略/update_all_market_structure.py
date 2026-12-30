import os
import sys
import pandas as pd
from datetime import datetime
import logging
from tqdm import tqdm

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from analyze_market_structure import MarketStructureAnalyzer, get_industry_data
from utils.market_indicators import MarketIndicators
from utils.data_loader import DataLoader
from config.config import Config

def setup_logger():
    """配置日志"""
    log_dir = os.path.join(BASE_DIR, 'logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    log_file = os.path.join(log_dir, f'update_all_market_structure_{datetime.now().strftime("%Y%m%d")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def update_all_market_structure():
    """更新所有历史市场结构数据"""
    logger = setup_logger()
    try:
        logger.info("开始全量更新市场结构数据...")
        
        # 获取当前文件所在目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(current_dir, "data")
        
        # 获取行业数据
        logger.info("正在获取行业分类数据...")
        industry_stocks_df = get_industry_data()
        if industry_stocks_df is None:
            logger.error("获取行业数据失败")
            return False
        
        # 获取所有股票数据
        logger.info("正在加载股票数据...")
        stock_data = {}
        processed_dir = os.path.join(data_dir, "processed")
        stock_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
        
        corrupted_files_count = 0
        corrupted_files_list = []
        
        for file in tqdm(stock_files):
            stock_code = file.replace('_daily.pkl', '')
            file_path = os.path.join(processed_dir, file)
            try:
                df = pd.read_pickle(file_path)
                if df is not None and not df.empty:
                    stock_data[stock_code] = df
            except Exception as e:
                corrupted_files_count += 1
                corrupted_files_list.append(stock_code)
                logger.error(f"读取{stock_code}数据时出错: {e}")
        
        logger.info(f"共发现{corrupted_files_count}个损坏的文件，将跳过这些文件继续处理")
        if corrupted_files_count > 0:
            logger.info(f"损坏的文件列表: {', '.join(corrupted_files_list[:10])}{'...' if len(corrupted_files_list) > 10 else ''}")
        
        # 备份现有市场结构数据
        market_indicators = MarketIndicators(data_dir)
        current_structure_df = market_indicators.load_market_structure()
        if current_structure_df is not None and not current_structure_df.empty:
            backup_file = os.path.join(data_dir, f"market_structure_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl")
            current_structure_df.to_pickle(backup_file)
            logger.info(f"现有市场结构数据已备份到: {backup_file}")
        
        # 分析市场结构 - 强制全量更新
        logger.info("开始从头分析所有市场结构数据...")
        analyzer = MarketStructureAnalyzer(data_dir)
        
        # 修改调用analyze_daily_structure的方式，传入已加载的股票数据
        # 而不是让analyzer自己加载每个文件
        result = analyzer.analyze_daily_structure(
            industry_stocks_df, 
            processed_dir, 
            force_recalculate=True,
            preloaded_stock_data=stock_data  # 传入已经加载好的数据（跳过了损坏的文件）
        )
        
        if result is not None:
            logger.info(f"所有历史市场结构数据已更新，日期范围: {result['date'].min()} 至 {result['date'].max()}")
        else:
            logger.error("市场结构数据更新失败")
            return False
        
        # 计算各行业每轮连续满足条件的首次日期
        logger.info("计算各行业每轮连续满足条件的首次日期...")
        
        # 按日期排序的市场结构数据
        market_structure_file = os.path.join(data_dir, "market_structure", "daily_market_structure.pkl")
        try:
            market_structure_df = pd.read_pickle(market_structure_file)
            market_structure_df['date'] = pd.to_datetime(market_structure_df['date'])
            market_structure_df = market_structure_df.sort_values('date')
        except Exception as e:
            logger.error(f"读取市场结构数据失败: {e}")
            return False
        
        # 存储每个日期每个行业的起始高流动性日期
        all_dates_industry_start_dates = {}
        
        # 跟踪每个行业当前是否满足条件及其起始日期
        current_industry_status = {}  # 格式: {行业: (是否满足条件, 起始日期)}
        
        # 遍历所有日期，处理每个行业的状态和起始日期
        for row in market_structure_df.itertuples(index=False):
            date = row.date
            date_str = date.strftime('%Y-%m-%d')
            industry_amounts = row.industry_amounts
            
            # 当前日期的行业起始日期字典
            current_date_start_dates = {}
            
            # 检查每个行业的状态
            for industry, amount in industry_amounts.items():
                is_high_liquidity = amount > 10000000000  # 100亿
                
                # 获取该行业的当前状态
                current_status, start_date = current_industry_status.get(industry, (False, None))
                
                if is_high_liquidity:
                    # 如果当前满足条件
                    if not current_status:
                        # 之前不满足，现在满足，记录新的起始日期
                        start_date = date_str
                    # 更新状态
                    current_industry_status[industry] = (True, start_date)
                else:
                    # 当前不满足条件，重置状态
                    current_industry_status[industry] = (False, None)
                
                # 记录当前日期该行业的起始日期
                if current_industry_status[industry][0]:  # 如果当前满足条件
                    current_date_start_dates[industry] = current_industry_status[industry][1]
                else:
                    current_date_start_dates[industry] = '/'
            
            # 存储当前日期的所有行业起始日期
            all_dates_industry_start_dates[date_str] = current_date_start_dates
        
        # 更新市场结构数据，为每个日期添加行业高流动性起始日期
        logger.info("更新市场结构数据，添加行业高流动性起始日期...")
        
        # 使用 map 替代 apply 以提高效率
        date_str_series = market_structure_df['date'].dt.strftime('%Y-%m-%d')
        market_structure_df['industry_liquidity_start_dates'] = date_str_series.map(all_dates_industry_start_dates).fillna({})
        
        # 计算并保存行业持续天数数据
        logger.info("重新计算行业持续天数...")
        try:
            durations_df = market_indicators.calculate_top3_industry_durations()
            if durations_df is not None and not durations_df.empty:
                market_indicators.save_top3_industry_durations(durations_df)
                
                # 更新market_structure_df，添加industry_durations字段
                logger.info("将持续天数数据添加到市场结构数据框中...")
                
                # 按日期分组计算每个行业的持续天数
                date_industry_durations = {}
                for date, group in durations_df.groupby('date'):
                    date_str = date.strftime('%Y-%m-%d') if isinstance(date, pd.Timestamp) else date
                    industry_durations_dict = dict(zip(group['industry'], group['duration']))
                    date_industry_durations[date_str] = industry_durations_dict
                
                # 为market_structure_df添加industry_durations字段
                # 使用 map 替代 apply 以提高效率
                date_str_series_dur = market_structure_df['date'].dt.strftime('%Y-%m-%d')
                market_structure_df['industry_durations'] = date_str_series_dur.map(date_industry_durations).fillna({})
                
                # 保存更新后的市场结构数据
                market_structure_df.to_pickle(market_structure_file)
                
                # 计算并记录最后一个交易日有多少行业有高流动性
                last_date = market_structure_df['date'].max().strftime('%Y-%m-%d')
                last_date_start_dates = all_dates_industry_start_dates[last_date]
                high_liquidity_industry_count = sum(1 for date in last_date_start_dates.values() if date != '/')
                
                logger.info(f"已添加行业高流动性起始日期指标，最新交易日({last_date})有{high_liquidity_industry_count}个行业满足高流动性条件")
                logger.info("已将持续天数数据添加到市场结构数据中")
                
                latest_date = durations_df['date'].max()
                latest_data = durations_df[durations_df['date'] == latest_date]
                latest_top3 = latest_data[latest_data['is_top3']].sort_values('rank')
                logger.info("当前前三名行业:")
                for _, row in latest_top3.iterrows():
                    logger.info(f"第{int(row['rank'])}名: {row['industry']}, 持续天数: {row['duration']}")
        except Exception as e:
            logger.error(f"计算行业持续天数时出错: {e}")
            import traceback
            logger.error(traceback.format_exc())
        
        # 更新其他市场指标
        logger.info("开始更新其他市场指标...")
        try:
            # 不使用参数，直接调用方法
            market_indicators.update_market_indicators()
            logger.info("所有历史数据更新完成")
        except Exception as e:
            logger.error(f"更新市场指标时出错: {e}")
            import traceback
            logger.error(traceback.format_exc())
        
        return True
        
    except Exception as e:
        logger.error(f"更新所有历史市场结构数据时出错: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    try:
        success = update_all_market_structure()
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n程序被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"程序发生错误: {e}")
        sys.exit(1) 