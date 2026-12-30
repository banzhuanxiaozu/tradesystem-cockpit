import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
import logging
import shutil
from tqdm import tqdm
import argparse # 引入参数解析
import traceback # 引入 traceback

# 兼容 numpy 2.x pickle 在 numpy 1.x 环境下的加载
from utils.numpy_pickle_compat import install_numpy_pickle_compat

install_numpy_pickle_compat()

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

    log_file = os.path.join(log_dir, f'update_market_structure_{datetime.now().strftime("%Y%m%d")}.log') # 修改日志文件名

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def cleanup_old_backups(directory, logger, max_backups=5):
    """清理旧的备份文件，只保留指定数量的最新备份。"""
    try:
        logger.info(f"开始清理旧的备份文件，将最多保留 {max_backups} 个。")
        if not os.path.isdir(directory):
            logger.warning(f"备份目录 '{directory}' 不存在，跳过清理。")
            return

        # 获取所有备份文件
        backup_files = [f for f in os.listdir(directory) if f.startswith('daily_market_structure_backup_') and f.endswith('.pkl')]
        
        # 如果备份文件数量不足，则无需清理
        if len(backup_files) <= max_backups:
            logger.info(f"当前备份文件数量 ({len(backup_files)}) 未超过限制，无需清理。")
            return

        # 按文件名排序，由于文件名包含时间戳，这相当于按时间排序
        backup_files.sort()
        
        # 计算要删除的文件数量
        num_to_delete = len(backup_files) - max_backups
        files_to_delete = backup_files[:num_to_delete]
        
        logger.info(f"找到 {len(backup_files)} 个备份，将删除最旧的 {num_to_delete} 个。")
        
        for filename in files_to_delete:
            file_path = os.path.join(directory, filename)
            try:
                os.remove(file_path)
                logger.info(f"已删除旧备份: {filename}")
            except OSError as e:
                logger.error(f"删除备份文件 {filename} 时出错: {e}")
                
    except Exception as e:
        logger.error(f"清理备份文件时发生未知错误: {e}")
        logger.error(traceback.format_exc())

def materialize_market_structure_symlink(file_path: str, logger) -> bool:
    """如果 market_structure 主文件是软链，替换为真实文件，避免 UI/脚本读取到旧备份。"""
    try:
        if not file_path or not os.path.islink(file_path):
            return True

        link_target = os.readlink(file_path)
        # 相对路径按所在目录解析
        if not os.path.isabs(link_target):
            link_target = os.path.join(os.path.dirname(file_path), link_target)

        if not os.path.isfile(link_target):
            logger.error(f"检测到市场结构文件为软链但目标不存在: {file_path} -> {link_target}")
            return False

        tmp_path = f"{file_path}.tmp_materialize"
        try:
            shutil.copy2(link_target, tmp_path)
            # 使用原子替换，确保最终 file_path 是“真实文件”而不是软链
            os.replace(tmp_path, file_path)
        finally:
            # 若 copy2 失败，清理临时文件
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        logger.warning(f"检测到市场结构主文件为软链，已替换为真实文件: {file_path} (来源: {link_target})")
        return True
    except Exception as e:
        logger.error(f"处理市场结构软链失败: {e}")
        logger.error(traceback.format_exc())
        return False

def update_market_structure(force_update=False):
    """
    更新市场结构数据。
    如果 force_update 为 True，则完全重新计算所有历史数据。
    否则，进行增量更新，从现有数据的最后一天开始重新计算，并添加新日期的数据。
    """
    logger = setup_logger()
    try:
        logger.info("开始更新市场结构数据...")
        if force_update:
            logger.info("参数 force_update=True，将执行全量重新计算。")
        else:
            logger.info("将执行增量更新（或首次全量计算）。")

        # 获取当前文件所在目录和数据目录
        config = Config()
        data_dir = config.DATA_PATH
        market_structure_dir = os.path.join(data_dir, 'market_structure')
        processed_dir = os.path.join(data_dir, "processed")
        market_structure_file = os.path.join(market_structure_dir, "daily_market_structure.pkl")

        # 若主文件被意外替换为软链（例如指向备份文件），先自愈，避免后续读取/备份逻辑异常
        if not materialize_market_structure_symlink(market_structure_file, logger):
            logger.error("无法修复 market_structure 主文件软链问题，退出。")
            return False

        # 初始化工具类
        data_loader = DataLoader(config)
        market_indicators = MarketIndicators(data_dir)

        # 获取最新交易日
        last_trading_date = data_loader.get_last_valid_trading_date()
        if not last_trading_date:
            logger.error("未能获取到最新的有效交易日，无法继续更新。")
            return False
        logger.info(f"最新的有效交易日: {last_trading_date.strftime('%Y-%m-%d')}")

        # 加载现有数据并确定起始日期
        existing_market_structure_df = None
        start_date = None # 计算起始日期 (YYYY-MM-DD 格式)

        if os.path.exists(market_structure_file) and not force_update:
            try:
                existing_market_structure_df = pd.read_pickle(market_structure_file)
                if not existing_market_structure_df.empty:
                    existing_market_structure_df['date'] = pd.to_datetime(existing_market_structure_df['date'])
                    last_existing_date = existing_market_structure_df['date'].max()
                    logger.info(f"找到现有市场结构数据，最新日期为: {last_existing_date.strftime('%Y-%m-%d')}")

                    # 修改判断条件：只有当现有数据严格比最新交易日还新时才跳过
                    if last_existing_date > last_trading_date:
                        logger.warning(f"现有数据日期 ({last_existing_date.strftime('%Y-%m-%d')}) 似乎比最新交易日 ({last_trading_date.strftime('%Y-%m-%d')}) 还新，将跳过更新。请检查数据源。")
                        # 仍然需要确保其他指标是最新的
                        logger.info("继续检查并更新其他市场指标...")
                        market_indicators.update_market_indicators(
                            force_recalculate=True  # 强制重新计算以确保最新数据，不传递preloaded_stock_data
                        )
                        logger.info("其他市场指标检查/更新完成。")
                        return True
                    # 如果等于或小于最新交易日，都需要设置 start_date 为最后存在的日期
                    elif last_existing_date == last_trading_date:
                         logger.info(f"现有数据最新日期与最新交易日相同 ({last_existing_date.strftime('%Y-%m-%d')})，将重新计算当天数据。")
                         start_date = last_existing_date.strftime('%Y-%m-%d')
                    else: # last_existing_date < last_trading_date
                        start_date = last_existing_date.strftime('%Y-%m-%d')
                        logger.info(f"将从现有数据的最后一天 {start_date} 开始增量计算（包含重新计算该天及之后的新日期）。")
                else:
                    logger.info("现有市场结构文件为空，将进行全量计算。")
                    start_date = None # 相当于全量
            except Exception as e:
                logger.warning(f"加载现有市场结构数据时出错: {e}。将执行全量计算。")
                existing_market_structure_df = None
                start_date = None # 出错则全量
        else:
            if force_update:
                 logger.info("强制全量更新，将忽略任何现有数据。")
                 start_date = None
            else:
                 logger.info("未找到现有市场结构数据文件，将进行首次全量计算。")
                 start_date = None

        # 获取行业数据
        logger.info("正在获取行业分类数据...")
        industry_stocks_df = get_industry_data()
        if industry_stocks_df is None:
            logger.error("获取行业数据失败")
            return False

        # 构建股票代码到行业的映射（供后续多个行业指标复用）
        stock_to_industry = {}
        all_industries = []
        try:
            if industry_stocks_df is not None and not industry_stocks_df.empty:
                code_series = industry_stocks_df.get('代码', pd.Series(dtype=str)).astype(str).str.strip()
                industry_series = industry_stocks_df.get('行业', pd.Series(dtype=str)).astype(str).str.strip()
                mask = code_series.ne('') & industry_series.ne('') & code_series.notna() & industry_series.notna()
                stock_to_industry = dict(zip(code_series[mask], industry_series[mask]))
                all_industries = sorted(industry_series[mask].unique().tolist())
        except Exception as map_err:
            logger.warning(f"构建股票行业映射失败，将继续执行（可能影响部分行业指标）: {map_err}")
            stock_to_industry = {}
            all_industries = []

        # 获取所有股票数据 (预加载)
        logger.info("正在加载股票数据...")
        stock_data = {}
        stock_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
        corrupted_files_count = 0
        corrupted_files_list = []

        for file in tqdm(stock_files, desc="加载股票数据"):
            stock_code = file.replace('_daily.pkl', '')
            file_path = os.path.join(processed_dir, file)
            try:
                df = pd.read_pickle(file_path)
                if df is not None and not df.empty:
                    stock_data[stock_code] = df
            except Exception as e:
                corrupted_files_count += 1
                corrupted_files_list.append(stock_code)
                # 不打印每个错误，避免日志过多
        if corrupted_files_count > 0:
             logger.warning(f"加载数据时跳过 {corrupted_files_count} 个损坏的文件。前10个: {', '.join(corrupted_files_list[:10])}{'...' if len(corrupted_files_list) > 10 else ''}")
        logger.info(f"成功加载 {len(stock_data)} 只股票的数据。")


        # 分析市场结构 (调用修改后的方法)
        logger.info(f"开始分析市场结构 (开始日期: {start_date or '所有'})...")
        analyzer = MarketStructureAnalyzer(data_dir)
        # force_recalculate 传递给 analyzer 用于内部判断是否需要参考 existing_dates
        new_structure_data_df = analyzer.analyze_daily_structure(
            industry_stocks_df,
            processed_dir,
            force_recalculate=force_update, # 如果强制更新，analyzer内部也会忽略existing_dates
            preloaded_stock_data=stock_data,
            start_date=start_date # 传递计算好的起始日期
        )

        if new_structure_data_df is None:
            logger.error("市场结构分析失败。")
            return False
        if new_structure_data_df.empty:
             logger.info("分析完成，但没有产生新的市场结构数据（可能所有日期已存在且未强制更新）。")
             # 检查是否真的需要更新，如果start_date当天数据没有变化，这里可能为空
             # 即使为空，也可能需要更新后续指标，所以继续执行
             updated_market_structure_df = existing_market_structure_df # 使用旧数据进行后续计算
             if updated_market_structure_df is None or updated_market_structure_df.empty:
                  logger.warning("没有新的结构数据，且无现有数据，无法继续。")
                  return False # 如果旧数据也没有，则无法继续
        else:
             logger.info(f"获得 {len(new_structure_data_df)} 条新计算的市场结构数据，日期范围: {new_structure_data_df['date'].min().strftime('%Y-%m-%d')} 至 {new_structure_data_df['date'].max().strftime('%Y-%m-%d')}")

             # 合并数据
             logger.info("合并新旧市场结构数据...")
             if existing_market_structure_df is not None and start_date is not None:
                 logger.info(f"增量更新模式：合并历史数据和新计算数据（分界日期：{start_date}）")
                 
                 # 数据完整性检查
                 logger.info(f"现有数据行数：{len(existing_market_structure_df)}")
                 logger.info(f"新计算数据行数：{len(new_structure_data_df)}")
                 
                 # 保留 start_date 之前的所有旧数据（不包含 start_date 当天）
                 start_date_dt = pd.to_datetime(start_date)
                 base_df = existing_market_structure_df[existing_market_structure_df['date'] < start_date_dt].copy()
                 logger.info(f"保留历史数据行数：{len(base_df)} (日期 < {start_date})")
                 
                 if len(base_df) > 0:
                     logger.info(f"历史数据日期范围：{base_df['date'].min().strftime('%Y-%m-%d')} 至 {base_df['date'].max().strftime('%Y-%m-%d')}")
                 
                 # 检查新数据的日期范围
                 if len(new_structure_data_df) > 0:
                     new_min_date = new_structure_data_df['date'].min()
                     new_max_date = new_structure_data_df['date'].max()
                     logger.info(f"新计算数据日期范围：{new_min_date.strftime('%Y-%m-%d')} 至 {new_max_date.strftime('%Y-%m-%d')}")
                     
                     # 边界检查：确保新数据的起始日期符合预期
                     if new_min_date < start_date_dt:
                         logger.warning(f"检测到异常：新计算数据的最小日期 ({new_min_date.strftime('%Y-%m-%d')}) 早于预期的起始日期 ({start_date})")
                     if new_min_date > start_date_dt:
                         logger.warning(f"检测到异常：新计算数据的最小日期 ({new_min_date.strftime('%Y-%m-%d')}) 晚于预期的起始日期 ({start_date})，可能存在数据缺失")
                 
                 # 合并数据
                 updated_market_structure_df = pd.concat([base_df, new_structure_data_df], ignore_index=True)
                 
                 # 数据重复检查
                 initial_count = len(updated_market_structure_df)
                 updated_market_structure_df = updated_market_structure_df.drop_duplicates(subset=['date']).reset_index(drop=True)
                 final_count = len(updated_market_structure_df)
                 if initial_count != final_count:
                     logger.warning(f"发现并移除了 {initial_count - final_count} 条重复日期数据")
                 
             else:
                 # 如果是首次计算、强制更新或加载旧数据失败，则新数据就是全部数据
                 logger.info("全量更新模式：使用新计算的数据作为完整数据")
                 updated_market_structure_df = new_structure_data_df

             # 确保按日期排序
             updated_market_structure_df = updated_market_structure_df.sort_values('date').reset_index(drop=True)
             
             # 最终数据完整性检查
             if len(updated_market_structure_df) > 0:
                 final_min_date = updated_market_structure_df['date'].min().strftime('%Y-%m-%d')
                 final_max_date = updated_market_structure_df['date'].max().strftime('%Y-%m-%d')
                 logger.info(f"最终合并数据：共 {len(updated_market_structure_df)} 条，日期范围: {final_min_date} 至 {final_max_date}")
                 
                 # 检查日期连续性
                 date_diff = updated_market_structure_df['date'].diff()
                 gaps = date_diff[date_diff > pd.Timedelta(days=7)]  # 检查超过7天的间隙
                 if len(gaps) > 0:
                     logger.warning(f"检测到 {len(gaps)} 个可能的日期间隙（>7天）")
             else:
                 logger.error("合并后数据为空！这是一个严重错误")


        # --- 计算衍生指标 (逻辑来自 update_all_market_structure.py) ---

        # 1. 计算行业高流动性起始日期 ('industry_liquidity_start_dates')
        logger.info("计算行业高流动性起始日期...")
        all_dates_industry_start_dates = {}
        current_industry_status = {}  # 格式: {行业: (是否满足条件, 起始日期)}
        high_liquidity_threshold = 10000000000 # 100亿
        
        # 关键修复：在增量更新时，从历史数据中恢复current_industry_status状态
        if existing_market_structure_df is not None and start_date is not None:
            logger.info(f"增量更新模式：从历史数据恢复行业高流动性状态（起始日期：{start_date}）")
            prev_data = existing_market_structure_df[existing_market_structure_df['date'] < pd.to_datetime(start_date)]
            
            if not prev_data.empty:
                # 获取start_date前最近的数据来恢复状态
                last_row = prev_data.iloc[-1]
                last_date = last_row['date']
                logger.info(f"基于历史数据最后日期 {last_date.strftime('%Y-%m-%d')} 恢复行业流动性状态")
                
                # 从最后一条记录的industry_amounts恢复状态
                if hasattr(last_row, 'industry_amounts') and isinstance(last_row.industry_amounts, dict):
                    for industry, amount in last_row.industry_amounts.items():
                        is_high_liquidity = amount > high_liquidity_threshold
                        if is_high_liquidity:
                            # 需要找到这个行业的起始日期
                            # 回溯查找起始日期
                            start_date_for_industry = None
                            for _, historical_row in prev_data.iloc[::-1].iterrows():  # 倒序查找
                                hist_amounts = historical_row.industry_amounts if isinstance(historical_row.industry_amounts, dict) else {}
                                hist_amount = hist_amounts.get(industry, 0)
                                if hist_amount <= high_liquidity_threshold:
                                    # 找到不满足条件的日期，起始日期是下一天
                                    break
                                start_date_for_industry = historical_row.date.strftime('%Y-%m-%d')
                            
                            # 如果没有找到中断点，说明在现有数据范围内一直满足条件
                            if start_date_for_industry is None:
                                start_date_for_industry = prev_data.iloc[0]['date'].strftime('%Y-%m-%d')
                            
                            current_industry_status[industry] = (True, start_date_for_industry)
                            logger.debug(f"恢复行业 {industry} 高流动性状态：起始日期={start_date_for_industry}")
                        else:
                            current_industry_status[industry] = (False, None)
                
                logger.info(f"成功恢复 {len([k for k, (status, _) in current_industry_status.items() if status])} 个行业的高流动性状态")
            else:
                logger.warning("未找到历史数据进行状态恢复，将从空状态开始计算")
        else:
            logger.info("全量计算模式：从空状态开始计算行业高流动性起始日期")

        for row in tqdm(updated_market_structure_df.itertuples(index=False), total=len(updated_market_structure_df), desc="计算流动性起始日"):
            date = row.date
            date_str = date.strftime('%Y-%m-%d')
            industry_amounts = row.industry_amounts if isinstance(row.industry_amounts, dict) else {}

            current_date_start_dates = {}
            all_industries_in_date = set(industry_amounts.keys())
            processed_industries = set()

            # 处理当天有数据的行业
            for industry, amount in industry_amounts.items():
                is_high_liquidity = amount > high_liquidity_threshold
                current_status, start_date_for_industry = current_industry_status.get(industry, (False, None))

                if is_high_liquidity:
                    if not current_status:
                        start_date_for_industry = date_str # 新的开始
                    current_industry_status[industry] = (True, start_date_for_industry)
                else:
                    current_industry_status[industry] = (False, None) # 不满足，重置

                # 记录当天的起始日期
                if current_industry_status[industry][0]:
                     current_date_start_dates[industry] = current_industry_status[industry][1]
                else:
                     current_date_start_dates[industry] = '/' # 用斜杠表示不满足或中断
                processed_industries.add(industry)

            # 处理当天没有成交额记录的行业（它们之前可能满足条件，现在需要重置）
            industries_to_reset = set(current_industry_status.keys()) - processed_industries
            for industry in industries_to_reset:
                 # 只有当行业之前是True时才需要重置并记录'/'
                 if current_industry_status[industry][0]:
                     current_industry_status[industry] = (False, None)
                 # 无论如何，当天这个行业没有数据，所以起始日期标记为'/'
                 current_date_start_dates[industry] = '/'


            all_dates_industry_start_dates[date_str] = current_date_start_dates

        # 添加列到 DataFrame (使用 map 提高效率)
        date_str_series = updated_market_structure_df['date'].dt.strftime('%Y-%m-%d')
        mapped_start_dates = date_str_series.map(all_dates_industry_start_dates)
        updated_market_structure_df['industry_liquidity_start_dates'] = mapped_start_dates.apply(
            lambda x: x if isinstance(x, dict) else {}
        )
        logger.info("行业高流动性起始日期计算完成并添加。")

        # 2. 计算行业 Top10+100亿 起始日期 ('industry_top10_liquidity_start_dates')
        logger.info("计算行业 Top10+100亿 起始日期...")
        all_dates_top10_start_dates = {}
        current_top10_status = {}  # 格式: {行业: (是否满足条件, 起始日期)}
        
        # 关键修复：在增量更新时，从历史数据中恢复current_top10_status状态
        if existing_market_structure_df is not None and start_date is not None:
            logger.info(f"增量更新模式：从历史数据恢复行业 Top10+100亿 状态（起始日期：{start_date}）")
            prev_data = existing_market_structure_df[existing_market_structure_df['date'] < pd.to_datetime(start_date)]
            
            if not prev_data.empty:
                # 获取start_date前最近的数据来恢复状态
                last_row = prev_data.iloc[-1]
                last_date = last_row['date']
                logger.info(f"基于历史数据最后日期 {last_date.strftime('%Y-%m-%d')} 恢复行业 Top10+100亿 状态")
                
                # 从最后一条记录的industry_amounts恢复状态
                if hasattr(last_row, 'industry_amounts') and isinstance(last_row.industry_amounts, dict):
                    # 计算最后一天的排名
                    last_sorted = sorted(last_row.industry_amounts.items(), key=lambda x: x[1], reverse=True)
                    last_top10 = {ind for ind, _ in last_sorted[:10]}
                    
                    for industry, amount in last_row.industry_amounts.items():
                        is_qualified = amount > high_liquidity_threshold and industry in last_top10
                        if is_qualified:
                            # 需要找到这个行业的起始日期
                            # 回溯查找起始日期
                            start_date_for_industry = None
                            for _, historical_row in prev_data.iloc[::-1].iterrows():  # 倒序查找
                                hist_amounts = historical_row.industry_amounts if isinstance(historical_row.industry_amounts, dict) else {}
                                hist_sorted = sorted(hist_amounts.items(), key=lambda x: x[1], reverse=True)
                                hist_top10 = {ind for ind, _ in hist_sorted[:10]}
                                hist_amount = hist_amounts.get(industry, 0)
                                hist_qualified = hist_amount > high_liquidity_threshold and industry in hist_top10
                                if not hist_qualified:
                                    # 找到不满足条件的日期，起始日期是下一天
                                    break
                                start_date_for_industry = historical_row.date.strftime('%Y-%m-%d')
                            
                            # 如果没有找到中断点，说明在现有数据范围内一直满足条件
                            if start_date_for_industry is None:
                                start_date_for_industry = prev_data.iloc[0]['date'].strftime('%Y-%m-%d')
                            
                            current_top10_status[industry] = (True, start_date_for_industry)
                            logger.debug(f"恢复行业 {industry} Top10+100亿状态：起始日期={start_date_for_industry}")
                        else:
                            current_top10_status[industry] = (False, None)
                
                logger.info(f"成功恢复 {len([k for k, (status, _) in current_top10_status.items() if status])} 个行业的 Top10+100亿 状态")
            else:
                logger.warning("未找到历史数据进行状态恢复，将从空状态开始计算")
        else:
            logger.info("全量计算模式：从空状态开始计算行业 Top10+100亿 起始日期")

        for row in tqdm(updated_market_structure_df.itertuples(index=False), total=len(updated_market_structure_df), desc="计算Top10+100亿起始日"):
            date = row.date
            date_str = date.strftime('%Y-%m-%d')
            industry_amounts = row.industry_amounts if isinstance(row.industry_amounts, dict) else {}

            # 计算当日行业排名（按成交额降序）
            sorted_industries = sorted(industry_amounts.items(), key=lambda x: x[1], reverse=True)
            top10_industries = {ind for ind, _ in sorted_industries[:10]}

            current_date_top10_starts = {}
            all_industries_in_date = set(industry_amounts.keys())
            processed_industries = set()

            # 处理当天有数据的行业
            for industry, amount in industry_amounts.items():
                # 双重条件：成交额>100亿 且 排名前10
                is_qualified = amount > high_liquidity_threshold and industry in top10_industries
                current_status, start_date_for_industry = current_top10_status.get(industry, (False, None))

                if is_qualified:
                    if not current_status:
                        start_date_for_industry = date_str # 新的开始
                    current_top10_status[industry] = (True, start_date_for_industry)
                else:
                    current_top10_status[industry] = (False, None) # 不满足，重置

                # 记录当天的起始日期
                if current_top10_status[industry][0]:
                     current_date_top10_starts[industry] = current_top10_status[industry][1]
                else:
                     current_date_top10_starts[industry] = '/' # 用斜杠表示不满足或中断
                processed_industries.add(industry)

            # 处理当天没有成交额记录的行业（它们之前可能满足条件，现在需要重置）
            industries_to_reset = set(current_top10_status.keys()) - processed_industries
            for industry in industries_to_reset:
                 # 只有当行业之前是True时才需要重置并记录'/'
                 if current_top10_status[industry][0]:
                     current_top10_status[industry] = (False, None)
                 # 无论如何，当天这个行业没有数据，所以起始日期标记为'/'
                 current_date_top10_starts[industry] = '/'

            all_dates_top10_start_dates[date_str] = current_date_top10_starts

        # 添加列到 DataFrame (使用 map 提高效率)
        mapped_top10_start_dates = date_str_series.map(all_dates_top10_start_dates)
        updated_market_structure_df['industry_top10_liquidity_start_dates'] = mapped_top10_start_dates.apply(
            lambda x: x if isinstance(x, dict) else {}
        )
        logger.info("行业 Top10+100亿 起始日期计算完成并添加。")

        # 备份旧的pkl文件，以防万一
        if os.path.exists(market_structure_file):
             backup_file = os.path.join(market_structure_dir, f"daily_market_structure_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl")
             try:
                 os.rename(market_structure_file, backup_file)
                 logger.info(f"旧的市场结构数据已备份到: {backup_file}")
                 # 成功备份后，清理旧的备份文件
                 cleanup_old_backups(market_structure_dir, logger, max_backups=5)
             except OSError as e:
                 logger.error(f"备份旧的市场结构文件失败: {e}")

        # 暂存市场结构数据，稍后统一保存
        logger.info("市场结构基础数据计算完成，继续计算衍生指标...")


        # 3. 计算行业持续天数 ('industry_durations')
        logger.info("重新计算行业持续天数 (基于高流动性)...")
        try:
            # 这个方法应该读取刚保存的 market_structure_file 来计算
            # 或者更好的是，直接传递 updated_market_structure_df
            # 如果是强制更新，则强制全量重新计算持续天数；否则增量更新
            durations_df = market_indicators.calculate_high_liquidity_industry_durations(
                updated_market_structure_df, 
                force_recalculate=force_update
            )
            if durations_df is not None and not durations_df.empty:
                market_indicators.save_high_liquidity_industry_durations(durations_df)

                # 将持续天数添加到主 DataFrame 中
                logger.info("将持续天数数据添加到市场结构数据框中...")
                # 超级优化版本：完全向量化操作，避免所有循环
                if not durations_df.empty and all(col in durations_df.columns for col in ['date', 'industry', 'duration']):
                    import time
                    start_time = time.time()
                    
                    logger.info("使用完全向量化方法合并持续天数数据...")
                    
                    # 筛选出有效的持续天数记录（> 0）
                    valid_durations = durations_df[
                        (durations_df['duration'].notna()) & 
                        (durations_df['duration'] > 0)
                    ].copy()
                    
                    if not valid_durations.empty:
                        # 超级优化：使用pandas的向量化操作构建字典
                        logger.info("使用向量化方法构建持续天数查找结构...")
                        
                        # 将日期转换为字符串进行统一处理
                        valid_durations['date_str'] = valid_durations['date'].dt.strftime('%Y-%m-%d')
                        updated_market_structure_df['date_str'] = updated_market_structure_df['date'].dt.strftime('%Y-%m-%d')
                        
                        # 构建高效查找结构：使用pandas的groupby生成嵌套字典
                        duration_lookup = (
                            valid_durations.groupby('date_str')
                            .apply(lambda x: dict(zip(x['industry'], x['duration'].astype(int))))
                            .to_dict()
                        )
                        
                        logger.info(f"构建完成，包含 {len(duration_lookup)} 个日期的持续天数数据")
                        
                        # 超级向量化处理：使用pandas内置方法批量处理
                        def batch_get_durations(row):
                            """批量获取持续天数的超高效函数"""
                            date_str = row['date_str']
                            industries = row['industry_amounts'].keys() if isinstance(row['industry_amounts'], dict) else []
                            
                            # 使用get方法快速获取日期对应的持续天数字典
                            date_durations = duration_lookup.get(date_str, {})
                            
                            # 使用字典推导式快速构建结果
                            return {industry: date_durations[industry] 
                                   for industry in industries 
                                   if industry in date_durations}
                        
                        logger.info("开始批量向量化处理...")
                        
                        # 使用更高效的向量化处理
                        updated_market_structure_df['industry_durations'] = updated_market_structure_df.apply(
                            batch_get_durations, axis=1
                        )
                        
                        # 清理临时列
                        updated_market_structure_df = updated_market_structure_df.drop(columns=['date_str'])
                        
                    else:
                        logger.warning("未找到有效的持续天数记录（duration > 0）")
                        updated_market_structure_df['industry_durations'] = [{}] * len(updated_market_structure_df)
                    
                    end_time = time.time()
                    logger.info(f"持续天数数据合并完成，耗时: {end_time - start_time:.2f} 秒")

                else:
                     logger.warning("计算出的持续天数 DataFrame 格式不正确或为空，无法添加到主数据框。")
                     updated_market_structure_df['industry_durations'] = [{}] * len(updated_market_structure_df) # 添加空字典


                # 持续天数已添加到内存中的DataFrame
                logger.info("行业持续天数计算完成并添加到内存数据。")

                # 打印最新信息 (基于高流动性)
                latest_date_dur = durations_df['date'].max()
                latest_data = durations_df[durations_df['date'] == latest_date_dur]
                latest_high_liq = latest_data[latest_data['is_high_liquidity']].sort_values('amount', ascending=False)

                logger.info(f"最新日期 ({latest_date_dur.strftime('%Y-%m-%d')}) 高流动性行业持续天数:")
                if not latest_high_liq.empty:
                     log_lines = []
                     for _, row in latest_high_liq.head(10).iterrows():
                         log_lines.append(f"  行业: {row['industry']}, 成交额: {row['amount']/1e8:.2f}亿, 持续 {row['duration']} 天")
                     if len(latest_high_liq) > 10:
                         log_lines.append(f"  ... (共 {len(latest_high_liq)} 个高流动性行业)")
                     logger.info("\\n".join(log_lines))
                else:
                     logger.info("  (无)")


            else:
                logger.warning("未能计算出行业持续天数数据。")

        except Exception as e:
            logger.error(f"计算或添加行业持续天数时出错: {e}")
            logger.error(traceback.format_exc())
            # 不中断，继续执行后续步骤

        # 4. 计算行业拥挤度（总成交额口径）与行业趋势拥挤度（趋势成交额口径）
        logger.info("计算行业拥挤度（总成交额口径）与行业趋势拥挤度（趋势成交额口径）...")
        try:
            # 4.1 先计算趋势口径（便于复用/迁移旧版 industry_crowding.pkl 作为趋势口径）
            trend_crowding_df = market_indicators.calculate_industry_trend_crowding(
                updated_market_structure_df,
                force_recalculate=force_update
            )
            if trend_crowding_df is not None and not trend_crowding_df.empty:
                market_indicators.save_industry_trend_crowding(trend_crowding_df)

                logger.info("将行业趋势拥挤度数据添加到市场结构数据框中...")
                date_industry_trend_crowding = {}
                for date, group in trend_crowding_df.groupby('date'):
                    date_str = date.strftime('%Y-%m-%d') if isinstance(date, pd.Timestamp) else date
                    date_industry_trend_crowding[date_str] = dict(zip(group['industry'], group['crowding']))

                date_str_series_trend_crowding = updated_market_structure_df['date'].dt.strftime('%Y-%m-%d')
                mapped_trend_crowding = date_str_series_trend_crowding.map(date_industry_trend_crowding)
                updated_market_structure_df['industry_trend_crowding'] = mapped_trend_crowding.apply(
                    lambda x: x if isinstance(x, dict) else {}
                )
                logger.info("行业趋势拥挤度计算完成并添加到内存数据。")
            else:
                logger.warning("未能计算出行业趋势拥挤度数据。")
                updated_market_structure_df['industry_trend_crowding'] = [{}] * len(updated_market_structure_df)

            # 4.2 再计算总成交额口径的行业拥挤度
            crowding_df = market_indicators.calculate_industry_crowding(
                updated_market_structure_df,
                force_recalculate=force_update
            )
            if crowding_df is not None and not crowding_df.empty:
                market_indicators.save_industry_crowding(crowding_df)

                logger.info("将行业拥挤度数据添加到市场结构数据框中...")
                date_industry_crowding = {}
                for date, group in crowding_df.groupby('date'):
                    date_str = date.strftime('%Y-%m-%d') if isinstance(date, pd.Timestamp) else date
                    date_industry_crowding[date_str] = dict(zip(group['industry'], group['crowding']))

                date_str_series_crowding = updated_market_structure_df['date'].dt.strftime('%Y-%m-%d')
                mapped_crowding = date_str_series_crowding.map(date_industry_crowding)
                updated_market_structure_df['industry_crowding'] = mapped_crowding.apply(
                    lambda x: x if isinstance(x, dict) else {}
                )
                logger.info("行业拥挤度计算完成并添加到内存数据。")
            else:
                logger.warning("未能计算出行业拥挤度数据。")
                updated_market_structure_df['industry_crowding'] = [{}] * len(updated_market_structure_df)

        except Exception as e:
            logger.error(f"计算行业拥挤度相关指标时出错: {e}")
            logger.error(traceback.format_exc())
            updated_market_structure_df['industry_crowding'] = [{}] * len(updated_market_structure_df)
            updated_market_structure_df['industry_trend_crowding'] = [{}] * len(updated_market_structure_df)

        # 5. 计算行业自由流通市值占比及5年分位 ('industry_free_float_mv_ratio' / 'industry_free_float_mv_pctile_5y')
        logger.info("计算行业自由流通市值占比及5年分位...")
        try:
            free_float_ratio_df = market_indicators.calculate_industry_free_float_mv_ratio(
                stock_data_dict=stock_data,
                industry_data=industry_stocks_df,
                lookback_days=1260,
                force_recalculate=force_update
            )
            if free_float_ratio_df is not None and not free_float_ratio_df.empty:
                market_indicators.save_industry_free_float_mv_ratio(free_float_ratio_df)

                ratio_dict = {}
                pctile_dict = {}
                for date, group in free_float_ratio_df.groupby('date'):
                    date_str = date.strftime('%Y-%m-%d') if isinstance(date, pd.Timestamp) else str(date)
                    ratio_dict[date_str] = dict(zip(group['industry'], group['ratio']))
                    pctile_dict[date_str] = dict(zip(group['industry'], group['ratio_pctile_5y']))

                date_str_series_free = updated_market_structure_df['date'].dt.strftime('%Y-%m-%d')
                # 注意：Series.fillna({}) 会被当作“映射字典”，不会把 NaN 替换成空 dict
                mapped_ratio = date_str_series_free.map(ratio_dict)
                updated_market_structure_df['industry_free_float_mv_ratio'] = mapped_ratio.apply(lambda x: x if isinstance(x, dict) else {})
                mapped_pctile = date_str_series_free.map(pctile_dict)
                updated_market_structure_df['industry_free_float_mv_pctile_5y'] = mapped_pctile.apply(lambda x: x if isinstance(x, dict) else {})

                logger.info("行业自由流通市值占比指标计算完成并添加到内存数据。")
            else:
                logger.warning("未能计算出行业自由流通市值占比数据。")
                updated_market_structure_df['industry_free_float_mv_ratio'] = [{}] * len(updated_market_structure_df)
                updated_market_structure_df['industry_free_float_mv_pctile_5y'] = [{}] * len(updated_market_structure_df)
        except Exception as e:
            logger.error(f"计算行业自由流通市值占比时出错: {e}")
            logger.error(traceback.format_exc())
            updated_market_structure_df['industry_free_float_mv_ratio'] = [{}] * len(updated_market_structure_df)
            updated_market_structure_df['industry_free_float_mv_pctile_5y'] = [{}] * len(updated_market_structure_df)

        # 6. 计算行业趋势流动性比例 ('industry_trend_liquidity_ratio')
        logger.info("计算行业趋势流动性比例...")
        try:
            # 计算行业趋势流动性比例
            ratio_df = market_indicators.calculate_industry_trend_liquidity_ratio(
                updated_market_structure_df, 
                force_recalculate=force_update
            )
            if ratio_df is not None and not ratio_df.empty:
                # 保存比例数据
                market_indicators.save_industry_trend_liquidity_ratio(ratio_df)
                
                # 将比例数据添加到市场结构数据框中
                # 按日期和行业组织数据，构建嵌套字典格式
                date_industry_ratios = {}
                for _, row in ratio_df.iterrows():
                    date_str = row['date'].strftime('%Y-%m-%d') if isinstance(row['date'], pd.Timestamp) else str(row['date'])
                    if date_str not in date_industry_ratios:
                        date_industry_ratios[date_str] = {}
                    date_industry_ratios[date_str][row['industry']] = row['trend_liquidity_ratio']
                
                # 为market_structure_df添加industry_trend_liquidity_ratio字段
                date_str_series_ratio = updated_market_structure_df['date'].dt.strftime('%Y-%m-%d')
                mapped_trend_liquidity_ratio = date_str_series_ratio.map(date_industry_ratios)
                updated_market_structure_df['industry_trend_liquidity_ratio'] = mapped_trend_liquidity_ratio.apply(
                    lambda x: x if isinstance(x, dict) else {}
                )
                
                logger.info("行业趋势流动性比例计算完成并添加到内存数据。")
                
            else:
                logger.warning("未能计算出行业趋势流动性比例数据。")
                # 添加空的比例列
                updated_market_structure_df['industry_trend_liquidity_ratio'] = [{}] * len(updated_market_structure_df)
                
        except Exception as e:
            logger.error(f"计算行业趋势流动性比例时出错: {e}")
            logger.error(traceback.format_exc())
            # 如果出错，添加空的比例列
            updated_market_structure_df['industry_trend_liquidity_ratio'] = [{}] * len(updated_market_structure_df)

        # 7. 计算行业趋势个股数量 ('industry_trend_stock_counts')
        logger.info("计算行业趋势个股数量...")
        try:
            trend_count_df = market_indicators.calculate_industry_trend_stock_count(
                updated_market_structure_df,
                force_recalculate=force_update
            )
            if trend_count_df is not None and not trend_count_df.empty:
                market_indicators.save_industry_trend_stock_count(trend_count_df)

                date_industry_counts = {}
                for _, row in trend_count_df.iterrows():
                    date_value = row['date']
                    date_str = date_value.strftime('%Y-%m-%d') if isinstance(date_value, pd.Timestamp) else str(date_value)
                    if date_str not in date_industry_counts:
                        date_industry_counts[date_str] = {}
                    count_value = row.get('trend_stock_count', 0)
                    if pd.isna(count_value):
                        count_value = 0
                    try:
                        count_value = int(count_value)
                    except (TypeError, ValueError):
                        count_value = 0
                    date_industry_counts[date_str][row['industry']] = count_value

                date_str_series_counts = updated_market_structure_df['date'].dt.strftime('%Y-%m-%d')
                mapped_counts = date_str_series_counts.map(date_industry_counts)
                updated_market_structure_df['industry_trend_stock_counts'] = mapped_counts.apply(lambda x: x if isinstance(x, dict) else {})

                logger.info("行业趋势个股数量计算完成并添加到内存数据。")
            else:
                logger.warning("未能计算出行业趋势个股数量数据。")
                if 'industry_trend_stock_counts' in updated_market_structure_df.columns:
                    updated_market_structure_df['industry_trend_stock_counts'] = updated_market_structure_df['industry_trend_stock_counts'].apply(
                        lambda x: x if isinstance(x, dict) else {}
                    )
                else:
                    updated_market_structure_df['industry_trend_stock_counts'] = [{} for _ in range(len(updated_market_structure_df))]
        except Exception as e:
            logger.error(f"计算行业趋势个股数量时出错: {e}")
            logger.error(traceback.format_exc())
            if 'industry_trend_stock_counts' in updated_market_structure_df.columns:
                updated_market_structure_df['industry_trend_stock_counts'] = updated_market_structure_df['industry_trend_stock_counts'].apply(
                    lambda x: x if isinstance(x, dict) else {}
                )
            else:
                updated_market_structure_df['industry_trend_stock_counts'] = [{} for _ in range(len(updated_market_structure_df))]

        # 8. 计算行业突破个股数量 ('industry_breakthrough_counts')
        # 参考 market_structure_viewer.py 的 get_industry_breakthrough_count 方法
        # 优化版本：只遍历一次所有股票数据，复杂度从 O(日期数×股票数) 降为 O(股票数)
        logger.info("计算行业突破个股数量（优化版）...")
        try:
            from collections import defaultdict

            # 构建股票代码到行业的映射
            stock_to_industry = {}
            if industry_stocks_df is not None and not industry_stocks_df.empty:
                for _, row in industry_stocks_df.iterrows():
                    code = str(row.get('代码', '')).strip()
                    industry = row.get('行业', '')
                    if code and industry:
                        stock_to_industry[code] = industry

            # 一次遍历所有股票，提取所有突破信号
            date_industry_breakthrough = defaultdict(lambda: defaultdict(int))

            for stock_code, stock_df in tqdm(stock_data.items(), desc="计算行业突破数"):
                # 获取该股票所属行业
                industry = stock_to_industry.get(stock_code)
                if not industry:
                    continue

                # 检查是否有启动突破信号列
                if '启动突破信号' not in stock_df.columns:
                    continue

                # 使用向量化操作找出所有有突破信号的日期
                signal_col = stock_df['启动突破信号']
                breakthrough_mask = signal_col.notna() & (signal_col > 0)
                breakthrough_dates = stock_df.index[breakthrough_mask]

                # 汇总到日期-行业字典
                for date_idx in breakthrough_dates:
                    if isinstance(date_idx, pd.Timestamp):
                        date_str = date_idx.strftime('%Y-%m-%d')
                    else:
                        date_str = str(date_idx)[:10]  # 取前10个字符作为日期
                    date_industry_breakthrough[date_str][industry] += 1

            # 转换为普通字典
            date_industry_breakthrough = {k: dict(v) for k, v in date_industry_breakthrough.items()}

            # 映射到 DataFrame
            date_str_series_bt = updated_market_structure_df['date'].dt.strftime('%Y-%m-%d')
            updated_market_structure_df['industry_breakthrough_counts'] = date_str_series_bt.map(
                lambda d: date_industry_breakthrough.get(d, {})
            )

            # 统计总体情况
            total_breakthrough_days = sum(1 for d in date_industry_breakthrough.values() if sum(d.values()) > 0)
            total_dates = len(updated_market_structure_df['date'].unique())
            logger.info(f"行业突破个股数量计算完成，共 {total_dates} 个日期，{total_breakthrough_days} 个日期有突破信号。")

        except Exception as e:
            logger.error(f"计算行业突破个股数量时出错: {e}")
            logger.error(traceback.format_exc())
            # 如果出错，添加空的突破数列
            updated_market_structure_df['industry_breakthrough_counts'] = [{}] * len(updated_market_structure_df)

        # 9. 计算行业5日动能 ('industry_momentum_5d')
        logger.info("计算行业5日动能...")
        try:
            # 计算行业5日动能
            momentum_df = market_indicators.calculate_industry_momentum_5d(
                stock_data,  # 使用预加载的stock_data
                force_recalculate=force_update
            )
            if momentum_df is not None and not momentum_df.empty:
                # 保存动能数据
                market_indicators.save_industry_momentum_5d(momentum_df)
                
                # 将动能数据添加到市场结构数据框中
                # 按日期和行业组织数据，构建嵌套字典格式
                date_industry_momentum = {}
                for _, row in momentum_df.iterrows():
                    date_str = row['date'].strftime('%Y-%m-%d') if isinstance(row['date'], pd.Timestamp) else str(row['date'])
                    if date_str not in date_industry_momentum:
                        date_industry_momentum[date_str] = {}
                    date_industry_momentum[date_str][row['industry']] = row['momentum_5d']
                
                # 为market_structure_df添加industry_momentum_5d字段
                date_str_series_momentum = updated_market_structure_df['date'].dt.strftime('%Y-%m-%d')
                mapped_momentum = date_str_series_momentum.map(date_industry_momentum)
                updated_market_structure_df['industry_momentum_5d'] = mapped_momentum.apply(
                    lambda x: x if isinstance(x, dict) else {}
                )
                
                logger.info("行业5日动能计算完成并添加到内存数据。")
                
            else:
                logger.warning("未能计算出行业5日动能数据。")
                # 添加空的动能列
                updated_market_structure_df['industry_momentum_5d'] = [{}] * len(updated_market_structure_df)
                
        except Exception as e:
            logger.error(f"计算行业5日动能时出错: {e}")
            logger.error(traceback.format_exc())
            # 如果出错，添加空的动能列
            updated_market_structure_df['industry_momentum_5d'] = [{}] * len(updated_market_structure_df)

        # 10. 计算行业短期趋势成交额 ('industry_short_trend_amounts')
        # 短期趋势定义：MA5 向上（MA5.diff()>0）且 收盘 > MA10
        logger.info("计算行业短期趋势成交额（MA5向上且收盘>MA10）...")
        try:
            if updated_market_structure_df is None or updated_market_structure_df.empty:
                logger.warning("市场结构数据为空，跳过行业短期趋势成交额计算。")
            elif not stock_data:
                logger.warning("未加载到股票数据，跳过行业短期趋势成交额计算。")
                updated_market_structure_df['industry_short_trend_amounts'] = [{}] * len(updated_market_structure_df)
            elif not stock_to_industry:
                logger.warning("股票-行业映射为空，跳过行业短期趋势成交额计算。")
                updated_market_structure_df['industry_short_trend_amounts'] = [{}] * len(updated_market_structure_df)
            else:
                # 若历史数据中不存在该列，则进行一次性全量回填；否则按增量日期范围更新
                need_full_backfill = force_update or ('industry_short_trend_amounts' not in updated_market_structure_df.columns)
                calc_start_dt = None
                if not need_full_backfill and start_date:
                    try:
                        calc_start_dt = pd.to_datetime(start_date)
                    except Exception:
                        calc_start_dt = None

                # 质量兜底：如果已有列但最新日期的短期成交额占比异常偏低，视为历史计算口径/数据缺陷，强制全量回填一次
                if (
                    not need_full_backfill
                    and 'industry_short_trend_amounts' in updated_market_structure_df.columns
                    and 'industry_total_amounts' in updated_market_structure_df.columns
                ):
                    try:
                        latest_row = updated_market_structure_df.iloc[-1]
                        existing_short = latest_row.get('industry_short_trend_amounts', {})
                        existing_total = latest_row.get('industry_total_amounts', {})

                        short_sum = sum(existing_short.values()) if isinstance(existing_short, dict) else 0.0
                        total_sum = sum(existing_total.values()) if isinstance(existing_total, dict) else 0.0

                        if total_sum > 0:
                            short_ratio = short_sum / total_sum
                            if short_ratio < 0.01:
                                logger.info(
                                    "检测到最新日期短期趋势成交额占比异常偏低(%.4f)，将执行一次性全量回填。",
                                    short_ratio,
                                )
                                need_full_backfill = True
                                calc_start_dt = None
                    except Exception:
                        # 兜底检查失败不影响主流程
                        pass

                # 如果列存在但出现非字典/缺失，也视为需要回填（避免旧文件导致 UI 空白）
                if not need_full_backfill and 'industry_short_trend_amounts' in updated_market_structure_df.columns:
                    try:
                        non_dict_mask = ~updated_market_structure_df['industry_short_trend_amounts'].apply(lambda x: isinstance(x, dict))
                        if bool(non_dict_mask.any()):
                            logger.info("检测到 industry_short_trend_amounts 存在非字典值，将执行一次性全量回填。")
                            need_full_backfill = True
                            calc_start_dt = None
                    except Exception:
                        # apply 失败则不强行回填，避免中断
                        pass

                # 计算目标日期集合（增量模式下仅计算起始日期及之后；全量则计算全部日期）
                target_dates = pd.to_datetime(updated_market_structure_df['date'], errors='coerce')
                target_dates = target_dates.dropna().sort_values().unique()
                if not need_full_backfill and calc_start_dt is not None:
                    target_dates = target_dates[target_dates >= calc_start_dt]

                if len(target_dates) == 0:
                    logger.warning("未找到需要计算的目标日期，跳过行业短期趋势成交额计算。")
                else:
                    date_index = pd.DatetimeIndex(target_dates)
                    industry_list = all_industries if all_industries else sorted(set(stock_to_industry.values()))
                    industry_to_idx = {ind: i for i, ind in enumerate(industry_list)}
                    amount_matrix = np.zeros((len(date_index), len(industry_list)), dtype=np.float64)

                    # 逐股票聚合到 (date, industry) 矩阵，避免构建超大中间 DataFrame
                    for stock_code, stock_df in tqdm(stock_data.items(), desc="计算行业短期趋势成交额"):
                        industry = stock_to_industry.get(stock_code)
                        if not industry or industry not in industry_to_idx:
                            continue
                        if stock_df is None or stock_df.empty:
                            continue

                        price_col = '收盘' if '收盘' in stock_df.columns else ('close' if 'close' in stock_df.columns else None)
                        required_cols = ['成交额', price_col] if price_col else []
                        if not required_cols or any(col not in stock_df.columns for col in required_cols):
                            continue

                        try:
                            idx = stock_df.index
                            if not isinstance(idx, pd.DatetimeIndex):
                                idx = pd.to_datetime(idx, errors='coerce')
                            if idx is None or getattr(idx, 'empty', False):
                                continue

                            price = pd.to_numeric(stock_df[price_col], errors='coerce')
                            amt = pd.to_numeric(stock_df['成交额'], errors='coerce')

                            # 使用价格序列即时计算 MA5/MA10，避免依赖历史文件中可能缺失/为 NaN 的 MA10 列
                            ma5 = price.rolling(5, min_periods=1).mean()
                            ma10 = price.rolling(10, min_periods=1).mean()

                            ma5_up = ma5.diff() > 0
                            short_mask = ma5_up & (price > ma10) & amt.notna()
                            if calc_start_dt is not None:
                                short_mask = short_mask & (idx >= calc_start_dt)

                            if not bool(getattr(short_mask, 'any', lambda: False)()):
                                continue

                            masked_dates = idx[short_mask.to_numpy(dtype=bool)]
                            date_pos = date_index.get_indexer(masked_dates)
                            valid = date_pos >= 0
                            if not bool(valid.any()):
                                continue

                            date_pos = date_pos[valid]
                            amt_values = amt[short_mask].to_numpy(dtype=np.float64, na_value=0.0)[valid]
                            col_idx = industry_to_idx[industry]
                            np.add.at(amount_matrix[:, col_idx], date_pos, amt_values)
                        except Exception:
                            # 单股票失败不影响整体
                            continue

                    # 组装为 date_str -> {industry: amount} 字典
                    date_industry_short_amounts = {}
                    for i, dt in enumerate(date_index):
                        # 使用固定行业顺序，UI 侧会再排序
                        date_industry_short_amounts[dt.strftime('%Y-%m-%d')] = dict(
                            zip(industry_list, amount_matrix[i, :].tolist())
                        )

                    # 若列不存在，先初始化为空字典列
                    if 'industry_short_trend_amounts' not in updated_market_structure_df.columns:
                        updated_market_structure_df['industry_short_trend_amounts'] = [{}] * len(updated_market_structure_df)

                    # 将计算结果写回（全量/增量）
                    date_str_series_short = updated_market_structure_df['date'].dt.strftime('%Y-%m-%d')
                    computed_date_set = set(date_industry_short_amounts.keys())
                    old_values = updated_market_structure_df['industry_short_trend_amounts'].tolist()
                    new_values = []
                    for date_str, old_val in zip(date_str_series_short.tolist(), old_values):
                        if date_str in computed_date_set:
                            new_values.append(date_industry_short_amounts[date_str])
                        else:
                            new_values.append(old_val if isinstance(old_val, dict) else {})
                    updated_market_structure_df['industry_short_trend_amounts'] = new_values

                    latest_date_str = max(computed_date_set) if computed_date_set else None
                    if latest_date_str:
                        latest_dict = date_industry_short_amounts.get(latest_date_str, {})
                        top5 = sorted(latest_dict.items(), key=lambda x: x[1], reverse=True)[:5]
                        logger.info(f"行业短期趋势成交额已更新，最新日期 {latest_date_str} Top5: {top5}")
                    else:
                        logger.info("行业短期趋势成交额计算完成，但未生成有效日期结果。")

        except Exception as e:
            logger.error(f"计算行业短期趋势成交额时出错: {e}")
            logger.error(traceback.format_exc())
            try:
                updated_market_structure_df['industry_short_trend_amounts'] = [{}] * len(updated_market_structure_df)
            except Exception:
                pass


        # --- 结束衍生指标计算 ---

        # 更新其他市场指标并获取计算结果
        logger.info("开始更新其他市场指标...")
        merged_indicators = {}
        try:
            # 确定是否需要强制重新计算指标
            # 如果是强制更新或者当前数据的最新日期等于最新交易日，则强制重新计算最新日期
            force_indicators_recalc = force_update
            if not force_update and existing_market_structure_df is not None and not existing_market_structure_df.empty:
                last_existing = pd.to_datetime(existing_market_structure_df['date']).max()
                if last_existing >= last_trading_date:
                    force_indicators_recalc = True
                    logger.info("检测到数据可能需要刷新最新日期，将强制重新计算指标...")
            
            # 将预加载的 stock_data 和 market_structure_df 传递给 update_market_indicators
            calculated_indicators = market_indicators.update_market_indicators(
                force_recalculate=force_indicators_recalc,
                preloaded_stock_data=stock_data,
                preloaded_market_structure=updated_market_structure_df
            )
            logger.info("其他市场指标更新完成。")
            
            # 直接使用计算返回的指标数据，避免重复加载
            if calculated_indicators and isinstance(calculated_indicators, dict):
                logger.info("使用计算返回的指标数据，避免重复文件读取...")
                # 筛选需要合并到市场结构中的指标
                indicators_to_merge = ['trend_liquidity_ratio', 'trend_liquidity_ratio_compass', 'absolute_winter', 'market_weekly_adx_ratio', 'market_daily_adx_ratio']
                for indicator_name in indicators_to_merge:
                    if indicator_name.upper() in calculated_indicators:
                        # 指标名称可能使用大写存储
                        merged_indicators[indicator_name] = calculated_indicators[indicator_name.upper()]
                        logger.info(f"获取到计算结果指标 {indicator_name}: {len(merged_indicators[indicator_name])} 个数据点")
                    elif indicator_name in calculated_indicators:
                        merged_indicators[indicator_name] = calculated_indicators[indicator_name]
                        logger.info(f"获取到计算结果指标 {indicator_name}: {len(merged_indicators[indicator_name])} 个数据点")
                    else:
                        logger.warning(f"计算结果中未找到指标 {indicator_name}")
            else:
                # 备用方案：如果返回值不是预期格式，回退到文件加载
                logger.warning("指标计算返回格式异常，回退到文件加载模式...")
                indicators_to_merge_dict = {
                    'trend_liquidity_ratio': market_indicators.load_trend_liquidity_ratio(use_latest=True),
                    'trend_liquidity_ratio_compass': market_indicators.load_trend_liquidity_ratio_compass(use_latest=True),
                    'absolute_winter': market_indicators.load_absolute_winter(use_latest=True),
                    'market_weekly_adx_ratio': market_indicators.load_market_weekly_adx_ratio(use_latest=True),
                    'market_daily_adx_ratio': market_indicators.load_market_daily_adx_ratio(use_latest=True),
                }
                
                for name, data in indicators_to_merge_dict.items():
                    if data is not None and not data.empty:
                        merged_indicators[name] = data
                        logger.info(f"从文件加载指标 {name}: {len(data)} 个数据点")
                    else:
                        logger.warning(f"指标 {name} 数据为空或不存在")
            
        except Exception as e:
             logger.error(f"更新其他市场指标时出错: {e}")
             logger.error(traceback.format_exc())

        # 最终合并所有指标数据到市场结构数据
        if merged_indicators:
            logger.info("合并市场指标数据到内存数据...")
            try:
                for indicator_name, indicator_data in merged_indicators.items():
                    # 检查是否已存在该列，如果存在则先删除
                    if indicator_name in updated_market_structure_df.columns:
                        logger.info(f"检测到重复列 {indicator_name}，将先删除旧列")
                        updated_market_structure_df = updated_market_structure_df.drop(columns=[indicator_name])
                    
                    # 将Series转换为DataFrame以便合并
                    indicator_df = indicator_data.reset_index()
                    indicator_df.columns = ['date', indicator_name]
                    indicator_df['date'] = pd.to_datetime(indicator_df['date'])
                    
                    # 合并到市场结构数据
                    updated_market_structure_df = updated_market_structure_df.merge(
                        indicator_df, 
                        on='date', 
                        how='left'
                    )
                    logger.info(f"指标 {indicator_name} 已合并到内存数据")
                    
            except Exception as merge_e:
                logger.error(f"合并市场指标数据时出错: {merge_e}")
                logger.error(traceback.format_exc())

        # === 最终数据完整性检查 ===
        logger.info("执行最终数据完整性检查...")
        try:
            # 基础数据检查
            if updated_market_structure_df is None or updated_market_structure_df.empty:
                logger.error("最终数据为空，无法保存！")
                return False
            
            # 检查必要的列是否存在
            required_columns = ['date', 'industry_amounts', 'industry_liquidity_start_dates']
            missing_columns = [col for col in required_columns if col not in updated_market_structure_df.columns]
            if missing_columns:
                logger.error(f"缺少必要的列: {missing_columns}")
                return False
                
            # 检查数据行数是否合理
            total_rows = len(updated_market_structure_df)
            if total_rows == 0:
                logger.error("最终数据行数为0，无法保存！")
                return False
            
            logger.info(f"数据完整性检查通过：{total_rows} 行数据，包含列: {list(updated_market_structure_df.columns)}")
            
            # 检查日期范围
            if 'date' in updated_market_structure_df.columns:
                min_date = updated_market_structure_df['date'].min()
                max_date = updated_market_structure_df['date'].max()
                logger.info(f"最终数据日期范围: {min_date.strftime('%Y-%m-%d')} 至 {max_date.strftime('%Y-%m-%d')}")
                
                # 检查是否包含最新交易日
                if max_date < last_trading_date:
                    logger.warning(f"最终数据的最大日期 ({max_date.strftime('%Y-%m-%d')}) 早于最新交易日 ({last_trading_date.strftime('%Y-%m-%d')})")
            
        except Exception as check_e:
            logger.error(f"数据完整性检查时出错: {check_e}")
            logger.error(traceback.format_exc())

        # === 最终统一保存所有数据 ===
        logger.info(f"统一保存完整的市场结构数据到: {market_structure_file}")
        try:
            # 再次确认保存前目录存在
            os.makedirs(os.path.dirname(market_structure_file), exist_ok=True)
            
            # 保存数据（使用临时文件 + 原子替换，避免中断导致主文件损坏或残留软链）
            tmp_save_path = f"{market_structure_file}.tmp_save"
            updated_market_structure_df.to_pickle(tmp_save_path)
            os.replace(tmp_save_path, market_structure_file)
            logger.info("市场结构及所有指标数据保存完成。")
            
            # 验证保存结果
            saved_df = pd.read_pickle(market_structure_file)
            if len(saved_df) == len(updated_market_structure_df):
                logger.info(f"保存验证成功：文件包含 {len(saved_df)} 行数据")
            else:
                logger.error(f"保存验证失败：预期 {len(updated_market_structure_df)} 行，实际 {len(saved_df)} 行")
                return False

            # 额外校验：确保保存后的最大日期不落后于最新交易日
            try:
                saved_df['date'] = pd.to_datetime(saved_df['date'], errors='coerce')
                saved_max_date = saved_df['date'].max()
                if pd.isna(saved_max_date) or saved_max_date < last_trading_date:
                    logger.error(
                        "保存后 market_structure 最大日期异常: %s (期望 >= %s)",
                        saved_max_date.strftime('%Y-%m-%d') if pd.notna(saved_max_date) else saved_max_date,
                        last_trading_date.strftime('%Y-%m-%d'),
                    )
                    return False
            except Exception:
                # 不因校验异常中断，但记录日志
                logger.warning("保存后日期校验失败（不影响主流程），请检查数据文件。")
                
        except Exception as save_e:
            logger.error(f"保存最终数据时出错: {save_e}")
            logger.error(traceback.format_exc())
            return False

        logger.info("市场结构及相关指标更新流程完成。")
        return True

    except Exception as e:
        logger.error(f"更新市场结构数据时发生严重错误: {e}")
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="更新市场结构数据，默认为增量更新。")
    parser.add_argument(
        '-f', '--force',
        action='store_true',
        help="强制执行全量更新，重新计算所有历史数据。"
    )
    args = parser.parse_args()

    try:
        success = update_market_structure(force_update=args.force)
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n程序被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"程序启动或参数解析时发生错误: {e}")
        print(traceback.format_exc())
        sys.exit(1) 
