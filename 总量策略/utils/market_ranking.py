#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
市场排名计算模块
包含成交额排名和RPS排名的计算函数
从update_indicators.py和update_weekly_indicators.py重构而来
"""

import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import pickle
import multiprocessing
from concurrent.futures import ProcessPoolExecutor


def update_stock_ranking_global(args):
    """优化版：更新单个股票文件的排名数据，只传递相关数据"""
    file_name, stock_rank_data, processed_dir = args
    try:
        file_path = os.path.join(processed_dir, file_name)
        stock_code = file_name.replace('_daily.pkl', '')
        
        # 如果该股票没有排名数据，跳过
        if not stock_rank_data:
            return f"跳过无排名数据: {stock_code}"
        
        # 使用更快的读取方式
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
        except:
            data = pd.read_pickle(file_path)
        
        if data is not None and not data.empty:
            # 确保索引格式一致
            if not isinstance(data.index, pd.DatetimeIndex):
                data.index = pd.to_datetime(data.index)
            
            # 初始化AMOUNT_RANK列
            if 'AMOUNT_RANK' not in data.columns:
                data['AMOUNT_RANK'] = 0
            
            # 向量化更新：构建更新掩码
            update_dates = []
            update_ranks = []
            
            for date_str, rank in stock_rank_data.items():
                try:
                    date_obj = pd.to_datetime(date_str)
                    if date_obj in data.index:
                        update_dates.append(date_obj)
                        update_ranks.append(rank)
                except:
                    continue
            
            # 批量更新
            if update_dates:
                data.loc[update_dates, 'AMOUNT_RANK'] = update_ranks
            
            # 使用更快的保存方式
            try:
                with open(file_path, 'wb') as f:
                    pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            except:
                data.to_pickle(file_path)
                
            return f"更新成功: {stock_code} ({len(update_dates)}条记录)"
        else:
            return f"跳过空数据: {stock_code}"
            
    except Exception as e:
        return f"更新失败: {file_name} - {str(e)}"


def update_stock_rps_ranking(args):
    """更新单个股票文件的RPS排名数据（0-100分值）"""
    file_name, stock_rps_data, processed_dir = args
    try:
        file_path = os.path.join(processed_dir, file_name)
        stock_code = file_name.replace('_daily.pkl', '')
        
        # 如果该股票没有排名数据，跳过
        if not stock_rps_data:
            return f"跳过无RPS数据: {stock_code}"
        
        # 使用更快的读取方式
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
        except:
            data = pd.read_pickle(file_path)
        
        if data is not None and not data.empty:
            # 确保索引格式一致
            if not isinstance(data.index, pd.DatetimeIndex):
                data.index = pd.to_datetime(data.index)
            
            # 初始化RPS_RANK列
            if 'RPS_RANK' not in data.columns:
                data['RPS_RANK'] = 0.0
            
            # 向量化更新：构建更新掩码
            update_dates = []
            update_scores = []
            
            for date_str, score in stock_rps_data.items():
                try:
                    date_obj = pd.to_datetime(date_str)
                    if date_obj in data.index:
                        update_dates.append(date_obj)
                        update_scores.append(score)
                except:
                    continue
            
            # 批量更新
            if update_dates:
                data.loc[update_dates, 'RPS_RANK'] = update_scores
            
            # 使用更快的保存方式
            try:
                with open(file_path, 'wb') as f:
                    pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            except:
                data.to_pickle(file_path)
                
            return f"更新成功: {stock_code} ({len(update_dates)}条记录)"
        else:
            return f"跳过空数据: {stock_code}"
            
    except Exception as e:
        return f"更新失败: {file_name} - {str(e)}"


def calculate_amount_ranking(processed_dir, logger, force_update_days=1):
    """使用向量化操作高效计算所有股票的成交额当日排名（支持增量更新）
    
    Args:
        processed_dir: 数据目录
        logger: 日志记录器
        force_update_days: 强制更新最近N天的数据（默认1天，确保当日数据更新）
    """
    try:
        # 获取所有股票文件
        stock_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
        
        logger.info(f"开始计算成交额排名...")
        
        # [增量更新优化]检查现有排名数据，找出需要更新的日期
        existing_ranking_dates = set()
        sample_count = min(100, len(stock_files))  # 采样检查，避免全量扫描
        
        for i, file_name in enumerate(stock_files[:sample_count]):
            try:
                file_path = os.path.join(processed_dir, file_name)
                data = pd.read_pickle(file_path)
                if data is not None and not data.empty and 'AMOUNT_RANK' in data.columns:
                    # 找出已有排名的日期（排名大于0的）
                    ranked_dates = data[data['AMOUNT_RANK'] > 0].index
                    if isinstance(ranked_dates, pd.DatetimeIndex):
                        existing_ranking_dates.update(ranked_dates.strftime('%Y-%m-%d'))
            except Exception as e:
                continue
        
        # 静默记录现有排名数据
        
        # 第一遍：收集所有日期和成交额数据，同时识别缺失日期
        amount_data_list = []
        all_trading_dates = set()
        
        # 先快速扫描获取所有交易日期
        for file_name in tqdm(stock_files[:50], desc="扫描交易日期"):  # 只扫描前50个文件获取日期范围
            try:
                file_path = os.path.join(processed_dir, file_name)
                data = pd.read_pickle(file_path)
                if data is not None and not data.empty:
                    if not isinstance(data.index, pd.DatetimeIndex):
                        data.index = pd.to_datetime(data.index)
                    all_trading_dates.update(data.index.strftime('%Y-%m-%d'))
            except:
                continue
        
        # 找出需要计算排名的日期（缺失的日期 + 强制更新的最近几天）
        missing_dates = all_trading_dates - existing_ranking_dates
        
        # [盘中数据更新]强制更新最近N天的数据，确保盘后数据覆盖盘中数据
        if force_update_days > 0:
            # 获取最近的交易日期
            all_dates_sorted = sorted(all_trading_dates, key=lambda x: pd.to_datetime(x), reverse=True)
            recent_dates = set(all_dates_sorted[:force_update_days])
            
            # 将最近N天的日期加入更新列表
            missing_dates = missing_dates.union(recent_dates)
            # 强制更新最近数据
        
        # 静默记录需要更新的日期数量
        
        if not missing_dates:
            logger.info("排名数据已是最新")
            return
        
        # 转换为日期对象便于过滤
        missing_date_objects = {pd.to_datetime(date_str) for date_str in missing_dates}
        
        # 显示更新策略
        recent_dates_count = len(set(all_dates_sorted[:force_update_days]) & missing_dates) if force_update_days > 0 else 0
        truly_missing_count = len(missing_dates) - recent_dates_count
        
        # 静默记录更新策略
        
        # 第二遍：只收集缺失日期的成交额数据
        for file_name in tqdm(stock_files, desc="读取缺失日期成交额"):
            try:
                file_path = os.path.join(processed_dir, file_name)
                stock_code = file_name.replace('_daily.pkl', '')
                
                data = pd.read_pickle(file_path)
                if data is not None and not data.empty and '成交额' in data.columns:
                    # 确保索引是日期格式
                    if not isinstance(data.index, pd.DatetimeIndex):
                        data.index = pd.to_datetime(data.index)
                    
                    # [增量优化]只处理缺失日期的数据
                    missing_data = data[data.index.isin(missing_date_objects) & (data['成交额'] > 0)]
                    
                    if not missing_data.empty:
                        # 构建用于排名的数据
                        for date, amount in missing_data['成交额'].items():
                            amount_data_list.append({
                                'date': date,
                                'stock_code': stock_code,
                                'amount': amount
                            })
                        
            except Exception as e:
                logger.warning(f"读取股票 {file_name} 时出错: {e}")
                continue
        
        if not amount_data_list:
            logger.warning("没有找到需要更新排名的成交额数据")
            return
        
        # 转换为DataFrame进行向量化操作
        amount_df = pd.DataFrame(amount_data_list)
        
        # 分批处理排名计算以避免内存溢出
        
        # 检查数据量大小
        total_rows = len(amount_df)
        unique_dates = amount_df['date'].unique()
        # 静默记录数据量
        
        if total_rows > 1000000:  # 超过100万行数据时分批处理
            batch_size = 500000
            amount_df['rank'] = 0
            
            # 按日期分组，逐批处理
            
            for i, date in enumerate(unique_dates):
                # 静默处理，不输出进度
                
                date_mask = amount_df['date'] == date
                date_data = amount_df.loc[date_mask, 'amount']
                amount_df.loc[date_mask, 'rank'] = date_data.rank(method='first', ascending=False).astype(int)
        else:
            # 数据量较小时直接使用groupby
            amount_df['rank'] = amount_df.groupby('date')['amount'].rank(method='first', ascending=False).astype(int)
        
        # 优化：使用向量化操作构建排名字典
        amount_df['date_str'] = amount_df['date'].dt.strftime('%Y-%m-%d')
        
        # 使用groupby和to_dict避免逐行遍历
        rank_dict = {}
        grouped = amount_df.groupby('date_str')
        
        for date_str, group in grouped:
            rank_dict[date_str] = dict(zip(group['stock_code'], group['rank']))
            
        # 完成排名字典构建
        
        # 第二遍：批量更新文件
        
        # 优化：为每个股票只准备相关的排名数据，大幅减少内存使用和传输成本
        update_tasks = []
        
        for file_name in stock_files:
            stock_code = file_name.replace('_daily.pkl', '')
            # 只提取该股票相关的排名数据
            stock_rank_data = {}
            for date_str, stock_ranks in rank_dict.items():
                if stock_code in stock_ranks:
                    stock_rank_data[date_str] = stock_ranks[stock_code]
            
            update_tasks.append((file_name, stock_rank_data, processed_dir))
        
        # 准备完成
        
        # 优化进程池配置：I/O密集型任务可以使用更多进程
        cpu_count = min(multiprocessing.cpu_count() * 2, 16)  # I/O密集型可以超额配置
        
        # 一次性处理所有任务（取消分批）
        with ProcessPoolExecutor(max_workers=cpu_count) as executor:
            results = list(tqdm(
                executor.map(update_stock_ranking_global, update_tasks),
                total=len(update_tasks),
                desc="更新排名数据"
            ))
        
        # 统计结果
        success_count = sum(1 for r in results if "更新成功" in r)
        error_count = sum(1 for r in results if "更新失败" in r)
        skip_count = sum(1 for r in results if "跳过" in r)
        
        # 计算实际更新的记录数
        total_records_updated = 0
        for result in results:
            if "更新成功" in result and "(" in result:
                try:
                    # 提取括号中的数字
                    count_str = result.split("(")[1].split("条记录")[0]
                    total_records_updated += int(count_str)
                except:
                    continue
        
        logger.info(f"成交额排名更新完成: 成功{success_count}, 失败{error_count}, 更新{total_records_updated:,}条记录")
        
        if error_count > 0:
            logger.warning(f"部分文件更新失败: {error_count}个")
        
    except Exception as e:
        logger.error(f"计算成交额排名时出错: {e}")


def calculate_rps_ranking(processed_dir, logger, force_update_days=1, period=22):
    """计算所有股票的RPS（相对价格强度）排名
    
    Args:
        processed_dir: 数据目录
        logger: 日志记录器
        force_update_days: 强制更新最近N天的数据（默认1天，确保盘中数据更新）
        period: RPS计算周期（默认22个交易日）
    
    RPS计算逻辑：
    1. 计算每只股票过去period天的涨跌幅
    2. 对所有股票的涨跌幅进行排名
    3. 转换为0-100的分值（百分位数）
    """
    try:
        # 获取所有股票文件
        stock_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
        
        logger.info(f"开始计算RPS排名（{period}日周期）...")
        
        # [增量更新优化]检查现有RPS数据，找出需要更新的日期
        existing_rps_dates = set()
        sample_count = min(100, len(stock_files))  # 采样检查，避免全量扫描
        
        for i, file_name in enumerate(stock_files[:sample_count]):
            try:
                file_path = os.path.join(processed_dir, file_name)
                data = pd.read_pickle(file_path)
                if data is not None and not data.empty and 'RPS_RANK' in data.columns:
                    # 找出已有RPS值的日期（值大于0的）
                    rps_dates = data[data['RPS_RANK'] > 0].index
                    if isinstance(rps_dates, pd.DatetimeIndex):
                        existing_rps_dates.update(rps_dates.strftime('%Y-%m-%d'))
            except Exception as e:
                continue
        
        # 第一遍：收集所有日期和价格数据，同时识别缺失日期
        all_trading_dates = set()
        
        # 先快速扫描获取所有交易日期
        for file_name in tqdm(stock_files[:50], desc="扫描交易日期"):  # 只扫描前50个文件获取日期范围
            try:
                file_path = os.path.join(processed_dir, file_name)
                data = pd.read_pickle(file_path)
                if data is not None and not data.empty:
                    if not isinstance(data.index, pd.DatetimeIndex):
                        data.index = pd.to_datetime(data.index)
                    all_trading_dates.update(data.index.strftime('%Y-%m-%d'))
            except:
                continue
        
        # 找出需要计算排名的日期（缺失的日期 + 强制更新的最近几天）
        missing_dates = all_trading_dates - existing_rps_dates
        
        # [盘中数据更新]强制更新最近N天的数据，确保盘中数据覆盖盘后数据
        if force_update_days > 0:
            # 获取最近的交易日期
            all_dates_sorted = sorted(all_trading_dates, key=lambda x: pd.to_datetime(x), reverse=True)
            recent_dates = set(all_dates_sorted[:force_update_days])
            
            # 将最近N天的日期加入更新列表
            missing_dates = missing_dates.union(recent_dates)
            logger.info(f"强制更新最近{force_update_days}天的RPS数据（支持盘中更新）")
        
        if not missing_dates:
            logger.info("RPS排名数据已是最新")
            return
        
        # 转换为日期对象便于过滤
        missing_date_objects = {pd.to_datetime(date_str) for date_str in missing_dates}
        
        # 显示更新策略
        recent_dates_count = len(set(all_dates_sorted[:force_update_days]) & missing_dates) if force_update_days > 0 else 0
        truly_missing_count = len(missing_dates) - recent_dates_count
        
        logger.info(f"需要计算RPS的日期: {len(missing_dates)}个（新缺失:{truly_missing_count}, 强制更新:{recent_dates_count}）")
        
        # 第二遍：收集所有股票的收盘价数据
        logger.info(f"收集{len(stock_files)}只股票的价格数据...")
        stock_price_data = {}  # {stock_code: DataFrame with Close prices}
        
        for file_name in tqdm(stock_files, desc="读取价格数据"):
            try:
                file_path = os.path.join(processed_dir, file_name)
                stock_code = file_name.replace('_daily.pkl', '')
                
                data = pd.read_pickle(file_path)
                if data is not None and not data.empty and '收盘' in data.columns:
                    if not isinstance(data.index, pd.DatetimeIndex):
                        data.index = pd.to_datetime(data.index)
                    
                    # 保存收盘价数据，按日期排序
                    stock_price_data[stock_code] = data['收盘'].sort_index()
                    
            except Exception as e:
                logger.warning(f"读取股票 {file_name} 时出错: {e}")
                continue
        
        if not stock_price_data:
            logger.warning("没有找到价格数据")
            return
        
        # 第三遍：计算每个日期的RPS值
        logger.info(f"计算{len(missing_dates)}个日期的RPS值...")
        rps_results = {}  # {date: {stock_code: rps_score}}
        
        for date_str in tqdm(sorted(missing_dates), desc="计算RPS"):
            date_obj = pd.to_datetime(date_str)
            date_returns = {}  # {stock_code: period_return}
            
            # 计算每只股票在该日期的period日涨跌幅
            for stock_code, price_series in stock_price_data.items():
                if date_obj in price_series.index:
                    # 获取当前价格
                    current_price = price_series[date_obj]
                    
                    # 获取period天前的价格
                    # 找到date_obj之前的所有日期
                    past_dates = price_series.index[price_series.index < date_obj]
                    if len(past_dates) >= period:
                        # 取第period个交易日前的价格
                        past_price = price_series[past_dates[-period]]
                        
                        # 计算涨跌幅
                        if past_price > 0:
                            period_return = (current_price - past_price) / past_price * 100
                            date_returns[stock_code] = period_return
            
            # 计算该日期所有股票的RPS分值（0-100）
            if date_returns:
                # 将涨跌幅转换为DataFrame以便排名
                returns_df = pd.DataFrame(list(date_returns.items()), 
                                         columns=['stock_code', 'return'])
                
                # 计算百分位数排名（0-100）
                # 使用rank的pct=True参数得到0-1的百分位，然后乘以100
                returns_df['rps_score'] = returns_df['return'].rank(pct=True) * 100
                
                # 存储结果
                date_rps = dict(zip(returns_df['stock_code'], returns_df['rps_score']))
                rps_results[date_str] = date_rps
        
        if not rps_results:
            logger.warning("没有计算出RPS排名数据")
            return
        
        # 第四遍：批量更新文件
        logger.info("准备更新股票文件...")
        
        # 优化：为每个股票只准备相关的排名数据，大幅减少内存使用和传输成本
        update_tasks = []
        
        for file_name in stock_files:
            stock_code = file_name.replace('_daily.pkl', '')
            # 只提取该股票相关的排名数据
            stock_rps_data = {}
            for date_str, stock_rps in rps_results.items():
                if stock_code in stock_rps:
                    stock_rps_data[date_str] = stock_rps[stock_code]
            
            update_tasks.append((file_name, stock_rps_data, processed_dir))
        
        # 优化进程池配置：I/O密集型任务可以使用更多进程
        cpu_count = min(multiprocessing.cpu_count() * 2, 16)  # I/O密集型可以超额配置
        
        # 一次性处理所有任务
        with ProcessPoolExecutor(max_workers=cpu_count) as executor:
            results = list(tqdm(
                executor.map(update_stock_rps_ranking, update_tasks),
                total=len(update_tasks),
                desc="更新RPS数据"
            ))
        
        # 统计结果
        success_count = sum(1 for r in results if "更新成功" in r)
        error_count = sum(1 for r in results if "更新失败" in r)
        skip_count = sum(1 for r in results if "跳过" in r)
        
        # 计算实际更新的记录数
        total_records_updated = 0
        for result in results:
            if "更新成功" in result and "(" in result:
                try:
                    # 提取括号中的数字
                    count_str = result.split("(")[1].split("条记录")[0]
                    total_records_updated += int(count_str)
                except:
                    continue
        
        logger.info(f"RPS排名更新完成: 成功{success_count}, 失败{error_count}, 更新{total_records_updated:,}条记录")
        
        if error_count > 0:
            logger.warning(f"部分文件更新失败: {error_count}个")
        
    except Exception as e:
        logger.error(f"计算RPS排名时出错: {e}")


def calculate_weekly_amount_ranking(weekly_dir, logger, force_update_days=1):
    """使用向量化操作高效计算所有股票的周线成交额当期排名（支持增量更新）
    
    Args:
        weekly_dir: 周线数据目录
        logger: 日志记录器
        force_update_days: 强制更新最近N期的数据（默认1期，确保当期数据更新）
    """
    try:
        # 获取所有周线股票文件
        stock_files = [f for f in os.listdir(weekly_dir) if f.endswith('_weekly.pkl')]
        
        logger.info(f"开始计算周线成交额排名...")
        
        # [增量更新优化]检查现有排名数据，找出需要更新的日期
        existing_ranking_dates = set()
        sample_count = min(100, len(stock_files))  # 采样检查，避免全量扫描
        
        for i, file_name in enumerate(stock_files[:sample_count]):
            try:
                file_path = os.path.join(weekly_dir, file_name)
                data = pd.read_pickle(file_path)
                if data is not None and not data.empty and 'AMOUNT_RANK' in data.columns:
                    # 找出已有排名的日期（排名大于0的）
                    ranked_dates = data[data['AMOUNT_RANK'] > 0].index
                    if isinstance(ranked_dates, pd.DatetimeIndex):
                        existing_ranking_dates.update(ranked_dates.strftime('%Y-%m-%d'))
            except Exception as e:
                continue
        
        # 第一遍：收集所有日期和成交额数据
        amount_data_list = []
        all_trading_dates = set()
        
        # 快速扫描获取所有交易日期
        for file_name in tqdm(stock_files[:50], desc="扫描周线交易日期"):
            try:
                file_path = os.path.join(weekly_dir, file_name)
                data = pd.read_pickle(file_path)
                if data is not None and not data.empty:
                    if not isinstance(data.index, pd.DatetimeIndex):
                        data.index = pd.to_datetime(data.index)
                    all_trading_dates.update(data.index.strftime('%Y-%m-%d'))
            except:
                continue
        
        # 找出需要计算排名的日期
        missing_dates = all_trading_dates - existing_ranking_dates
        
        # 强制更新最近N期的数据
        if force_update_days > 0:
            all_dates_sorted = sorted(all_trading_dates, key=lambda x: pd.to_datetime(x), reverse=True)
            recent_dates = set(all_dates_sorted[:force_update_days])
            missing_dates = missing_dates.union(recent_dates)
        
        if not missing_dates:
            logger.info("周线排名数据已是最新")
            return
        
        # 转换为日期对象
        missing_date_objects = {pd.to_datetime(date_str) for date_str in missing_dates}
        
        # 收集缺失日期的成交额数据
        for file_name in tqdm(stock_files, desc="读取缺失日期周线成交额"):
            try:
                file_path = os.path.join(weekly_dir, file_name)
                stock_code = file_name.replace('_weekly.pkl', '')
                
                data = pd.read_pickle(file_path)
                if data is not None and not data.empty and '成交额' in data.columns:
                    if not isinstance(data.index, pd.DatetimeIndex):
                        data.index = pd.to_datetime(data.index)
                    
                    missing_data = data[data.index.isin(missing_date_objects) & (data['成交额'] > 0)]
                    
                    if not missing_data.empty:
                        for date, amount in missing_data['成交额'].items():
                            amount_data_list.append({
                                'date': date,
                                'stock_code': stock_code,
                                'amount': amount
                            })
                        
            except Exception as e:
                logger.warning(f"读取周线股票 {file_name} 时出错: {e}")
                continue
        
        if not amount_data_list:
            logger.warning("没有找到需要更新排名的周线成交额数据")
            return
        
        # 转换为DataFrame并计算排名
        amount_df = pd.DataFrame(amount_data_list)
        amount_df['rank'] = amount_df.groupby('date')['amount'].rank(method='first', ascending=False).astype(int)
        
        # 构建排名字典
        amount_df['date_str'] = amount_df['date'].dt.strftime('%Y-%m-%d')
        rank_dict = {}
        grouped = amount_df.groupby('date_str')
        
        for date_str, group in grouped:
            rank_dict[date_str] = dict(zip(group['stock_code'], group['rank']))
        
        # 批量更新文件
        update_tasks = []
        for file_name in stock_files:
            stock_code = file_name.replace('_weekly.pkl', '')
            stock_rank_data = {}
            for date_str, stock_ranks in rank_dict.items():
                if stock_code in stock_ranks:
                    stock_rank_data[date_str] = stock_ranks[stock_code]
            
            if stock_rank_data:  # 只处理有数据需要更新的文件
                update_tasks.append((file_name.replace('_weekly.pkl', '_weekly.pkl'), stock_rank_data, weekly_dir))
        
        # 使用进程池更新
        cpu_count = min(multiprocessing.cpu_count() * 2, 16)
        
        with ProcessPoolExecutor(max_workers=cpu_count) as executor:
            results = list(tqdm(
                executor.map(update_weekly_ranking_global, update_tasks),
                total=len(update_tasks),
                desc="更新周线排名数据"
            ))
        
        # 统计结果
        success_count = sum(1 for r in results if "更新成功" in r)
        error_count = sum(1 for r in results if "更新失败" in r)
        
        total_records_updated = 0
        for result in results:
            if "更新成功" in result and "(" in result:
                try:
                    count_str = result.split("(")[1].split("条记录")[0]
                    total_records_updated += int(count_str)
                except:
                    continue
        
        logger.info(f"周线成交额排名更新完成: 成功{success_count}, 失败{error_count}, 更新{total_records_updated:,}条记录")
        
    except Exception as e:
        logger.error(f"计算周线成交额排名时出错: {e}")


def update_weekly_ranking_global(args):
    """更新单个周线股票文件的排名数据"""
    file_name, stock_rank_data, weekly_dir = args
    try:
        file_path = os.path.join(weekly_dir, file_name)
        stock_code = file_name.replace('_weekly.pkl', '')
        
        if not stock_rank_data:
            return f"跳过无排名数据: {stock_code}"
        
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
        except:
            data = pd.read_pickle(file_path)
        
        if data is not None and not data.empty:
            if not isinstance(data.index, pd.DatetimeIndex):
                data.index = pd.to_datetime(data.index)
            
            if 'AMOUNT_RANK' not in data.columns:
                data['AMOUNT_RANK'] = 0
            
            update_dates = []
            update_ranks = []
            
            for date_str, rank in stock_rank_data.items():
                try:
                    date_obj = pd.to_datetime(date_str)
                    if date_obj in data.index:
                        update_dates.append(date_obj)
                        update_ranks.append(rank)
                except:
                    continue
            
            if update_dates:
                data.loc[update_dates, 'AMOUNT_RANK'] = update_ranks
            
            try:
                with open(file_path, 'wb') as f:
                    pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            except:
                data.to_pickle(file_path)
                
            return f"更新成功: {stock_code} ({len(update_dates)}条记录)"
        else:
            return f"跳过空数据: {stock_code}"
            
    except Exception as e:
        return f"更新失败: {file_name} - {str(e)}"


def calculate_monthly_amount_ranking(monthly_dir, logger, force_update_days=1):
    """计算所有股票的月线成交额当期排名（增量）"""
    try:
        stock_files = [f for f in os.listdir(monthly_dir) if f.endswith('_monthly.pkl')]
        logger.info(f"开始计算月线成交额排名...")

        existing_ranking_dates = set()
        sample_count = min(100, len(stock_files))
        for file_name in stock_files[:sample_count]:
            try:
                file_path = os.path.join(monthly_dir, file_name)
                data = pd.read_pickle(file_path)
                if data is not None and not data.empty and 'AMOUNT_RANK' in data.columns:
                    ranked_dates = data[data['AMOUNT_RANK'] > 0].index
                    if isinstance(ranked_dates, pd.DatetimeIndex):
                        existing_ranking_dates.update(ranked_dates.strftime('%Y-%m-%d'))
            except Exception:
                continue

        amount_data_list = []
        all_trading_dates = set()

        for file_name in tqdm(stock_files[:50], desc="扫描月线交易日期"):
            try:
                file_path = os.path.join(monthly_dir, file_name)
                data = pd.read_pickle(file_path)
                if data is not None and not data.empty:
                    if not isinstance(data.index, pd.DatetimeIndex):
                        data.index = pd.to_datetime(data.index)
                    all_trading_dates.update(data.index.strftime('%Y-%m-%d'))
            except Exception:
                continue

        missing_dates = all_trading_dates - existing_ranking_dates
        if force_update_days > 0:
            all_dates_sorted = sorted(all_trading_dates, key=lambda x: pd.to_datetime(x), reverse=True)
            recent_dates = set(all_dates_sorted[:force_update_days])
            missing_dates = missing_dates.union(recent_dates)

        if not missing_dates:
            logger.info("月线排名数据已是最新")
            return

        missing_date_objects = {pd.to_datetime(date_str) for date_str in missing_dates}

        for file_name in tqdm(stock_files, desc="读取缺失日期月线成交额"):
            try:
                file_path = os.path.join(monthly_dir, file_name)
                stock_code = file_name.replace('_monthly.pkl', '')

                data = pd.read_pickle(file_path)
                if data is not None and not data.empty and '成交额' in data.columns:
                    if not isinstance(data.index, pd.DatetimeIndex):
                        data.index = pd.to_datetime(data.index)

                    missing_data = data[data.index.isin(missing_date_objects) & (data['成交额'] > 0)]

                    if not missing_data.empty:
                        for date, amount in missing_data['成交额'].items():
                            amount_data_list.append({
                                'date': date,
                                'stock_code': stock_code,
                                'amount': amount
                            })

            except Exception as e:
                logger.warning(f"读取月线股票 {file_name} 时出错: {e}")
                continue

        if not amount_data_list:
            logger.warning("没有找到需要更新排名的月线成交额数据")
            return

        amount_df = pd.DataFrame(amount_data_list)
        amount_df['rank'] = amount_df.groupby('date')['amount'].rank(method='first', ascending=False).astype(int)

        amount_df['date_str'] = amount_df['date'].dt.strftime('%Y-%m-%d')
        rank_dict = {}
        grouped = amount_df.groupby('date_str')
        for date_str, group in grouped:
            rank_dict[date_str] = dict(zip(group['stock_code'], group['rank']))

        update_tasks = []
        for file_name in stock_files:
            stock_code = file_name.replace('_monthly.pkl', '')
            stock_rank_data = {}
            for date_str, stock_ranks in rank_dict.items():
                if stock_code in stock_ranks:
                    stock_rank_data[date_str] = stock_ranks[stock_code]

            if stock_rank_data:
                update_tasks.append((file_name, stock_rank_data, monthly_dir))

        cpu_count = min(multiprocessing.cpu_count() * 2, 16)

        with ProcessPoolExecutor(max_workers=cpu_count) as executor:
            results = list(tqdm(
                executor.map(update_monthly_ranking_global, update_tasks),
                total=len(update_tasks),
                desc="更新月线排名数据"
            ))

        success_count = sum(1 for r in results if "更新成功" in r)
        error_count = sum(1 for r in results if "更新失败" in r)

        total_records_updated = 0
        for result in results:
            if "更新成功" in result and "(" in result:
                try:
                    count_str = result.split("(")[1].split("条记录")[0]
                    total_records_updated += int(count_str)
                except Exception:
                    continue

        logger.info(f"月线成交额排名更新完成: 成功{success_count}, 失败{error_count}, 更新{total_records_updated:,}条记录")

    except Exception as e:
        logger.error(f"计算月线成交额排名时出错: {e}")


def update_monthly_ranking_global(args):
    """更新单个月线股票文件的排名数据"""
    file_name, stock_rank_data, monthly_dir = args
    try:
        file_path = os.path.join(monthly_dir, file_name)
        stock_code = file_name.replace('_monthly.pkl', '')

        if not stock_rank_data:
            return f"跳过无排名数据: {stock_code}"

        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
        except Exception:
            data = pd.read_pickle(file_path)

        if data is not None and not data.empty:
            if not isinstance(data.index, pd.DatetimeIndex):
                data.index = pd.to_datetime(data.index)

            if 'AMOUNT_RANK' not in data.columns:
                data['AMOUNT_RANK'] = 0

            update_dates = []
            update_ranks = []

            for date_str, rank in stock_rank_data.items():
                try:
                    date_obj = pd.to_datetime(date_str)
                    if date_obj in data.index:
                        update_dates.append(date_obj)
                        update_ranks.append(rank)
                except Exception:
                    continue

            if update_dates:
                data.loc[update_dates, 'AMOUNT_RANK'] = update_ranks

            try:
                with open(file_path, 'wb') as f:
                    pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:
                data.to_pickle(file_path)

            return f"更新成功: {stock_code} ({len(update_dates)}条记录)"
        else:
            return f"跳过空数据: {stock_code}"

    except Exception as e:
        return f"更新失败: {file_name} - {str(e)}"
