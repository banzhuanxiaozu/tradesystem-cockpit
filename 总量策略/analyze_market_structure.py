import os
import sys
import pandas as pd
from datetime import datetime
from tqdm import tqdm
import time
from typing import Dict, List
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
import threading
import logging

# 获取当前脚本所在目录作为基础路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from config.config import Config
from utils.data_loader import DataLoader
from utils.data_processor import DataProcessor

# 添加一个线程锁来保护历史数据的写入
history_lock = threading.Lock()

class MarketStructureAnalyzer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.market_structure_dir = os.path.join(data_path, 'market_structure')
        
        # 创建市场结构数据目录
        if not os.path.exists(self.market_structure_dir):
            os.makedirs(self.market_structure_dir)
    
    def export_to_excel(self, market_structure_df):
        """将市场结构数据导出到Excel
        
        Args:
            market_structure_df (pd.DataFrame): 市场结构数据
        """
        try:
            print("正在导出数据到Excel...")
            
            # 创建一个新的DataFrame用于Excel输出
            excel_data = []
            
            for _, row in market_structure_df.iterrows():
                date = row['date']
                industry_amounts = row['industry_amounts']
                
                # 将行业排名展开为单独的列
                excel_row = {'日期': date}
                
                # 添加行业成交额列
                for i, (industry, amount) in enumerate(industry_amounts.items(), 1):
                    excel_row[f'排名{i}行业'] = industry
                    excel_row[f'排名{i}成交额'] = amount
                
                excel_data.append(excel_row)
            
            # 转换为DataFrame
            excel_df = pd.DataFrame(excel_data)
            
            # 设置日期列为索引
            excel_df.set_index('日期', inplace=True)
            
            # 保存到Excel
            output_file = os.path.join(self.market_structure_dir, 'market_structure.xlsx')
            
            # 使用ExcelWriter以设置格式
            with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
                excel_df.to_excel(writer, sheet_name='市场结构')
                
                # 获取工作表
                worksheet = writer.sheets['市场结构']
                
                # 设置列宽
                for column in worksheet.columns:
                    max_length = 0
                    column = [cell for cell in column]
                    for cell in column:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(str(cell.value))
                        except:
                            pass
                    adjusted_width = (max_length + 2)
                    worksheet.column_dimensions[column[0].column_letter].width = adjusted_width
                
                # 设置成交额列的数字格式
                for col in worksheet.columns:
                    if '成交额' in col[0].value:
                        for cell in col[1:]:
                            cell.number_format = '#,##0.00'
            
            print(f"Excel文件已保存至: {output_file}")
            
        except Exception as e:
            print(f"导出Excel时出错: {e}")
            import traceback
            print(traceback.format_exc())

    def analyze_daily_structure(self, industry_data, processed_dir, force_recalculate=False, preloaded_stock_data=None, start_date=None):
        """分析每日市场结构 (已优化)

        Args:
            industry_data (pd.DataFrame): 申万二级行业分类数据
            processed_dir (str): 处理后数据的目录路径 (如果 preloaded_stock_data 为 None 则使用)
            force_recalculate (bool): 是否强制重新计算所有日期的市场结构
            preloaded_stock_data (dict, optional): 预加载的股票数据字典，格式为 {股票代码: 数据DataFrame}
            start_date (str, optional): 计算的起始日期 (YYYY-MM-DD)。如果提供，则只计算此日期及之后的数据。默认为 None，计算所有日期或增量日期。
        """
        try:
            print("开始分析每日市场结构 (优化版)...")
            existing_dates = set()
            effective_start_date = None # 用于实际数据过滤的日期对象

            # --- 确定需要计算的日期范围 ---
            if not force_recalculate:
                try:
                    existing_data_path = os.path.join(self.market_structure_dir, 'daily_market_structure.pkl')
                    if os.path.exists(existing_data_path):
                        existing_df = pd.read_pickle(existing_data_path)
                        if not existing_df.empty and 'date' in existing_df.columns:
                            existing_dates = set(pd.to_datetime(existing_df['date']).dt.strftime('%Y-%m-%d'))
                            print(f"发现现有市场结构数据，包含 {len(existing_dates)} 个唯一日期。")
                            if not start_date and existing_dates:
                                last_existing_date_str = max(existing_dates)
                                start_date = last_existing_date_str # 从最后一天开始重算
                                print(f"未指定 start_date，自动设置为最后一个存在日期: {start_date}")
                except Exception as e:
                    print(f"加载现有数据日期时出错: {e}，将继续计算")

            if start_date:
                 try:
                     effective_start_date = pd.to_datetime(start_date)
                     print(f"将计算从 {start_date} 开始的日期。")
                 except ValueError:
                     print(f"警告：提供的 start_date '{start_date}' 格式无效，将忽略。")
                     effective_start_date = None


            # --- 准备数据 ---
            if preloaded_stock_data is None:
                print("错误：优化后的 analyze_daily_structure 需要 preloaded_stock_data。")
                # 可以选择在这里加载数据，或者强制要求调用者提供
                # 为了与 update_market_structure.py 保持一致，这里假设数据已预加载
                return None

            print("合并预加载的股票数据...")
            all_stock_data_list = []
            required_cols = ['BASICTREND', '成交额'] # 只保留需要的列

            # 使用多线程加速数据准备过程
            prepared_data = []
            lock = threading.Lock()

            def prepare_stock_data(stock_code_df_item):
                stock_code, df = stock_code_df_item
                if df is None or df.empty or not all(col in df.columns for col in required_cols):
                    return None

                # 获取行业信息
                stock_info = industry_data[industry_data['代码'] == stock_code]
                if stock_info.empty:
                    return None
                stock_industry = stock_info['行业'].iloc[0]

                # 只选择需要的列并添加标识列
                temp_df = df[required_cols].copy()
                temp_df['stock_code'] = stock_code
                temp_df['industry'] = stock_industry
                temp_df['date'] = pd.to_datetime(temp_df.index) # 将索引转为 date 列以便后续操作
                return temp_df

            # 使用 ThreadPoolExecutor
            # 注意：这里的瓶颈通常是 GIL 和 Pandas 操作，线程池可能帮助不大，但结构保留
            # 如果 CPU 密集型操作多，考虑 ProcessPoolExecutor （但数据传输开销大）
            # for item in tqdm(preloaded_stock_data.items(), desc="准备数据"):
            #     result = prepare_stock_data(item)
            #     if result is not None:
            #         all_stock_data_list.append(result)
            # 简单循环通常足够，因为瓶颈在后续 Pandas 操作
            for stock_code, df in tqdm(preloaded_stock_data.items(), desc="准备数据"):
                 if df is None or df.empty or not all(col in df.columns for col in required_cols):
                     continue
                 # 获取行业信息
                 stock_info = industry_data[industry_data['代码'] == stock_code]
                 if stock_info.empty:
                     continue
                 stock_industry = stock_info['行业'].iloc[0]
                 # 只选择需要的列并添加标识列
                 temp_df = df[required_cols].copy()
                 temp_df['stock_code'] = stock_code
                 temp_df['industry'] = stock_industry
                 temp_df['date'] = pd.to_datetime(temp_df.index) # 将索引转为 date 列以便后续操作
                 all_stock_data_list.append(temp_df)


            if not all_stock_data_list:
                 print("没有有效的预加载股票数据可供处理。")
                 return pd.DataFrame(columns=['date', 'industry_amounts', 'industry_total_amounts', 'industry_trend_stock_counts'])

            print("合并为一个 DataFrame...")
            combined_df = pd.concat(all_stock_data_list, ignore_index=True)
            del all_stock_data_list # 释放列表内存
            print(f"合并后的数据形状: {combined_df.shape}")
            import gc
            gc.collect() # 尝试回收内存


            # --- 过滤数据 ---
            print("过滤数据...")
            
            # 首先计算所有股票的行业总成交额（在过滤之前）
            print("计算行业总成交额（所有股票）...")
            combined_df['成交额'] = pd.to_numeric(combined_df['成交额'], errors='coerce')
            # 计算每日每行业的总成交额（包括非趋势股票）
            daily_industry_total = combined_df.dropna(subset=['成交额']).groupby(['date', 'industry'], observed=False)['成交额'].sum().reset_index()
            daily_industry_total.rename(columns={'成交额': 'total_amount'}, inplace=True)
            
            # 1. 过滤基础趋势 (使用 .loc 避免 SettingWithCopyWarning)
            combined_df = combined_df.loc[combined_df['BASICTREND'] > 0].copy()
            print(f"基础趋势过滤后形状: {combined_df.shape}")

            # 2. 过滤日期 (基于 effective_start_date)
            if effective_start_date:
                combined_df = combined_df.loc[combined_df['date'] >= effective_start_date].copy()
                print(f"按起始日期 {start_date} 过滤后形状: {combined_df.shape}")

            # 3. 如果不是强制重算，过滤掉已存在的日期（但保留 start_date 当天以便覆盖）
            if not force_recalculate and existing_dates:
                 dates_to_process_mask = ~combined_df['date'].dt.strftime('%Y-%m-%d').isin(existing_dates)
                 if start_date:
                     # 确保 start_date 当天的数据被包含进来用于重新计算
                     dates_to_process_mask |= (combined_df['date'].dt.strftime('%Y-%m-%d') == start_date)
                 combined_df = combined_df.loc[dates_to_process_mask].copy()
                 print(f"过滤已存在日期后形状: {combined_df.shape}")


            if combined_df.empty:
                print("过滤后没有需要计算的数据。")
                return pd.DataFrame(columns=['date', 'industry_amounts', 'industry_total_amounts', 'industry_trend_stock_counts'])

            # --- 核心计算：使用 groupby 计算每日行业成交额 ---
            print("开始核心计算 (groupby)...")
            # 成交额已经在前面转换为数值类型
            # 在聚合前丢弃 NaN 值，避免影响 sum
            daily_industry_amount = combined_df.dropna(subset=['成交额']).groupby(['date', 'industry'], observed=False)['成交额'].sum().reset_index()
            daily_industry_amount.rename(columns={'成交额': 'trend_amount'}, inplace=True)

            # 统计每日每个行业处于趋势的个股数量
            daily_trend_stock_counts = (
                 combined_df.dropna(subset=['stock_code'])
                 .groupby(['date', 'industry'], observed=False)['stock_code']
                 .nunique()
                 .reset_index()
            )
            daily_trend_stock_counts.rename(columns={'stock_code': 'trend_stock_count'}, inplace=True)
            print("核心计算完成。")

            # 释放不再需要的 combined_df 的内存
            del combined_df
            gc.collect()

            # --- 整理输出格式 ---
            print("整理输出格式...")
            
            # 合并趋势成交额和总成交额数据
            merged_data = daily_industry_amount.merge(
                daily_industry_total, 
                on=['date', 'industry'], 
                how='outer'
            ).fillna(0)

            # 合并趋势个股数量数据
            merged_data = merged_data.merge(
                 daily_trend_stock_counts,
                 on=['date', 'industry'],
                 how='left'
            )
            merged_data['trend_stock_count'] = merged_data['trend_stock_count'].fillna(0).astype(int)
            
            # 使用字典推导式和 groupby 可能更高效
            grouped_data = merged_data.groupby('date')
            market_structure_list = []
            for date, group in tqdm(grouped_data, desc="整理结果"):
                # 按趋势成交额降序排列行业
                group_sorted = group.sort_values('trend_amount', ascending=False)
                
                industry_amounts_dict = dict(group_sorted[['industry', 'trend_amount']].values)
                industry_total_amounts_dict = dict(group_sorted[['industry', 'total_amount']].values)
                industry_trend_stock_counts_dict = dict(group_sorted[['industry', 'trend_stock_count']].values)

                market_structure_list.append({
                    'date': date,
                    'industry_amounts': industry_amounts_dict,
                    'industry_total_amounts': industry_total_amounts_dict,
                    'industry_trend_stock_counts': industry_trend_stock_counts_dict
                })

            if not market_structure_list:
                print("没有计算出新的市场结构数据。")
                return pd.DataFrame(columns=['date', 'industry_amounts', 'industry_total_amounts', 'industry_trend_stock_counts'])

            new_market_structure_df = pd.DataFrame(market_structure_list)
            # 排序在这里可能不需要，因为groupby('date')通常是按日期顺序的
            # new_market_structure_df = new_market_structure_df.sort_values(by='date').reset_index(drop=True)

            print(f"分析完成，准备返回 {len(new_market_structure_df)} 条新计算/更新的市场结构数据。")
            return new_market_structure_df

        except Exception as e:
            print(f"分析每日市场结构时出错 (优化版): {e}")
            import traceback
            print(traceback.format_exc())
            return None # 返回 None 表示出错

    def analyze_top_industry_duration(self, turnover_threshold=100):
        """
        分析各行业保持头部市场结构的持续时间
        
        Args:
            turnover_threshold (float): 成交额阈值（单位：亿元）
            
        Returns:
            pd.DataFrame: 包含各行业头部持续时间的统计数据
        """
        try:
            # 读取历史数据
            history_data = pd.read_csv(
                os.path.join(self.data_path, "processed", "market_structure_history.csv"),
                parse_dates=['date']
            )
            
            # 标记满足条件的行业（前10且成交额>100亿）
            history_data['is_top'] = (
                (history_data['rank'] <= 10) & 
                (history_data['turnover'] > turnover_threshold)
            )
            
            # 按行业分组计算持续时间
            results = []
            for industry in history_data['industry'].unique():
                industry_data = history_data[history_data['industry'] == industry].sort_values('date')
                
                # 计算连续天数
                industry_data['streak_id'] = (
                    (industry_data['is_top'] != industry_data['is_top'].shift(1))
                    | (industry_data['date'] != industry_data['date'].shift(1) + pd.Timedelta(days=1))
                ).cumsum()
                
                # 统计头部持续时间
                top_streaks = industry_data[industry_data['is_top']].groupby('streak_id').agg({
                    'date': ['count', 'min', 'max']
                }).reset_index()
                
                if not top_streaks.empty:
                    results.append({
                        'industry': industry,
                        'max_duration': top_streaks['date']['count'].max(),
                        'total_top_days': top_streaks['date']['count'].sum(),
                        'latest_start': top_streaks['date']['min'].iloc[-1],
                        'latest_end': top_streaks['date']['max'].iloc[-1],
                        'streak_count': len(top_streaks)
                    })
            
            # 创建结果DataFrame
            result_df = pd.DataFrame(results)
            result_df = result_df.sort_values('max_duration', ascending=False)
            
            return result_df
            
        except Exception as e:
            logging.error(f"分析头部市场结构持续时间时出错: {e}")
            return None

    def update_market_structure(self):
        """更新市场结构数据"""
        try:
            # 获取最新交易日
            data_loader = DataLoader(Config())
            last_trading_date = data_loader.get_last_valid_trading_date()
            
            # 检查现有数据
            current_data = self.load_market_structure()
            if current_data is not None:
                current_latest = pd.to_datetime(current_data['date'].max())
                if current_latest >= last_trading_date:
                    print(f"市场结构数据已是最新 ({current_latest})")
                    return True
            
            # 获取行业数据
            industry_stocks_df = get_industry_data()
            if industry_stocks_df is None:
                print("获取行业数据失败")
                return False
            
            # 获取所有股票数据
            stock_data = {}
            processed_dir = os.path.join(BASE_DIR, "data", "processed")
            stock_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
            
            print("\n正在加载股票数据...")
            for file in tqdm(stock_files):
                stock_code = file.replace('_daily.pkl', '')
                file_path = os.path.join(processed_dir, file)
                try:
                    df = pd.read_pickle(file_path)
                    stock_data[stock_code] = df
                except Exception as e:
                    print(f"读取{stock_code}数据时出错: {e}")
            
            # 分析市场结构
            result = analyze_market_structure(stock_data, last_trading_date.strftime('%Y-%m-%d'), industry_stocks_df)
            if result:
                # 如果没有现有数据，创建一个空列表
                history_data = []
                if current_data is not None:
                    history_data = current_data.to_dict('records')
                
                # 保存更新后的数据
                save_market_structure(result, history_data)
                print(f"市场结构数据已更新到: {last_trading_date}")
                return True
            
            return False
            
        except Exception as e:
            print(f"更新市场结构数据时出错: {e}")
            import traceback
            print(traceback.format_exc())
            return False

    def get_latest_date(self):
        """获取最新的数据日期"""
        try:
            current_data = self.load_market_structure()
            if current_data is not None:
                return pd.to_datetime(current_data['date'].max())
            return None
        except Exception as e:
            print(f"获取最新日期时出错: {e}")
            return None

    def load_market_structure(self):
        """加载市场结构数据"""
        try:
            file_path = os.path.join(self.market_structure_dir, "daily_market_structure.pkl")
            if os.path.exists(file_path):
                return pd.read_pickle(file_path)
            return None
        except Exception as e:
            print(f"加载市场结构数据时出错: {e}")
            return None

def get_industry_data():
    """从本地Excel文件获取申万二级行业分类数据"""
    try:
        # 读取本地Excel文件
        print("正在读取本地行业分类数据...")
        excel_path = os.path.join(BASE_DIR, "data", "全部A股.xlsx")
        industry_df = pd.read_excel(excel_path)
        
        # 处理股票代码格式
        industry_df['证券代码'] = industry_df['证券代码'].astype(str)
        industry_df['代码'] = industry_df['证券代码'].str.replace(r'\.\w+$', '', regex=True)
        industry_df['代码'] = industry_df['代码'].astype(str).str.zfill(6)
        
        # 重命名相关列（根据实际Excel列名调整）
        industry_df = industry_df.rename(columns={
            '证券名称': '名称',
            '申万二级行业': '行业'
        })
        
        # 只保留需要的列
        industry_df = industry_df[['代码', '名称', '行业']]
        
        # 删除可能的重复值
        industry_df = industry_df.drop_duplicates(subset=['代码'])
        
        # 保存行业数据
        output_dir = os.path.join(BASE_DIR, "data", "industry")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        output_file = os.path.join(output_dir, 'sw_industry_stocks.pkl')
        industry_df.to_pickle(output_file)
        
        print(f"\n行业数据已保存至: {output_file}")
        print(f"共获取到 {len(industry_df)} 只股票的行业分类数据")
        
        # 显示行业统计信息
        industry_stats = industry_df['行业'].value_counts()
        print("\n行业分布统计：")
        print(f"共有 {len(industry_stats)} 个行业")
        print("前10个行业及其股票数量：")
        print(industry_stats.head(10))
        
        # 打印一些示例数据
        print("\n数据示例（前5条）：")
        print(industry_df.head())
        
        return industry_df
        
    except Exception as e:
        print(f"获取行业数据失败: {e}")
        print("\n尝试打印更多错误信息：")
        import traceback
        print(traceback.format_exc())
        return None

def analyze_market_structure(stock_data_dict: Dict[str, pd.DataFrame], date: str, industry_stocks_df: pd.DataFrame) -> Dict:
    """分析市场结构"""
    try:
        # 计算行业趋势流动性
        industry_amounts = {}  # 趋势流动性
        industry_total_amounts = {}  # 行业总成交额（新增）
        
        # 添加调试信息
        debug_info = {}
        
        # 遍历每只股票
        for stock_code, df in stock_data_dict.items():
            if df is None or df.empty or date not in df.index:
                continue
            
            # 获取股票所属行业
            industry_info = industry_stocks_df[industry_stocks_df['代码'] == stock_code]
            if industry_info.empty:
                continue
            industry = industry_info.iloc[0]['行业']
            
            # 获取股票成交额
            amount = df.loc[date, '成交额']
            
            # 累加行业总成交额（所有股票，无论是否趋势）
            if industry not in industry_total_amounts:
                industry_total_amounts[industry] = 0
            industry_total_amounts[industry] += amount
            
            # 只统计处于趋势中的股票
            if df.loc[date, 'BASICTREND'] > 0:
                # 计算趋势流动性（成交额 * 趋势系数）
                trend_coefficient = df.loc[date, 'BASICTREND']
                trend_liquidity = amount * trend_coefficient
                
                # 记录调试信息
                if industry not in debug_info:
                    debug_info[industry] = {
                        'total_amount': 0,
                        'trend_liquidity': 0,
                        'stock_count': 0
                    }
                debug_info[industry]['total_amount'] += amount
                debug_info[industry]['trend_liquidity'] += trend_liquidity
                debug_info[industry]['stock_count'] += 1
                
                # 累加到行业趋势流动性
                if industry not in industry_amounts:
                    industry_amounts[industry] = 0
                industry_amounts[industry] += trend_liquidity
        
        # 打印调试信息
        print(f"\n日期: {date} 的行业数据:")
        for industry, info in debug_info.items():
            print(f"\n行业: {industry}")
            print(f"趋势股票数量: {info['stock_count']}")
            print(f"总成交额: {info['total_amount']/100000000:.2f}亿")
            print(f"趋势流动性: {info['trend_liquidity']/100000000:.2f}亿")
            print(f"平均趋势系数: {info['trend_liquidity']/info['total_amount']:.2f}")

        # 计算总趋势流动性和行业数量
        total_amount = sum(industry_amounts.values())
        industry_count = len(industry_amounts)
        
        # 计算行业排名（按趋势流动性排序）
        industry_ranking = sorted(industry_amounts.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'date': date,
            'industry_amounts': industry_amounts,  # 现在存储的是趋势流动性
            'industry_total_amounts': industry_total_amounts,  # 行业总成交额（新增）
            'total_amount': total_amount,
            'industry_count': industry_count,
            'industry_ranking': industry_ranking
        }
        
    except Exception as e:
        print(f"分析市场结构时出错: {e}")
        return None

def analyze_market_structure_batch(args):
    """分析一批日期的市场结构"""
    dates, stock_data_dict, industry_stocks_df = args
    results = []
    for date in dates:
        result = analyze_market_structure(stock_data_dict, date, industry_stocks_df)
        if result:
            results.append(result)
    return results

def main():
    """主函数"""
    try:
        # 获取行业数据
        print("正在获取行业分类数据...")
        industry_stocks_df = get_industry_data()
        if industry_stocks_df is None:
            print("获取行业数据失败")
            return
        
        # 加载历史数据
        history_data = []
        history_file = os.path.join(BASE_DIR, "data", "market_structure", "daily_market_structure.pkl")
        if os.path.exists(history_file):
            history_data = pd.read_pickle(history_file).to_dict('records')
            existing_dates = set(data['date'] for data in history_data)
            print("\n历史数据信息:")
            print(f"历史数据条数: {len(history_data)}")
            if history_data:
                print(f"最早日期: {min(existing_dates)}")
                print(f"最新日期: {max(existing_dates)}")
        else:
            existing_dates = set()
            print("\n没有找到历史数据文件")
        
        # 获取所有股票数据
        stock_data = {}
        processed_dir = os.path.join(BASE_DIR, "data", "processed")
        stock_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
        
        print("\n正在加载股票数据...")
        for file in tqdm(stock_files):
            stock_code = file.replace('_daily.pkl', '')
            file_path = os.path.join(processed_dir, file)
            try:
                df = pd.read_pickle(file_path)
                stock_data[stock_code] = df
            except Exception as e:
                print(f"读取{stock_code}数据时出错: {e}")
        
        # 获取所有交易日期并排序
        all_dates = set()
        for df in stock_data.values():
            if df is not None and not df.empty:
                all_dates.update(df.index.strftime('%Y-%m-%d'))
        
        print("\n股票数据信息:")
        print(f"总日期数: {len(all_dates)}")
        print(f"最早日期: {min(all_dates)}")
        print(f"最新日期: {max(all_dates)}")
        
        # 只处理新增的日期
        new_dates = sorted(all_dates - existing_dates)
        
        if not new_dates:
            print("\n没有新的日期需要处理")
            return
        
        print(f"\n需要处理的日期:")
        print(f"新增日期数: {len(new_dates)}")
        print(f"开始日期: {new_dates[0]}")
        print(f"结束日期: {new_dates[-1]}")
        
        # 按日期顺序分析每一天的市场结构
        for date in tqdm(new_dates, desc="分析市场结构"):
            result = analyze_market_structure(stock_data, date, industry_stocks_df)
            if result:
                save_market_structure(result, history_data)
        
        print("市场结构分析完成")
        
    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
        print(traceback.format_exc())

def save_market_structure(result: Dict, history_data: List[Dict]):
    """保存市场结构数据"""
    try:
        # 确保日期格式统一
        if isinstance(result['date'], pd.Timestamp):
            result['date'] = result['date'].strftime('%Y-%m-%d')
        
        # 删除历史数据中与当前日期相同的记录
        history_data = [data for data in history_data if data['date'] != result['date']]
        
        # 添加新数据
        history_data.append(result)
        
        # 统一转换日期格式并排序
        for data in history_data:
            if isinstance(data['date'], pd.Timestamp):
                data['date'] = data['date'].strftime('%Y-%m-%d')
            
            # 确保 industry_durations 是字典类型
            if not isinstance(data.get('industry_durations'), dict):
                data['industry_durations'] = {}
        
        # 按日期排序
        history_data.sort(key=lambda x: pd.to_datetime(x['date']))
        
        # 去重（以防万一）
        seen_dates = set()
        unique_history = []
        for data in history_data:
            if data['date'] not in seen_dates:
                seen_dates.add(data['date'])
                unique_history.append(data)
        
        # 转换为DataFrame
        df = pd.DataFrame(unique_history)
        
        # 保存数据
        output_dir = os.path.join(BASE_DIR, "data", "market_structure")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        output_file = os.path.join(output_dir, "daily_market_structure.pkl")
        df.to_pickle(output_file)
        print(f"市场结构数据已保存至: {output_file}")
        
    except Exception as e:
        print(f"保存市场结构数据时出错: {e}")
        import traceback
        print(traceback.format_exc())

if __name__ == "__main__":
    main() 
