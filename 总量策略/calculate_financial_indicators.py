#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
财务指标计算脚本
A股利润表数据财务指标计算工具

功能：
1. 从profit_sheet文件夹读取所有股票的利润表数据
2. 计算毛利率、净利率、营收增长率
3. 将结果保存到financial_indicators文件夹

使用方法：
    python calculate_financial_indicators.py              # 默认处理所有股票
    python calculate_financial_indicators.py --stock 000001   # 处理指定股票
    python calculate_financial_indicators.py --update     # 只更新最新数据

作者: Claude
日期: 2025-09-01
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
import argparse
import multiprocessing as mp
from datetime import datetime
from tqdm import tqdm
from functools import partial
import time
import platform
from typing import Optional

STATEMENT_FILE_SUFFIXES = ('.csv', '.pkl')


def resolve_profit_file(profit_sheet_dir: str, stock_code: str) -> Optional[str]:
    """
    返回利润表文件路径，优先使用 CSV，其次兼容旧的 PKL。
    """
    for suffix in STATEMENT_FILE_SUFFIXES:
        candidate = os.path.join(profit_sheet_dir, f'{stock_code}{suffix}')
        if os.path.exists(candidate):
            return candidate
    return None


def load_profit_dataframe(file_path: str) -> Optional[pd.DataFrame]:
    """
    根据扩展名读取利润表数据。
    """
    try:
        if file_path.endswith('.csv'):
            return pd.read_csv(file_path)
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    except Exception as exc:
        print(f'[ERROR] 读取利润表 {file_path} 失败: {exc}')
        return None

def calculate_single_stock_financial_indicators(stock_data):
    """
    计算单个股票的财务指标（多进程友好版本）
    """
    if stock_data is None or stock_data.empty:
        return None
        
    # 复制数据并按日期排序
    df = stock_data.copy()
    if 'REPORT_DATE' in df.columns:
        df['REPORT_DATE'] = pd.to_datetime(df['REPORT_DATE'])
        df = df.sort_values('REPORT_DATE')
        df.reset_index(drop=True, inplace=True)
    
    # ========== 新增：TTM计算 ==========
    # 第1步：将累计值转换为单季度值
    df_with_quarterly = convert_cumulative_to_quarterly(df)
    
    # 第2步：计算TTM值
    df_with_ttm = calculate_ttm_values(df_with_quarterly)
    
    # 初始化结果DataFrame
    result_df = pd.DataFrame()
    result_df['report_date'] = df_with_ttm['REPORT_DATE'] if 'REPORT_DATE' in df_with_ttm.columns else range(len(df_with_ttm))
    result_df['stock_code'] = df_with_ttm['STOCK_CODE'].iloc[0] if 'STOCK_CODE' in df_with_ttm.columns else 'Unknown'
    result_df['stock_name'] = df_with_ttm['STOCK_NAME'].iloc[0] if 'STOCK_NAME' in df_with_ttm.columns else 'Unknown'
    
    # 获取基础财务数据（原始累计值）
    operate_income = df_with_ttm['OPERATE_INCOME'] if 'OPERATE_INCOME' in df_with_ttm.columns else pd.Series([np.nan] * len(df_with_ttm))
    net_profit = df_with_ttm['NETPROFIT'] if 'NETPROFIT' in df_with_ttm.columns else pd.Series([np.nan] * len(df_with_ttm))
    parent_net_profit = df_with_ttm['PARENT_NETPROFIT'] if 'PARENT_NETPROFIT' in df_with_ttm.columns else pd.Series([np.nan] * len(df_with_ttm))
    
    # 智能识别成本字段（兼容不同行业）
    if 'OPERATE_COST' in df_with_ttm.columns:
        operate_cost = df_with_ttm['OPERATE_COST']
        cost_field_name = 'OPERATE_COST'
    elif 'OPERATE_EXPENSE' in df_with_ttm.columns:
        operate_cost = df_with_ttm['OPERATE_EXPENSE']
        cost_field_name = 'OPERATE_EXPENSE'
    else:
        operate_cost = pd.Series([np.nan] * len(df_with_ttm))
        cost_field_name = 'OPERATE_COST'
    
    # 保存原始数据
    result_df['operate_income'] = operate_income
    result_df['operate_cost'] = operate_cost
    result_df['net_profit'] = net_profit
    result_df['parent_net_profit'] = parent_net_profit
    
    # 获取TTM数据
    ttm_income = df_with_ttm['OPERATE_INCOME_TTM'] if 'OPERATE_INCOME_TTM' in df_with_ttm.columns else pd.Series([np.nan] * len(df_with_ttm))
    ttm_net_profit = df_with_ttm['NETPROFIT_TTM'] if 'NETPROFIT_TTM' in df_with_ttm.columns else pd.Series([np.nan] * len(df_with_ttm))
    ttm_parent_net_profit = df_with_ttm['PARENT_NETPROFIT_TTM'] if 'PARENT_NETPROFIT_TTM' in df_with_ttm.columns else pd.Series([np.nan] * len(df_with_ttm))
    
    # TTM成本数据
    ttm_cost_field = f'{cost_field_name}_TTM'
    ttm_cost = df_with_ttm[ttm_cost_field] if ttm_cost_field in df_with_ttm.columns else pd.Series([np.nan] * len(df_with_ttm))
    
    # 保存TTM数据
    result_df['ttm_operate_income'] = ttm_income
    result_df['ttm_operate_cost'] = ttm_cost
    result_df['ttm_net_profit'] = ttm_net_profit
    result_df['ttm_parent_net_profit'] = ttm_parent_net_profit
    
    # ========== 原始指标计算（基于累计值） ==========
    # 计算毛利率（原始方法）
    result_df['gross_margin'] = np.where(
        (operate_income.notna()) & (operate_cost.notna()) & (operate_income != 0),
        ((operate_income - operate_cost) / operate_income) * 100,
        np.nan
    )
    
    # 计算净利率（原始方法）
    result_df['net_margin'] = np.where(
        (net_profit.notna()) & (operate_income.notna()) & (operate_income != 0),
        (net_profit / operate_income) * 100,
        np.nan
    )
    
    # 计算归母净利率（原始方法）
    result_df['parent_net_margin'] = np.where(
        (parent_net_profit.notna()) & (operate_income.notna()) & (operate_income != 0),
        (parent_net_profit / operate_income) * 100,
        np.nan
    )
    
    # ========== TTM指标计算 ==========
    # TTM毛利率
    result_df['ttm_gross_margin'] = np.where(
        (ttm_income.notna()) & (ttm_cost.notna()) & (ttm_income != 0),
        ((ttm_income - ttm_cost) / ttm_income) * 100,
        np.nan
    )
    
    # TTM净利率
    result_df['ttm_net_margin'] = np.where(
        (ttm_net_profit.notna()) & (ttm_income.notna()) & (ttm_income != 0),
        (ttm_net_profit / ttm_income) * 100,
        np.nan
    )
    
    # TTM归母净利率
    result_df['ttm_parent_net_margin'] = np.where(
        (ttm_parent_net_profit.notna()) & (ttm_income.notna()) & (ttm_income != 0),
        (ttm_parent_net_profit / ttm_income) * 100,
        np.nan
    )
    
    # TTM毛利率和净利率的变化率
    result_df['ttm_gross_margin_change'] = result_df['ttm_gross_margin'].diff()
    result_df['ttm_net_margin_change'] = result_df['ttm_net_margin'].diff()
    result_df['ttm_parent_net_margin_change'] = result_df['ttm_parent_net_margin'].diff()
    
    # 计算营收同比增长率（基于原始数据）
    result_df['revenue_growth_yoy'] = calculate_yoy_growth(df, operate_income)
    
    # 计算营收环比增长率
    result_df['revenue_growth_qoq'] = operate_income.pct_change(fill_method=None) * 100
    
    # TTM营收同比增长率
    ttm_income_yoy = calculate_yoy_growth(df_with_ttm, ttm_income)
    result_df['ttm_revenue_growth_yoy'] = ttm_income_yoy
    
    # ========== 财务评分计算（基于TTM指标） ==========
    
    # 1. TTM营收同比增长评分：同比增长20%以上得5分
    result_df['ttm_revenue_growth_score'] = np.where(
        (result_df['ttm_revenue_growth_yoy'].notna()) & (result_df['ttm_revenue_growth_yoy'] >= 20),
        5, 0
    )
    
    # 2. TTM毛利率水平评分：毛利率大于30%得5分
    result_df['ttm_gross_margin_level_score'] = np.where(
        (result_df['ttm_gross_margin'].notna()) & (result_df['ttm_gross_margin'] >= 30),
        5, 0
    )
    
    # 3. TTM毛利率趋势评分：毛利率上行得5分
    result_df['ttm_gross_margin_trend_score'] = np.where(
        (result_df['ttm_gross_margin_change'].notna()) & (result_df['ttm_gross_margin_change'] > 0),
        5, 0
    )
    
    # 4. TTM净利率趋势评分：净利率大于0且上行得5分
    result_df['ttm_net_margin_trend_score'] = np.where(
        (result_df['ttm_net_margin'].notna()) & (result_df['ttm_net_margin'] > 0) &
        (result_df['ttm_net_margin_change'].notna()) & (result_df['ttm_net_margin_change'] > 0),
        5, 0
    )
    
    # 5. 计算TTM总评分（满分20分）
    result_df['ttm_financial_score_total'] = (
        result_df['ttm_revenue_growth_score'] + 
        result_df['ttm_gross_margin_level_score'] + 
        result_df['ttm_gross_margin_trend_score'] + 
        result_df['ttm_net_margin_trend_score']
    )
    
    # ========== 保留原始评分计算作为对比 ==========
    
    # 1. 营收同比增长评分：同比增长20%以上得5分
    result_df['revenue_growth_score'] = np.where(
        (result_df['revenue_growth_yoy'].notna()) & (result_df['revenue_growth_yoy'] >= 20),
        5, 0
    )
    
    # 2. 毛利率水平评分：毛利率大于30%得5分
    result_df['gross_margin_level_score'] = np.where(
        (result_df['gross_margin'].notna()) & (result_df['gross_margin'] >= 30),
        5, 0
    )
    
    # 3. 毛利率趋势评分：毛利率上行得5分
    gross_margin_change = result_df['gross_margin'].diff()
    result_df['gross_margin_trend_score'] = np.where(
        (gross_margin_change.notna()) & (gross_margin_change > 0),
        5, 0
    )
    
    # 4. 净利率趋势评分：净利率大于0且上行得5分
    net_margin_change = result_df['net_margin'].diff()
    result_df['net_margin_trend_score'] = np.where(
        (result_df['net_margin'].notna()) & (result_df['net_margin'] > 0) &
        (net_margin_change.notna()) & (net_margin_change > 0),
        5, 0
    )
    
    # 5. 计算原始总评分（满分20分）
    result_df['financial_score_total'] = (
        result_df['revenue_growth_score'] + 
        result_df['gross_margin_level_score'] + 
        result_df['gross_margin_trend_score'] + 
        result_df['net_margin_trend_score']
    )
    
    # ========== 评分计算结束 ==========
    
    # 设置日期为索引（UI代码依赖此格式）
    if 'REPORT_DATE' in df_with_ttm.columns and 'report_date' in result_df.columns:
        result_df.set_index('report_date', inplace=True)
    
    return result_df

def convert_cumulative_to_quarterly(df):
    """
    将累计值转换为单季度值
    
    Args:
        df: 按日期排序的DataFrame，包含REPORT_DATE列
        
    Returns:
        DataFrame: 添加了单季度值的数据框
    """
    if 'REPORT_DATE' not in df.columns:
        return df
    
    df_result = df.copy()
    dates = pd.to_datetime(df_result['REPORT_DATE'])
    
    # 需要转换的财务字段
    financial_fields = ['OPERATE_INCOME', 'OPERATE_COST', 'OPERATE_EXPENSE', 'NETPROFIT', 'PARENT_NETPROFIT']
    available_fields = [field for field in financial_fields if field in df_result.columns]
    
    # 为每个字段添加单季度版本
    for field in available_fields:
        quarterly_values = []
        
        for i, current_date in enumerate(dates):
            current_value = df_result[field].iloc[i]
            
            # 判断季度
            month = current_date.month
            year = current_date.year
            
            if month == 3:  # Q1，直接使用
                quarterly_values.append(current_value)
            elif month in [6, 9, 12]:  # Q2, Q3, Q4
                # 找到同年前一个季度的数据
                if month == 6:  # Q2
                    prev_month = 3
                elif month == 9:  # Q3
                    prev_month = 6
                else:  # Q4 (month == 12)
                    prev_month = 9
                
                # 查找前一季度的数据
                prev_data = df_result[
                    (dates.dt.year == year) & 
                    (dates.dt.month == prev_month) &
                    (dates < current_date)
                ]
                
                if not prev_data.empty and pd.notna(current_value):
                    prev_value = prev_data[field].iloc[-1]  # 取最新的
                    if pd.notna(prev_value):
                        quarterly_value = current_value - prev_value
                    else:
                        quarterly_value = current_value
                else:
                    quarterly_value = current_value
                
                quarterly_values.append(quarterly_value)
            else:
                # 非标准报告期，直接使用原值
                quarterly_values.append(current_value)
        
        # 添加单季度字段
        df_result[f'{field}_Q'] = quarterly_values
    
    return df_result

def calculate_ttm_values(df):
    """
    计算TTM（过去4个季度滚动）值
    
    Args:
        df: 包含单季度值的DataFrame
        
    Returns:
        DataFrame: 添加了TTM值的数据框
    """
    if 'REPORT_DATE' not in df.columns:
        return df
        
    df_result = df.copy()
    dates = pd.to_datetime(df_result['REPORT_DATE'])
    
    # 需要计算TTM的字段（单季度版本）
    quarterly_fields = [col for col in df_result.columns if col.endswith('_Q')]
    
    for q_field in quarterly_fields:
        ttm_field = q_field.replace('_Q', '_TTM')
        ttm_values = []
        
        for i, current_date in enumerate(dates):
            # 获取过去4个季度的数据（包括当前季度）
            past_data = df_result.loc[:i]  # 包括当前及之前的所有数据
            
            if len(past_data) >= 4:
                # 取最近4个有效的季度数据
                recent_4q = past_data[q_field].dropna().tail(4)
                if len(recent_4q) == 4:
                    ttm_value = recent_4q.sum()
                else:
                    ttm_value = np.nan
            else:
                ttm_value = np.nan
            
            ttm_values.append(ttm_value)
        
        df_result[ttm_field] = ttm_values
    
    return df_result

def calculate_yoy_growth(df, income_series):
    """计算同比增长率"""
    if 'REPORT_DATE' not in df.columns:
        return pd.Series([np.nan] * len(df))
        
    yoy_growth = []
    dates = pd.to_datetime(df['REPORT_DATE'])
    
    for i, current_date in enumerate(dates):
        current_income = income_series.iloc[i]
        
        # 查找去年同期数据
        target_date = current_date.replace(year=current_date.year - 1)
        
        # 在前面的数据中查找最接近的日期
        prev_data = df[dates < current_date].copy()
        if not prev_data.empty:
            prev_dates = pd.to_datetime(prev_data['REPORT_DATE'])
            # 找到最接近去年同期的数据
            date_diff = abs((prev_dates - target_date).dt.days)
            if date_diff.min() <= 180:  # 允许180天的误差
                closest_idx = date_diff.idxmin()
                prev_income = income_series.loc[closest_idx]
                
                if pd.notna(current_income) and pd.notna(prev_income) and prev_income != 0:
                    growth = ((current_income - prev_income) / prev_income) * 100
                    yoy_growth.append(growth)
                else:
                    yoy_growth.append(np.nan)
            else:
                yoy_growth.append(np.nan)
        else:
            yoy_growth.append(np.nan)
    
    return pd.Series(yoy_growth)

def process_stock_batch(args):
    """
    多进程批量处理财报，兼容 CSV/PKL 输入。

    Args:
        args: (stock_codes, profit_sheet_dir, output_dir)

    Returns:
        tuple[int, list]: (成功数量, 失败列表)
    """
    stock_codes, profit_sheet_dir, output_dir = args

    success_count = 0
    failed_stocks = []

    for stock_code in stock_codes:
        try:
            profit_file = resolve_profit_file(profit_sheet_dir, stock_code)
            if not profit_file:
                failed_stocks.append((stock_code, '利润表文件不存在'))
                continue

            profit_data = load_profit_dataframe(profit_file)
            if profit_data is None or profit_data.empty:
                failed_stocks.append((stock_code, '利润表为空或读取失败'))
                continue

            indicators = calculate_single_stock_financial_indicators(profit_data)
            if indicators is None or indicators.empty:
                failed_stocks.append((stock_code, '指标计算结果为空'))
                continue

            output_file = os.path.join(output_dir, f'{stock_code}.pkl')
            with open(output_file, 'wb') as f:
                pickle.dump(indicators, f)

            success_count += 1

        except Exception as e:  # noqa: BLE001
            failed_stocks.append((stock_code, str(e)))

    return success_count, failed_stocks


class FinancialIndicatorCalculator:
    """财务指标计算器"""
    
    def __init__(self, data_dir=None):
        """
        初始化计算器
        
        Args:
            data_dir: 数据目录路径，默认为当前脚本所在目录的data子目录
        """
        if data_dir is None:
            # 获取当前脚本所在目录
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.data_dir = os.path.join(script_dir, 'data')
        else:
            self.data_dir = data_dir
            
        self.profit_sheet_dir = os.path.join(self.data_dir, 'profit_sheet')
        self.output_dir = os.path.join(self.data_dir, 'financial_indicators')
        
        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 日志信息
        self.processed_count = 0
        self.failed_stocks = []
        
    def calculate_single_stock_indicators(self, stock_data):
        """
        计算单个股票的财务指标
        
        Args:
            stock_data: 股票利润表DataFrame
            
        Returns:
            DataFrame: 包含财务指标的数据
        """
        # 调用全局函数进行计算
        return calculate_single_stock_financial_indicators(stock_data)
    
        def process_single_stock(self, stock_code):
        """处理单只股票。"""
        try:
            profit_file = resolve_profit_file(self.profit_sheet_dir, stock_code)
            if not profit_file:
                print(f'[WARNING] 利润表文件不存在: {stock_code}')
                return False

            profit_data = load_profit_dataframe(profit_file)
            if profit_data is None or profit_data.empty:
                print(f'[WARNING] 股票 {stock_code} 利润表为空或读取失败')
                return False

            indicators = self.calculate_single_stock_indicators(profit_data)
            if indicators is None or indicators.empty:
                print(f'[WARNING] 股票 {stock_code} 财务指标为空')
                return False

            output_file = os.path.join(self.output_dir, f'{stock_code}.pkl')
            with open(output_file, 'wb') as f:
                pickle.dump(indicators, f)

            self.processed_count += 1
            return True

        except Exception as e:  # noqa: BLE001
            error_msg = f'[ERROR] 处理股票 {stock_code} 失败: {str(e)}'
            print(error_msg)
            self.failed_stocks.append((stock_code, str(e)))
            return False
                
            with open(profit_file, 'rb') as f:
                profit_data = pickle.load(f)
            
            # 计算财务指标
            indicators = self.calculate_single_stock_indicators(profit_data)
            if indicators is None or indicators.empty:
                print(f'[WARNING] 股票 {stock_code} 计算结果为空')
                return False
            
            # 保存结果
            output_file = os.path.join(self.output_dir, f'{stock_code}.pkl')
            with open(output_file, 'wb') as f:
                pickle.dump(indicators, f)
            
            self.processed_count += 1
            return True
            
        except Exception as e:
            error_msg = f'[ERROR] 处理股票 {stock_code} 失败: {str(e)}'
            print(error_msg)
            self.failed_stocks.append((stock_code, str(e)))
            return False
    
    def get_stock_list(self):
        """获取可用的股票代码列表。"""
        if not os.path.exists(self.profit_sheet_dir):
            print(f'[ERROR] 利润表数据目录不存在: {self.profit_sheet_dir}')
            return []

        files = [
            f for f in os.listdir(self.profit_sheet_dir)
            if f.endswith('.csv') or f.endswith('.pkl')
        ]
        if not files:
            return []

        stock_codes = sorted({os.path.splitext(f)[0] for f in files})
        return stock_codes
    
    def process_all_stocks(self, show_progress=True, n_workers=None, batch_size=100):
        """
        处理所有股票（支持多进程）
        
        Args:
            show_progress: 是否显示进度条
            n_workers: 进程数（None为自动检测CPU核心数-1）
            batch_size: 每批处理的股票数量
        """
        stock_list = self.get_stock_list()
        if not stock_list:
            print('[ERROR] 未找到任何股票数据文件')
            return
        
        # 确定进程数
        if n_workers is None:
            n_workers = max(1, mp.cpu_count() - 1)
        
        print(f'[INFO] 开始处理 {len(stock_list)} 只股票的财务指标计算')
        print(f'[INFO] 数据源目录: {self.profit_sheet_dir}')
        print(f'[INFO] 输出目录: {self.output_dir}')
        print(f'[INFO] 使用进程数: {n_workers}')
        print(f'[INFO] 批次大小: {batch_size}')
        print('-' * 80)
        
        # 重置计数器
        self.processed_count = 0
        self.failed_stocks = []
        
        # 如果股票数量较少或只使用1个进程，使用单线程模式
        if len(stock_list) < batch_size or n_workers == 1:
            print('[INFO] 使用单线程模式')
            if show_progress:
                for stock_code in tqdm(stock_list, desc='处理股票'):
                    self.process_single_stock(stock_code)
            else:
                for i, stock_code in enumerate(stock_list):
                    success = self.process_single_stock(stock_code)
                    if (i + 1) % 100 == 0:
                        print(f'[INFO] 已处理 {i + 1}/{len(stock_list)} 只股票')
        else:
            # 使用多进程模式
            print(f'[INFO] 使用多进程模式 ({n_workers} 进程)')
            start_time = time.time()
            
            # 将股票列表分批
            batches = []
            for i in range(0, len(stock_list), batch_size):
                batch = stock_list[i:i + batch_size]
                batches.append((batch, self.profit_sheet_dir, self.output_dir))
            
            print(f'[INFO] 分成 {len(batches)} 个批次')
            
            # 使用进程池处理
            if show_progress:
                with mp.Pool(processes=n_workers) as pool:
                    results = list(tqdm(
                        pool.imap(process_stock_batch, batches),
                        total=len(batches),
                        desc='处理批次',
                        unit='batch'
                    ))
            else:
                with mp.Pool(processes=n_workers) as pool:
                    results = pool.map(process_stock_batch, batches)
                    for i, _ in enumerate(results, 1):
                        if i % max(1, len(batches) // 10) == 0:
                            print(f'[INFO] 已完成 {i}/{len(batches)} 个批次')
            
            # 汇总结果
            for success_count, failed_list in results:
                self.processed_count += success_count
                self.failed_stocks.extend(failed_list)
            
            elapsed_time = time.time() - start_time
            speed = len(stock_list) / elapsed_time if elapsed_time > 0 else 0
            print(f'[INFO] 多进程处理完成，耗时: {elapsed_time:.2f}秒')
            print(f'[INFO] 处理速度: {speed:.1f} 股票/秒')
        
        # 输出处理结果
        self._print_summary()
    
    def process_update_mode(self):
        """仅更新需要重新计算的股票。"""
        stock_list = self.get_stock_list()
        update_list = []

        for stock_code in stock_list:
            profit_file = resolve_profit_file(self.profit_sheet_dir, stock_code)
            if not profit_file:
                continue

            output_file = os.path.join(self.output_dir, f'{stock_code}.pkl')

            if not os.path.exists(output_file):
                update_list.append(stock_code)
            else:
                profit_mtime = os.path.getmtime(profit_file)
                output_mtime = os.path.getmtime(output_file)
                if profit_mtime > output_mtime:
                    update_list.append(stock_code)

        if not update_list:
            print('[INFO] 所有股票的财务指标均为最新，跳过更新')
            return

        print(f'[INFO] 需要更新 {len(update_list)} 只股票的财务指标')

        self.processed_count = 0
        self.failed_stocks = []

        for stock_code in tqdm(update_list, desc='更新股票'):
            self.process_single_stock(stock_code)

        self._print_summary()
    
    def _print_summary(self):
        """打印处理摘要"""
        print('\n' + '=' * 80)
        print('[INFO] 处理完成!')
        print(f'[INFO] 成功处理: {self.processed_count} 只股票')
        print(f'[INFO] 失败数量: {len(self.failed_stocks)} 只股票')
        
        if self.failed_stocks:
            print('\n[ERROR] 处理失败的股票列表:')
            for stock_code, error in self.failed_stocks[:10]:  # 只显示前10个错误
                print(f'  - {stock_code}: {error}')
            if len(self.failed_stocks) > 10:
                print(f'  ... 还有 {len(self.failed_stocks) - 10} 个错误')
        
        print('=' * 80)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='A股财务指标计算工具')
    parser.add_argument('--all', action='store_true', help='处理所有股票 (默认行为)')
    parser.add_argument('--stock', type=str, help='处理指定股票代码 (如: 000001)')
    parser.add_argument('--update', action='store_true', help='更新模式：只处理需要更新的股票')
    parser.add_argument('--data-dir', type=str, help='指定数据目录路径')
    parser.add_argument('--workers', type=int, help='进程数 (默认为CPU核心数-1)')
    parser.add_argument('--batch-size', type=int, default=100, help='每批处理股票数 (默认100)')
    parser.add_argument('--single-thread', action='store_true', help='强制使用单线程模式')
    
    args = parser.parse_args()
    
    # 创建计算器实例
    calculator = FinancialIndicatorCalculator(args.data_dir)
    
    # 根据参数执行相应操作
    if args.stock:
        stock_code = args.stock.zfill(6)  # 确保股票代码为6位
        print(f'[INFO] 处理股票: {stock_code}')
        success = calculator.process_single_stock(stock_code)
        if success:
            print(f'[INFO] 股票 {stock_code} 处理完成')
        else:
            print(f'[ERROR] 股票 {stock_code} 处理失败')
    elif args.update:
        calculator.process_update_mode()
    else:
        # 默认处理所有股票
        n_workers = 1 if args.single_thread else args.workers
        
        # 确保多进程在Windows上正常工作
        if platform.system().lower() == 'windows' and n_workers != 1:
            print(f'[INFO] Windows平台多进程模式，使用 {n_workers} 个进程')
            # Windows需要设置multiprocessing的start method
            mp.set_start_method('spawn', force=True)
        
        calculator.process_all_stocks(
            show_progress=True,
            n_workers=n_workers,
            batch_size=args.batch_size
        )


if __name__ == '__main__':
    # Windows多进程支持
    if platform.system().lower() == 'windows':
        mp.freeze_support()
    main()
