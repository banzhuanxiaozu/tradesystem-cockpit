"""
分析周线筛选后的年度表现变化
重点：使用方法一（趋势确认法）对35-40和46+区间进行年度分析
"""
import pandas as pd
import numpy as np
from datetime import datetime
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '指数策略'))

SELECTED_INDICES = [
    '980017', '931494', '930986', 'H30182', '930652',
    '399673', '930713', '931079', '930997', '000941',
    '930708', '930598', '930726', 'H30270', '932000'
]

ADX_RANGES = [
    ('8-12', 8, 12),
    ('35-40', 35, 40),
    ('46+', 46, float('inf'))
]

WEEKLY_DIR = os.path.join(os.path.dirname(__file__), '指数策略', 'processed_weekly')


def load_weekly_data(code: str) -> pd.DataFrame:
    file_path = os.path.join(WEEKLY_DIR, f'{code}_weekly.csv')
    if not os.path.exists(file_path):
        return None
    try:
        df = pd.read_csv(file_path)
        df['date'] = pd.to_datetime(df['date'])
        return df.sort_values('date')
    except:
        return None


def align_weekly_data(trades_df: pd.DataFrame, weekly_df: pd.DataFrame) -> pd.DataFrame:
    if weekly_df is None or weekly_df.empty:
        return None

    trades_df = trades_df.copy()
    trades_df['_buy_date'] = pd.to_datetime(trades_df['买入日期'])

    weekly_cols = ['date', 'TREND_STATE', 'BASICTREND']
    available_cols = [c for c in weekly_cols if c in weekly_df.columns]
    weekly_small = weekly_df[available_cols].copy()

    merged = pd.merge_asof(
        trades_df.sort_values('_buy_date'),
        weekly_small.sort_values('date'),
        left_on='_buy_date',
        right_on='date',
        direction='backward'
    )
    return merged


def calculate_stats(returns: pd.Series) -> dict:
    n = len(returns)
    if n == 0:
        return {'n': 0, 'win_rate': 0, 'expectation': 0}

    win_trades = returns[returns > 0]
    loss_trades = returns[returns <= 0]
    win_rate = len(win_trades) / n
    avg_profit = win_trades.mean() if len(win_trades) > 0 else 0
    avg_loss = abs(loss_trades.mean()) if len(loss_trades) > 0 else 0
    expectation = win_rate * avg_profit - (1 - win_rate) * avg_loss

    return {
        'n': n,
        'win_rate': round(win_rate * 100, 1),
        'expectation': round(expectation, 2)
    }


def main():
    input_file = '交易明细_20260103_211114.xlsx'

    print("=" * 90)
    print("周线筛选后的年度表现分析")
    print("方法：趋势确认法 (TREND_STATE>=1 或 BASICTREND=1)")
    print("=" * 90)

    # 读取并处理数据
    df = pd.read_excel(input_file)
    df = df.dropna(subset=['买入日_ADX', '最终收益率(%)', '买入日_high', '买入日_low'])
    df = df[df['指数代码'].astype(str).isin(SELECTED_INDICES)]

    # 关联周线数据
    all_merged = []
    for code in SELECTED_INDICES:
        code_df = df[df['指数代码'].astype(str) == code]
        if len(code_df) == 0:
            continue
        weekly_df = load_weekly_data(code)
        if weekly_df is None:
            continue
        merged = align_weekly_data(code_df, weekly_df)
        if merged is not None:
            all_merged.append(merged)

    merged_df = pd.concat(all_merged, ignore_index=True)

    # 应用趋势确认筛选
    merged_df['周线趋势通过'] = ((merged_df['TREND_STATE'] >= 1) | (merged_df['BASICTREND'] == 1)).astype(int)
    merged_df['买入年份'] = pd.to_datetime(merged_df['买入日期']).dt.year

    # 对每个ADX区间分析年度表现
    for range_name, low, high in ADX_RANGES:
        print(f"\n{'='*90}")
        print(f"ADX区间: {range_name}")
        print("="*90)

        mask = (merged_df['买入日_ADX'] >= low) & (merged_df['买入日_ADX'] < high)
        range_df = merged_df[mask]

        if len(range_df) == 0:
            print("  无数据")
            continue

        # 年度统计
        yearly_results = []
        years = sorted(range_df['买入年份'].unique())

        print(f"\n{'年份':>6} | {'全部':^20} | {'筛选后':^20} | {'提升':>8}")
        print(f"{'':>6} | {'样本':>6} {'期望%':>7} {'胜率%':>6} | {'样本':>6} {'期望%':>7} {'胜率%':>6} | {'期望%':>8}")
        print("-" * 90)

        positive_all = 0
        positive_filtered = 0

        for year in years:
            year_df = range_df[range_df['买入年份'] == year]
            year_pass_df = year_df[year_df['周线趋势通过'] == 1]

            all_stats = calculate_stats(year_df['最终收益率(%)'])
            pass_stats = calculate_stats(year_pass_df['最终收益率(%)'])

            improve = pass_stats['expectation'] - all_stats['expectation'] if pass_stats['n'] > 0 else 0

            if all_stats['expectation'] > 0:
                positive_all += 1
            if pass_stats['n'] > 0 and pass_stats['expectation'] > 0:
                positive_filtered += 1

            print(f"{int(year):>6} | {all_stats['n']:>6} {all_stats['expectation']:>7.2f} {all_stats['win_rate']:>6.1f} | "
                  f"{pass_stats['n']:>6} {pass_stats['expectation']:>7.2f} {pass_stats['win_rate']:>6.1f} | {improve:>8.2f}")

            yearly_results.append({
                '年份': int(year),
                '全部样本': all_stats['n'],
                '全部期望': all_stats['expectation'],
                '筛选样本': pass_stats['n'],
                '筛选期望': pass_stats['expectation'],
                '期望提升': round(improve, 2)
            })

        # 汇总
        print("-" * 90)
        total_all = calculate_stats(range_df['最终收益率(%)'])
        total_pass = calculate_stats(range_df[range_df['周线趋势通过'] == 1]['最终收益率(%)'])
        total_improve = total_pass['expectation'] - total_all['expectation']

        print(f"{'合计':>6} | {total_all['n']:>6} {total_all['expectation']:>7.2f} {total_all['win_rate']:>6.1f} | "
              f"{total_pass['n']:>6} {total_pass['expectation']:>7.2f} {total_pass['win_rate']:>6.1f} | {total_improve:>8.2f}")

        # 稳定性对比
        total_years = len([y for y in yearly_results if y['全部样本'] > 0])
        filtered_years = len([y for y in yearly_results if y['筛选样本'] > 0])

        print(f"\n稳定性对比:")
        print(f"  全部: 正期望年份 {positive_all}/{total_years} ({positive_all/total_years*100:.1f}%)")
        if filtered_years > 0:
            print(f"  筛选后: 正期望年份 {positive_filtered}/{filtered_years} ({positive_filtered/filtered_years*100:.1f}%)")

    # 保存结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print(f"\n分析完成 @ {timestamp}")


if __name__ == '__main__':
    main()
