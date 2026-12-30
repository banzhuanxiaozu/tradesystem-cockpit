"""
分析15个有效指数在3个ADX区间的年度收益情况
"""
import pandas as pd
import numpy as np
from datetime import datetime

# 15个去重后的有效指数
SELECTED_INDICES = [
    '980017', '931494', '930986', 'H30182', '930652',
    '399673', '930713', '931079', '930997', '000941',
    '930708', '930598', '930726', 'H30270', '932000'
]

# 3个ADX区间
ADX_RANGES = [
    ('8-12', 8, 12),
    ('35-40', 35, 40),
    ('46+', 46, float('inf'))
]


def analyze_yearly_returns(file_path: str) -> dict:
    """
    分析每年每个ADX区间的收益情况
    """
    # 读取数据
    df = pd.read_excel(file_path)

    # 过滤无效数据
    df = df.dropna(subset=['买入日_ADX', '最终收益率(%)', '买入日_high', '买入日_low'])

    # 筛选15个有效指数
    df = df[df['指数代码'].astype(str).isin(SELECTED_INDICES)]

    # 提取年份
    df['买入年份'] = pd.to_datetime(df['买入日期']).dt.year

    print(f"筛选后数据: {len(df)} 条交易记录")
    print(f"年份范围: {df['买入年份'].min()} - {df['买入年份'].max()}")

    results = {}

    for range_name, low, high in ADX_RANGES:
        # 筛选ADX区间
        mask = (df['买入日_ADX'] >= low) & (df['买入日_ADX'] < high)
        range_df = df[mask]

        yearly_stats = []
        for year in sorted(range_df['买入年份'].unique()):
            year_df = range_df[range_df['买入年份'] == year]
            returns = year_df['最终收益率(%)']

            n = len(returns)
            if n == 0:
                continue

            win_trades = returns[returns > 0]
            loss_trades = returns[returns <= 0]

            win_rate = len(win_trades) / n
            avg_profit = win_trades.mean() if len(win_trades) > 0 else 0
            avg_loss = abs(loss_trades.mean()) if len(loss_trades) > 0 else 0
            expectation = win_rate * avg_profit - (1 - win_rate) * avg_loss

            yearly_stats.append({
                '年份': int(year),
                '交易数': n,
                '胜率(%)': round(win_rate * 100, 1),
                '平均盈利(%)': round(avg_profit, 2),
                '平均亏损(%)': round(avg_loss, 2),
                '期望值(%)': round(expectation, 2),
                '总收益(%)': round(returns.sum(), 2),
                '平均收益(%)': round(returns.mean(), 2)
            })

        results[range_name] = pd.DataFrame(yearly_stats)

    return results, df


def print_results(results: dict):
    """打印分析结果"""
    for range_name, df in results.items():
        print(f"\n{'='*80}")
        print(f"ADX区间: {range_name}")
        print('='*80)

        if len(df) == 0:
            print("  无数据")
            continue

        # 打印表头
        print(f"{'年份':>6} {'交易数':>8} {'胜率%':>8} {'平均盈利%':>10} {'平均亏损%':>10} {'期望值%':>10} {'总收益%':>10} {'平均收益%':>10}")
        print('-'*80)

        for _, row in df.iterrows():
            print(f"{row['年份']:>6} {row['交易数']:>8} {row['胜率(%)']:>8.1f} {row['平均盈利(%)']:>10.2f} {row['平均亏损(%)']:>10.2f} {row['期望值(%)']:>10.2f} {row['总收益(%)']:>10.2f} {row['平均收益(%)']:>10.2f}")

        # 汇总行
        print('-'*80)
        total_trades = df['交易数'].sum()
        avg_win_rate = (df['胜率(%)'] * df['交易数']).sum() / total_trades
        avg_expectation = (df['期望值(%)'] * df['交易数']).sum() / total_trades
        total_return = df['总收益(%)'].sum()

        print(f"{'合计':>6} {total_trades:>8} {avg_win_rate:>8.1f} {'-':>10} {'-':>10} {avg_expectation:>10.2f} {total_return:>10.2f}")

        # 年度统计
        positive_years = len(df[df['期望值(%)'] > 0])
        print(f"\n正期望年份: {positive_years}/{len(df)} ({positive_years/len(df)*100:.1f}%)")


def save_results(results: dict, output_path: str):
    """保存结果到Excel"""
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        for range_name, df in results.items():
            sheet_name = f'ADX_{range_name.replace("+", "plus")}'
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    print(f"\n结果已保存到: {output_path}")


def main():
    input_file = '交易明细_20260103_211114.xlsx'

    print(f"分析文件: {input_file}")
    print(f"分析指数: {len(SELECTED_INDICES)}个")
    print(f"ADX区间: {[r[0] for r in ADX_RANGES]}")

    results, df = analyze_yearly_returns(input_file)
    print_results(results)

    # 保存结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'年度ADX分析_{timestamp}.xlsx'
    save_results(results, output_file)


if __name__ == '__main__':
    main()
