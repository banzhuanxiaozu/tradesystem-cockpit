"""
ADX分类交易期望分析
按ADX值分组，计算各组的胜率、平均盈利、平均亏损和期望值
"""
import pandas as pd
import numpy as np
from datetime import datetime


def analyze_adx_expectation(file_path: str, filter_invalid: bool = True) -> pd.DataFrame:
    """
    分析交易数据，按ADX分组计算期望值

    Args:
        file_path: 交易明细Excel文件路径
        filter_invalid: 是否过滤掉high/low缺失导致的无效ADX记录

    Returns:
        分析结果DataFrame
    """
    # 读取数据
    df = pd.read_excel(file_path)

    # 过滤掉ADX为空的记录
    df = df.dropna(subset=['买入日_ADX', '最终收益率(%)'])

    # 过滤掉high/low缺失导致的无效数据（这些指数的历史数据缺少high/low）
    if filter_invalid:
        original_count = len(df)
        # 排除high或low为NaN的记录
        df = df.dropna(subset=['买入日_high', '买入日_low'])
        filtered_count = original_count - len(df)
        if filtered_count > 0:
            print(f"已过滤 {filtered_count} 条high/low缺失的无效记录")

    # 定义ADX分组区间
    bins = [0, 10, 20, 30, 40, 50, float('inf')]
    labels = ['0-10', '10-20', '20-30', '30-40', '40-50', '50+']

    # 创建分组列
    df['ADX分组'] = pd.cut(df['买入日_ADX'], bins=bins, labels=labels, right=False)

    # 计算各组统计指标
    results = []
    for group_name in labels:
        group_df = df[df['ADX分组'] == group_name]

        if len(group_df) == 0:
            continue

        # 样本数
        sample_count = len(group_df)

        # 盈利和亏损交易
        profit_trades = group_df[group_df['最终收益率(%)'] > 0]
        loss_trades = group_df[group_df['最终收益率(%)'] <= 0]

        # 胜率
        win_rate = len(profit_trades) / sample_count

        # 平均盈利（盈利交易的平均收益率）
        avg_profit = profit_trades['最终收益率(%)'].mean() if len(profit_trades) > 0 else 0

        # 平均亏损（亏损交易的平均亏损率的绝对值）
        avg_loss = abs(loss_trades['最终收益率(%)'].mean()) if len(loss_trades) > 0 else 0

        # 期望值 = 胜率 × 平均盈利 - (1-胜率) × 平均亏损
        expectation = win_rate * avg_profit - (1 - win_rate) * avg_loss

        # 额外统计：平均收益率、最大盈利、最大亏损
        avg_return = group_df['最终收益率(%)'].mean()
        max_profit = group_df['最终收益率(%)'].max()
        max_loss = group_df['最终收益率(%)'].min()

        results.append({
            'ADX区间': group_name,
            '样本数': sample_count,
            '胜率(%)': round(win_rate * 100, 2),
            '平均盈利(%)': round(avg_profit, 2),
            '平均亏损(%)': round(avg_loss, 2),
            '期望值(%)': round(expectation, 2),
            '平均收益率(%)': round(avg_return, 2),
            '最大盈利(%)': round(max_profit, 2),
            '最大亏损(%)': round(max_loss, 2)
        })

    return pd.DataFrame(results)


def print_results(result_df: pd.DataFrame):
    """打印格式化的结果表格"""
    print("\n" + "=" * 100)
    print("ADX分类交易期望分析结果")
    print("=" * 100)
    print(f"\n期望公式: 期望 = 胜率 × 平均盈利 - (1-胜率) × 平均亏损\n")

    # 打印表头
    headers = ['ADX区间', '样本数', '胜率(%)', '平均盈利(%)', '平均亏损(%)',
               '期望值(%)', '平均收益率(%)', '最大盈利(%)', '最大亏损(%)']

    # 计算每列宽度
    col_widths = [12, 10, 10, 12, 12, 12, 14, 12, 12]

    # 打印表头
    header_line = '|'
    for h, w in zip(headers, col_widths):
        header_line += f' {h:^{w}} |'
    print(header_line)
    print('|' + '-' * (sum(col_widths) + len(col_widths) * 3 - 1) + '|')

    # 打印数据行
    for _, row in result_df.iterrows():
        data_line = '|'
        for h, w in zip(headers, col_widths):
            val = row[h]
            if isinstance(val, (int, np.integer)):
                data_line += f' {val:>{w}} |'
            else:
                data_line += f' {val:>{w}.2f} |' if isinstance(val, float) else f' {val:^{w}} |'
        print(data_line)

    print("=" * 100)

    # 找出期望值最高的区间
    best_idx = result_df['期望值(%)'].idxmax()
    best_row = result_df.loc[best_idx]
    print(f"\n最佳ADX区间: {best_row['ADX区间']}")
    print(f"  - 期望值: {best_row['期望值(%)']}%")
    print(f"  - 胜率: {best_row['胜率(%)']}%")
    print(f"  - 平均盈利: {best_row['平均盈利(%)']}%")
    print(f"  - 平均亏损: {best_row['平均亏损(%)']}%")
    print(f"  - 样本数: {best_row['样本数']}")


def save_to_excel(result_df: pd.DataFrame, output_path: str):
    """保存结果到Excel文件"""
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        result_df.to_excel(writer, sheet_name='ADX期望分析', index=False)
    print(f"\n结果已保存到: {output_path}")


def main():
    # 输入文件
    input_file = '交易明细_20260103_211114.xlsx'

    # 输出文件
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'ADX分析结果_{timestamp}.xlsx'

    print(f"正在分析文件: {input_file}")

    # 执行分析
    result_df = analyze_adx_expectation(input_file)

    # 打印结果
    print_results(result_df)

    # 保存到Excel
    save_to_excel(result_df, output_file)


if __name__ == '__main__':
    main()
