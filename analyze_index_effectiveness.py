"""
指数策略有效性分类
使用期望值和统计显著性两种方法对指数进行分类
"""
import pandas as pd
import numpy as np
from scipy import stats
from datetime import datetime


def analyze_index_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    分析每个指数的统计指标

    Returns:
        包含每个指数统计信息的DataFrame
    """
    results = []

    for (code, name), group in df.groupby(['指数代码', '指数名称']):
        returns = group['最终收益率(%)']
        n = len(returns)

        if n < 5:  # 样本太少，跳过
            continue

        # 基础统计
        win_trades = returns[returns > 0]
        loss_trades = returns[returns <= 0]

        win_rate = len(win_trades) / n
        avg_profit = win_trades.mean() if len(win_trades) > 0 else 0
        avg_loss = abs(loss_trades.mean()) if len(loss_trades) > 0 else 0

        # 期望值
        expectation = win_rate * avg_profit - (1 - win_rate) * avg_loss

        # 盈亏比
        profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else np.inf

        # t检验：检验平均收益是否显著大于0
        t_stat, p_value = stats.ttest_1samp(returns, 0)
        # 单尾检验（只关心收益>0）
        p_value_one_tail = p_value / 2 if t_stat > 0 else 1 - p_value / 2

        # 期望值分类
        if expectation > 1:
            exp_class = '有效'
        elif expectation >= 0:
            exp_class = '一般'
        else:
            exp_class = '无效'

        # 统计显著性分类
        if p_value_one_tail < 0.05 and returns.mean() > 0:
            stat_class = '有效'
        elif p_value_one_tail < 0.1 and returns.mean() > 0:
            stat_class = '一般'
        else:
            stat_class = '无效'

        # 综合分类
        if exp_class == '有效' and stat_class == '有效':
            final_class = '有效'
        elif exp_class == '无效' or stat_class == '无效':
            final_class = '无效'
        else:
            final_class = '一般'

        results.append({
            '指数代码': code,
            '指数名称': name,
            '样本数': n,
            '胜率(%)': round(win_rate * 100, 2),
            '平均盈利(%)': round(avg_profit, 2),
            '平均亏损(%)': round(avg_loss, 2),
            '盈亏比': round(profit_loss_ratio, 2),
            '期望值(%)': round(expectation, 2),
            '平均收益(%)': round(returns.mean(), 2),
            't统计量': round(t_stat, 2),
            'p值': round(p_value_one_tail, 4),
            '期望值分类': exp_class,
            '显著性分类': stat_class,
            '综合分类': final_class,
        })

    return pd.DataFrame(results)


def print_classification_summary(result_df: pd.DataFrame):
    """打印分类汇总"""
    print("\n" + "=" * 80)
    print("指数策略有效性分类结果")
    print("=" * 80)

    # 期望值分类汇总
    print("\n【方法一：期望值分类】")
    print("  有效(期望值>1%): ", end="")
    exp_counts = result_df['期望值分类'].value_counts()
    for cat in ['有效', '一般', '无效']:
        count = exp_counts.get(cat, 0)
        print(f"{cat}: {count}个  ", end="")
    print()

    # 统计显著性分类汇总
    print("\n【方法二：统计显著性分类】")
    print("  有效(p<0.05): ", end="")
    stat_counts = result_df['显著性分类'].value_counts()
    for cat in ['有效', '一般', '无效']:
        count = stat_counts.get(cat, 0)
        print(f"{cat}: {count}个  ", end="")
    print()

    # 综合分类汇总
    print("\n【综合分类】")
    final_counts = result_df['综合分类'].value_counts()
    for cat in ['有效', '一般', '无效']:
        count = final_counts.get(cat, 0)
        print(f"  {cat}: {count}个")


def print_detailed_results(result_df: pd.DataFrame):
    """按分类打印详细结果"""

    for category in ['有效', '一般', '无效']:
        subset = result_df[result_df['综合分类'] == category].sort_values('期望值(%)', ascending=False)
        print(f"\n{'='*80}")
        print(f"【{category}】共 {len(subset)} 个指数")
        print("=" * 80)

        if len(subset) == 0:
            print("  无")
            continue

        # 打印表头
        print(f"{'指数代码':<10} {'指数名称':<30} {'样本':>6} {'胜率%':>7} {'期望值%':>8} {'p值':>8} {'期望分类':<6} {'显著分类':<6}")
        print("-" * 90)

        for _, row in subset.iterrows():
            name = row['指数名称'][:25] + '...' if len(row['指数名称']) > 25 else row['指数名称']
            print(f"{row['指数代码']:<10} {name:<30} {row['样本数']:>6} {row['胜率(%)']:>7.1f} {row['期望值(%)']:>8.2f} {row['p值']:>8.4f} {row['期望值分类']:<6} {row['显著性分类']:<6}")


def save_results(result_df: pd.DataFrame, output_path: str):
    """保存结果到Excel"""
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # 全部数据
        result_df.to_excel(writer, sheet_name='全部指数', index=False)

        # 按分类分sheet
        for category in ['有效', '一般', '无效']:
            subset = result_df[result_df['综合分类'] == category].sort_values('期望值(%)', ascending=False)
            subset.to_excel(writer, sheet_name=f'{category}指数', index=False)

    print(f"\n结果已保存到: {output_path}")


def main():
    # 输入文件
    input_file = '交易明细_20260103_211114.xlsx'

    print(f"正在分析文件: {input_file}")

    # 读取数据
    df = pd.read_excel(input_file)

    # 过滤无效数据
    original_count = len(df)
    df = df.dropna(subset=['买入日_ADX', '最终收益率(%)', '买入日_high', '买入日_low'])
    print(f"已过滤 {original_count - len(df)} 条无效记录，剩余 {len(df)} 条")

    # 分析每个指数
    result_df = analyze_index_stats(df)

    # 打印汇总
    print_classification_summary(result_df)

    # 打印详细结果
    print_detailed_results(result_df)

    # 保存结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'指数有效性分类_{timestamp}.xlsx'
    save_results(result_df, output_file)


if __name__ == '__main__':
    main()
