"""
周线筛选方法论分析
对比5种周线筛选方法在15个有效指数、3个ADX区间的效果
"""
import pandas as pd
import numpy as np
from datetime import datetime
import os
import sys

# 添加指数策略目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '指数策略'))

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

# 周线数据目录
WEEKLY_DIR = os.path.join(os.path.dirname(__file__), '指数策略', 'processed_weekly')


def load_weekly_data(code: str) -> pd.DataFrame:
    """加载指数的周线数据"""
    file_path = os.path.join(WEEKLY_DIR, f'{code}_weekly.csv')
    if not os.path.exists(file_path):
        return None

    try:
        df = pd.read_csv(file_path)
        df['date'] = pd.to_datetime(df['date'])
        return df.sort_values('date')
    except Exception as e:
        print(f"加载周线数据失败 {code}: {e}")
        return None


def align_weekly_data(trades_df: pd.DataFrame, weekly_df: pd.DataFrame) -> pd.DataFrame:
    """将周线数据对齐到交易日期（向后对齐）"""
    if weekly_df is None or weekly_df.empty:
        return None

    trades_df = trades_df.copy()
    trades_df['_buy_date'] = pd.to_datetime(trades_df['买入日期'])

    # 需要的周线字段
    weekly_cols = ['date', 'close', 'ADX', 'DMP', 'DMN', 'MA10', 'MA20', 'MA30', 'MA60',
                   'TREND_STATE', 'BASICTREND', 'BASICTREND_SHORT']

    available_cols = [c for c in weekly_cols if c in weekly_df.columns]
    weekly_small = weekly_df[available_cols].copy()

    # merge_asof 向后对齐
    merged = pd.merge_asof(
        trades_df.sort_values('_buy_date'),
        weekly_small.sort_values('date'),
        left_on='_buy_date',
        right_on='date',
        direction='backward',
        suffixes=('', '_weekly')
    )

    return merged


def apply_filter_methods(df: pd.DataFrame) -> pd.DataFrame:
    """应用5种周线筛选方法"""
    df = df.copy()

    # 方法一：周线趋势确认法
    # TREND_STATE >= 1 或 BASICTREND = 1
    if 'TREND_STATE' in df.columns and 'BASICTREND' in df.columns:
        df['方法1_趋势确认'] = ((df['TREND_STATE'] >= 1) | (df['BASICTREND'] == 1)).astype(int)
    else:
        df['方法1_趋势确认'] = 0

    # 方法二：周线ADX配合法
    # ADX > 20 或 (ADX < 15 且 DMP > DMN)
    if 'ADX' in df.columns and 'DMP' in df.columns and 'DMN' in df.columns:
        weekly_adx = df['ADX']  # 这里是周线ADX
        df['方法2_ADX配合'] = ((weekly_adx > 20) | ((weekly_adx < 15) & (df['DMP'] > df['DMN']))).astype(int)
    else:
        df['方法2_ADX配合'] = 0

    # 方法三：周线均线多头排列
    # MA10 > MA20 > MA30 且 close > MA30
    if all(c in df.columns for c in ['MA10', 'MA20', 'MA30', 'close']):
        df['方法3_均线多头'] = ((df['MA10'] > df['MA20']) &
                              (df['MA20'] > df['MA30']) &
                              (df['close'] > df['MA30'])).astype(int)
    else:
        df['方法3_均线多头'] = 0

    # 方法四：避免周线下行趋势
    # BASICTREND_SHORT = 0 且 DMP > DMN
    if 'BASICTREND_SHORT' in df.columns and 'DMP' in df.columns and 'DMN' in df.columns:
        df['方法4_非下行'] = ((df['BASICTREND_SHORT'] == 0) & (df['DMP'] > df['DMN'])).astype(int)
    else:
        df['方法4_非下行'] = 0

    # 方法五：综合评分法
    score = pd.Series(0, index=df.index)
    if 'TREND_STATE' in df.columns:
        score += (df['TREND_STATE'] >= 1).astype(int) * 2
    if 'BASICTREND' in df.columns:
        score += (df['BASICTREND'] == 1).astype(int) * 2
    if all(c in df.columns for c in ['MA10', 'MA20', 'MA30']):
        score += ((df['MA10'] > df['MA20']) & (df['MA20'] > df['MA30'])).astype(int)
    if 'DMP' in df.columns and 'DMN' in df.columns:
        score += (df['DMP'] > df['DMN']).astype(int)
    if 'close' in df.columns and 'MA30' in df.columns:
        score += (df['close'] > df['MA30']).astype(int)
    if 'BASICTREND_SHORT' in df.columns:
        score += (df['BASICTREND_SHORT'] == 0).astype(int)

    df['方法5_综合评分'] = score
    df['方法5_综合通过'] = (score >= 4).astype(int)

    return df


def calculate_stats(returns: pd.Series) -> dict:
    """计算期望值等统计指标"""
    n = len(returns)
    if n == 0:
        return {'样本数': 0, '胜率': 0, '平均盈利': 0, '平均亏损': 0, '期望值': 0, '平均收益': 0}

    win_trades = returns[returns > 0]
    loss_trades = returns[returns <= 0]

    win_rate = len(win_trades) / n
    avg_profit = win_trades.mean() if len(win_trades) > 0 else 0
    avg_loss = abs(loss_trades.mean()) if len(loss_trades) > 0 else 0
    expectation = win_rate * avg_profit - (1 - win_rate) * avg_loss

    return {
        '样本数': n,
        '胜率': round(win_rate * 100, 1),
        '平均盈利': round(avg_profit, 2),
        '平均亏损': round(avg_loss, 2),
        '期望值': round(expectation, 2),
        '平均收益': round(returns.mean(), 2)
    }


def analyze_filter_effectiveness(df: pd.DataFrame, adx_range: tuple, method_col: str) -> dict:
    """分析单个筛选方法的有效性"""
    range_name, low, high = adx_range

    # 筛选ADX区间
    mask = (df['买入日_ADX'] >= low) & (df['买入日_ADX'] < high)
    range_df = df[mask]

    if len(range_df) == 0:
        return None

    # 筛选通过的交易
    pass_df = range_df[range_df[method_col] == 1]
    fail_df = range_df[range_df[method_col] == 0]

    all_stats = calculate_stats(range_df['最终收益率(%)'])
    pass_stats = calculate_stats(pass_df['最终收益率(%)'])
    fail_stats = calculate_stats(fail_df['最终收益率(%)'])

    return {
        'ADX区间': range_name,
        '全部_样本': all_stats['样本数'],
        '全部_期望': all_stats['期望值'],
        '通过_样本': pass_stats['样本数'],
        '通过_胜率': pass_stats['胜率'],
        '通过_期望': pass_stats['期望值'],
        '未通过_样本': fail_stats['样本数'],
        '未通过_期望': fail_stats['期望值'],
        '期望提升': round(pass_stats['期望值'] - all_stats['期望值'], 2) if pass_stats['样本数'] > 0 else 0
    }


def main():
    input_file = '交易明细_20260103_211114.xlsx'

    print("=" * 80)
    print("周线筛选方法论分析")
    print("=" * 80)
    print(f"分析指数: {len(SELECTED_INDICES)}个")
    print(f"ADX区间: {[r[0] for r in ADX_RANGES]}")
    print()

    # 读取交易数据
    print("正在读取交易数据...")
    df = pd.read_excel(input_file)

    # 过滤无效数据
    df = df.dropna(subset=['买入日_ADX', '最终收益率(%)', '买入日_high', '买入日_low'])

    # 筛选15个有效指数
    df = df[df['指数代码'].astype(str).isin(SELECTED_INDICES)]
    print(f"筛选后交易记录: {len(df)}条")

    # 关联周线数据
    print("\n正在关联周线数据...")
    all_merged = []

    for code in SELECTED_INDICES:
        code_df = df[df['指数代码'].astype(str) == code]
        if len(code_df) == 0:
            continue

        weekly_df = load_weekly_data(code)
        if weekly_df is None:
            print(f"  {code}: 无周线数据")
            continue

        merged = align_weekly_data(code_df, weekly_df)
        if merged is not None:
            all_merged.append(merged)
            print(f"  {code}: 关联{len(merged)}条")

    if not all_merged:
        print("没有成功关联周线数据的交易!")
        return

    merged_df = pd.concat(all_merged, ignore_index=True)
    print(f"\n成功关联周线数据: {len(merged_df)}条")

    # 应用筛选方法
    merged_df = apply_filter_methods(merged_df)

    # 分析各方法效果
    methods = [
        ('方法1_趋势确认', '方法一：周线趋势确认'),
        ('方法2_ADX配合', '方法二：周线ADX配合'),
        ('方法3_均线多头', '方法三：均线多头排列'),
        ('方法4_非下行', '方法四：非下行趋势'),
        ('方法5_综合通过', '方法五：综合评分>=4')
    ]

    results = []

    for method_col, method_name in methods:
        print(f"\n{'='*80}")
        print(f"{method_name}")
        print("="*80)

        for adx_range in ADX_RANGES:
            stats = analyze_filter_effectiveness(merged_df, adx_range, method_col)
            if stats:
                stats['方法'] = method_name
                results.append(stats)

                print(f"\nADX {stats['ADX区间']}:")
                print(f"  全部: {stats['全部_样本']}笔, 期望{stats['全部_期望']}%")
                print(f"  通过: {stats['通过_样本']}笔, 胜率{stats['通过_胜率']}%, 期望{stats['通过_期望']}%")
                print(f"  未通过: {stats['未通过_样本']}笔, 期望{stats['未通过_期望']}%")
                print(f"  期望提升: {stats['期望提升']}%")

    # 汇总最佳方法
    print("\n" + "=" * 80)
    print("各ADX区间最佳筛选方法")
    print("=" * 80)

    results_df = pd.DataFrame(results)

    for range_name, _, _ in ADX_RANGES:
        range_results = results_df[results_df['ADX区间'] == range_name]
        if len(range_results) > 0:
            # 按期望提升排序
            best = range_results.sort_values('期望提升', ascending=False).iloc[0]
            print(f"\nADX {range_name}:")
            print(f"  最佳方法: {best['方法']}")
            print(f"  期望提升: {best['期望提升']}%")
            print(f"  筛选后期望: {best['通过_期望']}% (原{best['全部_期望']}%)")
            print(f"  保留样本: {best['通过_样本']}/{best['全部_样本']} ({best['通过_样本']/best['全部_样本']*100:.1f}%)")

    # 保存结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'周线筛选分析_{timestamp}.xlsx'

    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='方法对比', index=False)

        # 保存带周线标记的交易明细
        merged_df.to_excel(writer, sheet_name='交易明细_周线', index=False)

    print(f"\n结果已保存到: {output_file}")


if __name__ == '__main__':
    main()
