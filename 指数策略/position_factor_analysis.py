#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
POSITION 因子贡献度分析脚本
对创业板指 (399006) 的 POSITION 策略进行因子拆分分析
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 导入现有的指标计算函数
from custom_indicators import (
    calculate_liquidity_score, calculate_trend_state, calculate_maadx_state,
    stdbias, calculate_trend, calculate_maadx, ma, adx
)

# ============================================================================
# 数据加载
# ============================================================================

def load_index_data(index_code="399006", data_dir="csi_data"):
    """加载指数数据"""
    import os

    # 查找匹配的文件
    for filename in os.listdir(data_dir):
        if filename.startswith(index_code) and filename.endswith('.csv'):
            filepath = os.path.join(data_dir, filename)
            df = pd.read_csv(filepath)

            # 标准化列名
            df.columns = df.columns.str.lower()

            # 确保日期列
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
                df = df.sort_values('date').reset_index(drop=True)

            print(f"加载数据: {filename}, 共 {len(df)} 条记录")
            print(f"日期范围: {df['date'].min()} ~ {df['date'].max()}")
            return df

    raise FileNotFoundError(f"未找到指数 {index_code} 的数据文件")


# ============================================================================
# 因子计算
# ============================================================================

def calculate_all_factors(df):
    """计算所有 POSITION 相关因子"""
    result = df.copy()

    # 确保有基础指标
    if 'LIQUIDITY_SCORE' not in result.columns:
        result['LIQUIDITY_SCORE'] = calculate_liquidity_score(result)

    if 'STATE' not in result.columns:
        result['STATE'] = calculate_trend_state(result)

    if 'MAADXSTATE' not in result.columns:
        if 'MAADX' not in result.columns:
            result['MAADX'] = calculate_maadx(result)
        result['MAADXSTATE'] = calculate_maadx_state(result)

    if 'STDBIAS' not in result.columns:
        result['STDBIAS'] = stdbias(result)

    # 计算 A 系列因子
    result['A1'] = 50.0
    result['A2'] = result['LIQUIDITY_SCORE'] * 10
    result['A3'] = np.where((result['STATE'] == 1) | (result['STATE'] == -1), 1, -1) * 10
    result['A4'] = np.where(result['MAADXSTATE'] > 0, 1, -1) * 10

    # STDBIAS 相关因子
    result['STDBIAS_HHV4'] = result['STDBIAS'].rolling(window=4).max()
    result['A51'] = np.where(result['STDBIAS_HHV4'] > 2, -1, 0) * 20
    result['A52'] = np.where(result['STDBIAS'] < -1, 1, 0) * 10
    result['A53'] = np.where(result['STDBIAS'] < -2, 1, 0) * 10

    # 计算完整 A
    result['A_TOTAL'] = result['A1'] + result['A2'] + result['A3'] + result['A4'] + \
                        result['A51'] + result['A52'] + result['A53']

    # 计算 AA 系列
    result['AA'] = np.where(result['A_TOTAL'] > 65, result['A_TOTAL'] + 5, result['A_TOTAL'] - 5)
    result['AA1'] = np.minimum(result['AA'], 100)
    result['AA2'] = np.maximum(result['AA1'], 0)
    result['AA2_AVG'] = (result['AA2'] + result['AA2'].shift(1)) / 2
    result['AA3'] = np.where((result['AA2_AVG'] >= 50) | (result['AA2_AVG'] <= 20), result['AA2_AVG'], 0)
    result['AA4'] = np.where((result['AA2_AVG'] > 20) & (result['AA2_AVG'] < 50), 20, 0)

    # 最终 POSITION
    result['POSITION'] = result['AA3'] + result['AA4']

    # 计算次日收益率（用于相关性分析）
    result['NEXT_RETURN'] = result['close'].pct_change().shift(-1)

    return result


def calculate_position_variant(df, exclude_factors=None, only_factors=None):
    """
    计算 POSITION 变体

    参数:
        df: DataFrame
        exclude_factors: list, 要剔除的因子列表 (如 ['A2', 'A3'])
        only_factors: list, 只保留的因子列表 (如 ['A3', 'A4'])
    """
    result = df.copy()

    # 确保已计算所有基础因子
    if 'A1' not in result.columns:
        result = calculate_all_factors(result)

    # 计算变体 A
    factors = ['A1', 'A2', 'A3', 'A4', 'A51', 'A52', 'A53']

    if only_factors:
        # 只保留指定因子
        a_variant = result['A1'].copy() * 0  # 先清零
        a_variant += 50  # 基础分
        for f in only_factors:
            if f in result.columns and f != 'A1':
                a_variant += result[f]
    elif exclude_factors:
        # 剔除指定因子
        a_variant = result['A1'].copy()
        for f in factors[1:]:  # 跳过 A1
            if f not in exclude_factors:
                a_variant += result[f]
    else:
        # 完整版本
        a_variant = result['A_TOTAL'].copy()

    # 计算 AA 系列
    aa = np.where(a_variant > 65, a_variant + 5, a_variant - 5)
    aa1 = np.minimum(aa, 100)
    aa2 = np.maximum(aa1, 0)
    aa2_avg = (aa2 + pd.Series(aa2).shift(1).values) / 2
    aa3 = np.where((aa2_avg >= 50) | (aa2_avg <= 20), aa2_avg, 0)
    aa4 = np.where((aa2_avg > 20) & (aa2_avg < 50), 20, 0)

    position_variant = aa3 + aa4

    return pd.Series(position_variant, index=df.index)


# ============================================================================
# 回测引擎（简化版）
# ============================================================================

def simple_backtest(df, position_col='POSITION', buy_threshold=20, sell_threshold=50,
                   initial_capital=100000, commission_rate=0.001):
    """
    简化回测引擎

    买入条件: POSITION > buy_threshold
    卖出条件: POSITION < sell_threshold
    """
    data = df.copy()

    # 生成信号
    data['signal'] = 0
    data.loc[data[position_col] > buy_threshold, 'signal'] = 1   # 买入信号
    data.loc[data[position_col] < sell_threshold, 'signal'] = -1  # 卖出信号

    # 生成持仓状态
    data['position'] = 0
    holding = False

    for i in range(1, len(data)):
        if not holding and data.iloc[i]['signal'] == 1:
            holding = True
        elif holding and data.iloc[i]['signal'] == -1:
            holding = False
        data.iloc[i, data.columns.get_loc('position')] = 1 if holding else 0

    # 计算收益
    data['daily_return'] = data['close'].pct_change()
    data['strategy_return'] = data['position'].shift(1) * data['daily_return']
    data['strategy_return'] = data['strategy_return'].fillna(0)

    # 扣除交易成本
    data['position_change'] = data['position'].diff().abs()
    data['cost'] = data['position_change'] * commission_rate
    data['strategy_return_net'] = data['strategy_return'] - data['cost']

    # 计算净值曲线
    data['equity'] = (1 + data['strategy_return_net']).cumprod() * initial_capital
    data['benchmark'] = (1 + data['daily_return'].fillna(0)).cumprod() * initial_capital

    # 计算统计指标
    total_return = (data['equity'].iloc[-1] / initial_capital - 1)

    # 年化收益
    days = len(data)
    annual_return = (1 + total_return) ** (252 / days) - 1 if days > 0 else 0

    # 最大回撤
    peak = data['equity'].expanding().max()
    drawdown = (data['equity'] - peak) / peak
    max_drawdown = drawdown.min()

    # 夏普比率
    daily_returns = data['strategy_return_net'].dropna()
    sharpe = np.sqrt(252) * daily_returns.mean() / daily_returns.std() if daily_returns.std() > 0 else 0

    # 交易次数
    trades = data['position_change'].sum() / 2

    # 胜率
    trade_returns = []
    entry_price = None
    for i in range(1, len(data)):
        if data.iloc[i]['position'] == 1 and data.iloc[i-1]['position'] == 0:
            entry_price = data.iloc[i]['close']
        elif data.iloc[i]['position'] == 0 and data.iloc[i-1]['position'] == 1:
            if entry_price is not None:
                trade_returns.append(data.iloc[i]['close'] / entry_price - 1)

    win_rate = sum(1 for r in trade_returns if r > 0) / len(trade_returns) if trade_returns else 0

    return {
        'total_return': total_return,
        'annual_return': annual_return,
        'max_drawdown': max_drawdown,
        'sharpe_ratio': sharpe,
        'trades': trades,
        'win_rate': win_rate,
        'equity_curve': data[['date', 'equity', 'benchmark']].copy()
    }


# ============================================================================
# 因子剔除回测（Ablation Study）
# ============================================================================

def run_ablation_study(df):
    """执行因子剔除回测"""
    results = {}

    # 确保所有因子已计算
    data = calculate_all_factors(df)

    # 定义回测变体
    variants = {
        '基准 (完整POSITION)': {'exclude': None, 'only': None},
        '无A2 (无流动性)': {'exclude': ['A2'], 'only': None},
        '无A3 (无趋势状态)': {'exclude': ['A3'], 'only': None},
        '无A4 (无ADX)': {'exclude': ['A4'], 'only': None},
        '无A51 (无高位惩罚)': {'exclude': ['A51'], 'only': None},
        '无A52A53 (无低位机会)': {'exclude': ['A52', 'A53'], 'only': None},
        '仅A3A4 (核心趋势)': {'exclude': None, 'only': ['A3', 'A4']},
        '仅A2 (仅流动性)': {'exclude': None, 'only': ['A2']},
        '仅A51A52A53 (仅STDBIAS)': {'exclude': None, 'only': ['A51', 'A52', 'A53']},
    }

    print("\n" + "="*70)
    print("因子剔除回测 (Ablation Study)")
    print("="*70)

    for name, config in variants.items():
        # 计算变体 POSITION
        data['POSITION_VARIANT'] = calculate_position_variant(
            data,
            exclude_factors=config['exclude'],
            only_factors=config['only']
        )

        # 执行回测
        result = simple_backtest(data, position_col='POSITION_VARIANT')
        results[name] = result

        print(f"\n{name}:")
        print(f"  总收益率: {result['total_return']*100:.2f}%")
        print(f"  年化收益: {result['annual_return']*100:.2f}%")
        print(f"  最大回撤: {result['max_drawdown']*100:.2f}%")
        print(f"  夏普比率: {result['sharpe_ratio']:.2f}")
        print(f"  交易次数: {result['trades']:.0f}")
        print(f"  胜率: {result['win_rate']*100:.1f}%")

    return results


# ============================================================================
# 相关性分析
# ============================================================================

def analyze_correlations(df):
    """分析因子相关性"""
    data = calculate_all_factors(df)

    # 选择要分析的因子
    factors = ['A2', 'A3', 'A4', 'A51', 'A52', 'A53', 'A_TOTAL', 'POSITION', 'NEXT_RETURN']

    # 计算相关性矩阵
    corr_matrix = data[factors].corr()

    print("\n" + "="*70)
    print("因子相关性分析")
    print("="*70)

    print("\n1. 各因子与次日收益率的相关性:")
    print("-" * 40)
    factor_return_corr = corr_matrix['NEXT_RETURN'].drop('NEXT_RETURN').sort_values(ascending=False)
    for factor, corr in factor_return_corr.items():
        print(f"  {factor:12s}: {corr:+.4f}")

    print("\n2. 因子间相关性矩阵:")
    print("-" * 40)
    factor_corr = data[['A2', 'A3', 'A4', 'A51', 'A52', 'A53']].corr()
    print(factor_corr.round(3).to_string())

    # 计算 IC (信息系数)
    print("\n3. 滚动IC分析 (20日窗口):")
    print("-" * 40)
    for factor in ['A2', 'A3', 'A4', 'A51', 'A52', 'A53', 'POSITION']:
        rolling_ic = data[factor].rolling(20).corr(data['NEXT_RETURN'])
        ic_mean = rolling_ic.mean()
        ic_std = rolling_ic.std()
        ir = ic_mean / ic_std if ic_std > 0 else 0
        print(f"  {factor:12s}: IC均值={ic_mean:+.4f}, IC标准差={ic_std:.4f}, IR={ir:.2f}")

    return corr_matrix


# ============================================================================
# 交互效应分析
# ============================================================================

def analyze_interactions(df):
    """分析因子交互效应"""
    data = calculate_all_factors(df)

    print("\n" + "="*70)
    print("因子交互效应分析")
    print("="*70)

    # 分析 A3 和 A4 的交互
    print("\n1. A3 (趋势状态) 与 A4 (ADX) 交互效应:")
    print("-" * 50)

    # A3=+10 且 A4=+10 的情况
    both_positive = data[(data['A3'] == 10) & (data['A4'] == 10)]['NEXT_RETURN'].mean()
    a3_only = data[(data['A3'] == 10) & (data['A4'] == -10)]['NEXT_RETURN'].mean()
    a4_only = data[(data['A3'] == -10) & (data['A4'] == 10)]['NEXT_RETURN'].mean()
    both_negative = data[(data['A3'] == -10) & (data['A4'] == -10)]['NEXT_RETURN'].mean()

    print(f"  A3=+10 且 A4=+10: 平均次日收益 = {both_positive*100:.4f}%")
    print(f"  A3=+10 且 A4=-10: 平均次日收益 = {a3_only*100:.4f}%")
    print(f"  A3=-10 且 A4=+10: 平均次日收益 = {a4_only*100:.4f}%")
    print(f"  A3=-10 且 A4=-10: 平均次日收益 = {both_negative*100:.4f}%")

    # 增强效应：(A3+A4同向) vs (A3+A4异向)
    synergy = both_positive - (a3_only + a4_only) / 2
    print(f"\n  协同效应: {synergy*100:+.4f}% (正值表示有增强效果)")

    # 分析 STDBIAS 系列的效果
    print("\n2. STDBIAS 因子效果分析:")
    print("-" * 50)

    # A51 (高位惩罚) 的有效性
    a51_triggered = data[data['A51'] == -20]['NEXT_RETURN'].mean()
    a51_not_triggered = data[data['A51'] == 0]['NEXT_RETURN'].mean()
    print(f"  A51触发时(-20): 平均次日收益 = {a51_triggered*100:.4f}%")
    print(f"  A51未触发时(0): 平均次日收益 = {a51_not_triggered*100:.4f}%")
    print(f"  惩罚有效性: {(a51_not_triggered - a51_triggered)*100:+.4f}% (正值表示惩罚有效)")

    # A52 + A53 (低位机会) 的有效性
    low_opportunity = data[(data['A52'] == 10) | (data['A53'] == 10)]['NEXT_RETURN'].mean()
    no_low_opportunity = data[(data['A52'] == 0) & (data['A53'] == 0)]['NEXT_RETURN'].mean()
    print(f"\n  低位机会触发时: 平均次日收益 = {low_opportunity*100:.4f}%")
    print(f"  低位机会未触发: 平均次日收益 = {no_low_opportunity*100:.4f}%")
    print(f"  低位机会有效性: {(low_opportunity - no_low_opportunity)*100:+.4f}%")

    # 分析流动性因子的条件效果
    print("\n3. A2 (流动性) 条件效果:")
    print("-" * 50)

    # 在趋势向上时，流动性的作用
    trend_up = data[data['A3'] == 10]
    a2_high_in_trend = trend_up[trend_up['A2'] > 0]['NEXT_RETURN'].mean()
    a2_low_in_trend = trend_up[trend_up['A2'] <= 0]['NEXT_RETURN'].mean()
    print(f"  趋势向上时，A2>0: 平均次日收益 = {a2_high_in_trend*100:.4f}%")
    print(f"  趋势向上时，A2<=0: 平均次日收益 = {a2_low_in_trend*100:.4f}%")
    print(f"  流动性在趋势中的增强效应: {(a2_high_in_trend - a2_low_in_trend)*100:+.4f}%")

    return {
        'a3_a4_synergy': synergy,
        'a51_effectiveness': a51_not_triggered - a51_triggered,
        'low_opportunity_effectiveness': low_opportunity - no_low_opportunity,
        'a2_enhancement': a2_high_in_trend - a2_low_in_trend
    }


# ============================================================================
# 生成报告
# ============================================================================

def generate_report(ablation_results, correlation_matrix, interaction_effects):
    """生成综合分析报告"""
    print("\n")
    print("="*70)
    print("POSITION 因子贡献度分析报告")
    print("="*70)

    # 1. 因子贡献度排名
    print("\n## 1. 因子贡献度排名 (基于回测收益差异)")
    print("-" * 50)

    baseline = ablation_results['基准 (完整POSITION)']['total_return']
    contributions = {}

    for name, result in ablation_results.items():
        if name != '基准 (完整POSITION)':
            # 剔除因子后收益下降 = 该因子有正贡献
            contribution = baseline - result['total_return']
            contributions[name] = contribution

    # 按贡献度排序
    sorted_contributions = sorted(contributions.items(), key=lambda x: x[1], reverse=True)

    for name, contrib in sorted_contributions:
        effect = "正贡献" if contrib > 0 else "负贡献" if contrib < 0 else "无影响"
        print(f"  {name:30s}: {contrib*100:+.2f}% ({effect})")

    # 2. 核心发现
    print("\n## 2. 核心发现")
    print("-" * 50)

    # 找出最重要的因子
    most_important = sorted_contributions[0] if sorted_contributions else None
    if most_important and most_important[1] > 0:
        print(f"  - 最重要因子: {most_important[0]} (贡献 {most_important[1]*100:.2f}%)")

    # 负贡献因子
    negative_factors = [(n, c) for n, c in sorted_contributions if c < 0]
    if negative_factors:
        print(f"  - 可能拖累收益的因子:")
        for n, c in negative_factors:
            print(f"    * {n}: {c*100:.2f}%")

    # 3. 交互效应总结
    print("\n## 3. 交互效应总结")
    print("-" * 50)

    if interaction_effects['a3_a4_synergy'] > 0:
        print(f"  - A3+A4 存在协同增强效应 (+{interaction_effects['a3_a4_synergy']*100:.4f}%)")
    else:
        print(f"  - A3+A4 无明显协同效应 ({interaction_effects['a3_a4_synergy']*100:.4f}%)")

    if interaction_effects['a51_effectiveness'] > 0:
        print(f"  - A51 高位惩罚有效 (+{interaction_effects['a51_effectiveness']*100:.4f}%)")
    else:
        print(f"  - A51 高位惩罚效果不明显")

    if interaction_effects['low_opportunity_effectiveness'] > 0:
        print(f"  - A52/A53 低位机会有效 (+{interaction_effects['low_opportunity_effectiveness']*100:.4f}%)")
    else:
        print(f"  - A52/A53 低位机会效果不明显")

    # 4. 优化建议
    print("\n## 4. 优化建议")
    print("-" * 50)

    # 基于分析结果给出建议
    if negative_factors:
        print("  考虑剔除或调整以下因子:")
        for n, c in negative_factors:
            factor_name = n.replace('无', '').replace('(', '').replace(')', '').strip()
            print(f"    - {factor_name}")

    # 简化建议
    core_only = ablation_results.get('仅A3A4 (核心趋势)', {})
    if core_only.get('total_return', 0) >= baseline * 0.9:
        print("  - 可考虑简化为仅使用 A3+A4 核心趋势因子")
        print(f"    (简化版收益: {core_only['total_return']*100:.2f}% vs 完整版: {baseline*100:.2f}%)")

    print("\n" + "="*70)
    print("分析完成")
    print("="*70)


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数"""
    print("="*70)
    print("POSITION 因子贡献度分析")
    print("目标指数: 创业板指 (399006)")
    print("="*70)

    # 1. 加载数据
    print("\n[1/4] 加载数据...")
    df = load_index_data("399006")

    # 2. 执行因子剔除回测
    print("\n[2/4] 执行因子剔除回测...")
    ablation_results = run_ablation_study(df)

    # 3. 相关性分析
    print("\n[3/4] 执行相关性分析...")
    correlation_matrix = analyze_correlations(df)

    # 4. 交互效应分析
    print("\n[4/4] 分析因子交互效应...")
    interaction_effects = analyze_interactions(df)

    # 5. 生成报告
    generate_report(ablation_results, correlation_matrix, interaction_effects)

    return {
        'ablation_results': ablation_results,
        'correlation_matrix': correlation_matrix,
        'interaction_effects': interaction_effects
    }


if __name__ == "__main__":
    main()
