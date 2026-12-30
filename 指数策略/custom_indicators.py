from technical_indicators import TechnicalIndicatorCalculator
import pandas as pd
import numpy as np
import os
import json

def register_custom_indicators(calculator):
    """
    向技术指标计算器中注册自定义指标
    
    参数:
        calculator: TechnicalIndicatorCalculator实例
    """
    # 注册SMA - 平滑移动平均线
    calculator.register_indicator("SMA5", lambda df: sma(df, N=5, M=1, price_col='close'))
    calculator.register_indicator("SMA10", lambda df: sma(df, N=10, M=1, price_col='close'))
    calculator.register_indicator("SMA20", lambda df: sma(df, N=20, M=1, price_col='close'))
    calculator.register_indicator("SMA60", lambda df: sma(df, N=60, M=1, price_col='close'))
    
    # 注册MA - 简单移动平均线
    calculator.register_indicator("MA5", lambda df: ma(df, N=5, price_col='close'))
    calculator.register_indicator("MA10", lambda df: ma(df, N=10, price_col='close'))
    calculator.register_indicator("MA20", lambda df: ma(df, N=20, price_col='close'))
    calculator.register_indicator("MA30", lambda df: ma(df, N=30, price_col='close'))
    calculator.register_indicator("MA60", lambda df: ma(df, N=60, price_col='close'))
    calculator.register_indicator("MA200", lambda df: ma(df, N=200, price_col='close'))
    
    # 注册ADX - 平均趋向指标
    calculator.register_indicator("ADX", lambda df: adx(df, n=14, m=1))
    
    # 注册STDBIAS - 标准化乖离率
    calculator.register_indicator("STDBIAS", lambda df: stdbias(df))
    
    # 注册趋势信号指标 - 单独注册每个买卖信号
    # 而不是注册TREND_SIGNALS作为整体
    def get_buy1(df):
        signals = calculate_trend_signals(df)
        return signals['BUY1']
    
    def get_buy2(df):
        signals = calculate_trend_signals(df)
        return signals['BUY2']
    
    def get_buy3(df):
        signals = calculate_trend_signals(df)
        return signals['BUY3']
    
    def get_sell1(df):
        signals = calculate_trend_signals(df)
        return signals['SELL1']
    
    def get_sell2(df):
        signals = calculate_trend_signals(df)
        return signals['SELL2']
    
    calculator.register_indicator("BUY1", get_buy1)
    calculator.register_indicator("BUY2", get_buy2)
    calculator.register_indicator("BUY3", get_buy3)
    calculator.register_indicator("SELL1", get_sell1)
    calculator.register_indicator("SELL2", get_sell2)
    
    # 注册趋势判断指标
    calculator.register_indicator("TREND", lambda df: calculate_trend(df))
    calculator.register_indicator("STATE", lambda df: calculate_trend_state(df))
    
    # 注册ADX均线距离指标
    calculator.register_indicator("MAADX", lambda df: calculate_maadx(df))
    calculator.register_indicator("MAADXSTATE", lambda df: calculate_maadx_state(df))
    
    # 注册流动性中枢指标
    calculator.register_indicator("LIQUIDITY_SCORE", lambda df: calculate_liquidity_score(df))
    calculator.register_indicator("VOLUME_SIGNALS", lambda df: calculate_volume_signals(df))

    # 注册涨跌幅指标
    calculator.register_indicator("PCT_CHANGE", lambda df: calculate_pct_change(df, price_col='close'))
    
    # 注册仓位信号的中间计算指标
    def get_position_a1(df):
        return pd.Series(50.0, index=df.index)
    
    def get_position_a2(df):
        liquidity_score = calculate_liquidity_score(df)
        return liquidity_score * 10
    
    def get_position_a3(df):
        state = calculate_trend_state(df)
        result = np.where((state == 1) | (state == -1), 1, -1) * 10
        return pd.Series(result, index=df.index)
    
    def get_position_a4(df):
        maadx_state = calculate_maadx_state(df)
        result = np.where(maadx_state > 0, 1, -1) * 10
        return pd.Series(result, index=df.index)
    
    def get_position_a51(df):
        stdbias_data = stdbias(df)
        stdbias_hhv4 = stdbias_data.rolling(window=4).max()
        result = np.where(stdbias_hhv4 > 2, -1, 0) * 20
        return pd.Series(result, index=df.index)
    
    def get_position_a52(df):
        stdbias_data = stdbias(df)
        result = np.where(stdbias_data < -1, 1, 0) * 10
        return pd.Series(result, index=df.index)
    
    def get_position_a53(df):
        stdbias_data = stdbias(df)
        result = np.where(stdbias_data < -2, 1, 0) * 10
        return pd.Series(result, index=df.index)
    
    def get_position_a_total(df):
        a1 = pd.Series(50.0, index=df.index)
        a2 = calculate_liquidity_score(df) * 10
        state = calculate_trend_state(df)
        a3 = pd.Series(np.where((state == 1) | (state == -1), 1, -1) * 10, index=df.index)
        maadx_state = calculate_maadx_state(df)
        a4 = pd.Series(np.where(maadx_state > 0, 1, -1) * 10, index=df.index)
        stdbias_data = stdbias(df)
        stdbias_hhv4 = stdbias_data.rolling(window=4).max()
        a51 = pd.Series(np.where(stdbias_hhv4 > 2, -1, 0) * 20, index=df.index)
        a52 = pd.Series(np.where(stdbias_data < -1, 1, 0) * 10, index=df.index)
        a53 = pd.Series(np.where(stdbias_data < -2, 1, 0) * 10, index=df.index)
        return a1 + a2 + a3 + a4 + a51 + a52 + a53
    
    def get_position_aa(df):
        a_total = get_position_a_total(df)
        result = np.where(a_total > 65, a_total + 5, a_total - 5)
        return pd.Series(result, index=df.index)
    
    def get_position_aa1(df):
        aa = get_position_aa(df)
        result = np.minimum(aa, 100)
        return pd.Series(result, index=df.index)
    
    def get_position_aa2(df):
        aa1 = get_position_aa1(df)
        result = np.maximum(aa1, 0)
        return pd.Series(result, index=df.index)
    
    def get_position_aa3(df):
        aa2 = get_position_aa2(df)
        aa2_avg = (aa2 + aa2.shift(1)) / 2
        result = np.where((aa2_avg >= 50) | (aa2_avg <= 20), aa2_avg, 0)
        return pd.Series(result, index=df.index)
    
    def get_position_aa4(df):
        aa2 = get_position_aa2(df)
        aa2_avg = (aa2 + aa2.shift(1)) / 2
        result = np.where((aa2_avg > 20) & (aa2_avg < 50), 20, 0)
        return pd.Series(result, index=df.index)
    
    # 注册所有 POSITION 的中间指标
    calculator.register_indicator("POSITION_A1", get_position_a1)
    calculator.register_indicator("POSITION_A2", get_position_a2)
    calculator.register_indicator("POSITION_A3", get_position_a3)
    calculator.register_indicator("POSITION_A4", get_position_a4)
    calculator.register_indicator("POSITION_A51", get_position_a51)
    calculator.register_indicator("POSITION_A52", get_position_a52)
    calculator.register_indicator("POSITION_A53", get_position_a53)
    calculator.register_indicator("POSITION_A_TOTAL", get_position_a_total)
    calculator.register_indicator("POSITION_AA", get_position_aa)
    calculator.register_indicator("POSITION_AA1", get_position_aa1)
    calculator.register_indicator("POSITION_AA2", get_position_aa2)
    calculator.register_indicator("POSITION_AA3", get_position_aa3)
    calculator.register_indicator("POSITION_AA4", get_position_aa4)
    
    # 注册仓位信号指标
    calculator.register_indicator("POSITION", lambda df: calculate_position(df))

    # 注册优化版仓位信号指标（POSITION_OPT 为评分；POSITION_OPT_HOLD 为 0/1 持仓）
    calculator.register_indicator("POSITION_OPT", lambda df: calculate_position_optimized(df))
    calculator.register_indicator("POSITION_OPT_HOLD", lambda df: calculate_position_optimized_hold(df))
    
    # 注册仓位信号详细分析指标
    calculator.register_indicator("POSITION_DETAILED", lambda df: calculate_position_detailed(df))
    
    # 注册新的仓位测试指标
    calculator.register_indicator("POSITIONTEST", lambda df: calculate_position_test(df))


# Helper function for Wilder's Smoothing (used by ADX)
def _wilder_smooth(series, n):
    # Wilder's Smoothing is equivalent to an EMA with alpha = 1/n
    # adjust=False uses the recursive formula closer to Wilder's original method
    # min_periods=n ensures we have enough data before starting calculation
    return series.ewm(alpha=1/n, adjust=False, min_periods=n).mean()


def sma(df_or_series, N, M, price_col=None):
    """
    计算平滑移动平均 (Using Wilder's Smoothing via pandas.ewm)
    参数:
        df_or_series: DataFrame or Series
        N: int, 周期
        M: int, 权重 (在此实现中未使用，遵循Wilder's Smoothing)
        price_col: str, 列名 (if df_or_series is DataFrame)
    """
    if isinstance(df_or_series, pd.DataFrame):
        # If DataFrame, ensure price_col is provided
        if price_col is None:
            raise ValueError("price_col must be specified when input is a DataFrame")
        series = df_or_series[price_col].astype(float)
    elif isinstance(df_or_series, pd.Series):
        series = df_or_series.astype(float)
    else:
        # Try converting potential array-like object to Series
        try:
            series = pd.Series(df_or_series).astype(float)
        except Exception as e:
            raise TypeError(f"Input must be a pandas DataFrame or Series, or convertible to Series. Error: {e}")

    # Wilder's Smoothing is equivalent to an EMA with alpha = 1/n
    # adjust=False uses the recursive formula closer to Wilder's original method
    # min_periods=N ensures we have enough data before starting calculation
    # Note: M parameter is ignored in this standard implementation
    return series.ewm(alpha=1/N, adjust=False, min_periods=N).mean()


def ma(df, N, price_col='close'):
    """
    计算简单移动平均
    参数:
        df: DataFrame, 包含价格数据
        N: int, 周期
        price_col: str, 价格列名
    """
    return df[price_col].rolling(N).mean()


def adx(df, n=14, m=1):
    """
    计算ADX指标 (使用标准的 Wilder's Smoothing)
    参数:
        df: DataFrame, 包含'high','low','close'价格的数据
        n: int, 计算周期，默认14
        m: int, 平滑系数 (未使用, 仅为保持签名一致性)
    返回:
        Series: ADX指标值
    """
    result = df.copy()
    high_col = 'high'
    low_col = 'low'
    close_col = 'close'

    # Check if required columns exist
    required_cols = [high_col, low_col, close_col]
    if not all(col in result.columns for col in required_cols):
        print(f"Warning: Missing required columns for ADX calculation: {required_cols}")
        return pd.Series(np.nan, index=df.index)

    # 计算TR (True Range)
    result['h_l'] = result[high_col] - result[low_col]
    result['h_c'] = abs(result[high_col] - result[close_col].shift(1))
    result['l_c'] = abs(result[low_col] - result[close_col].shift(1))
    result['TRM'] = result[['h_l', 'h_c', 'l_c']].max(axis=1)

    # 计算方向变动 (+DM, -DM)
    result['HD'] = result[high_col] - result[high_col].shift(1)
    result['LD'] = result[low_col].shift(1) - result[low_col]
    result['DMPt'] = np.where((result['HD'] > 0) & (result['HD'] > result['LD']), result['HD'], 0)
    result['DMMt'] = np.where((result['LD'] > 0) & (result['LD'] > result['HD']), result['LD'], 0)

    # --- 使用 Wilder's Smoothing 计算 ATR, +DI, -DI --- 
    atr = _wilder_smooth(result['TRM'], n)
    smoothed_dmp = _wilder_smooth(result['DMPt'], n)
    smoothed_dmm = _wilder_smooth(result['DMMt'], n)

    # 计算 PDI (+DI) 和 MDI (-DI)
    result['PDI'] = np.where(atr != 0, (smoothed_dmp / atr) * 100, 0)
    result['MDI'] = np.where(atr != 0, (smoothed_dmm / atr) * 100, 0)

    # 计算 DX (Directional Movement Index)
    sum_di = result['PDI'] + result['MDI']
    result['DX'] = np.where(sum_di != 0, abs(result['PDI'] - result['MDI']) / sum_di * 100, 0)

    # --- 使用 Wilder's Smoothing 计算 ADX --- 
    adx_series = _wilder_smooth(result['DX'], n)

    # 不再需要删除中间列，因为它们是在函数内部的result副本上创建的
    # 只返回最终的 ADX Series
    return adx_series


def stdbias(df, price_col='close'):
    """
    计算STDBIAS指标 (标准化乖离率)
    计算方法：
    1. A = (close - MA(close, 6))/MA(close, 6)
    2. B = 250日标准差(A)
    3. STDBIAS = A/B
    
    参数:
        df: DataFrame, 包含价格数据
        price_col: str, 价格列名
    返回:
        Series: STDBIAS指标值
    """
    try:
        # 计算6日移动平均
        ma6 = ma(df, 6, price_col)
        
        # 计算乖离率A
        dev = (df[price_col] - ma6) / ma6
        
        # 计算A的250日标准差B
        std_250 = dev.rolling(window=250).std()
        
        # 计算STDBIAS
        stdbias_values = dev / std_250
        
        return stdbias_values
        
    except Exception as e:
        print(f"计算STDBIAS失败: {e}")
        return pd.Series(np.nan, index=df.index)


def calculate_trend(df):
    """
    计算趋势判断指标
    基于通达信公式:
    A:=IF(MA(CLOSE,20)>REF(MA(CLOSE,20),1),1,0);
    B:=IF(CLOSE>MA(CLOSE,30),1,0);
    C1:=IF(PDI>MDI,1,0);
    D1:=IF(DX>REF(DX,1),1,0);
    A1:=IF(ADX>MDI,1,0);
    TREND:A1*A*C1*(1+D1);
    
    参数:
        df: DataFrame, 包含价格数据
    返回:
        Series: TREND指标值 
    """
    try:
        # 创建结果DataFrame
        result_df = df.copy()
        
        # 删除调试信息
        # 设置参数
        N = 14
        
        # 确保列名一致
        high_col = 'high'
        low_col = 'low'
        close_col = 'close'
        
        # 计算TR1
        result_df['h_l'] = result_df[high_col] - result_df[low_col]
        result_df['h_c'] = abs(result_df[high_col] - result_df[close_col].shift(1))
        result_df['l_c'] = abs(result_df[low_col] - result_df[close_col].shift(1))
        result_df['TRM'] = result_df[['h_l', 'h_c', 'l_c']].max(axis=1)
        result_df['TR1'] = sma(result_df, N, 1, 'TRM')
        
        # 计算HD和LD
        result_df['HD'] = result_df[high_col] - result_df[high_col].shift(1)
        result_df['LD'] = result_df[low_col].shift(1) - result_df[low_col]
        
        # 计算DMP和DMM
        result_df['DMP_temp'] = np.where(
            (result_df['HD'] > 0) & (result_df['HD'] > result_df['LD']),
            result_df['HD'],
            0
        )
        result_df['DMM_temp'] = np.where(
            (result_df['LD'] > 0) & (result_df['LD'] > result_df['HD']),
            result_df['LD'],
            0
        )
        
        result_df['DMP'] = sma(result_df, N, 1, 'DMP_temp')
        result_df['DMM'] = sma(result_df, N, 1, 'DMM_temp')
        
        # 计算PDI和MDI
        result_df['PDI'] = result_df['DMP'] * 100 / result_df['TR1']
        result_df['MDI'] = result_df['DMM'] * 100 / result_df['TR1']
        
        # 删除ADX相关调试输出
        
        # 计算MA
        result_df['MA20'] = ma(result_df, 20, close_col)
        result_df['MA30'] = ma(result_df, 30, close_col)
        
        # 计算条件A - MA20上升
        result_df['A'] = np.where(
            result_df['MA20'] > result_df['MA20'].shift(1),
            1,
            0
        )
        
        # 计算条件B - 收盘价大于MA30
        result_df['B'] = np.where(
            result_df[close_col] > result_df['MA30'],
            1,
            0
        )
        
        # 计算条件C1 - PDI大于MDI
        result_df['C1'] = np.where(
            result_df['PDI'] > result_df['MDI'],
            1,
            0
        )
        
        # 计算D和D1
        result_df['D_temp'] = abs(result_df['MDI'] - result_df['PDI']) / (result_df['MDI'] + result_df['PDI']) * 100
        result_df['D'] = sma(result_df, N, 1, 'D_temp')
        result_df['D1'] = np.where(
            result_df['D'] > result_df['D'].shift(1),
            1,
            0
        )
        
        # 计算ADX（如果尚未计算）
        if 'ADX' not in result_df.columns:
            result_df['ADX'] = sma(result_df, N, 1, 'D_temp')
        
        # 计算条件A1 - ADX大于MDI
        result_df['A1'] = np.where(
            result_df['ADX'] > result_df['MDI'],
            1,
            0
        )
        
        # 删除统计输出
        
        # 计算TREND
        result_df['TREND'] = result_df['A1'] * result_df['A'] * result_df['C1'] * (1 + result_df['D1'])
        
        # 删除TREND分析输出
        
        # 删除样本调试
        
        # 返回TREND列
        return result_df['TREND']
        
    except Exception as e:
        print(f"计算趋势判断指标失败: {e}")
        import traceback
        traceback.print_exc()
        return pd.Series(np.nan, index=df.index)


def calculate_trend_signals(df):
    """
    计算趋势信号
    基于通达信公式中的BUY和SELL信号:
    BUY1:=IF(ADX>15 AND ADX<20 AND ADX>REF(ADX,1) AND REF(ADX,1)>REF(ADX,2),1,0);
    BUY2:=IF(ADX<40,1,0);
    BUY3:=IF(ADX<40,1,2);
    SELL1:=IF(ADX>40,-1,0);
    SELL2:=IF(ADX>40,-3,0);
    
    参数:
        df: DataFrame, 包含价格数据
    返回:
        DataFrame: 包含BUY1, BUY2, BUY3, SELL1, SELL2信号的DataFrame
    """
    try:
        # 创建结果DataFrame
        result_df = df.copy()
        
        # 确保有ADX列，如果没有则计算
        if 'ADX' not in result_df.columns:
            result_df['ADX'] = adx(result_df)
        
        # 计算BUY1信号
        result_df['BUY1'] = np.where(
            (result_df['ADX'] > 15) & 
            (result_df['ADX'] < 20) & 
            (result_df['ADX'] > result_df['ADX'].shift(1)) & 
            (result_df['ADX'].shift(1) > result_df['ADX'].shift(2)),
            1,
            0
        )
        
        # 计算BUY2信号
        result_df['BUY2'] = np.where(
            result_df['ADX'] < 40,
            1,
            0
        )
        
        # 计算BUY3信号
        result_df['BUY3'] = np.where(
            result_df['ADX'] < 40,
            1,
            2
        )
        
        # 计算SELL1信号
        result_df['SELL1'] = np.where(
            result_df['ADX'] > 40,
            -1,
            0
        )
        
        # 计算SELL2信号
        result_df['SELL2'] = np.where(
            result_df['ADX'] > 40,
            -3,
            0
        )
        
        # 返回所有信号列
        return result_df[['BUY1', 'BUY2', 'BUY3', 'SELL1', 'SELL2']]
        
    except Exception as e:
        print(f"计算趋势信号失败: {e}")
        return pd.DataFrame(index=df.index)


def calculate_trend_state(df):
    """
    计算趋势状态
    基于通达信公式:
    LONGTREND:=IF(MA(CLOSE,10)>MA(CLOSE,20) AND MA(CLOSE,20)>MA(CLOSE,30),1,0);
    STATE1:=(BUY2+SELL1)*(IF(TREND>0,1,0));
    STATE2:=(BUY3+SELL2)*(IF(TREND>0,1,0));
    STATE:IF(LONGTREND=1,STATE2,STATE1);
    
    参数:
        df: DataFrame, 包含价格数据
    返回:
        Series: STATE指标值 
    """
    try:
        # 创建结果DataFrame
        result_df = df.copy()
        
        # 删除调试信息
        
        # 确保有需要的列，如果没有则计算
        if 'MA10' not in result_df.columns:
            result_df['MA10'] = ma(result_df, 10, 'close')
        if 'MA20' not in result_df.columns:
            result_df['MA20'] = ma(result_df, 20, 'close')
        if 'MA30' not in result_df.columns:
            result_df['MA30'] = ma(result_df, 30, 'close')
        
        # 删除均线统计输出
        
        # 确保有ADX列，如果没有则计算
        if 'ADX' not in result_df.columns:
            result_df['ADX'] = adx(result_df)
            
        # 直接计算需要的买卖信号，不再依赖TREND_SIGNALS
        # 计算BUY2信号：ADX < 40
        if 'BUY2' not in result_df.columns:
            result_df['BUY2'] = np.where(result_df['ADX'] < 40, 1, 0)
            
        # 计算BUY3信号：ADX < 40 ? 1 : 2
        if 'BUY3' not in result_df.columns:
            result_df['BUY3'] = np.where(result_df['ADX'] < 40, 1, 2)
            
        # 计算SELL1信号：ADX > 40 ? -1 : 0
        if 'SELL1' not in result_df.columns:
            result_df['SELL1'] = np.where(result_df['ADX'] > 40, -1, 0)
            
        # 计算SELL2信号：ADX > 40 ? -3 : 0
        if 'SELL2' not in result_df.columns:
            result_df['SELL2'] = np.where(result_df['ADX'] > 40, -3, 0)
        
        # 获取TREND
        if 'TREND' not in result_df.columns:
            result_df['TREND'] = calculate_trend(result_df)
        
        # 计算长期趋势 - LONGTREND
        result_df['LONGTREND'] = np.where(
            (result_df['MA10'] > result_df['MA20']) & (result_df['MA20'] > result_df['MA30']),
            1,
            0
        )
        
        # 删除LONGTREND统计输出
        
        # 计算STATE1和STATE2
        result_df['TREND_GT_0'] = np.where(result_df['TREND'] > 0, 1, 0)
        
        result_df['STATE1'] = (result_df['BUY2'] + result_df['SELL1']) * result_df['TREND_GT_0']
        
        result_df['STATE2'] = (result_df['BUY3'] + result_df['SELL2']) * result_df['TREND_GT_0']
        
        # 删除统计输出
        
        # 计算最终STATE
        # 关键：这里根据LONGTREND为1选STATE2，为0选STATE1
        result_df['STATE'] = np.where(
            result_df['LONGTREND'] == 1,
            result_df['STATE2'],
            result_df['STATE1']
        )
        
        # 删除STATE分析输出
        
        # 删除样本调试
        
        # 返回STATE列
        return result_df['STATE']
        
    except Exception as e:
        print(f"计算趋势状态失败: {e}")
        import traceback
        traceback.print_exc()
        return pd.Series(np.nan, index=df.index)


def calculate_maadx(df):
    """
    计算ADX均线
    基于通达信公式:
    N:=14;
    ADX:=SMA(ABS(MDI-PDI)/(MDI+PDI)*100,N,1);
    Y:=IF(ROUND(ADX-1)<45,50-MIN(ROUND(ADX-1),50),5);
    MAADX:=MA(CLOSE,Y);
    
    参数:
        df: DataFrame, 包含价格数据
    返回:
        Series: MAADX均线值
    """
    try:
        # 创建结果DataFrame
        result_df = df.copy()
        
        # 确保有ADX列，如果没有则计算
        if 'ADX' not in result_df.columns:
            result_df['ADX'] = adx(result_df)
        
        # 计算变动均线周期Y
        # Y:=IF(ROUND(ADX-1)<45,50-MIN(ROUND(ADX-1),50),5);
        result_df['ADX_minus_1'] = result_df['ADX'] - 1
        result_df['ADX_rounded'] = np.round(result_df['ADX_minus_1'])
        
        # 计算动态周期Y
        result_df['Y'] = np.where(
            result_df['ADX_rounded'] < 45,
            50 - np.minimum(result_df['ADX_rounded'], 50),
            5
        )
        
        # 将Y转换为整数
        result_df['Y'] = result_df['Y'].astype(int)
        
        # 初始化MAADX列
        result_df['MAADX'] = np.nan
        
        # 为每行计算不同周期的移动平均线
        for i in range(len(result_df)):
            period = result_df['Y'].iloc[i]
            if period > 0 and i >= period-1:
                # 计算当前行的移动平均线
                result_df.loc[result_df.index[i], 'MAADX'] = result_df['close'].iloc[i-period+1:i+1].mean()
        
        # 返回MAADX列
        return result_df['MAADX']
        
    except Exception as e:
        print(f"计算ADX均线失败: {e}")
        return pd.Series(np.nan, index=df.index)


def calculate_maadx_state(df):
    """
    计算ADX均线距离
    基于通达信公式:
    MAADXSTATE:(CLOSE-MAADX)/CLOSE*100;
    
    参数:
        df: DataFrame, 包含价格数据
    返回:
        Series: MAADXSTATE值，表示收盘价与MAADX的百分比距离
    """
    try:
        # 创建结果DataFrame
        result_df = df.copy()
        
        # 确保有MAADX列，如果没有则计算
        if 'MAADX' not in result_df.columns:
            result_df['MAADX'] = calculate_maadx(result_df)
        
        # 计算收盘价与MAADX的百分比距离
        # MAADXSTATE:(CLOSE-MAADX)/CLOSE*100;
        result_df['MAADXSTATE'] = (result_df['close'] - result_df['MAADX']) / result_df['close'] * 100
        
        # 返回MAADXSTATE列
        return result_df['MAADXSTATE']
        
    except Exception as e:
        print(f"计算ADX均线距离失败: {e}")
        return pd.Series(np.nan, index=df.index)


def calculate_liquidity_score(df, amount_col='amount'):
    """
    计算流动性中枢指标
    基于公式:
    B1:=IF(AMOUNT>=MA(AMOUNT,5),0.5,0);
    B2:=IF(MA(AMOUNT,5)>=REF(MA(AMOUNT,5),1),0.5,0);
    B3:=IF(MA(AMOUNT,20)>=REF(MA(AMOUNT,20),1),1,0);
    C1:=IF(AMOUNT<=MA(AMOUNT,5),-0.5,0);
    C2:=IF(MA(AMOUNT,5)<=REF(MA(AMOUNT,5),1),-0.5,0);
    C3:=IF(MA(AMOUNT,20)<=REF(MA(AMOUNT,20),1),-1,0);
    SCORE:=B1+B2+B3+C1+C2+C3;
    
    参数:
        df: DataFrame, 包含成交额数据
        amount_col: str, 成交额列名
    返回:
        Series: 流动性中枢评分
    """
    try:
        # 计算成交额的移动平均
        ma5 = df[amount_col].rolling(window=5).mean()
        ma20 = df[amount_col].rolling(window=20).mean()
        
        # 初始化得分序列，使用float类型
        score = pd.Series(0.0, index=df.index)
        
        # 计算B1: 成交额大于等于5日均量得0.5分 - 使用float类型
        B1 = pd.Series(0.0, index=df.index)
        B1[df[amount_col] >= ma5] = 0.5
        
        # 计算B2: 5日均量大于等于前一日5日均量得0.5分 - 使用float类型
        B2 = pd.Series(0.0, index=df.index)
        B2[ma5 >= ma5.shift(1)] = 0.5
        
        # 计算B3: 20日均量大于等于前一日20日均量得1分 - 使用float类型
        B3 = pd.Series(0.0, index=df.index)
        B3[ma20 >= ma20.shift(1)] = 1.0
        
        # 计算C1: 成交额小于等于5日均量得-0.5分 - 使用float类型
        C1 = pd.Series(0.0, index=df.index)
        C1[df[amount_col] <= ma5] = -0.5
        
        # 计算C2: 5日均量小于等于前一日5日均量得-0.5分 - 使用float类型
        C2 = pd.Series(0.0, index=df.index)
        C2[ma5 <= ma5.shift(1)] = -0.5
        
        # 计算C3: 20日均量小于等于前一日20日均量得-1分 - 使用float类型
        C3 = pd.Series(0.0, index=df.index)
        C3[ma20 <= ma20.shift(1)] = -1.0
        
        # 计算总分
        score = B1 + B2 + B3 + C1 + C2 + C3
        
        return score
        
    except Exception as e:
        print(f"计算流动性中枢指标失败: {e}")
        return pd.Series(np.nan, index=df.index)


def calculate_volume_signals(df, amount_col='amount'):
    """
    计算成交量信号
    基于公式:
    MA10:=MA(AMOUNT,10);
    DRAWICON(AMOUNT>MA10*1.2,LOW*0.95,1);
    DRAWICON(AMOUNT<REF(AMOUNT,1)*0.9 AND REF(AMOUNT,1)>REF(MA10,1)*1.2,LOW*0.95,2);
    
    参数:
        df: DataFrame, 包含成交额数据
        amount_col: str, 成交额列名
    返回:
        DataFrame: 包含两个信号：'volume_increase'和'volume_decrease'
    """
    try:
        # 计算10日成交额移动平均
        ma10 = df[amount_col].rolling(window=10).mean()
        
        # 初始化结果DataFrame
        result = pd.DataFrame(index=df.index)
        
        # 计算放量信号：当日成交额大于10日均量的1.2倍
        result['volume_increase'] = (df[amount_col] > ma10 * 1.2).astype(int)
        
        # 计算缩量信号：当日成交额比前一日减少10%以上且前一日成交额大于其前一日10日均量的1.2倍
        volume_decrease = ((df[amount_col] < df[amount_col].shift(1) * 0.9) & 
                          (df[amount_col].shift(1) > ma10.shift(1) * 1.2))
        result['volume_decrease'] = volume_decrease.astype(int)
        
        return result
        
    except Exception as e:
        print(f"计算成交量信号失败: {e}")
        empty_df = pd.DataFrame({'volume_increase': np.nan, 'volume_decrease': np.nan}, index=df.index)
        return empty_df


def calculate_position(df):
    """
    计算仓位信号指标
    基于通达信公式:
    A1:=50;
    A2:=流动性中枢*10;
    A3:=IF(趋势判断=1 OR 趋势判断=-1,1,-1)*10;
    A4:=IF(ADX均线距离>0,1,-1)*10;
    A51:=IF(HHV(STDBIAS,4)>2,-1,0)*20;
    A52:=IF(STDBIAS<-1,1,0)*10;
    A53:=IF(STDBIAS<-2,1,0)*10;
    A:=A1+A2+A3+A4+A51+A52+A53;
    AA:=IF(A>65,A+5,A-5);
    AA1:=MIN(AA,100);
    AA2:=MAX(AA1,0);
    AA3:=IF((AA2+REF(AA2,1))/2>=50 OR (AA2+REF(AA2,1))/2<=20,(AA2+REF(AA2,1))/2,0);
    AA4:=IF((AA2+REF(AA2,1))/2>20 AND (AA2+REF(AA2,1))/2<50,20,0);
    POSITION:AA3+AA4;
    
    参数:
        df: DataFrame, 包含价格和技术指标数据
    返回:
        Series: POSITION指标值，表示仓位信号
    """
    try:
        # 创建结果DataFrame
        result_df = df.copy()
        
        # 删除调试信息
        
        # 确保有需要的指标，如果没有则计算
        # 1. 检查并计算流动性中枢(LIQUIDITY_SCORE)
        if 'LIQUIDITY_SCORE' not in result_df.columns:
            result_df['LIQUIDITY_SCORE'] = calculate_liquidity_score(result_df)
        
        # 2. 检查并计算趋势判断(TREND)
        if 'TREND' not in result_df.columns:
            result_df['TREND'] = calculate_trend(result_df)
        
        # 2.1 检查并计算趋势状态(STATE) - 用于A3计算
        if 'STATE' not in result_df.columns:
            result_df['STATE'] = calculate_trend_state(result_df)
        
        # 3. 检查并计算ADX均线距离(MAADXSTATE)
        if 'MAADXSTATE' not in result_df.columns:
            if 'MAADX' not in result_df.columns:
                result_df['MAADX'] = calculate_maadx(result_df)
            result_df['MAADXSTATE'] = calculate_maadx_state(result_df)
        
        # 4. 检查并计算STDBIAS
        if 'STDBIAS' not in result_df.columns:
            result_df['STDBIAS'] = stdbias(result_df)
        
        # 计算A1 - 固定值50
        result_df['A1'] = 50
        
        # 计算A2 - 流动性中枢*10
        result_df['A2'] = result_df['LIQUIDITY_SCORE'] * 10
        
        # 计算A3 - IF(趋势判断=1 OR 趋势判断=-1,1,-1)*10
        # 修正：使用STATE指标而不是TREND指标
        result_df['A3'] = np.where(
            (result_df['STATE'] == 1) | (result_df['STATE'] == -1),
            1,
            -1
        ) * 10
        
        # 计算A4 - IF(ADX均线距离>0,1,-1)*10
        result_df['A4'] = np.where(
            result_df['MAADXSTATE'] > 0,
            1,
            -1
        ) * 10
        
        # 计算A51 - IF(HHV(STDBIAS,4)>2,-1,0)*20
        # HHV(STDBIAS,4) 计算过去4个周期的STDBIAS最大值
        result_df['STDBIAS_HHV4'] = result_df['STDBIAS'].rolling(window=4).max()
        result_df['A51'] = np.where(
            result_df['STDBIAS_HHV4'] > 2,
            -1,
            0
        ) * 20
        
        # 计算A52 - IF(STDBIAS<-1,1,0)*10
        result_df['A52'] = np.where(
            result_df['STDBIAS'] < -1,
            1,
            0
        ) * 10
        
        # 计算A53 - IF(STDBIAS<-2,1,0)*10
        result_df['A53'] = np.where(
            result_df['STDBIAS'] < -2,
            1,
            0
        ) * 10
        
        # 计算A - A1+A2+A3+A4+A51+A52+A53
        result_df['A'] = result_df['A1'] + result_df['A2'] + result_df['A3'] + \
                         result_df['A4'] + result_df['A51'] + result_df['A52'] + \
                         result_df['A53']
        
        # 计算AA - IF(A>65,A+5,A-5)
        result_df['AA'] = np.where(
            result_df['A'] > 65,
            result_df['A'] + 5,
            result_df['A'] - 5
        )
        
        # 计算AA1 - MIN(AA,100)
        result_df['AA1'] = np.minimum(result_df['AA'], 100)
        
        # 计算AA2 - MAX(AA1,0)
        result_df['AA2'] = np.maximum(result_df['AA1'], 0)
        
        # 计算(AA2+REF(AA2,1))/2 - AA2与前一个周期的AA2的平均值
        result_df['AA2_AVG'] = (result_df['AA2'] + result_df['AA2'].shift(1)) / 2
        
        # 计算AA3 - IF((AA2+REF(AA2,1))/2>=50 OR (AA2+REF(AA2,1))/2<=20,(AA2+REF(AA2,1))/2,0)
        result_df['AA3'] = np.where(
            (result_df['AA2_AVG'] >= 50) | (result_df['AA2_AVG'] <= 20),
            result_df['AA2_AVG'],
            0
        )
        
        # 计算AA4 - IF((AA2+REF(AA2,1))/2>20 AND (AA2+REF(AA2,1))/2<50,20,0)
        result_df['AA4'] = np.where(
            (result_df['AA2_AVG'] > 20) & (result_df['AA2_AVG'] < 50),
            20,
            0
        )
        
        # 计算POSITION - AA3+AA4
        result_df['POSITION'] = result_df['AA3'] + result_df['AA4']
        
        # 删除调试输出
        
        # 删除样本调试
        
        # 返回POSITION列
        return result_df['POSITION']
        
    except Exception as e:
        print(f"计算仓位信号失败: {e}")
        import traceback
        traceback.print_exc()
        return pd.Series(np.nan, index=df.index)


# ==============================
# Optimized POSITION (2019+)
# ==============================

_DEFAULT_POSITION_OPT_PARAMS = {
    # weights
    "w_trend": 1.5,
    "w_maadx": 1.0,
    "w_liq": 0.0,
    # regime gate
    "adx_mr_max": 25.0,
    # mean-reversion adjustments (only when ADX < adx_mr_max)
    "overbought_th": 2.0,
    "overbought_penalty": 0.0,
    "oversold_bonus1": 10.0,  # STDBIAS < -1
    "oversold_bonus2": 20.0,  # STDBIAS < -2
    # smoothing and hysteresis thresholds
    "smooth_score": True,
    "enter_th": 70.0,
    "exit_th": 45.0,
}

_POSITION_OPT_PARAMS_CACHE = None


def get_position_opt_params(config_path: str | None = None) -> dict:
    """
    读取优化版 POSITION 参数。
    - 默认读取同目录 `position_opt_params.json`
    - 若文件不存在/格式异常，则回退到内置默认参数
    """
    global _POSITION_OPT_PARAMS_CACHE

    if config_path is None and _POSITION_OPT_PARAMS_CACHE is not None:
        return dict(_POSITION_OPT_PARAMS_CACHE)

    if config_path is None:
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "position_opt_params.json")

    params = dict(_DEFAULT_POSITION_OPT_PARAMS)
    try:
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                for k in _DEFAULT_POSITION_OPT_PARAMS.keys():
                    if k in raw:
                        params[k] = raw[k]
    except Exception:
        # 保持稳健：任何读取异常都使用默认值
        params = dict(_DEFAULT_POSITION_OPT_PARAMS)

    if config_path.endswith("position_opt_params.json"):
        _POSITION_OPT_PARAMS_CACHE = dict(params)

    return params


def calculate_position_optimized(df, params: dict | None = None):
    """
    计算优化版 POSITION（输出 0~100 的评分）。

    核心思想：
    - 使用趋势框架（STATE / MAADXSTATE）给出基础评分（可调权重）
    - 仅在 ADX 较低的“弱趋势/震荡状态”下启用 STDBIAS 的均值回归修正
    """
    try:
        p = params or get_position_opt_params()

        result_df = df.copy()

        # Ensure required indicators exist
        if "ADX" not in result_df.columns:
            result_df["ADX"] = adx(result_df)
        if "LIQUIDITY_SCORE" not in result_df.columns:
            result_df["LIQUIDITY_SCORE"] = calculate_liquidity_score(result_df)
        if "STATE" not in result_df.columns:
            result_df["STATE"] = calculate_trend_state(result_df)
        if "MAADXSTATE" not in result_df.columns:
            if "MAADX" not in result_df.columns:
                result_df["MAADX"] = calculate_maadx(result_df)
            result_df["MAADXSTATE"] = calculate_maadx_state(result_df)
        if "STDBIAS" not in result_df.columns:
            result_df["STDBIAS"] = stdbias(result_df)

        result_df["STDBIAS_HHV4"] = result_df["STDBIAS"].rolling(window=4).max()

        # Base components (same scale as original POSITION A3/A4/A2)
        base = 50.0
        trend_term = np.where(result_df["STATE"].abs() > 0, 1.0, -1.0) * (10.0 * float(p["w_trend"]))
        maadx_term = np.where(result_df["MAADXSTATE"] > 0, 1.0, -1.0) * (10.0 * float(p["w_maadx"]))
        liq_term = result_df["LIQUIDITY_SCORE"].fillna(0.0) * (10.0 * float(p["w_liq"]))

        score = base + trend_term + maadx_term + liq_term

        # Regime gate: mean-reversion adjustments only when ADX is low
        adx_mr_max = float(p["adx_mr_max"])
        mr_mask = result_df["ADX"].fillna(np.inf) < adx_mr_max

        stdb = result_df["STDBIAS"]
        hhv4 = result_df["STDBIAS_HHV4"]

        oversold_adj = np.where(
            stdb < -2,
            float(p["oversold_bonus2"]),
            np.where(stdb < -1, float(p["oversold_bonus1"]), 0.0),
        )
        overbought_adj = np.where(
            hhv4 > float(p["overbought_th"]),
            -float(p["overbought_penalty"]),
            0.0,
        )

        score = score + np.where(mr_mask, oversold_adj + overbought_adj, 0.0)
        score = pd.Series(score, index=df.index)

        if bool(p.get("smooth_score", True)):
            score = (score + score.shift(1)) / 2.0

        return score.clip(lower=0.0, upper=100.0)

    except Exception as e:
        print(f"计算优化版POSITION失败: {e}")
        return pd.Series(np.nan, index=df.index)


def calculate_position_optimized_hold(df, params: dict | None = None):
    """根据优化版 POSITION 评分 + 迟滞阈值，生成 0/1 持仓序列（便于直接回测复现）。"""
    try:
        p = params or get_position_opt_params()
        score = calculate_position_optimized(df, params=p).fillna(0.0)
        enter_th = float(p.get("enter_th", 70.0))
        exit_th = float(p.get("exit_th", 45.0))

        holding = False
        pos = np.zeros(len(score), dtype=int)
        values = score.values
        for i in range(1, len(values)):
            if not holding and values[i] >= enter_th:
                holding = True
            elif holding and values[i] <= exit_th:
                holding = False
            pos[i] = 1 if holding else 0

        return pd.Series(pos, index=df.index)

    except Exception as e:
        print(f"计算优化版POSITION持仓失败: {e}")
        return pd.Series(np.nan, index=df.index)


def calculate_position_detailed(df):
    """
    计算仓位信号指标的详细分解数据
    返回包含所有中间计算结果的DataFrame，便于分析和优化
    
    参数:
        df: DataFrame, 包含价格和技术指标数据
    返回:
        DataFrame: 包含所有中间计算结果的详细数据
    """
    try:
        # 创建结果DataFrame
        result_df = df.copy()
        
        # 确保有需要的指标，如果没有则计算
        if 'LIQUIDITY_SCORE' not in result_df.columns:
            result_df['LIQUIDITY_SCORE'] = calculate_liquidity_score(result_df)
        
        if 'TREND' not in result_df.columns:
            result_df['TREND'] = calculate_trend(result_df)
        
        if 'STATE' not in result_df.columns:
            result_df['STATE'] = calculate_trend_state(result_df)
        
        if 'MAADXSTATE' not in result_df.columns:
            if 'MAADX' not in result_df.columns:
                result_df['MAADX'] = calculate_maadx(result_df)
            result_df['MAADXSTATE'] = calculate_maadx_state(result_df)
        
        if 'STDBIAS' not in result_df.columns:
            result_df['STDBIAS'] = stdbias(result_df)
        
        # 计算所有中间指标
        result_df['A1'] = 50  # 基础分数
        result_df['A2'] = result_df['LIQUIDITY_SCORE'] * 10  # 流动性分数
        result_df['A3'] = np.where((result_df['STATE'] == 1) | (result_df['STATE'] == -1), 1, -1) * 10  # 趋势分数
        result_df['A4'] = np.where(result_df['MAADXSTATE'] > 0, 1, -1) * 10  # ADX均线距离分数
        
        # STDBIAS相关分数
        result_df['STDBIAS_HHV4'] = result_df['STDBIAS'].rolling(window=4).max()
        result_df['A51'] = np.where(result_df['STDBIAS_HHV4'] > 2, -1, 0) * 20  # 高位风险分数
        result_df['A52'] = np.where(result_df['STDBIAS'] < -1, 1, 0) * 10  # 低位机会分数1
        result_df['A53'] = np.where(result_df['STDBIAS'] < -2, 1, 0) * 10  # 低位机会分数2
        
        # 计算总分A
        result_df['A_TOTAL'] = result_df['A1'] + result_df['A2'] + result_df['A3'] + \
                               result_df['A4'] + result_df['A51'] + result_df['A52'] + result_df['A53']
        
        # 计算调整后的分数
        result_df['AA'] = np.where(result_df['A_TOTAL'] > 65, result_df['A_TOTAL'] + 5, result_df['A_TOTAL'] - 5)
        result_df['AA1'] = np.minimum(result_df['AA'], 100)
        result_df['AA2'] = np.maximum(result_df['AA1'], 0)
        
        # 计算平滑后的分数
        result_df['AA2_AVG'] = (result_df['AA2'] + result_df['AA2'].shift(1)) / 2
        result_df['AA3'] = np.where((result_df['AA2_AVG'] >= 50) | (result_df['AA2_AVG'] <= 20), result_df['AA2_AVG'], 0)
        result_df['AA4'] = np.where((result_df['AA2_AVG'] > 20) & (result_df['AA2_AVG'] < 50), 20, 0)
        
        # 最终POSITION分数
        result_df['POSITION'] = result_df['AA3'] + result_df['AA4']
        
        # 返回包含详细分解的关键列
        detail_cols = ['close', 'LIQUIDITY_SCORE', 'STATE', 'MAADXSTATE', 'STDBIAS', 'STDBIAS_HHV4',
                       'A1', 'A2', 'A3', 'A4', 'A51', 'A52', 'A53', 'A_TOTAL',
                       'AA', 'AA1', 'AA2', 'AA2_AVG', 'AA3', 'AA4', 'POSITION']
        
        return result_df[detail_cols]
        
    except Exception as e:
        print(f"计算仓位信号详细数据失败: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame(index=df.index)


def calculate_position_test(df):
    """
    计算仓位信号测试指标
    与calculate_position基本一致，但在计算A3和A4分数时增加条件：
    1. 今天的最高价要是近三天的最高价，符合条件时正分才有效
    2. 如果前一天的POSITION>=50，则A3和A4不需要突破条件，可以直接响应
    
    基于通达信公式:
    A1:=50;
    A2:=流动性中枢*10;
    A3:=IF((趋势判断=1 OR 趋势判断=-1) AND (HIGH=HHV(HIGH,3) OR REF(POSITION,1)>=50),1,-1)*10;
    A4:=IF(ADX均线距离>0 AND (HIGH=HHV(HIGH,3) OR REF(POSITION,1)>=50),1,-1)*10;
    A51:=IF(HHV(STDBIAS,4)>2,-1,0)*20;
    A52:=IF(STDBIAS<-1,1,0)*10;
    A53:=IF(STDBIAS<-2,1,0)*10;
    A:=A1+A2+A3+A4+A51+A52+A53;
    AA:=IF(A>65,A+5,A-5);
    AA1:=MIN(AA,100);
    AA2:=MAX(AA1,0);
    AA3:=IF((AA2+REF(AA2,1))/2>=50 OR (AA2+REF(AA2,1))/2<=20,(AA2+REF(AA2,1))/2,0);
    AA4:=IF((AA2+REF(AA2,1))/2>20 AND (AA2+REF(AA2,1))/2<50,20,0);
    POSITIONTEST:AA3+AA4;
    
    参数:
        df: DataFrame, 包含价格和技术指标数据
    返回:
        Series: POSITIONTEST指标值，表示仓位信号测试
    """
    try:
        # 创建结果DataFrame
        result_df = df.copy()
        
        # 确保有需要的指标，如果没有则计算
        # 1. 检查并计算流动性中枢(LIQUIDITY_SCORE)
        if 'LIQUIDITY_SCORE' not in result_df.columns:
            result_df['LIQUIDITY_SCORE'] = calculate_liquidity_score(result_df)
        
        # 2. 检查并计算趋势判断(TREND)
        if 'TREND' not in result_df.columns:
            result_df['TREND'] = calculate_trend(result_df)
        
        # 2.1 检查并计算趋势状态(STATE) - 用于A3计算
        if 'STATE' not in result_df.columns:
            result_df['STATE'] = calculate_trend_state(result_df)
        
        # 3. 检查并计算ADX均线距离(MAADXSTATE)
        if 'MAADXSTATE' not in result_df.columns:
            if 'MAADX' not in result_df.columns:
                result_df['MAADX'] = calculate_maadx(result_df)
            result_df['MAADXSTATE'] = calculate_maadx_state(result_df)
        
        # 4. 检查并计算STDBIAS
        if 'STDBIAS' not in result_df.columns:
            result_df['STDBIAS'] = stdbias(result_df)
        
        # 5. 计算原始POSITION指标，用于判断前一天的仓位情况
        if 'POSITION' not in result_df.columns:
            result_df['POSITION'] = calculate_position(result_df)
        
        # 计算近三天最高价条件
        result_df['HIGH_3D_MAX'] = result_df['high'].rolling(window=3).max()
        result_df['IS_3D_HIGH'] = (result_df['high'] == result_df['HIGH_3D_MAX'])
        
        # 判断前一天的POSITION是否>=50（高仓位状态）
        result_df['PREV_POSITION_HIGH'] = result_df['POSITION'].shift(1) >= 50
        
        # 计算A1 - 固定值50
        result_df['A1'] = 50
        
        # 计算A2 - 流动性中枢*10
        result_df['A2'] = result_df['LIQUIDITY_SCORE'] * 10
        
        # 计算A3 - 增加前一天高仓位的判断
        # 原条件：IF((趋势判断=1 OR 趋势判断=-1) AND HIGH=HHV(HIGH,3),1,-1)*10
        # 新条件：IF((趋势判断=1 OR 趋势判断=-1) AND (HIGH=HHV(HIGH,3) OR REF(POSITION,1)>=50),1,-1)*10
        result_df['A3'] = np.where(
            ((result_df['STATE'] == 1) | (result_df['STATE'] == -1)) & 
            (result_df['IS_3D_HIGH'] | result_df['PREV_POSITION_HIGH']),
            1,
            -1
        ) * 10
        
        # 计算A4 - 增加前一天高仓位的判断
        # 原条件：IF(ADX均线距离>0 AND HIGH=HHV(HIGH,3),1,-1)*10
        # 新条件：IF(ADX均线距离>0 AND (HIGH=HHV(HIGH,3) OR REF(POSITION,1)>=50),1,-1)*10
        result_df['A4'] = np.where(
            (result_df['MAADXSTATE'] > 0) & 
            (result_df['IS_3D_HIGH'] | result_df['PREV_POSITION_HIGH']),
            1,
            -1
        ) * 10
        
        # 计算A51 - IF(HHV(STDBIAS,4)>2,-1,0)*20 (保持不变)
        result_df['STDBIAS_HHV4'] = result_df['STDBIAS'].rolling(window=4).max()
        result_df['A51'] = np.where(
            result_df['STDBIAS_HHV4'] > 2,
            -1,
            0
        ) * 20
        
        # 计算A52 - IF(STDBIAS<-1,1,0)*10 (保持不变)
        result_df['A52'] = np.where(
            result_df['STDBIAS'] < -1,
            1,
            0
        ) * 10
        
        # 计算A53 - IF(STDBIAS<-2,1,0)*10 (保持不变)
        result_df['A53'] = np.where(
            result_df['STDBIAS'] < -2,
            1,
            0
        ) * 10
        
        # 计算A - A1+A2+A3+A4+A51+A52+A53
        result_df['A'] = result_df['A1'] + result_df['A2'] + result_df['A3'] + \
                         result_df['A4'] + result_df['A51'] + result_df['A52'] + \
                         result_df['A53']
        
        # 计算AA - IF(A>65,A+5,A-5)
        result_df['AA'] = np.where(
            result_df['A'] > 65,
            result_df['A'] + 5,
            result_df['A'] - 5
        )
        
        # 计算AA1 - MIN(AA,100)
        result_df['AA1'] = np.minimum(result_df['AA'], 100)
        
        # 计算AA2 - MAX(AA1,0)
        result_df['AA2'] = np.maximum(result_df['AA1'], 0)
        
        # 计算(AA2+REF(AA2,1))/2 - AA2与前一个周期的AA2的平均值
        result_df['AA2_AVG'] = (result_df['AA2'] + result_df['AA2'].shift(1)) / 2
        
        # 计算AA3 - IF((AA2+REF(AA2,1))/2>=50 OR (AA2+REF(AA2,1))/2<=20,(AA2+REF(AA2,1))/2,0)
        result_df['AA3'] = np.where(
            (result_df['AA2_AVG'] >= 50) | (result_df['AA2_AVG'] <= 20),
            result_df['AA2_AVG'],
            0
        )
        
        # 计算AA4 - IF((AA2+REF(AA2,1))/2>20 AND (AA2+REF(AA2,1))/2<50,20,0)
        result_df['AA4'] = np.where(
            (result_df['AA2_AVG'] > 20) & (result_df['AA2_AVG'] < 50),
            20,
            0
        )
        
        # 计算POSITIONTEST - AA3+AA4
        result_df['POSITIONTEST'] = result_df['AA3'] + result_df['AA4']
        
        # 返回POSITIONTEST列
        return result_df['POSITIONTEST']
        
    except Exception as e:
        print(f"计算仓位信号测试指标失败: {e}")
        import traceback
        traceback.print_exc()
        return pd.Series(np.nan, index=df.index)


def calculate_pct_change(df, price_col='close'):
    """
    计算涨跌幅

    算法逻辑：
    涨跌幅 = (今日收盘价 - 昨日收盘价) / 昨日收盘价 × 100

    参数:
        df: DataFrame, 指数数据，必须包含价格列
        price_col: str, 价格列名，默认'close'

    返回:
        Series: 涨跌幅值（百分比）或NaN（第一条数据）
    """
    try:
        if price_col not in df.columns:
            print(f"[ERROR] 数据缺少价格列: {price_col}")
            return pd.Series(np.nan, index=df.index)

        # 计算涨跌幅：(今日 - 昨日) / 昨日 * 100
        pct_change = (df[price_col] - df[price_col].shift(1)) / df[price_col].shift(1) * 100

        return pct_change

    except Exception as e:
        print(f"[ERROR] 计算涨跌幅失败: {e}")
        import traceback
        traceback.print_exc()
        return pd.Series(np.nan, index=df.index)


def calculate_index_crowding(df, market_reference_df, lookback_days=750, smooth_days=5):
    """
    计算指数拥挤度指标

    算法逻辑：
    1. 指数占比 = 指数成交额(amount) / 市场总成交额(399317的amount)
    2. 指数占比5日平滑 = 指数占比的5日移动平均
    3. 拥挤度 = 指数占比5日平滑在过去750天历史中的分位数

    参数:
        df: DataFrame, 指数数据，必须包含'date'和'amount'列
        market_reference_df: DataFrame, 市场参考数据(399317国证A指)，必须包含'date'和'amount'列
        lookback_days: int, 回看天数，默认750个交易日（约3年）
        smooth_days: int, 平滑天数，默认5日

    返回:
        Series: 拥挤度值（0-1之间）或NaN（历史数据不足时）
    """
    try:
        result_df = df.copy()

        # 确保日期列是日期类型
        if 'date' not in result_df.columns or 'amount' not in result_df.columns:
            print("[ERROR] 指数数据缺少必要的列: date 或 amount")
            return pd.Series(np.nan, index=df.index)

        if 'date' not in market_reference_df.columns or 'amount' not in market_reference_df.columns:
            print("[ERROR] 市场参考数据缺少必要的列: date 或 amount")
            return pd.Series(np.nan, index=df.index)

        result_df['date'] = pd.to_datetime(result_df['date'])
        market_ref = market_reference_df.copy()
        market_ref['date'] = pd.to_datetime(market_ref['date'])

        # 合并市场参考数据，按日期匹配
        result_df = result_df.merge(
            market_ref[['date', 'amount']].rename(columns={'amount': 'market_amount'}),
            on='date',
            how='left'
        )

        # 计算指数占比
        result_df['index_ratio'] = result_df['amount'] / result_df['market_amount']

        # 计算指数占比的5日移动平均
        result_df['index_ratio_smooth'] = result_df['index_ratio'].rolling(
            window=smooth_days,
            min_periods=1
        ).mean()

        # 计算拥挤度（分位数）
        crowding_values = []

        for i in range(len(result_df)):
            current_smooth_ratio = result_df['index_ratio_smooth'].iloc[i]

            # 如果当前平滑占比为NaN，拥挤度也设为NaN
            if pd.isna(current_smooth_ratio):
                crowding_values.append(np.nan)
                continue

            # 获取历史数据（严格早于当前日期的数据）
            if i < 1:
                # 第一条数据，没有历史数据
                crowding_values.append(np.nan)
                continue

            # 取前lookback_days条历史数据
            start_idx = max(0, i - lookback_days)
            historical_smooth_ratios = result_df['index_ratio_smooth'].iloc[start_idx:i]

            # 过滤掉NaN值
            historical_smooth_ratios = historical_smooth_ratios.dropna()

            # 历史数据不足时，返回NaN
            if len(historical_smooth_ratios) < 2:
                crowding_values.append(np.nan)
                continue

            # 计算当前平滑占比在历史平滑占比序列中的分位数
            percentile = (historical_smooth_ratios < current_smooth_ratio).mean()

            crowding_values.append(round(percentile, 4))

        # 返回拥挤度Series
        return pd.Series(crowding_values, index=df.index, name='CROWDING')

    except Exception as e:
        print(f"[ERROR] 计算指数拥挤度失败: {e}")
        import traceback
        traceback.print_exc()
        return pd.Series(np.nan, index=df.index)


if __name__ == "__main__":
    # 示例用法
    from technical_indicators import TechnicalIndicatorCalculator
    
    # 创建计算器实例
    calculator = TechnicalIndicatorCalculator()
    
    # 注册自定义指标
    register_custom_indicators(calculator)
    
    # 加载指数数据
    df = calculator.load_index_data(index_code="399001", index_name="深证成指")
    
    if not df.empty:
        # 计算指标
        result_df = calculator.calculate_indicators(df)
        
        # 保存结果
        calculator.save_results(result_df, index_code="399001", index_name="深证成指_custom")
        
        # 绘制图表
        # ADX图表
        calculator.plot_indicator(result_df, "ADX")
        
        # STDBIAS图表
        calculator.plot_indicator(result_df, "STDBIAS")
        
        # MA对比图表
        calculator.plot_indicator(result_df, "MA20")
        
        # 趋势指标图表
        calculator.plot_indicator(result_df, "TREND")
        calculator.plot_indicator(result_df, "STATE")
        
        # ADX均线距离图表
        calculator.plot_indicator(result_df, "MAADXSTATE")
        
        # 流动性中枢指标图表
        calculator.plot_indicator(result_df, "LIQUIDITY_SCORE")
        
        print("自定义指标计算完成！") 
