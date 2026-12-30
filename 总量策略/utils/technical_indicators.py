import pandas as pd
import numpy as np
import warnings
from numba import jit
import sys # Add sys import

# Try to import Numba, handle error if not found
try:
    from numba import jit
except ImportError:
    print("Numba not found. Performance may be suboptimal. Consider installing with: pip install numba", file=sys.stderr)
    # Define a dummy jit decorator if numba is not available
    def jit(func=None, *args, **kwargs):
        if func is None:
            return lambda f: f
        return func

# REMOVE Numba functions as they are no longer used
# @jit(nopython=True)
# def sma_numba(data_np, N, M): ... 
# @jit(nopython=True)
# def calculate_adx_numba(high, low, close, period=14): ...


# 向量化优化工具函数
class VectorizedUtils:
    """向量化计算工具类 - 提供高性能的数值计算函数"""
    
    @staticmethod
    @jit(nopython=True)
    def fast_rolling_sum(arr, window):
        """
        快速滚动求和 - 使用Numba加速
        比pandas.rolling().sum()快约3-5倍
        """
        n = len(arr)
        result = np.full(n, np.nan)
        
        # 第一个窗口
        if n >= window:
            result[window-1] = np.sum(arr[:window])
            
            # 滚动计算后续值
            for i in range(window, n):
                result[i] = result[i-1] - arr[i-window] + arr[i]
                
        return result
    
    @staticmethod
    @jit(nopython=True)
    def fast_rolling_max(arr, window):
        """
        快速滚动最大值 - 使用Numba加速
        对于固定窗口大小，比pandas快约2-3倍
        """
        n = len(arr)
        result = np.full(n, np.nan)
        
        for i in range(window-1, n):
            start_idx = i - window + 1
            result[i] = np.max(arr[start_idx:i+1])
            
        return result
    
    @staticmethod
    def vectorized_condition_count(condition_series, reset_on_false=True):
        """
        向量化条件计数 - 替代低效的循环计数
        用于替代barslastcount等函数
        """
        values = condition_series.values.astype(bool)
        
        if reset_on_false:
            # 遇到False时重置计数
            result = np.zeros_like(values, dtype=int)
            count = 0
            for i in range(len(values)):
                if values[i]:
                    count += 1
                    result[i] = count
                else:
                    count = 0
                    result[i] = 0
        else:
            # 累计计数，不重置
            result = np.cumsum(values)
            
        return pd.Series(result, index=condition_series.index)

class TechnicalIndicators:
    @staticmethod
    def sma(df, N, M): # df is Series or array
        """
        计算平滑移动平均 (Using Wilder's Smoothing via pandas.ewm)
        参数:
            df: Series或array, 需要计算的数据
            N: int, 周期
            M: int, 权重 (在此实现中未使用，遵循Wilder's Smoothing)
        """
        # Ensure input is treated as a Series
        try:
            series = pd.Series(df).astype(float)
        except Exception as e:
            print(f"Error converting input to Series in sma: {e}")
            if hasattr(df, 'index'):
                return pd.Series(np.nan, index=df.index)
            else:
                return pd.Series(dtype=float)

        # Wilder's Smoothing is equivalent to an EMA with alpha = 1/n
        # adjust=False uses the recursive formula closer to Wilder's original method
        # min_periods=N ensures we have enough data before starting calculation
        # Note: M parameter is ignored in this standard implementation
        return series.ewm(alpha=1/N, adjust=False, min_periods=N).mean()

    @staticmethod
    def ma(df, N):
        """
        计算简单移动平均
        参数:
            df: Series或array, 需要计算的数据
            N: int, 周期
        """
        if isinstance(df, pd.Series):
            return df.rolling(N, min_periods=1).mean()
        else:
            return pd.Series(df).rolling(N, min_periods=1).mean()
    
    @staticmethod
    def barslastcount(condition_series):
        """
        计算连续满足条件的周期数 (类似通达信的BARSLASTCOUNT函数)
        使用向量化算法，大幅提升性能
        参数:
            condition_series: pandas.Series, 布尔值序列或0/1序列
        返回:
            pandas.Series: 每个位置连续满足条件的天数
        """
        try:
            # 确保输入是pandas Series
            if not isinstance(condition_series, pd.Series):
                condition_series = pd.Series(condition_series)
            
            # 转换为布尔值
            condition_bool = condition_series.astype(bool)
            
            # 优先使用向量化版本
            try:
                return TechnicalIndicators._barslastcount_vectorized(condition_bool)
            except Exception as vec_error:
                print(f"向量化版本失败，回退到循环版本: {vec_error}")
                return TechnicalIndicators._barslastcount_loop(condition_bool)
                    
        except Exception as e:
            print(f"BARSLASTCOUNT计算失败: {e}")
            return pd.Series(0, index=condition_series.index, dtype=int)
    
    @staticmethod
    def _barslastcount_vectorized(condition_bool):
        """
        向量化版本的barslastcount计算 - 性能优化版本
        """
        # 转换为NumPy数组进行向量化操作
        values = condition_bool.values.astype(bool)
        n = len(values)
        
        if n == 0:
            return pd.Series([], dtype=int, index=condition_bool.index)
        
        # 使用向量化算法
        result = np.zeros(n, dtype=int)
        
        # 找到所有从False到True的边界点
        # 这些是连续序列的开始点
        boundaries = np.where(np.diff(np.concatenate(([False], values))))[0]
        
        for i in range(len(boundaries)):
            start = boundaries[i]
            # 找到这个连续序列的结束点
            if i + 1 < len(boundaries):
                end = boundaries[i + 1]
            else:
                end = n
            
            # 如果这是一个True序列（不是False序列）
            if values[start]:
                # 填充连续计数：1, 2, 3, ...
                seq_length = end - start
                result[start:end] = np.arange(1, seq_length + 1)
        
        return pd.Series(result, index=condition_bool.index, dtype=int)
    
    @staticmethod  
    def _barslastcount_loop(condition_bool):
        """
        循环版本的barslastcount计算 - 备用版本
        """
        # 初始化结果序列
        result = pd.Series(0, index=condition_bool.index, dtype=int)
        
        # 计算连续满足条件的天数
        count = 0
        for i in range(len(condition_bool)):
            if condition_bool.iloc[i]:
                count += 1
                result.iloc[i] = count
            else:
                count = 0
                result.iloc[i] = 0
                
        return result

    @staticmethod
    def calculate_pct_change(data):
        """
        计算涨跌幅
        参数:
            data: DataFrame, 包含'收盘'价格的数据
        返回:
            DataFrame: 添加了'涨跌幅'列的数据
        """
        result = data.copy()
        
        try:
            if '收盘' not in result.columns:
                print("Warning: '收盘' column not found for pct_change calculation")
                result['涨跌幅'] = np.nan
                return result
            
            # 计算涨跌幅 = (今日收盘 - 昨日收盘) / 昨日收盘 * 100
            close_filled = result['收盘'].ffill()
            result['涨跌幅'] = close_filled.pct_change(fill_method=None) * 100
            
            # 首日涨跌幅设为0（而不是NaN）
            result['涨跌幅'] = result['涨跌幅'].fillna(0)
            
        except Exception as e:
            print(f"Error calculating 涨跌幅: {e}")
            result['涨跌幅'] = np.nan
        
        return result

    @staticmethod
    def calculate_ma(data, periods=[5, 20, 30, 60, 200]):
        """
        计算移动平均线
        参数:
            data: DataFrame, 包含'收盘'价格的数据
            periods: list, MA的周期列表，默认为[5, 20, 30, 60, 200]
        """
        result = data.copy()
        close_col = result['收盘']
        for period in periods:
            result[f'MA{period}'] = TechnicalIndicators.ma(close_col, period)
        return result

    @staticmethod
    def calculate_ma20_upward(data):
        """
        计算MA20向上指标
        判断MA20是否相比前一天向上
        参数:
            data: DataFrame, 包含'收盘'价格的数据
        返回:
            DataFrame: 添加了'MA20向上'列，1表示向上，0表示向下或持平
        """
        result = data.copy()
        
        try:
            # 确保有MA20指标
            if 'MA20' not in result.columns:
                result['MA20'] = TechnicalIndicators.ma(result['收盘'], 20)
            
            # 计算MA20向上: 当前MA20 > 前一天MA20
            result['MA20向上'] = (result['MA20'] > result['MA20'].shift(1)).astype(int)
            
        except Exception as e:
            print(f"Error calculating MA20向上: {e}")
            result['MA20向上'] = 0
        
        return result

    @staticmethod
    def calculate_adx(data, n=14, m=1): # Keep m for signature consistency if needed
        """
        计算ADX指标 (使用标准的 Wilder's Smoothing)
        参数:
            data: DataFrame, 包含'最高','最低','收盘'价格的数据
            n: int, 计算周期，默认14
            m: int, 平滑系数 (未使用, 仅为保持签名一致性)
        返回:
            DataFrame: 包含 ADX, DMP, DMN, ATR 列的 DataFrame
        """
        result = data.copy()
        high_col = '最高'
        low_col = '最低'
        close_col = '收盘'

        required_cols = [high_col, low_col, close_col]
        if not all(col in result.columns for col in required_cols):
            print(f"Warning: Missing required columns for ADX calculation: {required_cols}")
            result['ADX'] = np.nan
            result['DMP'] = np.nan # Positive Directional Indicator (+DI), renamed later
            result['DMN'] = np.nan # Negative Directional Indicator (-DI), renamed later
            result['ATR'] = np.nan
            return result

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

        # --- 使用 Wilder's Smoothing (via sma method) 计算 ATR, +DI, -DI ---
        # Note: Using TechnicalIndicators.sma which now uses ewm
        atr = TechnicalIndicators.sma(result['TRM'], n, M=1) # M=1 implies alpha=1/n
        smoothed_dmp = TechnicalIndicators.sma(result['DMPt'], n, M=1)
        smoothed_dmm = TechnicalIndicators.sma(result['DMMt'], n, M=1)

        # 计算 PDI (+DI) 和 MDI (-DI)
        pdi = pd.Series(np.nan, index=result.index) # Initialize PDI
        mdi = pd.Series(np.nan, index=result.index) # Initialize MDI

        valid_atr_mask = atr.notna() & (atr != 0)
        pdi.loc[valid_atr_mask] = np.where(smoothed_dmp.loc[valid_atr_mask].notna(), 
                                           (smoothed_dmp.loc[valid_atr_mask] / atr.loc[valid_atr_mask]) * 100, 0)
        mdi.loc[valid_atr_mask] = np.where(smoothed_dmm.loc[valid_atr_mask].notna(), 
                                           (smoothed_dmm.loc[valid_atr_mask] / atr.loc[valid_atr_mask]) * 100, 0)

        # 计算 DX (Directional Movement Index)
        dx = pd.Series(np.nan, index=result.index) # Initialize DX
        sum_di = pdi + mdi
        valid_sum_di_mask = sum_di.notna() & (sum_di != 0)
        dx.loc[valid_sum_di_mask] = (abs(pdi.loc[valid_sum_di_mask] - mdi.loc[valid_sum_di_mask]) / sum_di.loc[valid_sum_di_mask]) * 100
        dx = dx.fillna(0) # Fill remaining NaNs in DX with 0 before smoothing ADX

        # --- 使用 Wilder's Smoothing (via sma method) 计算 ADX ---
        adx_series = TechnicalIndicators.sma(dx, n, M=1)

        # Add final columns to result DataFrame
        result['ADX'] = adx_series
        result['DMP'] = pdi # Keep as PDI (+DI) for now, rename if needed later
        result['DMN'] = mdi # Keep as MDI (-DI) for now, rename if needed later
        result['ATR'] = atr # Add ATR

        # Remove intermediate columns
        columns_to_drop = ['h_l', 'h_c', 'l_c', 'TRM', 'HD', 'LD', 'DMPt', 'DMMt']
        cols_exist_to_drop = [col for col in columns_to_drop if col in result.columns]
        if cols_exist_to_drop:
            result.drop(columns=cols_exist_to_drop, axis=1, inplace=True)
            
        # Ensure PDI and MDI columns are not dropped if they were intermediate
        # They are now DMP and DMN directly. BASICTREND needs DMP/DMN.

        return result

    @staticmethod
    def calculate_stdbias(data):
        """
        计算STDBIAS指标
        计算方法：
        1. A = (close - MA(close, 6))/MA(close, 6)
        2. B = 250日标准差(A)
        3. STDBIAS = A/B
        参数:
            data: DataFrame, 包含'收盘'价格的数据
        """
        result = data.copy()
        
        try:
            # Ensure MA6 exists
            if 'MA6' not in result.columns:
                 # Calculate MA6 if missing
                 result['MA6'] = TechnicalIndicators.ma(result['收盘'], 6)

            ma6 = result['MA6']

            # Avoid division by zero or operations on NaN MA6
            # Calculate deviation only where ma6 is valid and non-zero
            dev = pd.Series(np.nan, index=result.index) # Initialize with NaN
            valid_ma6_mask = ma6.notna() & (ma6 != 0)
            dev.loc[valid_ma6_mask] = (result.loc[valid_ma6_mask, '收盘'] - ma6[valid_ma6_mask]) / ma6[valid_ma6_mask]


            # 计算A的250日标准差B
            # Use min_periods to get results earlier, though 250 is standard
            std_250 = dev.rolling(window=250, min_periods=50).std() # Adjust min_periods if needed

            # 计算STDBIAS, avoid division by zero in std_250
            result['STDBIAS'] = np.nan # Initialize with NaN
            valid_std_mask = std_250.notna() & (std_250 != 0)
            result.loc[valid_std_mask, 'STDBIAS'] = dev.loc[valid_std_mask] / std_250.loc[valid_std_mask]


        except Exception as e:
            print(f"计算STDBIAS失败: {e}")
            if 'STDBIAS' not in result.columns:
                 result['STDBIAS'] = np.nan # Ensure column exists

        return result
    
    @staticmethod
    def calculate_basictrend(data):
        """
        计算BASICTREND指标 (Updated to use DMP/DMN)
        条件：
        1. DMP > DMN
        2. ADX > DMN
        3. 收盘价 > MA30
        4. MA60向上
        5. 收盘价 > MA200
        满足所有条件时BASICTREND=1，否则为0
        参数:
            data: DataFrame, 包含'收盘'等数据
        """
        result = data.copy()
        
        try:
            # 确保有必要的指标 (Now checks for DMP, DMN)
            required_adx_cols = ['DMP', 'DMN', 'ADX']
            if not all(col in result.columns for col in required_adx_cols):
                # Calculate ADX which now returns DMP and DMN (renamed from DI+/DI-)
                result = TechnicalIndicators.calculate_adx(result)

            # Check again if columns exist after calculation attempt
            if not all(col in result.columns for col in required_adx_cols):
                 print(f"Warning: Could not calculate required {required_adx_cols} columns for BASICTREND.")
                 result['BASICTREND'] = 0 # Default to 0 if prereqs missing
                 return result

            # 计算需要的均线
            required_ma = ['MA30', 'MA60', 'MA200']
            missing_ma = [ma for ma in required_ma if ma not in result.columns]
            if missing_ma:
                 # Extract periods from names like 'MA30' -> 30
                 periods_to_calc = [int(ma[2:]) for ma in missing_ma]
                 # Only calculate missing MAs
                 result = TechnicalIndicators.calculate_ma(result, periods=periods_to_calc)


            # Check again if MAs exist
            if not all(ma in result.columns for ma in required_ma):
                 print(f"Warning: Could not calculate required {required_ma} columns for BASICTREND.")
                 result['BASICTREND'] = 0 # Default to 0 if prereqs missing
                 return result

            # 计算MA60的斜率（用简单的差分来表示）
            ma60_slope = result['MA60'].diff()

            # 计算BASICTREND using DMP and DMN
            # Ensure columns are numeric and handle potential NaNs from calculations
            # Use .get() for safety in case columns somehow still missing despite checks
            cond1 = result.get('DMP', pd.Series(np.nan)) > result.get('DMN', pd.Series(np.nan))
            cond2 = result.get('ADX', pd.Series(np.nan)) > result.get('DMN', pd.Series(np.nan))
            cond3 = result.get('收盘', pd.Series(np.nan)) > result.get('MA30', pd.Series(np.nan))
            cond4 = ma60_slope > 0
            cond5 = result.get('收盘', pd.Series(np.nan)) > result.get('MA200', pd.Series(np.nan))


            # Combine conditions, filling NaNs with False before converting to int
            all_conditions = (cond1 & cond2 & cond3 & cond4 & cond5).fillna(False)
            result['BASICTREND'] = all_conditions.astype(int)

        except Exception as e:
            print(f"计算BASICTREND失败: {e}")
            # Add BASICTREND column with 0 if calculation fails
            if 'BASICTREND' not in result.columns:
                 result['BASICTREND'] = 0 # Ensure column exists

        return result

    @staticmethod
    def calculate_basictrend_short(data):
        """
        计算BASICTREND_SHORT指标 (不含MA200约束)
        条件：
        1. DMP > DMN
        2. ADX > DMN
        3. 收盘价 > MA30
        4. MA60向上
        满足所有条件时BASICTREND_SHORT=1，否则为0
        参数:
            data: DataFrame, 包含'收盘'等数据
        """
        result = data.copy()

        try:
            # 确保有必要的指标
            required_adx_cols = ['DMP', 'DMN', 'ADX']
            if not all(col in result.columns for col in required_adx_cols):
                result = TechnicalIndicators.calculate_adx(result)

            if not all(col in result.columns for col in required_adx_cols):
                print(f"Warning: Could not calculate required {required_adx_cols} columns for BASICTREND_SHORT.")
                result['BASICTREND_SHORT'] = 0
                return result

            # 计算需要的均线 (不需要MA200)
            required_ma = ['MA30', 'MA60']
            missing_ma = [ma for ma in required_ma if ma not in result.columns]
            if missing_ma:
                periods_to_calc = [int(ma[2:]) for ma in missing_ma]
                result = TechnicalIndicators.calculate_ma(result, periods=periods_to_calc)

            if not all(ma in result.columns for ma in required_ma):
                print(f"Warning: Could not calculate required {required_ma} columns for BASICTREND_SHORT.")
                result['BASICTREND_SHORT'] = 0
                return result

            # 计算MA60的斜率
            ma60_slope = result['MA60'].diff()

            # 计算BASICTREND_SHORT (只有4个条件，不含MA200)
            cond1 = result.get('DMP', pd.Series(np.nan)) > result.get('DMN', pd.Series(np.nan))
            cond2 = result.get('ADX', pd.Series(np.nan)) > result.get('DMN', pd.Series(np.nan))
            cond3 = result.get('收盘', pd.Series(np.nan)) > result.get('MA30', pd.Series(np.nan))
            cond4 = ma60_slope > 0

            all_conditions = (cond1 & cond2 & cond3 & cond4).fillna(False)
            result['BASICTREND_SHORT'] = all_conditions.astype(int)

        except Exception as e:
            print(f"计算BASICTREND_SHORT失败: {e}")
            if 'BASICTREND_SHORT' not in result.columns:
                result['BASICTREND_SHORT'] = 0

        return result

    @staticmethod
    def calculate_adx_change(data):
        """
        计算ADX变化指标
        如果ADX相比昨天持平或者高了，则为1；如果降低了，则为0
        """
        result = data.copy()
        
        try:
            # 确保有ADX指标
            if 'ADX' not in result.columns:
                result = TechnicalIndicators.calculate_adx(result)

            # Check again
            if 'ADX' not in result.columns:
                print("Warning: ADX column not available for ADX_CHANGE calculation.")
                result['ADX_CHANGE'] = 0 # Default to 0
                return result

            # 计算ADX的变化, handle potential NaNs in comparison
            adx_series = result['ADX']
            adx_shifted = adx_series.shift(1)
            # Condition is true if ADX >= ADX_prev OR ADX_prev is NaN (start of series)
            condition = (adx_series >= adx_shifted) | (adx_shifted.isna())
            result['ADX_CHANGE'] = condition.fillna(False).astype(int) # Fill NaNs in ADX itself as False


        except Exception as e:
            print(f"计算ADX变化指标失败: {e}")
            if 'ADX_CHANGE' not in result.columns:
                 result['ADX_CHANGE'] = 0 # Ensure column exists

        return result

    @staticmethod
    def calculate_trend_conclusion(data):
        """
        基于 BASICTREND、ADX、ADX_CHANGE 计算趋势结论，并记录当前结论起始日期
        输出:
            TREND_CONCLUSION: 文本结论
            TREND_CONCLUSION_DATE: 该结论起始日期
        """
        result = data.copy()
        if result.empty:
            return result

        try:
            bt = result.get('BASICTREND', pd.Series(np.nan, index=result.index))
            adx = result.get('ADX', pd.Series(np.nan, index=result.index))
            adx_change = result.get('ADX_CHANGE', pd.Series(np.nan, index=result.index))

            conclusions = []
            change_dates = []

            def derive_conclusion(bt_val, adx_val, adx_chg):
                if pd.isna(bt_val):
                    return "--"
                try:
                    bt_num = float(bt_val)
                except Exception:
                    return "--"
                if bt_num <= 0:
                    return "无上行趋势"

                # ADX 缺失
                if pd.isna(adx_val):
                    return "趋势状态=1"
                try:
                    adx_num = float(adx_val)
                except Exception:
                    return "趋势状态=1"

                try:
                    adx_chg_num = float(adx_chg) if not pd.isna(adx_chg) else np.nan
                except Exception:
                    adx_chg_num = np.nan

                if adx_num <= 25:
                    return "弱趋势"
                if adx_num >= 40:
                    if adx_chg_num == 1:
                        return "强趋势演绎中"
                    if adx_chg_num == 0:
                        return "强趋势震荡"
                    return "强趋势"
                # 25 < ADX < 40
                if adx_chg_num == 1:
                    return "趋势演绎中"
                if adx_chg_num == 0:
                    return "趋势震荡"
                return "趋势"

            last_state = None
            last_change_date = None

            for i in range(len(result)):
                state = derive_conclusion(bt.iloc[i], adx.iloc[i], adx_change.iloc[i])
                if state != last_state:
                    idx_val = result.index[i]
                    # 统一为时间戳/日期字符串，失败则保留原值
                    try:
                        last_change_date = pd.to_datetime(idx_val)
                    except Exception:
                        last_change_date = idx_val
                    last_state = state

                conclusions.append(state)
                change_dates.append(last_change_date)

            result['TREND_CONCLUSION'] = conclusions
            result['TREND_CONCLUSION_DATE'] = change_dates
        except Exception as e:
            print(f"计算趋势结论失败: {e}")
            if 'TREND_CONCLUSION' not in result.columns:
                result['TREND_CONCLUSION'] = np.nan
            if 'TREND_CONCLUSION_DATE' not in result.columns:
                result['TREND_CONCLUSION_DATE'] = np.nan

        return result
    
    @staticmethod
    def calculate_momentum_stop_loss(data):
        """
        计算动量止损线指标
        通达信公式:
        A1:=MAX(MAX((HIGH-LOW),ABS(REF(CLOSE,1)-HIGH)),ABS(REF(CLOSE,1)-LOW));
        A2:=MA(A1,14);
        A3:=MA(A1,7);
        A4:=1/3*A2+2/3*A3;
        A:CLOSE+A4*1.1;
        B:CLOSE-A4*1.1;
        
        参数:
            data: DataFrame, 包含'最高','最低','收盘'价格的数据
        返回:
            添加了'MOMENTUM_UPPER'和'MOMENTUM_STOP'列的DataFrame
        """
        result = data.copy()
        
        try:
            high = result['最高']
            low = result['最低']
            close = result['收盘']
            prev_close = close.shift(1)

            # 计算A1, handle NaNs from shift(1)
            hl_diff = high - low
            prev_close_high_diff = abs(prev_close - high)
            prev_close_low_diff = abs(prev_close - low)

            # Use np.fmax which ignores NaNs in comparisons if possible, or pandas max
            temp_max = pd.concat([hl_diff, prev_close_high_diff], axis=1).max(axis=1)
            a1 = pd.concat([temp_max, prev_close_low_diff], axis=1).max(axis=1)

            # 计算A2和A3 (恢复使用每日 a1)
            a2 = TechnicalIndicators.ma(a1, 14)
            a3 = TechnicalIndicators.ma(a1, 7)

            # 计算A4, ensure A2 and A3 are not NaN
            # Initialize A4 with NaN
            a4 = pd.Series(np.nan, index=result.index)
            valid_a2_a3 = a2.notna() & a3.notna()
            a4.loc[valid_a2_a3] = (1/3) * a2[valid_a2_a3] + (2/3) * a3[valid_a2_a3]

            # 计算原始的每日上轨和止损线
            factor = 1.1
            daily_momentum_upper = close + a4 * factor
            daily_momentum_stop = close - a4 * factor

            # --- 新增: 计算每日止损线的10日滚动最大值 ---
            final_momentum_stop = daily_momentum_stop.rolling(window=10, min_periods=1).max()
            # --- 结束新增 ---

            # 最终输出: 上轨用每日计算值，止损线用10日最大值
            result['MOMENTUM_UPPER'] = daily_momentum_upper
            result['MOMENTUM_STOP'] = final_momentum_stop

            # 中间列 A1, A2, A3, A4 不再添加到 result 中

        except Exception as e:
            print(f"计算动量止损线指标失败: {e}")
            # Ensure columns exist even on error
            if 'MOMENTUM_UPPER' not in result.columns: result['MOMENTUM_UPPER'] = np.nan
            if 'MOMENTUM_STOP' not in result.columns: result['MOMENTUM_STOP'] = np.nan


        return result
    
    @staticmethod
    def calculate_breakthrough_signal(data):
        """
        计算突破信号指标
        通达信公式: IF(HIGH>=REF(HHV(HIGH,40),1),1,0)  # 修改为40日突破
        
        解释:
        判断当天最高价是否大于等于过去40天（不含当天）的最高价。
        
        参数:
            data: DataFrame, 包含'最高'价格的数据
        返回:
            添加了'BREAKTHROUGH_SIGNAL'列的DataFrame
        """
        result = data.copy()
        
        try:
            # 计算过去40天的最高价 (不含当天)
            # 修改：将20改为40
            hhv_40_prev = result['最高'].rolling(window=40, min_periods=1).max().shift(1)

            # 比较当天最高价和过去的最高价
            condition = result['最高'] >= hhv_40_prev
            result['BREAKTHROUGH_SIGNAL'] = condition.fillna(False).astype(int) # Fill NaNs from shift as False

        except Exception as e:
            print(f"计算突破信号指标失败: {e}")
            if 'BREAKTHROUGH_SIGNAL' not in result.columns:
                 result['BREAKTHROUGH_SIGNAL'] = 0 # Default to 0

        return result
    
    @staticmethod
    def calculate_breakthrough_momentum_stop(data):
        """
        计算突破动量止损指标
        通达信公式: IF(BREAKTHROUGH_SIGNAL=1, MOMENTUM_STOP, 0) ? - Not exactly, check logic
        More likely: If breakthrough happens, use momentum stop, otherwise carry forward previous value?

        Let's assume: Signal is 1 if breakthrough happens AND price is above momentum stop.
                     Or simply use momentum stop value when breakthrough occurs.
        Let's implement the simpler version: Value is MOMENTUM_STOP value only on days where BREAKTHROUGH_SIGNAL is 1.
        """
        result = data.copy()
        try:
            # Ensure dependent columns exist
            if 'BREAKTHROUGH_SIGNAL' not in result.columns:
                result = TechnicalIndicators.calculate_breakthrough_signal(result)
            if 'MOMENTUM_STOP' not in result.columns:
                result = TechnicalIndicators.calculate_momentum_stop_loss(result)

            # Check again
            if 'BREAKTHROUGH_SIGNAL' not in result.columns or 'MOMENTUM_STOP' not in result.columns:
                 print("Warning: Missing prerequisites for BREAKTHROUGH_MOMENTUM_STOP")
                 result['BREAKTHROUGH_MOMENTUM_STOP'] = np.nan
                 return result

            # 仅当信号为1时设置值，否则暂时设为 NaN
            intermediate_stop = np.where(
                result['BREAKTHROUGH_SIGNAL'] == 1,
                result['MOMENTUM_STOP'],
                np.nan # Use NaN when no breakthrough initially
            )

            # 使用 forward fill 填充 NaN 值，继承上一个有效值
            result['BREAKTHROUGH_MOMENTUM_STOP'] = pd.Series(intermediate_stop, index=result.index).ffill()

        except Exception as e:
            print(f"计算突破动量止损指标失败: {e}")
            if 'BREAKTHROUGH_MOMENTUM_STOP' not in result.columns:
                 result['BREAKTHROUGH_MOMENTUM_STOP'] = np.nan # Ensure column exists

        return result
    
    @staticmethod
    def calculate_breakthrough_momentum_stop_test1(data):
        """
        计算突破动量止损指标 - 测试版本1
        主要改动: 将动量止损系数从1.1调整为1.3
        
        实现逻辑:
        1. 计算真实波幅和ATR加权平均
        2. 使用1.3系数计算动量止损线
        3. 结合40日突破信号
        4. 使用前向填充保持止损值
        
        参数:
            data: DataFrame, 包含'最高','最低','收盘'价格的数据
        返回:
            添加了'BREAKTHROUGH_MOMENTUM_STOP_TEST1'列的DataFrame
        """
        result = data.copy()
        
        try:
            # 第一步: 确保突破信号存在
            if 'BREAKTHROUGH_SIGNAL' not in result.columns:
                result = TechnicalIndicators.calculate_breakthrough_signal(result)
            
            # 第二步: 计算专用的动量止损线 (使用1.3系数)
            high = result['最高']
            low = result['最低']
            close = result['收盘']
            prev_close = close.shift(1)

            # 计算真实波幅 A1
            hl_diff = high - low
            prev_close_high_diff = abs(prev_close - high)
            prev_close_low_diff = abs(prev_close - low)

            temp_max = pd.concat([hl_diff, prev_close_high_diff], axis=1).max(axis=1)
            a1 = pd.concat([temp_max, prev_close_low_diff], axis=1).max(axis=1)

            # 计算ATR的加权平均
            a2 = TechnicalIndicators.ma(a1, 14)  # 14日移动平均
            a3 = TechnicalIndicators.ma(a1, 7)   # 7日移动平均
            
            # 计算加权系数 A4
            a4 = pd.Series(np.nan, index=result.index)
            valid_a2_a3 = a2.notna() & a3.notna()
            a4.loc[valid_a2_a3] = (1/3) * a2[valid_a2_a3] + (2/3) * a3[valid_a2_a3]

            # 使用1.3系数计算止损线
            factor = 1.3  # 关键改动: 从1.1改为1.3
            daily_momentum_stop_test1 = close - a4 * factor

            # 计算10日滚动最大值
            final_momentum_stop_test1 = daily_momentum_stop_test1.rolling(window=10, min_periods=1).max()

            # 第三步: 结合突破信号计算最终指标
            if 'BREAKTHROUGH_SIGNAL' not in result.columns:
                print("Warning: Missing BREAKTHROUGH_SIGNAL for TEST1")
                result['BREAKTHROUGH_MOMENTUM_STOP_TEST1'] = np.nan
                return result

            # 仅当突破信号为1时设置值，否则设为 NaN
            intermediate_stop = np.where(
                result['BREAKTHROUGH_SIGNAL'] == 1,
                final_momentum_stop_test1,
                np.nan
            )

            # 使用前向填充保持止损值
            result['BREAKTHROUGH_MOMENTUM_STOP_TEST1'] = pd.Series(intermediate_stop, index=result.index).ffill()

        except Exception as e:
            print(f"计算突破动量止损指标TEST1失败: {e}")
            if 'BREAKTHROUGH_MOMENTUM_STOP_TEST1' not in result.columns:
                result['BREAKTHROUGH_MOMENTUM_STOP_TEST1'] = np.nan

        return result
    
    @staticmethod
    def calculate_new_high_250(data):
        """
        计算250日新高指标
        通达信公式: IF(HIGH>=REF(HHV(HIGH,250),1),1,0)
        
        解释:
        判断当天最高价是否大于等于过去250天（不含当天）的最高价。
        
        参数:
            data: DataFrame, 包含'最高'价格的数据
        返回:
            添加了'NEW_HIGH_250'列的DataFrame
        """
        result = data.copy()
        
        try:
            # 计算过去250天的最高价 (不含当天)
            hhv_250_prev = result['最高'].rolling(window=250, min_periods=1).max().shift(1)

            # 比较当天最高价和过去的最高价
            condition = result['最高'] >= hhv_250_prev
            result['NEW_HIGH_250'] = condition.fillna(False).astype(int) # Fill NaNs from shift as False

        except Exception as e:
            print(f"计算250日新高指标失败: {e}")
            if 'NEW_HIGH_250' not in result.columns:
                 result['NEW_HIGH_250'] = 0 # Default to 0

        return result
    
    @staticmethod
    def calculate_daily_return(data):
        """
        计算单日涨幅（收益率）
        
        参数:
            data: DataFrame, 包含'收盘'价格的数据
        返回:
            添加了'DAILY_RETURN'列的DataFrame，值为单日涨幅（百分比）
        """
        result = data.copy()
        
        try:
            # 计算单日涨幅 (今日收盘价 / 昨日收盘价 - 1) * 100
            close_filled = result['收盘'].ffill()
            result['DAILY_RETURN'] = close_filled.pct_change(fill_method=None) * 100
            
            # 第一天没有昨日收盘价，设为0
            result['DAILY_RETURN'] = result['DAILY_RETURN'].fillna(0)
            
        except Exception as e:
            print(f"计算单日涨幅指标失败: {e}")
            result['DAILY_RETURN'] = 0
                
        return result

    @staticmethod
    def calculate_gain_10d(data):
        """
        计算过去10天累计涨幅（超高性能纯向量化版本）
        
        参数:
            data: DataFrame, 包含'收盘'价格的数据
        返回:
            添加了'GAIN_10D'列的DataFrame，值为过去10天的累计涨幅（百分比）
        """
        result = data.copy()
        
        try:
            close_prices = result['收盘'].values
            length = len(close_prices)
            
            if length == 0:
                result['GAIN_10D'] = 0.0
                return result
            
            # 纯向量化计算：创建移位后的价格数组
            # 当前收盘价
            current_prices = close_prices.copy()
            
            # 10天前的收盘价（向前移位10位，前面填充NaN）
            prices_10d_ago = np.concatenate([np.full(10, np.nan), close_prices[:-10]])
            
            # 向量化计算涨幅：(当前价格 / 10天前价格 - 1) * 100
            with np.errstate(divide='ignore', invalid='ignore'):
                gain_10d = (current_prices / prices_10d_ago - 1) * 100
            
            # 处理无效值：前10天和除零情况
            gain_10d = np.where(np.isfinite(gain_10d), gain_10d, 0.0)
            
            result['GAIN_10D'] = gain_10d
            
        except Exception as e:
            print(f"计算10天涨幅指标失败: {e}")
            if 'GAIN_10D' not in result.columns:
                result['GAIN_10D'] = 0.0  # Default to 0
        
        return result
    
    @staticmethod
    def calculate_high_250_pullback(data):
        """
        计算250日新高回撤指标
        通达信公式: IF(NEW_HIGH_250=1 AND CLOSE < OPEN, 1, 0)
        
        解释:
        当天创250日新高，但收盘价低于开盘价（收阴线）。
        
        参数:
            data: DataFrame, 包含'收盘'价格的数据
        返回:
            添加了'HIGH_250_PULLBACK'列的DataFrame
        """
        result = data.copy()
        
        try:
            # Ensure NEW_HIGH_250 exists
            if 'NEW_HIGH_250' not in result.columns:
                result = TechnicalIndicators.calculate_new_high_250(result)

            if 'NEW_HIGH_250' not in result.columns:
                 print("Warning: Missing NEW_HIGH_250 for pullback calculation.")
                 result['HIGH_250_PULLBACK'] = 0
                 return result

            # Check condition
            condition = (result['NEW_HIGH_250'] == 1) & (result['收盘'] < result['开盘'])
            result['HIGH_250_PULLBACK'] = condition.astype(int) # NaNs in condition treated as False

        except Exception as e:
            print(f"计算250日新高回撤指标失败: {e}")
            if 'HIGH_250_PULLBACK' not in result.columns:
                 result['HIGH_250_PULLBACK'] = 0 # Default to 0

        return result
    
    @staticmethod
    def calculate_new_buy_signal(data):
        """
        计算新的复合买点指标 "趋势动量回踩"
        (原 A = A1*A2*A3*A6*A7*A8*A9)
        其中:
        A1:=ADX向上 (ADX_CHANGE == 1)
        A2:=IF(动量止损距离>0 AND 动量止损距离<0.06,1,0)
        A3:=ATR/CLOSE>0.02
        A6:=ADX.ADX<40
        A7:=STDBIAS<2
        A8:=LLV(动量止损距离,2)>0
        A9:=基础趋势 (BASICTREND == 1)

        注意：此函数假设输入的 data DataFrame 包含所有必需的基础指标列。
        参数:
            data: DataFrame, 包含所有依赖指标的数据
        返回:
            添加了 '趋势动量回踩' 列的 DataFrame
        """
        result = data.copy()

        # 检查必需的指标列是否存在
        required_indicators = [
            '收盘', 'ADX', 'ADX_CHANGE', 'MOMENTUM_STOP',
            'STDBIAS', 'BASICTREND', 'ATR'
        ]
        missing_indicators = [col for col in required_indicators if col not in result.columns]
        if missing_indicators:
            print(f"警告: 计算 趋势动量回踩 缺少指标列: {missing_indicators}。返回原数据。")
            return data

        try:
            # 计算动量止损距离 (相对值)
            # 防止除以0
            momentum_distance = pd.Series(np.nan, index=result.index)
            valid_close = result['收盘'].notna() & (result['收盘'] != 0)
            valid_stop = result['MOMENTUM_STOP'].notna()
            valid_mask = valid_close & valid_stop

            momentum_distance.loc[valid_mask] = (
                result.loc[valid_mask, '收盘'] - result.loc[valid_mask, 'MOMENTUM_STOP']
            ) / result.loc[valid_mask, '收盘']

            # 条件 A2: 动量止损距离 > 0 AND < 0.06
            cond_A2 = (momentum_distance > 0) & (momentum_distance < 0.06)

            # 条件 A3: ATR / 收盘 > 0.02
            # 同样防止除以0
            atr_ratio = pd.Series(np.nan, index=result.index)
            valid_atr = result['ATR'].notna()
            valid_mask_atr = valid_close & valid_atr
            atr_ratio.loc[valid_mask_atr] = result.loc[valid_mask_atr, 'ATR'] / result.loc[valid_mask_atr, '收盘']
            cond_A3 = atr_ratio > 0.02

            # 条件 A8: LLV(动量止损距离, 2) > 0
            # 计算2日最低动量止损距离
            llv_momentum_distance_2 = momentum_distance.rolling(window=2, min_periods=1).min()
            cond_A8 = llv_momentum_distance_2 > 0

            # --- 获取其他条件 --- 
            cond_A1 = result['ADX_CHANGE'] == 1
            cond_A6 = result['ADX'] < 40
            cond_A7 = result['STDBIAS'] < 2
            cond_A9 = result['BASICTREND'] == 1

            # --- 组合所有条件 --- 
            # 使用 .fillna(False) 处理计算过程中可能产生的 NaN
            final_signal = (
                cond_A1.fillna(False) &
                cond_A2.fillna(False) &
                cond_A3.fillna(False) &
                cond_A6.fillna(False) &
                cond_A7.fillna(False) &
                cond_A8.fillna(False) &
                cond_A9.fillna(False)
            ).astype(int)

            result['趋势动量回踩'] = final_signal

        except Exception as e:
            print(f"计算 趋势动量回踩 时出错: {e}")
            result['趋势动量回踩'] = 0

        return result
    
    @staticmethod
    def calculate_ao_indicator(data):
        """
        计算AO指标
        通达信公式：
        VAS:=(HIGH+LOW)/2;
        AO:(MA(VAS,5)-MA(VAS,34))/CLOSE*100
        
        参数:
            data: DataFrame, 包含'最高','最低','收盘'价格的数据
        返回:
            添加了'AO'列的DataFrame
        """
        result = data.copy()
        
        try:
            # 计算价格中值
            result['VAS'] = (result['最高'] + result['最低']) / 2
            
            # 计算5日和34日均线
            vas_ma5 = TechnicalIndicators.ma(result['VAS'], 5)
            vas_ma34 = TechnicalIndicators.ma(result['VAS'], 34)
            
            # 计算AO指标
            ao = pd.Series(np.nan, index=result.index)
            valid_close = result['收盘'].notna() & (result['收盘'] != 0)
            ao.loc[valid_close] = (vas_ma5.loc[valid_close] - vas_ma34.loc[valid_close]) / result.loc[valid_close, '收盘'] * 100
            
            result['AO'] = ao
            
            # 删除中间计算列
            if 'VAS' in result.columns:
                result = result.drop(columns=['VAS'])
                
        except Exception as e:
            print(f"计算AO指标失败: {e}")
            if 'AO' not in result.columns:
                result['AO'] = np.nan
                
        return result
    
    @staticmethod
    def calculate_ao_upward(data):
        """
        计算AO上行指标
        判断AO是否相比前一天向上
        
        参数:
            data: DataFrame, 包含AO指标的数据
        返回:
            DataFrame: 添加了'AO上行'列，1表示向上，0表示向下或持平
        """
        result = data.copy()
        
        try:
            # 如果没有AO指标，先计算
            if 'AO' not in result.columns:
                result = TechnicalIndicators.calculate_ao_indicator(result)
            
            # 计算AO上行: 当前AO > 前一天AO
            result['AO上行'] = (result['AO'] > result['AO'].shift(1)).astype(int)
            
        except Exception as e:
            print(f"计算AO上行指标失败: {e}")
            result['AO上行'] = 0
        
        return result
    
    @staticmethod
    def calculate_pullback_250(data):
        """
        计算250天回撤
        通达信公式：
        HIGH250:=HHV(HIGH,250);
        DD:CLOSE/HIGH250-1;
        
        参数:
            data: DataFrame, 包含'最高','收盘'价格的数据
        返回:
            添加了'HIGH250'和'PULLBACK_250'列的DataFrame
        """
        result = data.copy()
        
        try:
            # 计算250天最高价
            result['HIGH250'] = result['最高'].rolling(window=250, min_periods=1).max()
            
            # 计算回撤
            pullback = pd.Series(np.nan, index=result.index)
            valid_high250 = result['HIGH250'].notna() & (result['HIGH250'] != 0)
            pullback.loc[valid_high250] = result.loc[valid_high250, '收盘'] / result.loc[valid_high250, 'HIGH250'] - 1
            
            result['PULLBACK_250'] = pullback
            
        except Exception as e:
            print(f"计算250天回撤失败: {e}")
            if 'HIGH250' not in result.columns:
                result['HIGH250'] = np.nan
            if 'PULLBACK_250' not in result.columns:
                result['PULLBACK_250'] = np.nan
                
        return result
    
    @staticmethod
    def calculate_startup_signal(data):
        """
        计算启动突破信号
        包括首次突破信号和二次突破信号
        
        参数:
            data: DataFrame, 包含所需指标的数据
        返回:
            添加了'首次突破信号', '二次突破信号', '启动突破信号'列的DataFrame
        """
        result = data.copy()
        
        # 检查必需的指标列是否存在
        required_indicators = [
            '收盘', 'ADX', 'ADX_CHANGE', 'AO', 'PULLBACK_250', 
            'BREAKTHROUGH_SIGNAL', '成交额'
        ]
        missing_indicators = [col for col in required_indicators if col not in result.columns]
        if missing_indicators:
            print(f"警告: 计算启动突破信号缺少指标列: {missing_indicators}")
            # 计算缺失的指标
            if 'AO' not in result.columns:
                result = TechnicalIndicators.calculate_ao_indicator(result)
            if 'PULLBACK_250' not in result.columns:
                result = TechnicalIndicators.calculate_pullback_250(result)
            if 'BREAKTHROUGH_SIGNAL' not in result.columns:
                result = TechnicalIndicators.calculate_breakthrough_signal(result)
            if 'ADX_CHANGE' not in result.columns:
                result = TechnicalIndicators.calculate_adx_change(result)
        
        try:
            # 计算日线突破
            daily_breakthrough = result['BREAKTHROUGH_SIGNAL']
            
            # 计算250天回撤大于-0.25的条件
            pullback_cond = result['PULLBACK_250'] > -0.25
            
            # 计算近3天成交额大于2的条件（这里可以根据实际情况调整或忽略）
            # 计算AO指标向上或ADX向上的条件
            ao_up = result['AO'] > result['AO'].shift(1)
            adx_up = result['ADX_CHANGE'] == 1
            ao_adx_cond = ao_up | adx_up
            
            # 计算首次突破信号
            # A1:=日线突破;
            # A2:=250天回撤>-0.25;
            # A3:=REF(SUM(A1*A2,5),1)=0;
            # A6:=IF(AO指标>REF(AO指标,1) OR ADX向上=1,1,0);
            # A:A1*A2*A3*A6;
            cond_a1 = daily_breakthrough == 1
            cond_a2 = pullback_cond
            
            # 计算前5天日线突破且回撤大于-0.25的次数
            breakthrough_pullback = (daily_breakthrough * pullback_cond.astype(int)).astype(int)
            sum_5days = breakthrough_pullback.rolling(window=5).sum().shift(1)
            cond_a3 = sum_5days == 0
            
            cond_a6 = ao_adx_cond
            
            first_signal = (
                cond_a1.fillna(False) &
                cond_a2.fillna(False) &
                cond_a3.fillna(False) &
                cond_a6.fillna(False)
            ).astype(int)
            
            # 计算二次突破信号
            # A1:=日线突破;
            # A2:=250天回撤>-0.25;
            # A3:=REF(SUM(A1*A2,5),1)=1;
            # A6:=IF(AO指标>REF(AO指标,1) OR ADX向上=1,1,0);
            # A:A1*A2*A3*A6;
            cond_a3_second = sum_5days == 1
            
            second_signal = (
                cond_a1.fillna(False) &
                cond_a2.fillna(False) &
                cond_a3_second.fillna(False) &
                cond_a6.fillna(False)
            ).astype(int)
            
            # 计算启动突破信号
            # A1:=首次突破信号+二次突破信号;
            # A21:=CLOSE>MA(CLOSE,200);
            # A22:=MA(CLOSE,60)>REF(MA(CLOSE,60),1);
            # A2:=IF(A21+A22=2,1,1);
            # A3:=IF(AO指标>REF(AO指标,1) OR ADX向上=1,1,0);
            # A:A1*A2*A3;
            
            # 确保有MA200和MA60
            if 'MA200' not in result.columns:
                result['MA200'] = TechnicalIndicators.ma(result['收盘'], 200)
            if 'MA60' not in result.columns:
                result['MA60'] = TechnicalIndicators.ma(result['收盘'], 60)
                
            cond_a1_startup = (first_signal + second_signal) > 0
            cond_a21 = result['收盘'] > result['MA200']
            cond_a22 = result['MA60'] > result['MA60'].shift(1)
            
            # 原代码是A2:=IF(A21+A22=2,1,1)，这里直接设为1
            cond_a2_startup = pd.Series(1, index=result.index)
            
            cond_a3_startup = ao_adx_cond
            
            startup_signal = (
                cond_a1_startup.fillna(False) &
                cond_a2_startup.fillna(False) &
                cond_a3_startup.fillna(False)
            ).astype(int)
            
            # 保存计算结果
            result['首次突破信号'] = first_signal
            result['二次突破信号'] = second_signal
            result['启动突破信号'] = startup_signal
            
        except Exception as e:
            print(f"计算启动突破信号失败: {e}")
            if '首次突破信号' not in result.columns:
                result['首次突破信号'] = 0
            if '二次突破信号' not in result.columns:
                result['二次突破信号'] = 0
            if '启动突破信号' not in result.columns:
                result['启动突破信号'] = 0
                
        return result
    
    @staticmethod
    def calculate_startup_signal_test1(data):
        """
        计算启动突破信号(测试版1-无回撤条件)
        移除首次和二次突破中的PULLBACK_250条件
        
        参数:
            data: DataFrame, 包含所需指标的数据
        返回:
            添加了'首次突破信号_测试1', '二次突破信号_测试1', '启动突破信号_测试1'列的DataFrame
        """
        result = data.copy()
        
        # 检查必需的指标列是否存在
        required_indicators = [
            '收盘', 'ADX', 'ADX_CHANGE', 'AO', 
            'BREAKTHROUGH_SIGNAL', '成交额'
        ]
        missing_indicators = [col for col in required_indicators if col not in result.columns]
        if missing_indicators:
            print(f"警告: 计算启动突破信号(测试1)缺少指标列: {missing_indicators}")
            # 计算缺失的指标
            if 'AO' not in result.columns:
                result = TechnicalIndicators.calculate_ao_indicator(result)
            if 'BREAKTHROUGH_SIGNAL' not in result.columns:
                result = TechnicalIndicators.calculate_breakthrough_signal(result)
            if 'ADX_CHANGE' not in result.columns:
                result = TechnicalIndicators.calculate_adx_change(result)
        
        try:
            # 计算日线突破
            daily_breakthrough = result['BREAKTHROUGH_SIGNAL']
            
            # 计算AO指标向上或ADX向上的条件
            ao_up = result['AO'] > result['AO'].shift(1)
            adx_up = result['ADX_CHANGE'] == 1
            ao_adx_cond = ao_up | adx_up
            
            # 计算首次突破信号(测试版1-移除回撤条件)
            # A1:=日线突破;
            # A3:=REF(SUM(A1,5),1)=0;  # 注意：这里移除了A2条件，所以只统计A1
            # A6:=IF(AO指标>REF(AO指标,1) OR ADX向上=1,1,0);
            # A:A1*A3*A6;
            cond_a1 = daily_breakthrough == 1
            
            # 计算前5天日线突破的次数(无回撤条件)
            sum_5days = daily_breakthrough.rolling(window=5).sum().shift(1)
            cond_a3 = sum_5days == 0
            
            cond_a6 = ao_adx_cond
            
            first_signal_test1 = (
                cond_a1.fillna(False) &
                cond_a3.fillna(False) &
                cond_a6.fillna(False)
            ).astype(int)
            
            # 计算二次突破信号(测试版1-移除回撤条件)
            # A1:=日线突破;
            # A3:=REF(SUM(A1,5),1)=1;  # 注意：这里移除了A2条件，所以只统计A1
            # A6:=IF(AO指标>REF(AO指标,1) OR ADX向上=1,1,0);
            # A:A1*A3*A6;
            cond_a3_second = sum_5days == 1
            
            second_signal_test1 = (
                cond_a1.fillna(False) &
                cond_a3_second.fillna(False) &
                cond_a6.fillna(False)
            ).astype(int)
            
            # 计算启动突破信号(测试版1)
            # A1:=首次突破信号+二次突破信号;
            # A2:=1;  # 保持原来的固定值1
            # A3:=IF(AO指标>REF(AO指标,1) OR ADX向上=1,1,0);
            # A:A1*A2*A3;
            
            cond_a1_startup = (first_signal_test1 + second_signal_test1) > 0
            cond_a2_startup = pd.Series(1, index=result.index)
            cond_a3_startup = ao_adx_cond
            
            startup_signal_test1 = (
                cond_a1_startup.fillna(False) &
                cond_a2_startup.fillna(False) &
                cond_a3_startup.fillna(False)
            ).astype(int)
            
            # 保存计算结果
            result['首次突破信号_测试1'] = first_signal_test1
            result['二次突破信号_测试1'] = second_signal_test1
            result['启动突破信号_测试1'] = startup_signal_test1
            
        except Exception as e:
            print(f"计算启动突破信号(测试1)失败: {e}")
            if '首次突破信号_测试1' not in result.columns:
                result['首次突破信号_测试1'] = 0
            if '二次突破信号_测试1' not in result.columns:
                result['二次突破信号_测试1'] = 0
            if '启动突破信号_测试1' not in result.columns:
                result['启动突破信号_测试1'] = 0
                
        return result
    
    @staticmethod
    def calculate_startup_signal_test2(data):
        """
        计算启动突破信号(测试版2-修正A2条件)
        修正启动突破信号中的A2条件为实际判断条件
        
        参数:
            data: DataFrame, 包含所需指标的数据
        返回:
            添加了'启动突破信号_测试2'列的DataFrame
        """
        result = data.copy()
        
        # 检查必需的指标列是否存在
        required_indicators = [
            '收盘', 'ADX', 'ADX_CHANGE', 'AO', 'PULLBACK_250', 
            'BREAKTHROUGH_SIGNAL', '成交额'
        ]
        missing_indicators = [col for col in required_indicators if col not in result.columns]
        if missing_indicators:
            print(f"警告: 计算启动突破信号(测试2)缺少指标列: {missing_indicators}")
            # 计算缺失的指标
            if 'AO' not in result.columns:
                result = TechnicalIndicators.calculate_ao_indicator(result)
            if 'PULLBACK_250' not in result.columns:
                result = TechnicalIndicators.calculate_pullback_250(result)
            if 'BREAKTHROUGH_SIGNAL' not in result.columns:
                result = TechnicalIndicators.calculate_breakthrough_signal(result)
            if 'ADX_CHANGE' not in result.columns:
                result = TechnicalIndicators.calculate_adx_change(result)
        
        try:
            # 先计算原版的首次和二次突破信号
            daily_breakthrough = result['BREAKTHROUGH_SIGNAL']
            pullback_cond = result['PULLBACK_250'] > -0.25
            ao_up = result['AO'] > result['AO'].shift(1)
            adx_up = result['ADX_CHANGE'] == 1
            ao_adx_cond = ao_up | adx_up
            
            # 首次突破信号(保持原逻辑)
            cond_a1 = daily_breakthrough == 1
            cond_a2 = pullback_cond
            breakthrough_pullback = (daily_breakthrough * pullback_cond.astype(int)).astype(int)
            sum_5days = breakthrough_pullback.rolling(window=5).sum().shift(1)
            cond_a3 = sum_5days == 0
            cond_a6 = ao_adx_cond
            
            first_signal = (
                cond_a1.fillna(False) &
                cond_a2.fillna(False) &
                cond_a3.fillna(False) &
                cond_a6.fillna(False)
            ).astype(int)
            
            # 二次突破信号(保持原逻辑)
            cond_a3_second = sum_5days == 1
            second_signal = (
                cond_a1.fillna(False) &
                cond_a2.fillna(False) &
                cond_a3_second.fillna(False) &
                cond_a6.fillna(False)
            ).astype(int)
            
            # 计算启动突破信号(测试版2-修正A2条件)
            # A1:=首次突破信号+二次突破信号;
            # A21:=CLOSE>MA(CLOSE,200);
            # A22:=MA(CLOSE,60)>REF(MA(CLOSE,60),1);
            # A2:=IF(A21+A22=2,1,0);  # 修正：改为实际判断
            # A3:=IF(AO指标>REF(AO指标,1) OR ADX向上=1,1,0);
            # A:A1*A2*A3;
            
            # 确保有MA200和MA60
            if 'MA200' not in result.columns:
                result['MA200'] = TechnicalIndicators.ma(result['收盘'], 200)
            if 'MA60' not in result.columns:
                result['MA60'] = TechnicalIndicators.ma(result['收盘'], 60)
                
            cond_a1_startup = (first_signal + second_signal) > 0
            cond_a21 = result['收盘'] > result['MA200']
            cond_a22 = result['MA60'] > result['MA60'].shift(1)
            
            # 修正A2条件：只有当同时满足A21和A22时才为1，否则为0
            cond_a2_startup = (cond_a21.fillna(False) & cond_a22.fillna(False)).astype(int)
            
            cond_a3_startup = ao_adx_cond
            
            startup_signal_test2 = (
                cond_a1_startup.fillna(False) &
                (cond_a2_startup == 1) &
                cond_a3_startup.fillna(False)
            ).astype(int)
            
            # 保存计算结果
            result['启动突破信号_测试2'] = startup_signal_test2
            
        except Exception as e:
            print(f"计算启动突破信号(测试2)失败: {e}")
            if '启动突破信号_测试2' not in result.columns:
                result['启动突破信号_测试2'] = 0
                
        return result
    
    @staticmethod
    def calculate_target_price(data):
        """
        计算目标点位
        通达信公式:
        A1:=MAX(MAX((HIGH-LOW),ABS(REF(CLOSE,1)-HIGH)),ABS(REF(CLOSE,1)-LOW));
        A2:=MA(A1,14);
        A3:=MA(A1,7);
        A4:=1/3*A2+2/3*A3;
        A:CLOSE+A4*1.1;
        """
        result = data.copy()
        
        try:
            # 获取必要的列数据作为numpy数组，提高性能
            high = result['最高'].values
            low = result['最低'].values
            close = result['收盘'].values
            prev_close = np.roll(close, 1)  # 使用numpy.roll代替shift提高性能
            prev_close[0] = close[0]  # 修复首行
            
            # 使用numpy向量化操作计算
            hl_diff = high - low
            prev_close_high_diff = np.abs(prev_close - high)
            prev_close_low_diff = np.abs(prev_close - low)
            
            # 直接使用numpy操作计算最大值
            temp_max = np.maximum(hl_diff, prev_close_high_diff)
            a1 = np.maximum(temp_max, prev_close_low_diff)
            
            # 计算移动平均
            a2 = pd.Series(a1).rolling(window=14, min_periods=1).mean().values
            a3 = pd.Series(a1).rolling(window=7, min_periods=1).mean().values
            
            # 向量化计算A4和目标点位
            a4 = (1/3) * a2 + (2/3) * a3
            result['TARGET_PRICE'] = close + a4 * 1.1
            
        except Exception as e:
            print(f"计算目标点位失败: {e}")
            if 'TARGET_PRICE' not in result.columns:
                result['TARGET_PRICE'] = np.nan
                
        return result
        
    @staticmethod
    def calculate_new_high_200(data):
        """
        计算创200日新高
        通达信公式: IF(HIGH=HHV(HIGH,200),1,0);
        """
        result = data.copy()
        
        try:
            # 使用rolling的max方法计算200日最高价
            high_200 = result['最高'].rolling(window=200, min_periods=1).max()
            
            # 使用向量化比较计算是否创200日新高
            result['NEW_HIGH_200'] = (result['最高'] == high_200).astype(int)
            
            # 如果数据量很大，可以考虑使用inplace操作减少内存占用
            
        except Exception as e:
            print(f"计算创200日新高失败: {e}")
            if 'NEW_HIGH_200' not in result.columns:
                result['NEW_HIGH_200'] = 0
                
        return result
        
    @staticmethod
    def calculate_ma30_ratio(data):
        """
        计算30日线赔率
        通达信公式:
        A1:=目标点位-CLOSE;
        A2:=CLOSE-MA(CLOSE,30)*0.98;
        A3:=趋势判断!=0;  # 这里假设趋势判断使用BASICTREND
        A4:=IF((CLOSE-MA(CLOSE,30)*0.98)>0,1,0);
        AT1:=IF(CLOSE<MA(CLOSE,20),1,0);
        AT:=BARSLASTCOUNT(AT1!=0);  # 连续收盘价低于MA20的天数
        A6:=IF(AT<3 AND AT!=0,1,0);
        A7:=IF(20天大趋势=1,1,0);  # 这里假设20天大趋势使用MA20>MA60
        A5:=A4*MIN(5,A1/A2);
        A:IF(A5>1,A5,0);
        """
        result = data.copy()
        
        try:
            # 检查并计算所需指标，合并相关计算以减少函数调用和计算量
            if 'TARGET_PRICE' not in result.columns:
                # 不重复计算，使用向量化操作直接计算目标点位
                high = result['最高'].values
                low = result['最低'].values
                close = result['收盘'].values
                prev_close = np.roll(close, 1)
                prev_close[0] = close[0]
                
                hl_diff = high - low
                prev_close_high_diff = np.abs(prev_close - high)
                prev_close_low_diff = np.abs(prev_close - low)
                
                temp_max = np.maximum(hl_diff, prev_close_high_diff)
                a1 = np.maximum(temp_max, prev_close_low_diff)
                
                a2 = pd.Series(a1).rolling(window=14, min_periods=1).mean().values
                a3 = pd.Series(a1).rolling(window=7, min_periods=1).mean().values
                
                a4 = (1/3) * a2 + (2/3) * a3
                result['TARGET_PRICE'] = close + a4 * 1.1
            
            # 确保计算必要的均线
            if 'MA30' not in result.columns:
                close_series = result['收盘']
                result['MA30'] = close_series.rolling(window=30, min_periods=1).mean()
            if 'MA20' not in result.columns:
                close_series = result['收盘']
                result['MA20'] = close_series.rolling(window=20, min_periods=1).mean()
            if 'MA60' not in result.columns:
                close_series = result['收盘']
                result['MA60'] = close_series.rolling(window=60, min_periods=1).mean()
            
            # 确保BASICTREND指标
            if 'BASICTREND' not in result.columns and ('DMP' in result.columns and 'DMN' in result.columns and 'ADX' in result.columns):
                # 如果基础指标已经存在，直接计算BASICTREND而不是调用calculate_basictrend
                cond1 = result['DMP'] > result['DMN']
                cond2 = result['ADX'] > result['DMN']
                cond3 = result['收盘'] > result['MA30']
                cond4 = result['MA60'].diff() > 0
                cond5 = result['收盘'] > result['MA200']
                all_conditions = (cond1 & cond2 & cond3 & cond4 & cond5).fillna(False)
                result['BASICTREND'] = all_conditions.astype(int)
            elif 'BASICTREND' not in result.columns:
                # 如果没有基础指标，则调用函数计算
                result = TechnicalIndicators.calculate_basictrend(result)
            
            # 向量化计算所有组件
            # A1: 目标点位-收盘价
            a1 = result['TARGET_PRICE'] - result['收盘']
            
            # A2: 收盘价-MA30*0.98
            ma30_98 = result['MA30'] * 0.98
            a2 = result['收盘'] - ma30_98
            
            # A3: 趋势判断!=0 (使用BASICTREND)
            a3 = result['BASICTREND'] != 0
            
            # A4: 收盘价是否高于MA30*0.98
            a4 = (a2 > 0).astype(int)
            
            # 计算AT1: 收盘价是否低于MA20
            at1 = (result['收盘'] < result['MA20']).astype(int)
            
            # 优化：使用向量化操作计算连续天数，而不是嵌套循环
            # 这里使用一个技巧来计算连续的天数
            at = np.zeros(len(result))
            mask = at1.values == 1  # 获取为1的位置
            
            # 用numpy实现连续计数
            # 通过group_count方式实现，比原始嵌套循环效率高得多
            if mask.any():
                # 反转mask以找出连续的1
                breaks = np.concatenate(([0], np.where(~mask)[0], [len(mask)]))
                for i in range(1, len(breaks)):
                    if breaks[i-1] < breaks[i]-1:  # 有连续的1
                        segment = np.arange(breaks[i]-breaks[i-1])
                        segment = segment[::-1]  # 反转，使得计数从高到低
                        at[breaks[i-1]:breaks[i]] = segment
            
            result['AT'] = at  # 存储用于调试
            
            # 计算A6: AT<3 且 AT!=0
            a6 = ((at < 3) & (at != 0)).astype(int)
            
            # 计算A7: 20天大趋势 (使用MA20>MA60作为判断)
            a7 = (result['MA20'] > result['MA60']).astype(int)
            
            # 计算A5: A4 * MIN(5, A1/A2)
            a5 = pd.Series(0.0, index=result.index)
            valid_mask = (a4 == 1) & (a2 > 0) & (a1 > 0)
            
            # 使用numpy的where和minimum函数来优化
            ratio_vals = np.minimum(5, a1.loc[valid_mask].values / a2.loc[valid_mask].values)
            a5.loc[valid_mask] = a4.loc[valid_mask] * ratio_vals
            
            # 计算最终结果: 如果A5>1则为A5，否则为0
            result['MA30_RATIO'] = np.where(a5.values > 1, a5.values, 0)
            
        except Exception as e:
            print(f"计算30日线赔率失败: {e}")
            import traceback
            print(traceback.format_exc())
            if 'MA30_RATIO' not in result.columns:
                result['MA30_RATIO'] = 0
                
        return result
    
    @staticmethod
    def calculate_ma30_pullback(data):
        """
        计算回踩MA30买入信号
        通达信公式:
        A1:=IF(30日线赔率>0,1,0);
        A2:=IF(ADX向上=0,1,0);
        A3:=SUM(基础趋势,5)>=4;
        A4:=HHV(创250新高,20)=1;
        A5:=LLV(CLOSE-MA(CLOSE,30)*0.98,10)>0;
        A6:=HHV(ADX.ADX,30)>30;
        A:A1*A3*30日线赔率*A4*A5*A6;
        """
        result = data.copy()
        
        try:
            # 优化：一次性检查和计算所有需要的指标，避免多次调用子函数
            required_cols = {
                'MA30_RATIO': lambda df: TechnicalIndicators.calculate_ma30_ratio(df),
                'ADX_CHANGE': lambda df: TechnicalIndicators.calculate_adx_change(df),
                'BASICTREND': lambda df: TechnicalIndicators.calculate_basictrend(df),
                'NEW_HIGH_200': lambda df: TechnicalIndicators.calculate_new_high_200(df),
                'MA30': lambda df: pd.Series(df['收盘']).rolling(window=30, min_periods=1).mean(),
                'ADX': lambda df: TechnicalIndicators.calculate_adx(df)
            }
            
            # 检查哪些列需要计算，并一次性计算
            missing_cols = [col for col in required_cols if col not in result.columns]
            for col in missing_cols:
                # 只计算缺失的列，避免重复计算
                calc_func = required_cols[col]
                if col == 'MA30':
                    # 特殊处理MA30避免重复计算
                    result[col] = calc_func(result)
                else:
                    temp_result = calc_func(result)
                    if col in temp_result.columns:
                        result[col] = temp_result[col]
            
            # 向量化计算所有条件
            # 使用numpy操作提高性能
            close_values = result['收盘'].values
            ma30_values = result['MA30'].values
            ma30_ratio_values = result['MA30_RATIO'].values
            basictrend_values = result['BASICTREND'].values
            adx_values = result['ADX'].values
            new_high_values = result['NEW_HIGH_200'].values
            
            # 计算A1: 30日线赔率>0
            a1 = (ma30_ratio_values > 0).astype(int)
            
            # 计算A2: ADX向上=0 (未使用，故不计算)
            
            # 计算A3: SUM(基础趋势,5)>=4
            # 使用rolling_window技术计算滑动窗口和以提高性能
            def rolling_window(a, window):
                shape = a.shape[:-1] + (a.shape[-1] - window + 1, window)
                strides = a.strides + (a.strides[-1],)
                return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)
            
            # 预分配数组，初始值为0
            trend_sum = np.zeros(len(basictrend_values))
            
            # 只在足够的数据点上计算滑动窗口和
            if len(basictrend_values) >= 5:
                # 为前4个元素分配值(如果足够的话)
                for i in range(min(4, len(basictrend_values))):
                    trend_sum[i] = np.sum(basictrend_values[:i+1])
                
                # 使用滑动窗口计算剩余的值
                windows = rolling_window(basictrend_values, 5)
                trend_sum[4:] = np.sum(windows, axis=1)
            else:
                # 如果数据点不足，使用简单方法
                for i in range(len(basictrend_values)):
                    trend_sum[i] = np.sum(basictrend_values[max(0, i-4):i+1])
            
            a3 = (trend_sum >= 4).astype(int)
            
            # 计算A4: HHV(创250新高,20)=1
            # 使用类似的滑动窗口技术
            high_200_max = np.zeros(len(new_high_values))
            
            if len(new_high_values) >= 20:
                # 为前19个元素分配值(如果足够的话)
                for i in range(min(19, len(new_high_values))):
                    high_200_max[i] = np.max(new_high_values[:i+1])
                
                # 使用滑动窗口计算剩余的值
                windows = rolling_window(new_high_values, 20)
                high_200_max[19:] = np.max(windows, axis=1)
            else:
                # 如果数据点不足，使用简单方法
                for i in range(len(new_high_values)):
                    high_200_max[i] = np.max(new_high_values[max(0, i-19):i+1])
            
            a4 = (high_200_max == 1).astype(int)
            
            # 计算A5: LLV(CLOSE-MA(CLOSE,30)*0.98,10)>0
            price_diff = close_values - ma30_values * 0.98
            price_diff_min = np.zeros(len(price_diff))
            
            if len(price_diff) >= 10:
                # 为前9个元素分配值(如果足够的话)
                for i in range(min(9, len(price_diff))):
                    price_diff_min[i] = np.min(price_diff[:i+1])
                
                # 使用滑动窗口计算剩余的值
                windows = rolling_window(price_diff, 10)
                price_diff_min[9:] = np.min(windows, axis=1)
            else:
                # 如果数据点不足，使用简单方法
                for i in range(len(price_diff)):
                    price_diff_min[i] = np.min(price_diff[max(0, i-9):i+1])
            
            a5 = (price_diff_min > 0).astype(int)
            
            # 计算A6: HHV(ADX.ADX,30)>30
            adx_max = np.zeros(len(adx_values))
            
            if len(adx_values) >= 30:
                # 为前29个元素分配值(如果足够的话)
                for i in range(min(29, len(adx_values))):
                    adx_max[i] = np.max(adx_values[:i+1])
                
                # 使用滑动窗口计算剩余的值
                windows = rolling_window(adx_values, 30)
                adx_max[29:] = np.max(windows, axis=1)
            else:
                # 如果数据点不足，使用简单方法
                for i in range(len(adx_values)):
                    adx_max[i] = np.max(adx_values[max(0, i-29):i+1])
            
            a6 = (adx_max > 30).astype(int)
            
            # 计算最终信号: A1*A3*30日线赔率*A4*A5*A6
            ma30_pullback = a1 * a3 * ma30_ratio_values * a4 * a5 * a6
            
            result['回踩MA30'] = ma30_pullback
            
        except Exception as e:
            print(f"计算回踩MA30买入信号失败: {e}")
            import traceback
            print(traceback.format_exc())
            if '回踩MA30' not in result.columns:
                result['回踩MA30'] = 0
                
        return result
    
    @staticmethod
    def calculate_recent_high_count(data):
        """
        计算近期新高次数
        通达信公式:
        A1:=创200新高;  # 修改为200日新高
        A:COUNT(A1,7);
        
        参数:
            data: DataFrame, 包含'NEW_HIGH_200'列的数据 # 修改依赖
        返回:
            添加了'近期新高次数'列的DataFrame
        """
        result = data.copy()
        
        try:
            # 确保有NEW_HIGH_200指标
            if 'NEW_HIGH_200' not in result.columns: # 修改检查的指标
                result = TechnicalIndicators.calculate_new_high_200(result) # 修改调用的函数
            
            if 'NEW_HIGH_200' not in result.columns: # 修改检查的指标
                print("Warning: NEW_HIGH_200 column not available for recent high count calculation.") # 修改警告信息
                result['近期新高次数'] = 0
                return result
            
            # 计算过去7天内创200新高的次数
            result['近期新高次数'] = result['NEW_HIGH_200'].rolling(window=7, min_periods=1).sum() # 修改使用的列
            
        except Exception as e:
            print(f"计算近期新高次数失败: {e}")
            if '近期新高次数' not in result.columns:
                result['近期新高次数'] = 0
                
        return result
    
    @staticmethod
    def calculate_signal_33(data):
        """
        计算33信号（最新版本）
        通达信公式:
        A1:=ADX.ADX<50;
        A2:=ADX向上;
        A3:=创200新高;
        A4:=IF(近期新高次数!=0,1,0);
        AA:=A1*A2*A3*A4;
        A:IF(REF(HHV(AA,7),1)=0,AA,0);
        
        近期新高次数算法:
        A1:=创200新高;
        A:COUNT(A1,7);
        
        参数:
            data: DataFrame, 包含相关指标的数据
        返回:
            添加了'33信号'列的DataFrame
        """
        result = data.copy()
        
        try:
            # 确保有ADX指标
            if 'ADX' not in result.columns:
                result = TechnicalIndicators.calculate_adx(result)
            
            # 确保有ADX_CHANGE指标
            if 'ADX_CHANGE' not in result.columns:
                result = TechnicalIndicators.calculate_adx_change(result)
            
            # 确保有NEW_HIGH_200指标
            if 'NEW_HIGH_200' not in result.columns:
                result = TechnicalIndicators.calculate_new_high_200(result)
                
            # 确保有近期新高次数指标
            if '近期新高次数' not in result.columns:
                result = TechnicalIndicators.calculate_recent_high_count(result)
            
            # 检查必需的列是否存在
            required_cols = ['ADX', 'ADX_CHANGE', 'NEW_HIGH_200', '近期新高次数']
            if not all(col in result.columns for col in required_cols):
                print(f"Warning: Missing required columns for 33信号: {required_cols}")
                result['33信号'] = 0
                return result
            
            # 计算33信号（新版本）
            # A1: ADX < 50
            a1 = result['ADX'] < 50
            
            # A2: ADX向上
            a2 = result['ADX_CHANGE'] == 1
            
            # A3: 创200新高
            a3 = result['NEW_HIGH_200'] == 1
            
            # A4: 近期新高次数!=0（只要有新高就行）
            a4 = result['近期新高次数'] != 0
            
            # AA: A1*A2*A3*A4
            aa = (a1 & a2 & a3 & a4).astype(int)
            
            # A: IF(REF(HHV(AA,7),1)=0,AA,0)
            # 计算过去7天AA的最高值，并向前移动1天
            aa_hhv_7 = aa.rolling(window=7, min_periods=1).max().shift(1)
            
            # 最终33信号：只有当前一天的过去7天内AA信号最高值为0时，才输出AA，否则为0
            signal_33 = pd.Series(0, index=result.index)
            signal_33.loc[aa_hhv_7 == 0] = aa.loc[aa_hhv_7 == 0]
            
            result['33信号'] = signal_33.astype(int)
            
        except Exception as e:
            print(f"计算33信号失败: {e}")
            if '33信号' not in result.columns:
                result['33信号'] = 0
                
        return result
    
    @staticmethod
    def get_stock_board_limits(stock_code):
        """
        根据股票代码判断板块和涨幅限制
        参数:
            stock_code: str, 股票代码
        返回:
            list: 测试涨幅列表
        """
        if stock_code.startswith(('300', '688')):  # 创业板、科创板
            return [0.20]  # 20%
        elif stock_code.startswith(('8', '9')):    # 北交所
            return [0.30]  # 30%
        else:                                      # 主板
            return [0.10]  # 10%
    
    @staticmethod
    def simulate_next_day_adx(data, simulated_high, simulated_low, simulated_close, last_n_days=14):
        """
        模拟第二天的ADX指标
        参数:
            data: DataFrame, 原始数据
            simulated_high: float, 模拟的最高价
            simulated_low: float, 模拟的最低价  
            simulated_close: float, 模拟的收盘价
            last_n_days: int, 用于计算的天数
        返回:
            tuple: (simulated_adx, simulated_adx_change)
        """
        try:
            if len(data) < 2:
                return 0, 0
            
            # 获取最后n天的数据用于计算
            calc_data = data.tail(last_n_days).copy()
            
            # 添加模拟的第二天数据
            last_date = calc_data.index[-1]
            next_date = last_date + pd.Timedelta(days=1)
            
            # 构建模拟行
            simulated_row = calc_data.iloc[-1].copy()
            simulated_row['最高'] = simulated_high
            simulated_row['最低'] = simulated_low
            simulated_row['收盘'] = simulated_close
            simulated_row['开盘'] = data['收盘'].iloc[-1]  # 开盘=前日收盘
            
            # 添加到计算数据中
            calc_data.loc[next_date] = simulated_row
            
            # 计算ADX
            calc_data = TechnicalIndicators.calculate_adx(calc_data)
            
            if 'ADX' not in calc_data.columns or len(calc_data) < 2:
                return 0, 0
            
            # 获取模拟的ADX值
            simulated_adx = calc_data['ADX'].iloc[-1]
            previous_adx = calc_data['ADX'].iloc[-2]
            
            # 计算ADX变化
            simulated_adx_change = 1 if simulated_adx >= previous_adx else 0
            
            return simulated_adx, simulated_adx_change
            
        except Exception as e:
            print(f"模拟ADX计算失败: {e}")
            return 0, 0
    
    @staticmethod
    def calculate_signal_33_preselect(data, stock_code=None):
        """
        计算33条件预选指标（重写版本）
        判断如果第二天上涨10%能否触发33信号
        
        核心逻辑：
        1. 模拟第二天股价上涨10%
        2. 重新计算所有相关指标
        3. 检查是否满足33信号的完整条件
        4. 特别注意过滤条件：IF(REF(HHV(AA,7),1)=0,AA,0)
        
        参数:
            data: DataFrame, 包含股票价格数据
            stock_code: str, 股票代码（暂未使用，默认10%涨幅）
        返回:
            添加了'33条件预选'列的DataFrame
        """
        result = data.copy()
        
        try:
            # 初始化结果列
            result['33条件预选'] = 0
            
            if len(result) < 200:  # 需要足够的数据计算200日新高
                return result
            
            # 确保有基础指标
            if 'ADX' not in result.columns:
                result = TechnicalIndicators.calculate_adx(result)
            if 'ADX_CHANGE' not in result.columns:
                result = TechnicalIndicators.calculate_adx_change(result)
            if 'NEW_HIGH_200' not in result.columns:
                result = TechnicalIndicators.calculate_new_high_200(result)
            if '近期新高次数' not in result.columns:
                result = TechnicalIndicators.calculate_recent_high_count(result)
            
            # 向量化计算：模拟第二天的价格（上涨10%）
            simulated_close = result['收盘'] * 1.10
            simulated_high = simulated_close  # 假设最高价就是收盘价
            
            # 向量化计算：模拟第二天的NEW_HIGH_200
            # 获取每天的200日历史最高价（不包括当天）
            rolling_high_200 = result['最高'].rolling(window=200, min_periods=200).max().shift(1)
            simulated_new_high_200 = (simulated_high >= rolling_high_200).astype(int)
            
            # 向量化计算：模拟第二天的近期新高次数
            # 构建一个临时的NEW_HIGH_200序列，包含模拟的第二天数据
            temp_new_high_series = result['NEW_HIGH_200'].copy()
            
            # 向量化计算：模拟第二天的近期新高次数
            # 使用滚动窗口计算过去6天的NEW_HIGH_200总和
            past_6_days_sum = temp_new_high_series.rolling(window=6, min_periods=0).sum().shift(1).fillna(0)
            simulated_recent_count = past_6_days_sum + simulated_new_high_200
            
            # 前199行数据不足的处理
            simulated_recent_count.iloc[:199] = 0
            
            # 向量化计算：模拟第二天的ADX和ADX_CHANGE
            # 这里使用简化方法：假设ADX趋势延续
            # 更精确的方法需要重新计算整个ADX序列，但计算成本很高
            simulated_adx = result['ADX']  # 近似：ADX值保持不变
            simulated_adx_change = result['ADX_CHANGE']  # 近似：ADX变化方向保持不变
            
            # 计算模拟第二天的AA条件
            a1_tomorrow = simulated_adx < 50
            a2_tomorrow = simulated_adx_change == 1
            a3_tomorrow = simulated_new_high_200 == 1
            a4_tomorrow = simulated_recent_count > 0
            aa_tomorrow = (a1_tomorrow & a2_tomorrow & a3_tomorrow & a4_tomorrow).astype(int)
            
            # 计算今天的AA条件（用于过滤条件）
            a1_today = result['ADX'] < 50
            a2_today = result['ADX_CHANGE'] == 1
            a3_today = result['NEW_HIGH_200'] == 1
            a4_today = result['近期新高次数'] > 0
            aa_today = (a1_today & a2_today & a3_today & a4_today).astype(int)
            
            # 关键：计算过滤条件 IF(REF(HHV(AA,7),1)=0,AA,0)
            # 对于模拟的第二天，它的前一天就是我们正在评估的"今天"
            # 所以我们需要检查"今天"的过去7天内AA的最高值
            aa_hhv_7_today = aa_today.rolling(window=7, min_periods=1).max()
            
            # 最终预选信号：
            # 1. 模拟的第二天AA条件满足
            # 2. 今天的过去7天内AA最高值为0（确保这是首次突破）
            preselect_signal = (aa_tomorrow == 1) & (aa_hhv_7_today == 0)
            result['33条件预选'] = preselect_signal.astype(int)
            
        except Exception as e:
            print(f"计算33条件预选失败: {e}")
            result['33条件预选'] = 0
        
        return result
    
    @staticmethod
    def calculate_ao_positive_days(data):
        """
        计算AO大于0的持续天数（向量化优化版本）
        
        参数:
            data: DataFrame, 包含AO指标的数据
        返回:
            添加了'AO持续天数'列的DataFrame
        """
        result = data.copy()
        
        try:
            # 确保有AO指标
            if 'AO' not in result.columns:
                result = TechnicalIndicators.calculate_ao_indicator(result)
            
            # 向量化计算AO大于0的持续天数
            ao_positive = result['AO'] > 0
            
            # 使用cumsum技巧来计算连续天数
            # 1. 创建分组标识符（当AO从负变正时重新开始计数）
            groups = (~ao_positive).cumsum()
            
            # 2. 对每个组计算累计计数
            ao_positive_days = ao_positive.groupby(groups).cumsum()
            
            # 3. 当AO不大于0时，重置为0
            ao_positive_days = ao_positive_days.where(ao_positive, 0)
            
            result['AO持续天数'] = ao_positive_days.astype(int)
            
        except Exception as e:
            print(f"计算AO持续天数失败: {e}")
            if 'AO持续天数' not in result.columns:
                result['AO持续天数'] = 0
                
        return result
    
    @staticmethod
    def calculate_ma30_low(data):
        """
        计算MA30低指标
        公式: MA30 * 0.98
        
        参数:
            data: DataFrame, 包含收盘价数据
        返回:
            添加了'MA30低'列的DataFrame
        """
        result = data.copy()
        
        try:
            # 确保有MA30指标
            if 'MA30' not in result.columns:
                result['MA30'] = TechnicalIndicators.ma(result['收盘'], 30)
            
            # 计算MA30低
            result['MA30低'] = result['MA30'] * 0.98
            
        except Exception as e:
            print(f"计算MA30低指标失败: {e}")
            if 'MA30低' not in result.columns:
                result['MA30低'] = np.nan
                
        return result
    
    @staticmethod
    def calculate_5y_growth_days(data):
        """
        计算过去5年单日涨幅>9.8%的累计天数
        5年按1260个交易日计算，使用滚动窗口
        
        参数:
            data: DataFrame, 包含收盘价数据
        返回:
            添加了'5年涨幅累计天数'列的DataFrame
        """
        result = data.copy()
        
        try:
            close_prices = result['收盘']
            threshold = 0.098  # 9.8%单日涨幅阈值
            window_size = 1260  # 5年交易日数量
            
            # 计算单日涨幅 (今日收盘价 / 昨日收盘价 - 1)
            close_filled = close_prices.ffill()
            daily_return = close_filled.pct_change(fill_method=None).fillna(0)
            
            # 判断单日涨幅是否超过9.8%
            exceed_threshold = (daily_return > threshold).astype(int)
            
            # 使用滚动窗口计算过去5年内的累计天数
            result['5年涨幅累计天数'] = exceed_threshold.rolling(
                window=window_size, 
                min_periods=1
            ).sum().astype(int)
            
        except Exception as e:
            print(f"计算5年涨幅累计天数失败: {e}")
            if '5年涨幅累计天数' not in result.columns:
                result['5年涨幅累计天数'] = 0
                
        return result
    
    @staticmethod
    def calculate_stock_nature(data):
        """
        计算股性指标：过去750天最大涨幅前5%的平均值
        
        算法：
        1. 对每一天，取其过去750天的日涨幅数据
        2. 找出前5%最大涨幅的天数
        3. 计算这些天数的平均涨幅
        
        参数:
            data: DataFrame, 必须包含'DAILY_RETURN'列（单日涨幅百分比）
        返回:
            添加了'STOCK_NATURE'列的DataFrame
        """
        result = data.copy()
        
        try:
            if 'DAILY_RETURN' not in result.columns:
                print("计算股性指标失败：缺少DAILY_RETURN列")
                result['STOCK_NATURE'] = 0.0
                return result
            
            daily_returns = result['DAILY_RETURN'].values
            n = len(daily_returns)
            window_size = 750  # 750天窗口
            
            # 计算前5%的数量 (至少1天)
            top_5_percent_count = max(1, int(window_size * 0.05))
            
            # 预分配结果数组
            stock_nature = np.full(n, np.nan)
            
            # 对每一天计算股性指标
            for i in range(n):
                # 确定窗口范围
                start_idx = max(0, i - window_size + 1)
                window_returns = daily_returns[start_idx:i+1]
                
                # 过滤有效数据（非NaN且非无穷大）
                valid_returns = window_returns[~np.isnan(window_returns) & np.isfinite(window_returns)]
                
                if len(valid_returns) > 0:
                    # 按降序排序，取前5%最大值
                    sorted_returns = np.sort(valid_returns)[::-1]
                    actual_count = min(top_5_percent_count, len(sorted_returns))
                    top_returns = sorted_returns[:actual_count]
                    
                    # 计算平均值
                    stock_nature[i] = np.mean(top_returns)
                
            result['STOCK_NATURE'] = stock_nature
            
        except Exception as e:
            print(f"计算股性指标失败: {e}")
            result['STOCK_NATURE'] = 0.0
                
        return result
    
    @staticmethod
    def calculate_nature_ratio(data):
        """
        计算股性赔率指标：股性指标 ÷ 止损空间
        
        基于动量止损线计算的止损空间：
        - A4 = 1/3 * MA(TR,14) + 2/3 * MA(TR,7)  (7日和14日ATR的加权平均)
        - 止损空间 = A4 * 1.1
        
        参数:
            data: DataFrame, 必须包含'STOCK_NATURE'列和价格数据用于计算止损空间
        返回:
            添加了'NATURE_RATIO'列的DataFrame
        """
        result = data.copy()
        
        try:
            if 'STOCK_NATURE' not in result.columns:
                print("计算股性赔率指标失败：缺少STOCK_NATURE列")
                result['NATURE_RATIO'] = 0.0
                return result
            
            # 计算止损空间 (A4 * 1.1)
            # 首先需要计算真实波幅TR和ATR
            high = result['最高'].values
            low = result['最低'].values 
            close = result['收盘'].values
            n = len(close)
            
            # 计算真实波幅TR
            tr = np.zeros(n)
            for i in range(1, n):
                tr[i] = max(
                    high[i] - low[i],
                    abs(close[i-1] - high[i]),
                    abs(close[i-1] - low[i])
                )
            tr[0] = high[0] - low[0]  # 第一天用高低价差
            
            # 计算14日和7日ATR的简单移动平均
            atr_14 = pd.Series(tr).rolling(window=14, min_periods=1).mean().values
            atr_7 = pd.Series(tr).rolling(window=7, min_periods=1).mean().values
            
            # 计算A4 = 1/3 * ATR14 + 2/3 * ATR7
            a4 = (1/3) * atr_14 + (2/3) * atr_7
            
            # 止损空间 = A4 * 1.1
            stop_loss_space = a4 * 1.1
            
            # 计算股性赔率 = 股性指标 ÷ 止损空间
            # 注意：需要统一单位，将止损空间转换为百分比
            stock_nature = result['STOCK_NATURE'].values  # 已经是百分比
            nature_ratio = np.full(n, np.nan)
            
            # 将止损空间从绝对价格转换为百分比
            # 先检查收盘价避免除零警告
            stop_loss_space_percent = np.full(n, np.nan)
            close_valid_mask = (close > 0.001)  # 避免接近零的价格
            stop_loss_space_percent[close_valid_mask] = (stop_loss_space[close_valid_mask] / close[close_valid_mask]) * 100
            
            # 避免除零错误
            valid_mask = (stop_loss_space_percent > 0) & (~np.isnan(stock_nature)) & (~np.isnan(stop_loss_space_percent))
            nature_ratio[valid_mask] = stock_nature[valid_mask] / stop_loss_space_percent[valid_mask]
            
            result['NATURE_RATIO'] = nature_ratio
            
        except Exception as e:
            print(f"计算股性赔率指标失败: {e}")
            result['NATURE_RATIO'] = 0.0
                
        return result
    
    @staticmethod
    def calculate_volume_ma5_percentile(data):
        """
        计算当日MA（成交额，5）在过去3年的分位数（终极优化版本）
        3年按756个交易日计算（252*3）
        
        终极优化策略：
        1. 预先处理所有有效数据，避免重复NaN检查
        2. 使用编译时优化的NumPy操作
        3. 批量处理减少循环开销
        4. 内存预分配避免动态扩容
        5. 使用searchsorted进行快速排序位置查找（可选）
        
        参数:
            data: DataFrame, 包含'成交额'数据
        返回:
            添加了'成交额MA5'和'成交额MA5分位数'列的DataFrame
        """
        result = data.copy()
        
        try:
            # 检查是否有成交额列
            if '成交额' not in result.columns:
                print("警告: 数据中缺少'成交额'列")
                result['成交额MA5'] = np.nan
                result['成交额MA5分位数'] = np.nan
                return result
            
            # 计算成交额的5日移动平均
            volume_ma5 = TechnicalIndicators.ma(result['成交额'], 5)
            result['成交额MA5'] = volume_ma5
            
            # 终极性能优化计算分位数
            window_size = 756  # 3年交易日数量
            ma5_values = volume_ma5.values
            n = len(ma5_values)
            
            if n <= 1:
                result['成交额MA5分位数'] = np.nan
                return result
            
            # 预分配结果数组，使用最优数据类型
            percentiles = np.full(n, np.nan, dtype=np.float32)  # 使用float32节省内存
            
            # 预先找出所有有效数据的位置
            valid_indices = np.where(~np.isnan(ma5_values))[0]
            
            # 如果没有有效数据，直接返回
            if len(valid_indices) == 0:
                result['成交额MA5分位数'] = percentiles
                return result
            
            # 只对有效数据进行计算，跳过第一个数据点（没有历史数据）
            valid_indices = valid_indices[valid_indices > 0]
            
            # 批量处理有效数据点
            for i in valid_indices:
                # 确定历史窗口范围（不包括当天）
                start_idx = max(0, i - window_size + 1)
                
                # 直接切片获取历史窗口
                historical_window = ma5_values[start_idx:i]
                
                # 使用向量化操作快速过滤NaN
                valid_historical = historical_window[~np.isnan(historical_window)]
                
                # 如果有有效历史数据，计算分位数
                if len(valid_historical) > 0:
                    current_value = ma5_values[i]
                    
                    # 使用向量化的布尔比较和求和
                    rank = np.sum(valid_historical < current_value)
                    
                    # 直接计算分位数，避免中间变量
                    percentiles[i] = (rank / len(valid_historical)) * 100
            
            result['成交额MA5分位数'] = percentiles.astype(np.float64)  # 转回float64确保精度
            
        except Exception as e:
            print(f"计算成交额MA5分位数失败: {e}")
            import traceback
            print(traceback.format_exc())
            if '成交额MA5' not in result.columns:
                result['成交额MA5'] = np.nan
            if '成交额MA5分位数' not in result.columns:
                result['成交额MA5分位数'] = np.nan
                
        return result
    
    @staticmethod
    def calculate_volume_ratio(data):
        """
        计算当日成交额与过去20个交易日平均成交额的比值
        参数:
            data: DataFrame, 包含'成交额'数据
        返回:
            添加了'成交额比值'列的DataFrame
        """
        result = data.copy()
        
        try:
            # 检查是否有成交额列
            if '成交额' not in result.columns:
                print("警告: 数据中缺少'成交额'列")
                result['成交额比值'] = np.nan
                return result
            
            # 计算成交额的20日移动平均
            volume_ma20 = TechnicalIndicators.ma(result['成交额'], 20)
            
            # 计算当日成交额/过去20日平均成交额
            result['成交额比值'] = result['成交额'] / volume_ma20
            
            # 处理除零和无穷大的情况
            result['成交额比值'] = result['成交额比值'].replace([np.inf, -np.inf], np.nan)
            
        except Exception as e:
            print(f"计算成交额比值失败: {e}")
            result['成交额比值'] = np.nan
                
        return result

    @staticmethod
    def calculate_future_max_gain_20d(data):
        """
        计算未来20日最大涨幅 (向量化版本)
        
        参数:
            data: DataFrame, 包含'收盘'价格的数据
        返回:
            添加了'FUTURE_MAX_GAIN_20D'列的DataFrame
        """
        result = data.copy()
        try:
            close_prices = result['收盘'].values
            length = len(close_prices)
            
            # Create a matrix of future prices
            future_prices = np.full((length, 20), np.nan)
            for i in range(1, 21):
                if length > i:
                    future_prices[:length-i, i-1] = close_prices[i:]
            
            # Find the max in each row, suppressing expected warnings for recent dates
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', r'All-NaN slice encountered')
                max_future_price = np.nanmax(future_prices, axis=1)
            
            # Calculate gain
            with np.errstate(divide='ignore', invalid='ignore'):
                gain = ((max_future_price - close_prices) / close_prices) * 100
            
            result['FUTURE_MAX_GAIN_20D'] = np.nan_to_num(gain)
        except Exception as e:
            print(f"计算未来20日最大涨幅失败: {e}")
            if 'FUTURE_MAX_GAIN_20D' not in result.columns:
                result['FUTURE_MAX_GAIN_20D'] = np.nan
        return result

    @staticmethod
    def calculate_future_gain_20d(data):
        """
        计算20日后涨幅
        
        参数:
            data: DataFrame, 包含'收盘'价格的数据
        返回:
            添加了'FUTURE_GAIN_20D'列的DataFrame
        """
        result = data.copy()
        try:
            close_prices = result['收盘']
            # Shift the close price 20 days into the past
            # This means for each day, we get the price from 20 days in the future
            close_20d_future = close_prices.shift(-20)
            
            # Calculate the percentage gain
            future_gain = ((close_20d_future - close_prices) / close_prices) * 100
            
            result['FUTURE_GAIN_20D'] = future_gain
        except Exception as e:
            print(f"计算20日后涨幅失败: {e}")
            if 'FUTURE_GAIN_20D' not in result.columns:
                result['FUTURE_GAIN_20D'] = np.nan
        return result

    @staticmethod
    def calculate_future_max_loss_20d(data):
        """
        计算未来20日最大跌幅 (向量化版本)
        
        参数:
            data: DataFrame, 包含'收盘'价格的数据
        返回:
            添加了'FUTURE_MAX_LOSS_20D'列的DataFrame
        """
        result = data.copy()
        try:
            close_prices = result['收盘'].values
            length = len(close_prices)
            
            # Create a matrix of future prices
            future_prices = np.full((length, 20), np.nan)
            for i in range(1, 21):
                if length > i:
                    future_prices[:length-i, i-1] = close_prices[i:]
            
            # Find the min in each row, suppressing expected warnings for recent dates
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', r'All-NaN slice encountered')
                min_future_price = np.nanmin(future_prices, axis=1)
            
            # Calculate loss
            with np.errstate(divide='ignore', invalid='ignore'):
                loss = ((min_future_price - close_prices) / close_prices) * 100
            
            result['FUTURE_MAX_LOSS_20D'] = np.nan_to_num(loss)
        except Exception as e:
            print(f"计算未来20日最大跌幅失败: {e}")
            if 'FUTURE_MAX_LOSS_20D' not in result.columns:
                result['FUTURE_MAX_LOSS_20D'] = np.nan
        return result

    @staticmethod
    def calculate_future_max_gain_60d(data):
        """
        计算未来60日最大涨幅 (向量化版本)
        
        参数:
            data: DataFrame, 包含'收盘'价格的数据
        返回:
            添加了'FUTURE_MAX_GAIN'列的DataFrame
        """
        result = data.copy()
        try:
            close_prices = result['收盘'].values
            length = len(close_prices)
            
            # Create a matrix of future prices
            future_prices = np.full((length, 60), np.nan)
            for i in range(1, 61):
                if length > i:
                    future_prices[:length-i, i-1] = close_prices[i:]
            
            # Find the max in each row, suppressing expected warnings for recent dates
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', r'All-NaN slice encountered')
                max_future_price = np.nanmax(future_prices, axis=1)
            
            # Calculate gain
            with np.errstate(divide='ignore', invalid='ignore'):
                gain = ((max_future_price - close_prices) / close_prices) * 100
            
            result['FUTURE_MAX_GAIN'] = np.nan_to_num(gain)
        except Exception as e:
            print(f"计算未来60日最大涨幅失败: {e}")
            if 'FUTURE_MAX_GAIN' not in result.columns:
                result['FUTURE_MAX_GAIN'] = np.nan
        return result
    
    @staticmethod
    def calculate_all(data):
        """
        计算所有定义的技术指标 (Updated Order and Dependencies)
        """
        result = data.copy()
        if result.empty:
             print("Warning: Input data for calculate_all is empty.")
             return result # Return empty dataframe if input is empty

        # print(f"Calculating indicators for {len(result)} rows...") # Add basic logging

        # 0. Ensure basic columns exist
        required_input_cols = ['开盘', '最高', '最低', '收盘']
        if not all(col in result.columns for col in required_input_cols):
             print(f"Error: Missing required input columns: {required_input_cols}")
             # Return original data or add empty columns? Returning indicates failure.
             return data # Indicate failure by returning original


        try:
            # 0.5. 计算基础涨跌幅指标 (必须在其他指标之前计算)
            result = TechnicalIndicators.calculate_pct_change(result)
            
            # 1. 移动平均线 (MA) - Needed by STDBIAS, BASICTREND, Momentum Stop Loss (indirectly via A1)
            # 补齐 MA10：用于短期趋势条件与 TREND_STATE 的均线多头排列判定，避免增量/历史数据出现 MA10 为 NaN
            result = TechnicalIndicators.calculate_ma(result, periods=[5, 6, 7, 10, 14, 20, 30, 34, 50, 60, 120, 200]) # 添加MA34用于AO指标计算，添加MA50用于保证盈利策略
            
            # 1.5. MA20向上指标 (Needs MA20)
            result = TechnicalIndicators.calculate_ma20_upward(result)

            # 2. ADX, DMP, DMN, TR (using Numba) - Needed by BASICTREND, ADX_CHANGE
            result = TechnicalIndicators.calculate_adx(result, n=14)

            # 3. STDBIAS (Needs MA6)
            result = TechnicalIndicators.calculate_stdbias(result)

            # 4. BASICTREND (Needs ADX, DMP, DMN, MA30, MA60, MA200)
            result = TechnicalIndicators.calculate_basictrend(result)

            # 4.5 BASICTREND_SHORT (Needs ADX, DMP, DMN, MA30, MA60, 不含MA200)
            result = TechnicalIndicators.calculate_basictrend_short(result)

            # 5. ADX Change (Needs ADX)
            result = TechnicalIndicators.calculate_adx_change(result)

            # 5.5 趋势结论与起始日期 (基于 BASICTREND/ADX/ADX_CHANGE)
            result = TechnicalIndicators.calculate_trend_conclusion(result)

            # 6. Momentum Stop Loss (Needs MA7, MA14 indirectly via A1)
            result = TechnicalIndicators.calculate_momentum_stop_loss(result)

            # 7. Breakthrough Signal (Needs HIGH)
            result = TechnicalIndicators.calculate_breakthrough_signal(result)

            # 8. Breakthrough Momentum Stop (Needs MOMENTUM_STOP and BREAKTHROUGH_SIGNAL)
            result = TechnicalIndicators.calculate_breakthrough_momentum_stop(result)

            # 8.1. Breakthrough Momentum Stop Test1 (系数1.3版本)
            result = TechnicalIndicators.calculate_breakthrough_momentum_stop_test1(result)

            # 9. New High 250 (Needs HIGH)
            result = TechnicalIndicators.calculate_new_high_250(result)

            # 9.5. DAILY_RETURN - 单日涨幅 (Needs CLOSE)
            result = TechnicalIndicators.calculate_daily_return(result)

            # 9.6. GAIN_10D - 10日累计涨幅 (Needs CLOSE)
            result = TechnicalIndicators.calculate_gain_10d(result)

            # 10. High 250 Pullback (Needs NEW_HIGH_250, OPEN, CLOSE)
            result = TechnicalIndicators.calculate_high_250_pullback(result)

            # 11. AO指标
            result = TechnicalIndicators.calculate_ao_indicator(result)
            
            # 11.5. AO上行指标 (Needs AO)
            result = TechnicalIndicators.calculate_ao_upward(result)
            
            # 12. AO持续天数
            result = TechnicalIndicators.calculate_ao_positive_days(result)
            
            # 13. 250天回撤
            result = TechnicalIndicators.calculate_pullback_250(result)
            
            # 14. 启动突破信号
            result = TechnicalIndicators.calculate_startup_signal(result)
            
            # 15. 目标点位 
            result = TechnicalIndicators.calculate_target_price(result)
            
            # 16. 创200日新高
            result = TechnicalIndicators.calculate_new_high_200(result)
            
            # 17. 30日线赔率
            result = TechnicalIndicators.calculate_ma30_ratio(result)
            
            # 18. 回踩MA30
            result = TechnicalIndicators.calculate_ma30_pullback(result)
            
            # 19. 近期新高次数
            result = TechnicalIndicators.calculate_recent_high_count(result)
            
            # 20. 33信号
            result = TechnicalIndicators.calculate_signal_33(result)

            # 21. 33条件预选 (注意：在实际应用中需要传入stock_code参数)
            result = TechnicalIndicators.calculate_signal_33_preselect(result)

            # 22. MA30低
            result = TechnicalIndicators.calculate_ma30_low(result)

            # 23. 5年涨幅累计天数
            result = TechnicalIndicators.calculate_5y_growth_days(result)

            # 24. 股性指标 (需要DAILY_RETURN)
            result = TechnicalIndicators.calculate_stock_nature(result)

            # 25. 股性赔率指标 (需要STOCK_NATURE和价格数据)
            result = TechnicalIndicators.calculate_nature_ratio(result)

            # 26. 成交额MA5分位数
            result = TechnicalIndicators.calculate_volume_ma5_percentile(result)
            
            # 27. 成交额比值 (当日成交额/过去20日平均成交额)
            result = TechnicalIndicators.calculate_volume_ratio(result)

            # 28. New Buy Signal (Needs all other indicators + '总市值' if available)
            # 注意: calculate_new_buy_signal 会检查 '总市值'，如果不存在会打印警告
            result = TechnicalIndicators.calculate_new_buy_signal(result)

            # 29. 趋势判断指标 (回踩信号的前置依赖)
            result = TechnicalIndicators.calculate_trend_state(result)
            
            # 30. 20天大趋势指标 (依赖趋势判断)
            result = TechnicalIndicators.calculate_20day_trend(result)
            
            # 31. 回踩信号指标 (依赖所有上述指标)
            result = TechnicalIndicators.calculate_pullback_signal(result)
            
            # 32. 大趋势短踩买点指标 (依赖趋势判断、ADX、最高价、成交额)
            result = TechnicalIndicators.calculate_big_trend_short_step_buy(result)

            # 33. 5日动能指标 (依赖成交额、涨跌幅)
            result = TechnicalIndicators.calculate_momentum_5d(result)

            # 34. 新增：未来20日最大涨幅
            result = TechnicalIndicators.calculate_future_max_gain_20d(result)

            # 35. 新增：20日后涨幅
            result = TechnicalIndicators.calculate_future_gain_20d(result)

            # 36. 新增：未来20日最大跌幅
            result = TechnicalIndicators.calculate_future_max_loss_20d(result)

            # 37. 新增：未来60日最大涨幅
            result = TechnicalIndicators.calculate_future_max_gain_60d(result)

            # Ensure required output columns from process_stock exist
            final_required = ['ADX', 'DMP', 'DMN'] # 移除了 TR，因为现在输出 ATR
            for col in final_required:
                 if col not in result.columns:
                      print(f"Warning: Final required column '{col}' missing after calculate_all. Filling with NaN.")
                      result[col] = np.nan


            # print(f"Finished calculating indicators.") # Add basic logging

        except Exception as e:
             print(f"Error during calculate_all: {e}")
             # Attempt to return partially calculated results or original data?
             # Returning result as is, might have partial calculations or NaNs
             return result

        return result 
    
    @staticmethod
    def calculate_trend_state(data):
        """
        计算趋势判断指标
        基于回踩信号算法中的复杂趋势判断逻辑
        通达信公式转换:
        A_TREND := IF(MA(CLOSE,20)>REF(MA(CLOSE,20),1),1,0);
        B_TREND := IF(CLOSE>MA(CLOSE,30),1,0);
        C1_TREND := IF(PDI>MDI,1,0);
        D_TREND := ADX_TEMP;
        D1_TREND := IF(D_TREND>REF(D_TREND,1),1,0);
        A1_TREND := IF(ADX_TEMP>MDI,1,0);
        TREND := A1_TREND * A_TREND * C1_TREND * (1+D1_TREND);
        
        根据ADX值和TREND计算最终状态
        """
        result = data.copy()
        
        try:
            # 确保必要的指标存在
            required_indicators = ['MA20', 'MA30', 'ADX', 'DMP', 'DMN']
            missing_indicators = [col for col in required_indicators if col not in result.columns]
            
            if missing_indicators:
                # 计算缺失的指标
                if 'MA20' not in result.columns or 'MA30' not in result.columns:
                    result = TechnicalIndicators.calculate_ma(result, periods=[20, 30])
                if 'ADX' not in result.columns or 'DMP' not in result.columns or 'DMN' not in result.columns:
                    result = TechnicalIndicators.calculate_adx(result)
            
            # 再次检查
            if not all(col in result.columns for col in required_indicators):
                print(f"Warning: 计算趋势判断缺少必要指标: {missing_indicators}")
                result['TREND_STATE'] = 0
                return result
            
            # 获取所需数据
            close = result['收盘']
            ma20 = result['MA20']
            ma30 = result['MA30']
            adx = result['ADX']
            pdi = result['DMP']  # +DI
            mdi = result['DMN']  # -DI
            
            # 计算各个趋势组件
            # A_TREND: MA20向上
            a_trend = (ma20 > ma20.shift(1)).astype(int)
            
            # B_TREND: 收盘价>MA30
            b_trend = (close > ma30).astype(int)
            
            # C1_TREND: PDI>MDI
            c1_trend = (pdi > mdi).astype(int)
            
            # D1_TREND: ADX向上
            d1_trend = (adx > adx.shift(1)).astype(int)
            
            # A1_TREND: ADX>MDI
            a1_trend = (adx > mdi).astype(int)
            
            # 计算TREND基础值
            trend_base = a1_trend * a_trend * c1_trend * (1 + d1_trend)
            
            # 根据ADX范围和TREND计算买卖信号
            # BUY1: ADX在15-20且向上的特殊信号
            buy1 = ((adx > 15) & (adx < 20) & (adx > adx.shift(1)) & 
                   (adx.shift(1) > adx.shift(2))).astype(int)
            
            # BUY2/BUY3: ADX<40的买入信号
            buy2 = (adx < 40).astype(int)
            buy3 = (adx < 40).astype(int) * 2  # 权重为2
            
            # SELL1/SELL2: ADX>40的卖出信号  
            sell1 = (adx > 40).astype(int) * (-1)
            sell2 = (adx > 40).astype(int) * (-3)  # 权重为-3
            
            # LONGTREND: 均线多头排列 (MA10>MA20>MA30)
            if 'MA10' not in result.columns:
                result = TechnicalIndicators.calculate_ma(result, periods=[10])
            
            ma10 = result['MA10']
            longtrend = ((ma10 > ma20) & (ma20 > ma30)).astype(int)
            
            # 计算最终状态
            # 当TREND>0时才考虑买卖信号
            trend_positive = (trend_base > 0).astype(int)
            
            # STATE1和STATE2的选择逻辑
            state1 = (buy2 + sell1) * trend_positive
            state2 = (buy3 + sell2) * trend_positive
            
            # 根据是否为长期趋势选择最终状态
            final_state = np.where(longtrend == 1, state2, state1)
            
            result['TREND_STATE'] = final_state
            
        except Exception as e:
            print(f"计算趋势判断失败: {e}")
            result['TREND_STATE'] = 0
            
        return result
    
    @staticmethod
    def calculate_20day_trend(data):
        """
        计算20天大趋势指标
        通达信公式: 20天大趋势: IF(LLV(趋势判断,20)=-1,1,0)
        参数:
            data: DataFrame, 包含TREND_STATE列的数据
        """
        result = data.copy()
        
        try:
            # 确保趋势判断指标存在
            if 'TREND_STATE' not in result.columns:
                result = TechnicalIndicators.calculate_trend_state(result)
            
            if 'TREND_STATE' not in result.columns:
                print("Warning: 无法计算TREND_STATE，20天大趋势设为0")
                result['20DAY_TREND'] = 0
                return result
            
            # 计算过去20天趋势判断的最低值
            trend_state = result['TREND_STATE']
            
            # 使用rolling window计算20天内的最小值
            llv_20 = trend_state.rolling(window=20, min_periods=1).min()
            
            # 如果最小值为-1，则20天大趋势为1，否则为0
            day20_trend = (llv_20 == -1).astype(int)
            
            result['20DAY_TREND'] = day20_trend
            
        except Exception as e:
            print(f"计算20天大趋势失败: {e}")
            result['20DAY_TREND'] = 0
            
        return result
    
    @staticmethod
    def calculate_pullback_signal(data):
        """
        计算回踩信号指标 (最终A线)
        通达信公式:
        HC_A1 := 目标点位 - CLOSE;
        HC_A2 := CLOSE - MA(CLOSE,30) * 0.98;
        HC_A3 := 趋势判断 != 0;
        HC_A4 := IF((CLOSE - MA(CLOSE,30) * 0.98) > 0, 1, 0);
        HC_AT1 := IF(CLOSE < MA(CLOSE,20), 1, 0);
        HC_AT := BARSLASTCOUNT(HC_AT1 != 0);
        HC_A6 := IF(HC_AT < 3 AND HC_AT != 0, 1, 0);
        HC_A7 := IF(20天大趋势 = 1, 1, 0);
        HC_FILTER := HC_A3 * HC_A4 * HC_A6 * HC_A7;
        HC_A5 := MIN(5, HC_A1 / HC_A2);
        A: IF(HC_FILTER = 1 AND HC_A5 > 1, HC_A5, 0);
        """
        result = data.copy()
        
        try:
            # 确保所有必要的指标存在
            required_indicators = {
                'TARGET_PRICE': TechnicalIndicators.calculate_target_price,
                'MA20': lambda df: TechnicalIndicators.calculate_ma(df, periods=[20]),
                'MA30': lambda df: TechnicalIndicators.calculate_ma(df, periods=[30]),
                'TREND_STATE': TechnicalIndicators.calculate_trend_state,
                '20DAY_TREND': TechnicalIndicators.calculate_20day_trend
            }
            
            # 检查并计算缺失的指标
            for indicator, calc_func in required_indicators.items():
                if indicator not in result.columns:
                    result = calc_func(result)
            
            # 再次验证所有指标都存在
            missing = [ind for ind in required_indicators.keys() if ind not in result.columns]
            if missing:
                print(f"Warning: 计算回踩信号缺少指标: {missing}")
                result['PULLBACK_SIGNAL'] = 0
                return result
            
            # 获取所需数据
            close = result['收盘']
            target_price = result['TARGET_PRICE']
            ma20 = result['MA20']
            ma30 = result['MA30']
            trend_state = result['TREND_STATE']
            day20_trend = result['20DAY_TREND']
            
            # 计算各个组件
            # HC_A1: 目标点位 - 收盘价 (上涨空间)
            hc_a1 = target_price - close
            
            # HC_A2: 收盘价 - MA30*0.98 (支撑距离)
            ma30_support = ma30 * 0.98
            hc_a2 = close - ma30_support
            
            # HC_A3: 趋势判断 != 0
            hc_a3 = (trend_state != 0).astype(int)
            
            # HC_A4: 收盘价是否高于MA30*0.98
            hc_a4 = (hc_a2 > 0).astype(int)
            
            # HC_AT1: 收盘价是否低于MA20
            hc_at1 = (close < ma20).astype(int)
            
            # HC_AT: 使用BARSLASTCOUNT计算连续低于MA20的天数
            hc_at = TechnicalIndicators.barslastcount(hc_at1)
            
            # HC_A6: 距离上次低于MA20是1-2天
            hc_a6 = ((hc_at < 3) & (hc_at != 0)).astype(int)
            
            # HC_A7: 20天大趋势=1
            hc_a7 = (day20_trend == 1).astype(int)
            
            # HC_FILTER: 所有过滤条件
            hc_filter = hc_a3 * hc_a4 * hc_a6 * hc_a7
            
            # HC_A5: 上涨空间与支撑距离的比值(上限5)
            # 避免除零错误
            hc_a5 = pd.Series(0.0, index=result.index)
            valid_mask = (hc_a2 > 0) & (hc_a1 > 0)
            hc_a5[valid_mask] = np.minimum(5, hc_a1[valid_mask] / hc_a2[valid_mask])
            
            # 最终信号: 所有条件满足且比值>1
            final_signal = pd.Series(0.0, index=result.index)
            signal_mask = (hc_filter == 1) & (hc_a5 > 1)
            final_signal[signal_mask] = hc_a5[signal_mask]
            
            result['PULLBACK_SIGNAL'] = final_signal
            
        except Exception as e:
            print(f"计算回踩信号失败: {e}")
            result['PULLBACK_SIGNAL'] = 0
            
        return result
    
    @staticmethod
    def calculate_big_trend_short_step_buy(data):
        """
        计算大趋势的短踩买点指标
        
        条件:
        1. 趋势判断 < 0 (TREND_STATE < 0, 强趋势卖出信号)
        2. ADX > 45
        3. 连续3天没创新高（T/T-1/T-2都低于max(T-3,T-4)，且T-3/T-4中最高者创200日新高）
        4. 当天的成交额是近3天的最低值
        5. 5天内只出现1次信号（去重机制）
        
        Args:
            data: DataFrame, 包含所需指标的数据
            
        Returns:
            添加了'BIG_TREND_SHORT_STEP_BUY'列的DataFrame
        """
        result = data.copy()
        
        try:
            # 检查必要的指标是否存在
            required_indicators = ['TREND_STATE', 'ADX', '最高', '成交额', 'NEW_HIGH_200']
            missing_indicators = [col for col in required_indicators if col not in result.columns]
            
            if missing_indicators:
                print(f"Warning: 计算大趋势短踩买点缺少必要指标: {missing_indicators}")
                result['BIG_TREND_SHORT_STEP_BUY'] = 0
                return result
            
            # 获取所需数据
            trend_state = result['TREND_STATE']
            adx = result['ADX']
            high = result['最高']
            volume_amount = result['成交额']
            new_high_200 = result['NEW_HIGH_200']
            
            # 条件1: 趋势判断 < 0 (强趋势卖出信号)
            condition1 = (trend_state < 0)
            
            # 条件2: ADX > 45
            condition2 = (adx > 45)
            
            # 条件3: 连续3天没创新高的复杂逻辑
            # T-4和T-3的最高价
            high_t_minus_4 = high.shift(4)
            high_t_minus_3 = high.shift(3)
            
            # T-4和T-3中的最大值作为参考高点
            reference_high = pd.concat([high_t_minus_4, high_t_minus_3], axis=1).max(axis=1)
            
            # 判断T-4和T-3哪天更高
            higher_day_is_t_minus_4 = high_t_minus_4 >= high_t_minus_3
            higher_day_is_t_minus_3 = high_t_minus_3 > high_t_minus_4
            
            # 检查更高的那天是否创200日新高
            new_high_t_minus_4 = new_high_200.shift(4)
            new_high_t_minus_3 = new_high_200.shift(3)
            
            # 更高的那天必须是200日新高
            higher_day_new_high = ((higher_day_is_t_minus_4 & (new_high_t_minus_4 == 1)) | 
                                   (higher_day_is_t_minus_3 & (new_high_t_minus_3 == 1)))
            
            # T、T-1、T-2都低于参考高点
            condition3_today = high < reference_high
            condition3_yesterday = high.shift(1) < reference_high
            condition3_day_before = high.shift(2) < reference_high
            
            # 最终条件3：连续3天低于参考高点 且 参考高点那天创200日新高
            condition3 = (condition3_today & condition3_yesterday & condition3_day_before & 
                         higher_day_new_high)
            
            # 条件4: 当天成交额是近3天的最低值
            # 计算包含当天在内的3天成交额的最小值
            volume_3days_min = volume_amount.rolling(window=3, min_periods=1).min()
            # 当天成交额等于3天内的最小值
            condition4 = (volume_amount == volume_3days_min)
            
            # 基础信号：前4个条件都满足
            basic_signal = (condition1 & condition2 & condition3 & condition4).astype(int)
            
            # 条件5: 5天内只出现1次信号（去重机制）
            final_signal = pd.Series(0, index=result.index)
            
            # 遍历每一天，应用5天去重规则
            signal_indices = basic_signal[basic_signal == 1].index
            
            for signal_date in signal_indices:
                # 获取当前信号日期的位置
                current_idx = result.index.get_loc(signal_date)
                
                # 检查前4天是否已有信号
                start_idx = max(0, current_idx - 4)
                recent_signals = final_signal.iloc[start_idx:current_idx]
                
                # 如果前4天没有信号，则当天可以出信号
                if recent_signals.sum() == 0:
                    final_signal.iloc[current_idx] = 1
            
            result['BIG_TREND_SHORT_STEP_BUY'] = final_signal
            
        except Exception as e:
            print(f"计算大趋势短踩买点失败: {e}")
            result['BIG_TREND_SHORT_STEP_BUY'] = 0
            
        return result
    
    @staticmethod
    def get_all_available_indicators():
        """
        自动发现并返回所有可用的技术指标名称
        通过调用calculate_all方法并检查返回的DataFrame列名来实现
        """
        try:
            # 创建一个示例数据来测试calculate_all方法
            # 使用足够的数据点以确保所有指标都能计算
            dates = pd.date_range(start='2020-01-01', end='2024-01-01', freq='D')
            n_points = len(dates)
            
            # 创建模拟的股票数据
            np.random.seed(42)  # 确保结果可重复
            
            # 生成模拟价格数据（随机游走模式）
            base_price = 100
            returns = np.random.normal(0, 0.02, n_points)  # 日收益率
            prices = [base_price]
            for ret in returns[1:]:
                prices.append(prices[-1] * (1 + ret))
            
            # 生成OHLC数据
            sample_data = pd.DataFrame({
                '开盘': [p * np.random.uniform(0.98, 1.02) for p in prices],
                '最高': [p * np.random.uniform(1.00, 1.05) for p in prices],
                '最低': [p * np.random.uniform(0.95, 1.00) for p in prices],
                '收盘': prices,
                '成交量': [np.random.randint(1000000, 10000000) for _ in range(n_points)],
                '成交额': [np.random.randint(100000000, 1000000000) for _ in range(n_points)]
            }, index=dates)
            
            # 确保价格逻辑一致性（最高>=开盘,收盘；最低<=开盘,收盘）
            for i in range(len(sample_data)):
                open_price = sample_data.iloc[i]['开盘']
                close_price = sample_data.iloc[i]['收盘']
                sample_data.iloc[i, sample_data.columns.get_loc('最高')] = max(
                    sample_data.iloc[i]['最高'], open_price, close_price
                )
                sample_data.iloc[i, sample_data.columns.get_loc('最低')] = min(
                    sample_data.iloc[i]['最低'], open_price, close_price
                )
            
            # 调用calculate_all方法
            result = TechnicalIndicators.calculate_all(sample_data)
            
            # 提取所有非原始数据的列名作为指标
            original_columns = ['开盘', '最高', '最低', '收盘', '成交量', '成交额']
            all_indicators = []
            
            for col in result.columns:
                if col not in original_columns:
                    all_indicators.append(col)
            
            # 添加原始数据列（在策略中也可能用到）
            all_indicators.extend(original_columns)
            
            # 排序并返回
            all_indicators.sort()
            
            print(f"自动发现了 {len(all_indicators)} 个指标")
            return all_indicators
            
        except Exception as e:
            print(f"自动发现指标时出错: {e}")
            # 如果自动发现失败，返回一个基本的指标列表
            return [
                '开盘', '最高', '最低', '收盘', '成交量', '成交额',
                'MA5', 'MA20', 'MA30', 'MA60', 'MA200',
                'ADX', 'DMP', 'DMN', 'ATR', 'STDBIAS', 'BASICTREND',
                'ADX_CHANGE', 'MOMENTUM_UPPER', 'MOMENTUM_STOP',
                'BREAKTHROUGH_SIGNAL', 'NEW_HIGH_250', 'AO', 'AO持续天数',
                'PULLBACK_250', '首次突破信号', '二次突破信号',
                '启动突破信号', 'TARGET_PRICE', 'NEW_HIGH_200',
                'MA30_RATIO', '回踩MA30', '近期新高次数', '33信号',
                '趋势动量回踩', 'MA30低'
            ]

    @staticmethod
    def test_volume_ma5_percentile_performance():
        """
        测试成交额MA5分位数计算性能
        """
        import time
        
        print("成交额MA5分位数计算性能测试")
        print("=" * 50)
        
        # 生成测试数据
        test_sizes = [100, 500, 1000, 2000]
        
        for size in test_sizes:
            print(f"\n测试数据量: {size} 个数据点")
            
            # 生成模拟数据
            np.random.seed(42)
            base_amount = 1e8
            amounts = []
            for i in range(size):
                # 生成随机波动的成交额
                change = np.random.normal(0, 0.1)
                amount = base_amount * (1 + 0.1 * np.sin(i * 0.1) + change)
                amounts.append(max(amount, base_amount * 0.1))
            
            dates = pd.date_range(start='2020-01-01', periods=size, freq='D')
            test_data = pd.DataFrame({'成交额': amounts}, index=dates)
            
            # 测试性能
            start_time = time.time()
            
            try:
                result = TechnicalIndicators.calculate_volume_ma5_percentile(test_data)
                end_time = time.time()
                
                calculation_time = end_time - start_time
                valid_count = result['成交额MA5分位数'].dropna().shape[0]
                
                print(f"  计算时间: {calculation_time:.4f} 秒")
                print(f"  有效分位数数量: {valid_count}")
                print(f"  平均每个数据点: {calculation_time/size*1000:.2f} 毫秒")
                
                # 显示一些结果样本
                percentiles = result['成交额MA5分位数'].dropna()
                if len(percentiles) > 0:
                    print(f"  分位数范围: {percentiles.min():.1f}% - {percentiles.max():.1f}%")
                    print(f"  分位数均值: {percentiles.mean():.1f}%")
                
            except Exception as e:
                print(f"  计算失败: {e}")
        
        print("\n性能测试完成！")
        return True

    @staticmethod
    def calculate_momentum_5d(data):
        """
        计算5日动能指标
        
        动能公式：sum(成交额 * 涨跌幅, 5)
        
        Args:
            data: DataFrame, 包含成交额和涨跌幅列的股票数据
            
        Returns:
            DataFrame: 添加了MOMENTUM_5D列的数据
        """
        result = data.copy()
        
        try:
            # 检查必要的列
            required_cols = ['成交额', '涨跌幅']
            missing_cols = [col for col in required_cols if col not in result.columns]
            
            if missing_cols:
                print(f"Warning: 计算5日动能缺少必要列: {missing_cols}")
                result['MOMENTUM_5D'] = 0
                return result
            
            # 计算每日动能贡献值 = 成交额 * 涨跌幅 
            # 涨跌幅除以100是因为数据中涨跌幅是百分比形式（如2.5表示2.5%）
            # 处理NaN值：如果涨跌幅为NaN，则当日动能贡献为0
            momentum_daily = result['成交额'] * result['涨跌幅'].fillna(0) / 100
            
            # 5日滚动求和，最小期数为1（即使不足5天也计算）
            result['MOMENTUM_5D'] = momentum_daily.rolling(
                window=5, min_periods=1
            ).sum()
            
            # 对于全部都是NaN涨跌幅的情况，动能设为0而不是NaN
            result['MOMENTUM_5D'] = result['MOMENTUM_5D'].fillna(0)
            
            return result
            
        except Exception as e:
            print(f"Error: 计算5日动能时出错: {e}")
            result['MOMENTUM_5D'] = 0
            return result

    @staticmethod
    def calculate_technical_score(daily_data, weekly_data=None):
        """
        计算技术评分指标
        
        评分规则（总分50分）：
        - 日线评分（15分）：趋势判断5分 + ADX评分最高10分
        - 周线评分（15分）：周线趋势5分 + 周线ADX最高10分  
        - 成交额评分（10分）：>5亿得5分 + 前100得5分
        - 其他指标（10分）：STDBIAS<2得5分 + RPS>90得5分
        
        Args:
            daily_data: DataFrame, 日线数据，包含所需指标
            weekly_data: DataFrame, 周线数据，可选
            
        Returns:
            DataFrame: 添加了TECHNICAL_SCORE及各项明细评分列的数据
        """
        result = daily_data.copy()
        
        try:
            # 检查必要的日线指标
            required_daily = ['TREND_STATE', 'ADX', '成交额', 'AMOUNT_RANK', 'STDBIAS', 'RPS_RANK']
            missing_daily = [col for col in required_daily if col not in result.columns]
            
            if missing_daily:
                print(f"Warning: 技术评分缺少日线指标: {missing_daily}")
                # 初始化所有评分列
                result['TECHNICAL_SCORE'] = 0
                result['DAILY_TREND_SCORE'] = 0
                result['DAILY_ADX_SCORE'] = 0
                result['WEEKLY_TREND_SCORE'] = 0
                result['WEEKLY_ADX_SCORE'] = 0
                result['AMOUNT_SCORE'] = 0
                result['OTHER_SCORE'] = 0
                return result
            
            # 获取日线数据
            trend_state = result['TREND_STATE']
            adx = result['ADX']
            amount = result['成交额']
            amount_rank = result['AMOUNT_RANK']
            stdbias = result['STDBIAS']
            rps_rank = result['RPS_RANK']
            
            # 1. 日线趋势判断评分（5分）
            daily_trend_score = (trend_state != 0).astype(int) * 5
            
            # 2. 日线ADX评分（最高10分，需满足趋势判断!=0）
            daily_adx_score = pd.Series(0, index=result.index)
            # 只有在趋势判断!=0时才给ADX评分
            valid_trend_mask = (trend_state != 0)
            
            # ADX在20-30之间：5分
            adx_20_30_mask = valid_trend_mask & (adx >= 20) & (adx < 30)
            daily_adx_score.loc[adx_20_30_mask] = 5
            
            # ADX在30-40之间：10分
            adx_30_40_mask = valid_trend_mask & (adx >= 30) & (adx <= 40)
            daily_adx_score.loc[adx_30_40_mask] = 10
            
            # 3. 周线评分（最高15分）
            weekly_trend_score = pd.Series(0, index=result.index)
            weekly_adx_score = pd.Series(0, index=result.index)
            
            if weekly_data is not None:
                # 检查周线必要指标
                required_weekly = ['TREND_STATE', 'ADX']
                if all(col in weekly_data.columns for col in required_weekly):
                    # 将日线数据与周线数据对齐
                    aligned_weekly = TechnicalIndicators._align_weekly_to_daily(result.index, weekly_data)
                    
                    if aligned_weekly is not None:
                        weekly_trend_state = aligned_weekly['TREND_STATE']
                        weekly_adx = aligned_weekly['ADX']
                        
                        # 周线趋势判断评分（5分）
                        weekly_trend_score = (weekly_trend_state != 0).astype(int) * 5
                        
                        # 周线ADX评分（最高10分，需满足周线趋势判断!=0）
                        weekly_valid_trend_mask = (weekly_trend_state != 0)
                        
                        # 周线ADX在20-30之间：5分
                        weekly_adx_20_30_mask = weekly_valid_trend_mask & (weekly_adx >= 20) & (weekly_adx < 30)
                        weekly_adx_score.loc[weekly_adx_20_30_mask] = 5
                        
                        # 周线ADX在30-40之间：10分
                        weekly_adx_30_40_mask = weekly_valid_trend_mask & (weekly_adx >= 30) & (weekly_adx <= 40)
                        weekly_adx_score.loc[weekly_adx_30_40_mask] = 10
            
            # 4. 成交额评分（最高10分）
            amount_score = pd.Series(0, index=result.index)
            
            # 成交额大于5亿：5分
            amount_5yi_mask = (amount > 5e8)
            amount_score.loc[amount_5yi_mask] += 5
            
            # 成交额排名前100（AMOUNT_RANK <= 100且>0）：5分
            amount_top100_mask = (amount_rank <= 100) & (amount_rank > 0)
            amount_score.loc[amount_top100_mask] += 5
            
            # 5. 其他指标评分（最高10分）
            other_score = pd.Series(0, index=result.index)
            
            # STDBIAS < 2：5分
            stdbias_mask = (stdbias < 2)
            other_score.loc[stdbias_mask] += 5
            
            # RPS > 90：5分（注意RPS_RANK是0-100的分值）
            rps_mask = (rps_rank > 90)
            other_score.loc[rps_mask] += 5
            
            # 计算总分
            technical_score = (daily_trend_score + daily_adx_score + 
                             weekly_trend_score + weekly_adx_score + 
                             amount_score + other_score)
            
            # 保存各项评分到结果中
            result['DAILY_TREND_SCORE'] = daily_trend_score
            result['DAILY_ADX_SCORE'] = daily_adx_score
            result['WEEKLY_TREND_SCORE'] = weekly_trend_score
            result['WEEKLY_ADX_SCORE'] = weekly_adx_score
            result['AMOUNT_SCORE'] = amount_score
            result['OTHER_SCORE'] = other_score
            result['TECHNICAL_SCORE'] = technical_score
            
        except Exception as e:
            print(f"计算技术评分失败: {e}")
            # 发生错误时初始化所有列为0
            result['TECHNICAL_SCORE'] = 0
            result['DAILY_TREND_SCORE'] = 0
            result['DAILY_ADX_SCORE'] = 0
            result['WEEKLY_TREND_SCORE'] = 0
            result['WEEKLY_ADX_SCORE'] = 0
            result['AMOUNT_SCORE'] = 0
            result['OTHER_SCORE'] = 0
        
        return result
    
    @staticmethod
    def _align_weekly_to_daily(daily_index, weekly_data):
        """
        将周线数据对齐到日线数据的索引
        
        Args:
            daily_index: 日线数据的DatetimeIndex
            weekly_data: 周线DataFrame
            
        Returns:
            DataFrame: 对齐后的周线数据，索引与daily_index相同
        """
        try:
            if weekly_data is None or weekly_data.empty:
                return None
                
            # 确保索引都是DatetimeIndex
            if not isinstance(daily_index, pd.DatetimeIndex):
                daily_index = pd.to_datetime(daily_index)
            if not isinstance(weekly_data.index, pd.DatetimeIndex):
                weekly_data.index = pd.to_datetime(weekly_data.index)
            
            # 对于每个日期，找到最近的周线数据（向前填充）
            aligned_data = weekly_data.reindex(daily_index, method='ffill')
            
            return aligned_data
            
        except Exception as e:
            print(f"周线数据对齐失败: {e}")
            return None
