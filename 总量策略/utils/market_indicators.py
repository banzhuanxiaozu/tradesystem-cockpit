import pandas as pd
import numpy as np
import os
from typing import Dict, List, Tuple, Any, Optional
import logging
from datetime import datetime
import glob
import time
import pickle
from tqdm import tqdm

class MarketIndicators:
    """市场整体指标计算类"""
    _pickle_cache: Dict[str, tuple[float, Any]] = {}

    def __init__(self, data_dir: str):
        """
        初始化市场指标计算器

        参数:
        data_dir: str, 数据目录的路径
        """
        self.data_dir = data_dir
        self.market_structure_dir = os.path.join(data_dir, "market_structure")
        self.industry_dir = os.path.join(data_dir, "industry")
        self.processed_dir = os.path.join(data_dir, "processed")
        self.weekly_dir = os.path.join(data_dir, "weekly")
        self.market_indicators_dir = os.path.join(data_dir, 'market_indicators')
        self.logger = self._setup_logger()

        # 确保市场指标目录存在
        if not os.path.exists(self.market_indicators_dir):
            os.makedirs(self.market_indicators_dir)

        # 设置指数策略目录路径（用于读取市场风格数据）
        parent_dir = os.path.dirname(os.path.dirname(self.data_dir))
        self.index_strategy_dir = os.path.join(parent_dir, "指数策略")
        self.market_style_dir = os.path.join(self.index_strategy_dir, "market_style_results")

    @classmethod
    def _load_pickle_cached(cls, file_path: str):
        """Load pickle data with simple mtime-aware caching to avoid repeated disk I/O."""
        if not file_path or not os.path.exists(file_path):
            return None

        try:
            mtime = os.path.getmtime(file_path)
        except OSError:
            return None

        cached = cls._pickle_cache.get(file_path)
        if cached and cached[0] == mtime:
            return cached[1]

        logger = logging.getLogger('MarketIndicators')
        try:
            data = pd.read_pickle(file_path)
            cls._pickle_cache[file_path] = (mtime, data)
            return data
        except Exception as exc:
            logger.warning("读取pickle文件失败 %s: %s，尝试兼容加载", file_path, exc)
            try:
                data = cls._load_pickle_with_numpy_compat(file_path)
                cls._pickle_cache[file_path] = (mtime, data)
                logger.info("兼容模式读取成功 %s", file_path)
                return data
            except Exception as compat_exc:
                logger.error("兼容模式读取pickle失败 %s: %s", file_path, compat_exc)
                return None

    @staticmethod
    def _load_pickle_with_numpy_compat(file_path: str):
        """读取因 numpy 版本差异导致路径变化的 pickle（将 numpy._core.* 映射到 numpy.core.*）。"""
        class NumpyCompatUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module.startswith('numpy._core'):
                    module = module.replace('numpy._core', 'numpy.core', 1)
                return super().find_class(module, name)

        with open(file_path, 'rb') as f:
            return NumpyCompatUnpickler(f).load()

    def _read_pickle(self, file_path: str):
        return self._load_pickle_cached(file_path)
    
    def _setup_logger(self):
        """设置日志记录器"""
        logger = logging.getLogger('MarketIndicators')
        logger.setLevel(logging.INFO)
        
        # 创建控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        return logger
    
    @staticmethod
    def calculate_kama(data: pd.Series, period: int = 10, fast_sc: float = 2, slow_sc: float = 30) -> pd.Series:
        """
        计算考夫曼自适应移动平均线 (KAMA)
        
        Args:
            data: 价格序列
            period: ER计算周期，默认10
            fast_sc: 快速平滑常数，默认2 (对应2日EMA)
            slow_sc: 慢速平滑常数，默认30 (对应30日EMA)
        
        Returns:
            pd.Series: KAMA序列
        """
        if len(data) < period + 1:
            return pd.Series(index=data.index, dtype=float)
        
        # 转换平滑常数
        fast_sc = 2.0 / (fast_sc + 1.0)
        slow_sc = 2.0 / (slow_sc + 1.0)
        
        # 计算效率比率 (ER)
        change = np.abs(data.diff(period))  # period期间的净变化
        volatility = np.abs(data.diff()).rolling(window=period).sum()  # period期间的波动总和
        
        # 避免除零
        er = change / volatility
        er = er.fillna(0)
        
        # 计算平滑常数 (SC)
        sc = np.square(er * (fast_sc - slow_sc) + slow_sc)
        
        # 计算KAMA
        kama = pd.Series(index=data.index, dtype=float)
        
        # 初始值设为第一个有效值
        first_valid_idx = period
        if first_valid_idx < len(data):
            kama.iloc[first_valid_idx] = data.iloc[first_valid_idx]
        
        # 递推计算KAMA
        for i in range(first_valid_idx + 1, len(data)):
            if pd.notna(sc.iloc[i]) and pd.notna(kama.iloc[i-1]):
                kama.iloc[i] = kama.iloc[i-1] + sc.iloc[i] * (data.iloc[i] - kama.iloc[i-1])
            else:
                kama.iloc[i] = kama.iloc[i-1]
        
        return kama
    
    @staticmethod
    def calculate_macd(data: pd.Series, fast_period: int = 12, slow_period: int = 26, signal_period: int = 9) -> dict:
        """
        计算MACD指标
        
        Args:
            data: 价格序列
            fast_period: 快线EMA周期，默认12
            slow_period: 慢线EMA周期，默认26  
            signal_period: 信号线EMA周期，默认9
        
        Returns:
            dict: 包含MACD线、信号线、柱状图的字典
        """
        if len(data) < slow_period:
            return {
                'macd': pd.Series(index=data.index, dtype=float),
                'signal': pd.Series(index=data.index, dtype=float),
                'histogram': pd.Series(index=data.index, dtype=float)
            }
        
        # 计算快线EMA和慢线EMA
        fast_ema = data.ewm(span=fast_period).mean()
        slow_ema = data.ewm(span=slow_period).mean()
        
        # 计算MACD线 (DIF)
        macd_line = fast_ema - slow_ema
        
        # 计算信号线 (DEA)
        signal_line = macd_line.ewm(span=signal_period).mean()
        
        # 计算MACD柱状图 (MACD - Signal)
        histogram = macd_line - signal_line
        
        return {
            'macd': macd_line,
            'signal': signal_line,
            'histogram': histogram
        }
    
    @staticmethod
    def _calculate_daily_amounts(stock_data_dict: Dict[str, pd.DataFrame], trend_only: bool = False) -> pd.Series:
        """
        (内部辅助函数) 计算每日总成交额或趋势成交额 (已优化)

        Args:
            stock_data_dict: 预加载的股票数据字典
            trend_only: 是否只计算趋势股票 (BASICTREND > 0)

        Returns:
            pd.Series: 索引为日期，值为成交额
        """
        print(f"开始计算每日{'趋势' if trend_only else '总'}成交额 (优化版)...")
        all_stock_data_list = []
        required_cols = ['成交额']
        if trend_only:
            required_cols.append('BASICTREND')

        # 改用简单循环准备列表，避免多线程开销
        for stock_code, df in tqdm(stock_data_dict.items(), desc=f"准备{'趋势' if trend_only else '总'}额数据"):
            if df is None or df.empty or not all(col in df.columns for col in required_cols):
                continue

            temp_df = df[required_cols].copy()
            temp_df['date'] = pd.to_datetime(temp_df.index)
            all_stock_data_list.append(temp_df)

        if not all_stock_data_list:
            print(f"警告: 没有有效的股票数据用于计算{'趋势' if trend_only else '总'}成交额。")
            return pd.Series(dtype=float)

        print("合并数据...")
        combined_df = pd.concat(all_stock_data_list, ignore_index=True)
        del all_stock_data_list
        import gc
        gc.collect()

        print("过滤和计算...")
        # 确保成交额是数值
        combined_df['成交额'] = pd.to_numeric(combined_df['成交额'], errors='coerce')

        if trend_only:
            # 确保 BASICTREND 也是数值或可以比较的类型
            try:
                combined_df['BASICTREND'] = pd.to_numeric(combined_df['BASICTREND'], errors='coerce')
                # 使用 .loc 避免 SettingWithCopyWarning
                combined_df = combined_df.loc[combined_df['BASICTREND'] > 0].copy()
            except Exception as e:
                 print(f"警告: 处理 BASICTREND 列时出错: {e}。可能影响趋势计算。")
                 # 根据需要决定是否在这里返回空 Series 或继续尝试

        # 按日期分组求和 (丢弃成交额为 NaN 的行)
        daily_amount = combined_df.dropna(subset=['成交额']).groupby('date')['成交额'].sum()
        del combined_df # 及时释放内存
        gc.collect()

        print(f"每日{'趋势' if trend_only else '总'}成交额计算完成。")
        return daily_amount.sort_index() # 确保按日期排序

    @staticmethod
    def calculate_trend_liquidity(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
        """
        计算趋势个股流动性指标 (已优化，调用辅助函数)

        Args:
            stock_data_dict: 字典，键为股票代码，值为包含该股票数据的DataFrame

        Returns:
            pd.Series: 每个交易日趋势个股的总成交额
        """
        return MarketIndicators._calculate_daily_amounts(stock_data_dict, trend_only=True)

    @staticmethod
    def calculate_trend_industry_count(market_structure_df: pd.DataFrame) -> pd.Series:
        """计算每日趋势成交额大于100亿的行业数量"""
        result = {}
        print("\n计算趋势行业数量...")  # 只保留一条开始提示
        
        # 使用 .loc 避免 SettingWithCopyWarning
        market_structure_df = market_structure_df.copy()
        market_structure_df['date'] = pd.to_datetime(market_structure_df['date'])

        # 尝试向量化操作
        threshold = 10000000000
        try:
            # 定义一个函数来计算满足条件的行业数量
            def count_high_liquidity(amounts_dict):
                if not isinstance(amounts_dict, dict):
                    return 0 # 或者返回 np.nan
                return sum(1 for amount in amounts_dict.values() if pd.notna(amount) and amount > threshold)

            # 使用 apply 应用该函数
            # 确保 industry_amounts 列存在
            if 'industry_amounts' in market_structure_df.columns:
                 result_series = market_structure_df.set_index('date')['industry_amounts'].apply(count_high_liquidity)
                 result_series.sort_index(inplace=True)
                 print(f"\n最近5个交易日的趋势行业数量 (优化版):")
                 print(result_series.tail())
                 return result_series
            else:
                 print("错误: market_structure_df 中缺少 'industry_amounts' 列")
                 return pd.Series(dtype=int)

        except Exception as e:
             print(f"向量化计算趋势行业数量时出错: {e}，回退到迭代方法")
             # 回退到原始迭代方法
             for _, row in market_structure_df.iterrows():
                 date = row['date']
                 industry_amounts = row['industry_amounts']
                 if not isinstance(industry_amounts, dict):
                      count = 0
                 else:
                      count = sum(1 for amount in industry_amounts.values() if pd.notna(amount) and amount > threshold)
                 result[date] = count
             result_series = pd.Series(result)
             result_series.sort_index(inplace=True)
             print(f"\n最近5个交易日的趋势行业数量 (迭代):")
             print(result_series.tail())
             return result_series

    def load_stock_data(self) -> Dict[str, pd.DataFrame]:
        """加载所有股票数据"""
        self.logger.info("开始加载股票数据...")
        stock_data = {}
        stock_files = [f for f in os.listdir(self.processed_dir) if f.endswith('_daily.pkl')]
        
        for file in stock_files:
            stock_code = file.replace('_daily.pkl', '')
            file_path = os.path.join(self.processed_dir, file)
            try:
                df = pd.read_pickle(file_path)
                stock_data[stock_code] = df
            except Exception as e:
                self.logger.error(f"读取{stock_code}数据时出错: {e}")
        
        self.logger.info(f"成功加载 {len(stock_data)} 只股票的数据")
        return stock_data
    
    def calculate_trend_liquidity_ratio(self, stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
        """
        计算趋势流动性比例指标 (已优化)
        """
        print("开始计算趋势流动性比例 (优化版)...")
        # 计算趋势个股流动性
        trend_liquidity = self.calculate_trend_liquidity(stock_data_dict)

        # 计算每日总成交额
        total_amount = self._calculate_daily_amounts(stock_data_dict, trend_only=False)

        # 确保两个Series使用相同的索引
        common_dates = total_amount.index.intersection(trend_liquidity.index)
        if common_dates.empty:
             self.logger.warning("趋势流动性和总成交额没有共同日期，无法计算比例。")
             return pd.Series(dtype=float)

        # 使用 reindex 确保对齐，即使某个 Series 在某些日期没有数据
        trend_liquidity = trend_liquidity.reindex(common_dates, fill_value=0)
        total_amount = total_amount.reindex(common_dates, fill_value=0)

        # 计算比例 (添加除零检查)
        ratio = pd.Series(np.nan, index=common_dates) # 初始化为 NaN
        # 使用向量化计算，避免循环
        # 只有在 total_amount > 0 时才进行计算
        mask = total_amount > 0
        # 使用 .loc 防止 SettingWithCopyWarning
        ratio.loc[mask] = (trend_liquidity.loc[mask] / total_amount.loc[mask]) * 100

        # 记录总成交额为0或负数的情况
        zero_or_neg_mask = ~mask
        if zero_or_neg_mask.any():
             # 确保索引是 DatetimeIndex 以便使用 strftime
             if isinstance(common_dates, pd.DatetimeIndex):
                 zero_dates = common_dates[zero_or_neg_mask].strftime('%Y-%m-%d').tolist()
                 self.logger.warning(f"以下日期总成交额为0或无效，无法计算比例: {', '.join(zero_dates[:5])}{'...' if len(zero_dates) > 5 else ''}")
             else:
                 self.logger.warning(f"存在总成交额为0或无效的日期，但日期索引类型不是 DatetimeIndex，无法格式化输出。")

        # 添加调试信息
        last_dates = sorted(common_dates)[-5:]
        self.logger.info(f"计算趋势流动性比例 - 最后5天数据:")
        debug_df = pd.DataFrame({
             'Trend': trend_liquidity.reindex(last_dates),
             'Total': total_amount.reindex(last_dates),
             'Ratio': ratio.reindex(last_dates)
        })
        # 使用更健壮的方式处理可能的非数值类型
        try:
            log_output = debug_df.to_string(float_format='%.2f')
        except TypeError:
            log_output = debug_df.to_string()
        self.logger.info(f"\n{log_output}")


        print("趋势流动性比例计算完成。")
        return ratio
    
    def calculate_trend_liquidity_ratio_kama(self, stock_data_dict: Dict[str, pd.DataFrame] = None, 
                                           trend_liquidity_ratio: pd.Series = None,
                                           period: int = 10, fast_sc: float = 2, slow_sc: float = 30) -> pd.Series:
        """
        计算趋势流动性比例的KAMA指标
        
        Args:
            stock_data_dict: 股票数据字典（如果trend_liquidity_ratio为None则使用此参数计算）
            trend_liquidity_ratio: 预计算的趋势流动性比例数据（可选）
            period: KAMA的ER计算周期，默认10
            fast_sc: 快速平滑常数，默认2
            slow_sc: 慢速平滑常数，默认30
        
        Returns:
            pd.Series: 趋势流动性比例的KAMA
        """
        print("开始计算趋势流动性比例KAMA...")
        
        # 如果没有提供预计算的ratio数据，则计算它
        if trend_liquidity_ratio is None:
            if stock_data_dict is None:
                print("错误: 必须提供stock_data_dict或trend_liquidity_ratio")
                return pd.Series(dtype=float)
            trend_liquidity_ratio = self.calculate_trend_liquidity_ratio(stock_data_dict)
        
        if trend_liquidity_ratio.empty:
            print("警告: 趋势流动性比例为空，无法计算KAMA")
            return pd.Series(dtype=float)
        
        # 计算KAMA
        kama = self.calculate_kama(trend_liquidity_ratio, period=period, fast_sc=fast_sc, slow_sc=slow_sc)
        
        print("趋势流动性比例KAMA计算完成。")
        return kama
    
    def calculate_trend_liquidity_ratio_kama_incremental(self, stock_data_dict: Dict[str, pd.DataFrame] = None,
                                                       trend_liquidity_ratio: pd.Series = None,
                                                       force_recalculate=False,
                                                       period: int = 10, fast_sc: float = 2, slow_sc: float = 30) -> pd.Series:
        """
        增量计算趋势流动性比例的KAMA指标
        """
        self.logger.info("开始趋势流动性比例KAMA增量计算...")
        
        # 尝试加载现有数据
        existing_data = self.load_trend_liquidity_ratio_kama(use_latest=True)
        
        if force_recalculate or existing_data is None or existing_data.empty:
            # 强制重算或没有现有数据，进行全量计算
            self.logger.info("执行趋势流动性比例KAMA全量计算...")
            return self.calculate_trend_liquidity_ratio_kama(stock_data_dict, trend_liquidity_ratio, period, fast_sc, slow_sc)
        
        # 获取依赖数据（趋势流动性比例）
        if trend_liquidity_ratio is None:
            if stock_data_dict is None:
                self.logger.warning("无法获取趋势流动性比例数据进行增量计算")
                return existing_data
            # 如果没有预计算的比例数据，需要获取最新的比例数据进行增量计算
            current_ratio_data = self.load_trend_liquidity_ratio(use_latest=True)
            if current_ratio_data is None or current_ratio_data.empty:
                self.logger.warning("无法加载趋势流动性比例数据")
                return existing_data
            trend_liquidity_ratio = current_ratio_data
        
        # 获取现有数据的最新日期
        existing_latest_date = existing_data.index.max()
        
        # 获取比例数据的最新日期  
        ratio_latest_date = trend_liquidity_ratio.index.max()
        
        # 如果比例数据没有新的日期，直接返回现有数据
        # 注意：对于盘中更新，即使日期相同也需要更新当天数据
        if ratio_latest_date < existing_latest_date:
            self.logger.info("趋势流动性比例KAMA数据已是最新，无需更新")
            return existing_data
        elif ratio_latest_date == existing_latest_date:
            self.logger.info("趋势流动性比例KAMA数据日期相同，为支持盘中更新将重新计算当天数据")
        
        # 获取需要更新的日期范围
        # 为了正确计算KAMA，需要足够的历史数据
        need_history_days = max(period * 3, 50)  # 确保有足够的历史数据
        start_date = existing_latest_date - pd.Timedelta(days=need_history_days)
        
        # 获取所需的比例数据
        ratio_data_for_kama = trend_liquidity_ratio[trend_liquidity_ratio.index >= start_date]
        
        if ratio_data_for_kama.empty:
            self.logger.warning("没有足够的比例数据进行KAMA增量计算")
            return existing_data
        
        # 计算完整的KAMA（包含历史部分）
        full_kama = self.calculate_kama(ratio_data_for_kama, period=period, fast_sc=fast_sc, slow_sc=slow_sc)
        
        if full_kama.empty:
            self.logger.warning("KAMA计算失败")
            return existing_data
        
        # 只保留新增的数据部分，与现有数据合并
        new_kama_data = full_kama[full_kama.index > existing_latest_date]
        
        if new_kama_data.empty:
            self.logger.info("没有新的KAMA数据需要添加")
            return existing_data
        
        # 合并数据
        updated_data = pd.concat([existing_data, new_kama_data]).sort_index()
        
        self.logger.info(f"趋势流动性比例KAMA增量计算完成，新增 {len(new_kama_data)} 个数据点")
        return updated_data
    
    def calculate_trend_liquidity_ratio_kama_macd(self, stock_data_dict: Dict[str, pd.DataFrame] = None,
                                                kama_data: pd.Series = None,
                                                fast_period: int = 12, slow_period: int = 26, signal_period: int = 9) -> dict:
        """
        计算趋势流动性比例KAMA的MACD指标
        
        Args:
            stock_data_dict: 股票数据字典（如果kama_data为None则使用此参数计算）
            kama_data: 预计算的KAMA数据（可选）
            fast_period: MACD快线周期，默认12
            slow_period: MACD慢线周期，默认26
            signal_period: MACD信号线周期，默认9
        
        Returns:
            dict: 包含MACD线、信号线、柱状图的字典
        """
        print("开始计算趋势流动性比例KAMA的MACD...")
        
        # 如果没有提供预计算的KAMA数据，则计算它
        if kama_data is None:
            if stock_data_dict is None:
                print("错误: 必须提供stock_data_dict或kama_data")
                return {
                    'macd': pd.Series(dtype=float),
                    'signal': pd.Series(dtype=float),
                    'histogram': pd.Series(dtype=float)
                }
            kama_data = self.calculate_trend_liquidity_ratio_kama(stock_data_dict)
        
        if kama_data.empty:
            print("警告: KAMA数据为空，无法计算MACD")
            return {
                'macd': pd.Series(dtype=float),
                'signal': pd.Series(dtype=float),
                'histogram': pd.Series(dtype=float)
            }
        
        # 计算MACD
        macd_result = self.calculate_macd(kama_data, fast_period=fast_period, 
                                        slow_period=slow_period, signal_period=signal_period)
        
        print("趋势流动性比例KAMA的MACD计算完成。")
        return macd_result
    
    def calculate_trend_liquidity_ratio_kama_macd_incremental(self, stock_data_dict: Dict[str, pd.DataFrame] = None,
                                                            kama_data: pd.Series = None,
                                                            force_recalculate=False,
                                                            fast_period: int = 12, slow_period: int = 26, signal_period: int = 9) -> dict:
        """
        增量计算趋势流动性比例KAMA的MACD指标
        """
        self.logger.info("开始趋势流动性比例KAMA-MACD增量计算...")
        
        # 尝试加载现有数据
        existing_macd = self.load_trend_liquidity_ratio_kama_macd(use_latest=True)
        existing_signal = self.load_trend_liquidity_ratio_kama_signal(use_latest=True)
        existing_histogram = self.load_trend_liquidity_ratio_kama_histogram(use_latest=True)
        
        if (force_recalculate or existing_macd is None or existing_macd.empty or
            existing_signal is None or existing_signal.empty or
            existing_histogram is None or existing_histogram.empty):
            # 强制重算或没有现有数据，进行全量计算
            self.logger.info("执行趋势流动性比例KAMA-MACD全量计算...")
            return self.calculate_trend_liquidity_ratio_kama_macd(stock_data_dict, kama_data, fast_period, slow_period, signal_period)
        
        # 获取依赖数据（KAMA数据）
        if kama_data is None:
            if stock_data_dict is None:
                self.logger.warning("无法获取KAMA数据进行增量计算")
                return {
                    'macd': existing_macd,
                    'signal': existing_signal,
                    'histogram': existing_histogram
                }
            # 如果没有预计算的KAMA数据，需要获取最新的KAMA数据进行增量计算
            current_kama_data = self.load_trend_liquidity_ratio_kama(use_latest=True)
            if current_kama_data is None or current_kama_data.empty:
                self.logger.warning("无法加载KAMA数据")
                return {
                    'macd': existing_macd,
                    'signal': existing_signal,
                    'histogram': existing_histogram
                }
            kama_data = current_kama_data
        
        # 获取现有数据的最新日期
        existing_latest_date = existing_macd.index.max()
        
        # 获取KAMA数据的最新日期  
        kama_latest_date = kama_data.index.max()
        
        # 如果KAMA数据没有新的日期，直接返回现有数据
        # 注意：对于盘中更新，即使日期相同也需要更新当天数据
        if kama_latest_date < existing_latest_date:
            self.logger.info("趋势流动性比例KAMA-MACD数据已是最新，无需更新")
            return {
                'macd': existing_macd,
                'signal': existing_signal,
                'histogram': existing_histogram
            }
        elif kama_latest_date == existing_latest_date:
            self.logger.info("趋势流动性比例KAMA-MACD数据日期相同，为支持盘中更新将重新计算当天数据")
        
        # 获取需要更新的日期范围
        # 为了正确计算MACD，需要足够的历史数据
        need_history_days = max(slow_period * 3, 100)  # 确保有足够的历史数据计算EMA
        start_date = existing_latest_date - pd.Timedelta(days=need_history_days)
        
        # 获取所需的KAMA数据
        kama_data_for_macd = kama_data[kama_data.index >= start_date]
        
        if kama_data_for_macd.empty:
            self.logger.warning("没有足够的KAMA数据进行MACD增量计算")
            return {
                'macd': existing_macd,
                'signal': existing_signal,
                'histogram': existing_histogram
            }
        
        # 计算完整的MACD（包含历史部分）
        full_macd_result = self.calculate_macd(kama_data_for_macd, 
                                             fast_period=fast_period, 
                                             slow_period=slow_period, 
                                             signal_period=signal_period)
        
        if (full_macd_result['macd'].empty or 
            full_macd_result['signal'].empty or 
            full_macd_result['histogram'].empty):
            self.logger.warning("MACD计算失败")
            return {
                'macd': existing_macd,
                'signal': existing_signal,
                'histogram': existing_histogram
            }
        
        # 只保留新增的数据部分，与现有数据合并
        new_macd_data = full_macd_result['macd'][full_macd_result['macd'].index > existing_latest_date]
        new_signal_data = full_macd_result['signal'][full_macd_result['signal'].index > existing_latest_date]
        new_histogram_data = full_macd_result['histogram'][full_macd_result['histogram'].index > existing_latest_date]
        
        if new_macd_data.empty:
            self.logger.info("没有新的MACD数据需要添加")
            return {
                'macd': existing_macd,
                'signal': existing_signal,
                'histogram': existing_histogram
            }
        
        # 合并数据
        updated_macd = pd.concat([existing_macd, new_macd_data]).sort_index()
        updated_signal = pd.concat([existing_signal, new_signal_data]).sort_index()
        updated_histogram = pd.concat([existing_histogram, new_histogram_data]).sort_index()
        
        self.logger.info(f"趋势流动性比例KAMA-MACD增量计算完成，新增 {len(new_macd_data)} 个数据点")
        return {
            'macd': updated_macd,
            'signal': updated_signal,
            'histogram': updated_histogram
        }

    def calculate_trend_liquidity_ratio_compass(self, stock_data_dict: Dict[str, pd.DataFrame] = None,
                                               macd_data: dict = None) -> pd.Series:
        """
        计算趋势流动性比例罗盘指标 - KAMA市场状态罗盘
        
        基于趋势流动性比例的KAMA-MACD指标，输出市场状态：
        - 0: 防守模式 (Defensive Mode) - 趋势不确定或向下
        - 1: 尝试模式 (Attempt Mode) - 下跌动能衰竭，新趋势萌芽
        - 2: 进攻模式 (Offensive Mode) - 强劲上升趋势且加速
        
        Args:
            stock_data_dict: 股票数据字典（如果macd_data为None则使用此参数计算）
            macd_data: 预计算的MACD数据字典（可选，包含macd, signal, histogram）
            
        Returns:
            pd.Series: 索引为日期，值为市场状态(0/1/2)
        """
        print("开始计算趋势流动性比例罗盘...")
        
        # 获取MACD数据
        if macd_data is None:
            if stock_data_dict is None:
                print("错误: 必须提供stock_data_dict或macd_data")
                return pd.Series(dtype=int)
            macd_result = self.calculate_trend_liquidity_ratio_kama_macd(stock_data_dict)
            dif_kama = macd_result['macd']
            histogram = macd_result['histogram']
        else:
            dif_kama = macd_data.get('macd', pd.Series(dtype=float))
            histogram = macd_data.get('histogram', pd.Series(dtype=float))
        
        if dif_kama.empty or histogram.empty:
            print("警告: MACD数据为空，无法计算罗盘指标")
            return pd.Series(dtype=int)
        
        # 确保数据对齐
        common_dates = dif_kama.index.intersection(histogram.index)
        if common_dates.empty:
            print("警告: DIF和Histogram没有共同日期")
            return pd.Series(dtype=int)
        
        dif_kama = dif_kama.reindex(common_dates)
        histogram = histogram.reindex(common_dates)
        
        # 计算histogram的前一日值
        histogram_prev = histogram.shift(1)
        
        # 初始化状态序列
        status = pd.Series(0, index=common_dates, dtype=int)
        
        # 状态判断逻辑 (按优先级顺序)
        for date in common_dates:
            dif_val = dif_kama.loc[date]
            hist_val = histogram.loc[date]
            hist_prev_val = histogram_prev.loc[date]
            
            # 跳过无效数据
            if pd.isna(dif_val) or pd.isna(hist_val):
                status.loc[date] = 0
                continue
            
            # 状态2: 进攻模式 - DIF>0 AND Histogram>0 AND Histogram递增
            if (dif_val > 0 and 
                hist_val > 0 and 
                pd.notna(hist_prev_val) and hist_val > hist_prev_val):
                status.loc[date] = 2
                
            # 状态1: 尝试模式 - Histogram>0 AND 前一日Histogram<=0 (首次翻红)
            elif (hist_val > 0 and 
                  pd.notna(hist_prev_val) and hist_prev_val <= 0):
                status.loc[date] = 1
                
            # 状态0: 防守模式 - 所有其他情况
            else:
                status.loc[date] = 0
        
        # 统计各状态出现次数
        status_counts = status.value_counts().sort_index()
        print(f"\n罗盘状态统计:")
        for state in [0, 1, 2]:
            count = status_counts.get(state, 0)
            total = len(status)
            pct = (count / total * 100) if total > 0 else 0
            state_names = {0: "防守", 1: "尝试", 2: "进攻"}
            print(f"  状态{state}({state_names[state]}): {count}次 ({pct:.1f}%)")
        
        # 显示最近的状态
        print(f"\n最近5个交易日的罗盘状态:")
        recent_status = status.tail()
        for date, state in recent_status.items():
            state_names = {0: "防守", 1: "尝试", 2: "进攻"}
            print(f"  {date.strftime('%Y-%m-%d')}: {state}({state_names[state]})")
        
        print("趋势流动性比例罗盘计算完成。")
        return status

    def calculate_trend_liquidity_ratio_compass_incremental(self, stock_data_dict: Dict[str, pd.DataFrame] = None,
                                                           macd_data: dict = None) -> pd.Series:
        """
        增量计算趋势流动性比例罗盘指标
        
        Args:
            stock_data_dict: 股票数据字典（可选）
            macd_data: 预计算的MACD数据字典（可选）
            
        Returns:
            pd.Series: 完整的罗盘状态序列
        """
        self.logger.info("开始趋势流动性比例罗盘增量计算...")
        
        # 加载现有数据
        existing_data = self.load_trend_liquidity_ratio_compass(use_latest=True)
        
        # 如果没有历史数据，执行全量计算
        if existing_data is None or existing_data.empty:
            self.logger.info("执行趋势流动性比例罗盘全量计算...")
            return self.calculate_trend_liquidity_ratio_compass(stock_data_dict, macd_data)
        
        # 获取依赖数据（MACD）
        if macd_data is None:
            current_macd_data = self.load_trend_liquidity_ratio_kama_macd(use_latest=True)
            current_signal_data = self.load_trend_liquidity_ratio_kama_signal(use_latest=True)
            current_histogram_data = self.load_trend_liquidity_ratio_kama_histogram(use_latest=True)
            
            if (current_macd_data is None or current_signal_data is None or 
                current_histogram_data is None):
                self.logger.warning("无法加载MACD数据")
                return existing_data
                
            macd_data = {
                'macd': current_macd_data,
                'signal': current_signal_data,
                'histogram': current_histogram_data
            }
        
        # 检查是否需要更新
        existing_latest_date = existing_data.index.max()
        macd_latest_date = macd_data['macd'].index.max()
        
        # 注意：对于盘中更新，即使日期相同也需要更新当天数据
        if existing_latest_date > macd_latest_date:
            self.logger.info("趋势流动性比例罗盘数据已是最新，无需更新")
            return existing_data
        elif existing_latest_date == macd_latest_date:
            self.logger.info("趋势流动性比例罗盘数据日期相同，为支持盘中更新将重新计算当天数据")
        
        # 执行增量计算
        # 获取需要计算的日期范围（保留一些重叠以确保准确性）
        start_date = existing_latest_date - pd.Timedelta(days=5)  # 重叠5天确保连续性
        
        # 过滤MACD数据到需要的日期范围
        macd_filtered = {}
        for key, series in macd_data.items():
            macd_filtered[key] = series[series.index >= start_date]
        
        # 计算新的罗盘状态
        new_compass_data = self.calculate_trend_liquidity_ratio_compass(
            stock_data_dict=None, 
            macd_data=macd_filtered
        )
        
        if new_compass_data.empty:
            self.logger.warning("增量计算结果为空")
            return existing_data
        
        # 合并数据
        # 对于重叠部分，使用新计算的数据
        combined_data = existing_data[existing_data.index < start_date]
        combined_data = pd.concat([combined_data, new_compass_data]).sort_index()
        
        # 保存更新后的数据
        self.save_trend_liquidity_ratio_compass(combined_data)
        
        self.logger.info(f"趋势流动性比例罗盘增量计算完成，新增 {len(new_compass_data)} 个数据点")
        return combined_data

    def calculate_absolute_winter(self, stock_data_dict: Dict[str, pd.DataFrame] = None,
                                 macd_data: dict = None) -> pd.Series:
        """
        计算绝对冬季判断指标
        
        基于趋势流动性比例的KAMA-MACD指标，判断是否处于绝对冬季状态：
        - 当 dif_kama < 0 AND dea_kama < 0 时，Is_Winter = True (输出 -1)
        - 否则 Is_Winter = False (输出 0)
        
        Args:
            stock_data_dict: 股票数据字典（如果macd_data为None则使用此参数计算）
            macd_data: 预计算的MACD数据字典（可选，包含macd, signal, histogram）
            
        Returns:
            pd.Series: 索引为日期，值为绝对冬季状态 (-1: 绝对冬季, 0: 非绝对冬季)
        """
        print("开始计算绝对冬季判断指标...")
        
        # 获取MACD数据
        if macd_data is None:
            if stock_data_dict is None:
                print("错误: 必须提供stock_data_dict或macd_data")
                return pd.Series(dtype=int)
            macd_result = self.calculate_trend_liquidity_ratio_kama_macd(stock_data_dict)
            dif_kama = macd_result['macd']
            dea_kama = macd_result['signal']
        else:
            dif_kama = macd_data.get('macd', pd.Series(dtype=float))
            dea_kama = macd_data.get('signal', pd.Series(dtype=float))
        
        if dif_kama.empty or dea_kama.empty:
            print("警告: MACD数据为空，无法计算绝对冬季指标")
            return pd.Series(dtype=int)
        
        # 确保数据对齐
        common_dates = dif_kama.index.intersection(dea_kama.index)
        if common_dates.empty:
            print("警告: DIF和DEA没有共同日期")
            return pd.Series(dtype=int)
        
        dif_kama = dif_kama.reindex(common_dates)
        dea_kama = dea_kama.reindex(common_dates)
        
        # 初始化绝对冬季状态序列
        winter_status = pd.Series(index=common_dates, dtype=int)
        
        # 绝对冬季判断逻辑
        for date in common_dates:
            dif_val = dif_kama.loc[date]
            dea_val = dea_kama.loc[date]
            
            # 跳过无效数据
            if pd.isna(dif_val) or pd.isna(dea_val):
                winter_status.loc[date] = 0  # 默认为非绝对冬季
                continue
            
            # 核心判断逻辑: IF (dif_kama < 0) AND (dea_kama < 0) THEN Is_Winter = TRUE
            if dif_val < 0 and dea_val < 0:
                winter_status.loc[date] = -1  # 绝对冬季
            else:
                winter_status.loc[date] = 0   # 非绝对冬季
        
        # 输出最近几天的状态供调试
        print("\n最近5天的绝对冬季状态:")
        recent_status = winter_status.tail(5)
        for date, state in recent_status.items():
            state_names = {-1: "绝对冬季", 0: "非绝对冬季"}
            dif_val = dif_kama.loc[date] if date in dif_kama.index else "N/A"
            dea_val = dea_kama.loc[date] if date in dea_kama.index else "N/A"
            print(f"  {date.strftime('%Y-%m-%d')}: {state}({state_names[state]}) [DIF:{dif_val:.4f}, DEA:{dea_val:.4f}]")
        
        print("绝对冬季判断指标计算完成。")
        return winter_status

    def calculate_absolute_winter_incremental(self, stock_data_dict: Dict[str, pd.DataFrame] = None,
                                            macd_data: dict = None) -> pd.Series:
        """
        增量计算绝对冬季判断指标
        
        Args:
            stock_data_dict: 股票数据字典（可选）
            macd_data: 预计算的MACD数据字典（可选）
            
        Returns:
            pd.Series: 完整的绝对冬季状态序列
        """
        self.logger.info("开始绝对冬季判断指标增量计算...")
        
        # 加载现有数据
        existing_data = self.load_absolute_winter(use_latest=True)
        
        # 如果没有历史数据，执行全量计算
        if existing_data is None or existing_data.empty:
            self.logger.info("执行绝对冬季判断指标全量计算...")
            return self.calculate_absolute_winter(stock_data_dict, macd_data)
        
        # 获取依赖数据（MACD）
        if macd_data is None:
            current_macd_data = self.load_trend_liquidity_ratio_kama_macd(use_latest=True)
            current_signal_data = self.load_trend_liquidity_ratio_kama_signal(use_latest=True)
            
            if current_macd_data is None or current_signal_data is None:
                self.logger.warning("无法加载MACD数据")
                return existing_data
            
            macd_data = {
                'macd': current_macd_data,
                'signal': current_signal_data,
                'histogram': self.load_trend_liquidity_ratio_kama_histogram(use_latest=True)
            }
        
        # 获取现有数据的最新日期
        existing_latest_date = existing_data.index.max()
        
        # 获取MACD数据的最新日期
        macd_latest_date = macd_data['macd'].index.max()
        
        # 如果MACD数据没有新的日期，直接返回现有数据
        if macd_latest_date <= existing_latest_date:
            self.logger.info("绝对冬季判断指标数据已是最新，无需更新")
            return existing_data
        
        # 计算新的绝对冬季数据
        new_winter_data = self.calculate_absolute_winter(stock_data_dict, macd_data)
        
        if new_winter_data.empty:
            self.logger.warning("绝对冬季指标计算失败")
            return existing_data
        
        # 只保留新增的数据部分
        new_data_only = new_winter_data[new_winter_data.index > existing_latest_date]
        
        if new_data_only.empty:
            self.logger.info("没有新的绝对冬季数据需要添加")
            return existing_data
        
        # 合并数据
        combined_data = pd.concat([existing_data, new_data_only]).sort_index()
        
        # 保存更新后的数据
        self.save_absolute_winter(combined_data)
        
        self.logger.info(f"绝对冬季判断指标增量计算完成，新增 {len(new_data_only)} 个数据点")
        return combined_data

    @staticmethod
    def _calculate_daily_condition_count(stock_data_dict: Dict[str, pd.DataFrame], column_name: str, condition_value=1) -> pd.Series:
        """
        (内部辅助函数) 计算每日满足特定列条件的股票数量 (已优化)

        Args:
            stock_data_dict: 预加载的股票数据字典
            column_name: 需要检查条件的列名 (如 'NEW_HIGH_250', '涨停')
            condition_value: 列需要满足的值 (通常是 1)

        Returns:
            pd.Series: 索引为日期，值为满足条件的股票数量
        """
        # 使用 logger 替代 print
        logger = logging.getLogger('MarketIndicators') # 获取实例化的 logger
        logger.info(f"开始计算每日 {column_name} == {condition_value} 的数量 (优化版)...")
        all_stock_data_list = []
        required_cols = [column_name] # 只需要条件列

        # 使用 tqdm 显示进度
        for stock_code, df in tqdm(stock_data_dict.items(), desc=f"准备 {column_name} 数据"):
             # 检查 DataFrame 是否有效以及是否包含所需列
             if df is None or df.empty or column_name not in df.columns:
                 # logger.debug(f"跳过股票 {stock_code}，缺少列 {column_name} 或数据为空") # 可以添加详细日志
                 continue

             # 只选择需要的列，并确保索引是 datetime 类型以便转换为 date 列
             try:
                 temp_df = df[[column_name]].copy()
                 temp_df['date'] = pd.to_datetime(df.index)
                 all_stock_data_list.append(temp_df)
             except Exception as e:
                 logger.error(f"处理股票 {stock_code} 时准备数据出错: {e}")
                 continue # 跳过这个股票


        if not all_stock_data_list:
            logger.warning(f"没有有效的股票数据包含列 '{column_name}' 用于计算。")
            return pd.Series(dtype=int)

        logger.info(f"合并 {column_name} 数据...")
        combined_df = pd.concat(all_stock_data_list, ignore_index=True)
        del all_stock_data_list
        import gc
        gc.collect()

        logger.info(f"过滤和计算 {column_name} 数量...")
        daily_count = pd.Series(dtype=int) # 初始化为空 Series
        try:
            # 尝试将条件列转换为数值类型，处理潜在错误
            # 优化：直接比较可能更快，避免强制类型转换（如果列已经是 0/1）
            # combined_df[column_name] = pd.to_numeric(combined_df[column_name], errors='coerce')
            # 过滤掉 NaN 值和不满足条件的行
            # 使用 .loc[...].copy() 模式或者直接 boolean indexing
            # filtered_df = combined_df.loc[combined_df[column_name] == condition_value].copy()
            mask = combined_df[column_name] == condition_value
            # 处理可能的 NaN 值 (NaN != condition_value)
            mask = mask & pd.notna(combined_df[column_name])
            filtered_dates = combined_df.loc[mask, 'date']

            # 按日期分组计算数量
            if not filtered_dates.empty:
                daily_count = filtered_dates.groupby(filtered_dates).size()
            else:
                logger.info(f"没有找到满足条件 {column_name} == {condition_value} 的记录。")
                # 保留空的 daily_count

        except KeyError:
             logger.error(f"错误: 合并后的 DataFrame 中缺少列 '{column_name}'。")
             # 返回空 Series
        except Exception as e:
             logger.error(f"计算 {column_name} 数量时出错: {e}", exc_info=True)
             # 返回空 Series
        finally:
             # 无论是否成功，尝试释放内存
             del combined_df
             # filtered_df 在新逻辑中不再创建
             gc.collect()

        logger.info(f"每日 {column_name} == {condition_value} 数量计算完成。")
        # 确保返回的 Series 索引是排序的 DatetimeIndex
        daily_count = daily_count.sort_index()
        # 重新索引以包含所有可能的日期（从 stock_data_dict 的某个 DataFrame 获取完整日期范围）
        # 这可以确保即使某天数量为0，该日期也会出现在结果中
        all_dates = None
        logger.info("获取完整日期范围用于填充缺失日期...")
        try:
            # 从字典的值（DataFrames）中找到第一个非空的 DataFrame 来获取索引
            all_dates_index = next((df.index for df in stock_data_dict.values() if df is not None and not df.empty), None)
            if all_dates_index is not None:
                all_dates = pd.to_datetime(all_dates_index).unique()
                if all_dates is not None:
                    daily_count = daily_count.reindex(all_dates.sort_values(), fill_value=0)
                    logger.info("使用完整日期范围填充缺失日期完成。")
                else:
                     logger.warning("从样本DataFrame获取的日期索引为空。")
            else:
                logger.warning("未找到有效的 DataFrame 来获取日期范围。")
        except Exception as e:
            logger.error(f"获取或处理完整日期范围时出错: {e}")

        return daily_count

    @staticmethod
    def _calculate_daily_greater_than_zero_count(stock_data_dict: Dict[str, pd.DataFrame], column_name: str) -> pd.Series:
        """
        (内部辅助函数) 计算每日指定列值>0的股票数量
        专门用于统计持续时间>0的个股数量

        Args:
            stock_data_dict: 预加载的股票数据字典
            column_name: 需要检查条件的列名 (如 '启动突破策略持有时间')

        Returns:
            pd.Series: 索引为日期，值为满足条件的股票数量
        """
        # 使用 logger 替代 print
        logger = logging.getLogger('MarketIndicators')
        logger.info(f"开始计算每日 {column_name} > 0 的数量...")
        all_stock_data_list = []
        required_cols = [column_name]

        # 使用 tqdm 显示进度
        for stock_code, df in tqdm(stock_data_dict.items(), desc=f"准备 {column_name} 数据"):
             # 检查 DataFrame 是否有效以及是否包含所需列
             if df is None or df.empty or column_name not in df.columns:
                 continue

             # 只选择需要的列，并确保索引是 datetime 类型以便转换为 date 列
             try:
                 temp_df = df[[column_name]].copy()
                 temp_df['date'] = pd.to_datetime(df.index)
                 all_stock_data_list.append(temp_df)
             except Exception as e:
                 logger.error(f"处理股票 {stock_code} 时准备数据出错: {e}")
                 continue

        if not all_stock_data_list:
            logger.warning(f"没有有效的股票数据包含列 '{column_name}' 用于计算。")
            return pd.Series(dtype=int)

        logger.info(f"合并 {column_name} 数据...")
        combined_df = pd.concat(all_stock_data_list, ignore_index=True)
        del all_stock_data_list
        import gc
        gc.collect()

        logger.info(f"过滤和计算 {column_name} > 0 数量...")
        daily_count = pd.Series(dtype=int)
        try:
            # 尝试将条件列转换为数值类型，处理潜在错误
            combined_df[column_name] = pd.to_numeric(combined_df[column_name], errors='coerce')
            
            # 过滤条件：列值 > 0
            filtered_df = combined_df[combined_df[column_name] > 0]
            
            if not filtered_df.empty:
                daily_count = filtered_df.groupby('date').size()
                daily_count.index = pd.to_datetime(daily_count.index)
                logger.info(f"计算完成，共获得 {len(daily_count)} 个交易日的数据。")
            else:
                logger.warning(f"没有找到 {column_name} > 0 的数据。")
                
        except KeyError:
             logger.error(f"错误: 合并后的 DataFrame 中缺少列 '{column_name}'。")
        except Exception as e:
             logger.error(f"计算 {column_name} > 0 数量时出错: {e}", exc_info=True)
        finally:
             del combined_df
             gc.collect()

        logger.info(f"每日 {column_name} > 0 数量计算完成。")
        daily_count = daily_count.sort_index()
        
        # 重新索引以包含所有可能的日期
        all_dates = None
        logger.info("获取完整日期范围用于填充缺失日期...")
        try:
            all_dates_index = next((df.index for df in stock_data_dict.values() if df is not None and not df.empty), None)
            if all_dates_index is not None:
                all_dates = pd.to_datetime(all_dates_index).unique()
                if all_dates is not None:
                    daily_count = daily_count.reindex(all_dates.sort_values(), fill_value=0)
                    logger.info("使用完整日期范围填充缺失日期完成。")
                else:
                     logger.warning("从样本DataFrame获取的日期索引为空。")
            else:
                logger.warning("未找到有效的 DataFrame 来获取日期范围。")
        except Exception as e:
            logger.error(f"获取或处理完整日期范围时出错: {e}")

        return daily_count

    @staticmethod
    def calculate_new_high_250_count(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
        """
        计算每日创250日新高的个股数量 (已优化)
        """
        return MarketIndicators._calculate_daily_condition_count(stock_data_dict, 'NEW_HIGH_250', 1)

    @staticmethod
    def calculate_limit_up_count(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
        """
        计算每日涨停个股数量
        通过涨跌幅判断涨停：主板/中小板 10%，创业板/科创板 20%
        """
        logger = logging.getLogger('MarketIndicators')
        logger.info("开始计算每日涨停个股数量...")
        
        daily_counts = []
        
        for stock_code, df in tqdm(stock_data_dict.items(), desc="计算涨停"):
            if df is None or df.empty or len(df) < 2:
                continue
                
            # 计算涨跌幅 (收盘价相对于前一日收盘价的变化百分比)
            pct_change = df['收盘'].ffill().pct_change(fill_method=None) * 100
            
            # 根据股票代码判断涨停阈值
            # 创业板(300开头)、科创板(688开头) 20%，其他 10%
            if stock_code.startswith('300') or stock_code.startswith('688'):
                limit_threshold = 19.8  # 略小于20%以处理浮点数精度问题
            else:
                limit_threshold = 9.8   # 略小于10%以处理浮点数精度问题
            
            # 判断涨停
            is_limit_up = pct_change >= limit_threshold
            
            # 为每个交易日添加股票代码
            temp_df = pd.DataFrame({
                'date': pd.to_datetime(df.index),
                'is_limit_up': is_limit_up.values
            })
            daily_counts.append(temp_df)
        
        if not daily_counts:
            logger.warning("没有有效的股票数据用于计算涨停。")
            return pd.Series(dtype=int)
        
        # 合并所有股票数据
        combined_df = pd.concat(daily_counts, ignore_index=True)
        
        # 按日期分组计算涨停数量
        daily_count = combined_df.groupby('date')['is_limit_up'].sum()
        
        # 确保索引是排序的
        daily_count = daily_count.sort_index()
        
        logger.info(f"每日涨停数量计算完成，数据点: {len(daily_count)}")
        return daily_count

    @staticmethod
    def calculate_limit_down_count(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
        """
        计算每日跌停个股数量
        通过涨跌幅判断跌停：主板/中小板 -10%，创业板/科创板 -20%
        """
        logger = logging.getLogger('MarketIndicators')
        logger.info("开始计算每日跌停个股数量...")
        
        daily_counts = []
        
        for stock_code, df in tqdm(stock_data_dict.items(), desc="计算跌停"):
            if df is None or df.empty or len(df) < 2:
                continue
                
            # 计算涨跌幅 (收盘价相对于前一日收盘价的变化百分比)
            pct_change = df['收盘'].ffill().pct_change(fill_method=None) * 100
            
            # 根据股票代码判断跌停阈值
            # 创业板(300开头)、科创板(688开头) -20%，其他 -10%
            if stock_code.startswith('300') or stock_code.startswith('688'):
                limit_threshold = -19.8  # 略大于-20%以处理浮点数精度问题
            else:
                limit_threshold = -9.8   # 略大于-10%以处理浮点数精度问题
            
            # 判断跌停
            is_limit_down = pct_change <= limit_threshold
            
            # 为每个交易日添加股票代码
            temp_df = pd.DataFrame({
                'date': pd.to_datetime(df.index),
                'is_limit_down': is_limit_down.values
            })
            daily_counts.append(temp_df)
        
        if not daily_counts:
            logger.warning("没有有效的股票数据用于计算跌停。")
            return pd.Series(dtype=int)
        
        # 合并所有股票数据
        combined_df = pd.concat(daily_counts, ignore_index=True)
        
        # 按日期分组计算跌停数量
        daily_count = combined_df.groupby('date')['is_limit_down'].sum()
        
        # 确保索引是排序的
        daily_count = daily_count.sort_index()
        
        logger.info(f"每日跌停数量计算完成，数据点: {len(daily_count)}")
        return daily_count

    @staticmethod
    def calculate_trend_stock_count(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
        """
        计算趋势个股数量指标
        统计每日BASICTREND=1的个股数量
        
        Args:
            stock_data_dict: 字典，键为股票代码，值为包含该股票数据的DataFrame
            
        Returns:
            pd.Series: 每个交易日趋势个股的数量
        """
        return MarketIndicators._calculate_daily_condition_count(stock_data_dict, 'BASICTREND', 1)

    @staticmethod
    def calculate_startup_breakthrough_stock_count(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
        """
        计算启动突破个股数量指标
        统计每日启动突破策略持续时间>0的个股数量
        
        Args:
            stock_data_dict: 字典，键为股票代码，值为包含该股票数据的DataFrame
            
        Returns:
            pd.Series: 每个交易日启动突破策略持续时间>0的个股数量
        """
        return MarketIndicators._calculate_daily_greater_than_zero_count(stock_data_dict, '启动突破策略持有时间')

    @staticmethod
    def calculate_momentum_profit_effect(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
        """
        计算动量赚钱效应指标（优化版）
        统计每日涨幅>5%的股票，计算其未来3天的平均涨跌幅
        
        Args:
            stock_data_dict: 字典，键为股票代码，值为包含该股票数据的DataFrame
                           DataFrame的索引为日期，包含'开盘'、'收盘'等价格列
            
        Returns:
            pd.Series: 每个交易日的动量赚钱效应值（未来3天平均涨跌幅）
        """
        print("开始计算动量赚钱效应指标（优化版）...")
        if not stock_data_dict:
            print("股票数据字典为空")
            return pd.Series()
        
        # 第一步：构建所有股票的涨跌幅数据矩阵
        print("构建股票涨跌幅数据矩阵...")
        all_returns_data = []
        all_stock_codes = []
        
        for stock_code, stock_df in stock_data_dict.items():
            if stock_df is None or stock_df.empty or '收盘' not in stock_df.columns:
                continue
            
            # 计算日收益率
            closes = stock_df['收盘'].copy().ffill()
            returns = closes.pct_change(fill_method=None) * 100  # 转换为百分比
            
            # 创建包含日期、收益率和股票代码的DataFrame
            temp_df = pd.DataFrame({
                'date': pd.to_datetime(stock_df.index),
                'return': returns,
                'stock_code': stock_code
            }).dropna()  # 去掉NaN值
            
            all_returns_data.append(temp_df)
            all_stock_codes.append(stock_code)
        
        if not all_returns_data:
            print("没有有效的股票数据")
            return pd.Series()
        
        # 合并所有股票数据
        print("合并股票数据...")
        combined_df = pd.concat(all_returns_data, ignore_index=True)
        del all_returns_data  # 释放内存
        
        # 第二步：创建日期-股票的收益率透视表
        print("创建收益率透视表...")
        pivot_returns = combined_df.pivot(index='date', columns='stock_code', values='return')
        
        # 获取所有交易日
        all_dates = sorted(pivot_returns.index)
        momentum_effect = {}
        
        print(f"开始向量化计算 {len(all_dates)} 个交易日的动量赚钱效应...")
        
        # 第三步：向量化计算动量赚钱效应
        for i in range(len(all_dates) - 3):  # 确保有未来3天数据
            current_date = all_dates[i]
            
            if i % 500 == 0:  # 每500天打印一次进度
                print(f"正在计算第 {i+1}/{len(all_dates)-3} 个交易日: {current_date.strftime('%Y-%m-%d')}")
            
            # 获取当日所有股票的收益率
            current_returns = pivot_returns.loc[current_date]
            
            # 找出涨幅>5%的股票
            high_momentum_mask = current_returns > 5.0
            high_momentum_stocks = current_returns[high_momentum_mask]
            
            if high_momentum_stocks.empty:
                momentum_effect[current_date] = np.nan
                continue
            
            # 获取这些股票未来3天的收益率
            future_dates = all_dates[i+1:i+4]  # 未来3天
            future_returns_matrix = pivot_returns.loc[future_dates, high_momentum_stocks.index]
            
            # 计算每只股票未来3天的平均收益率
            stock_avg_future_returns = future_returns_matrix.mean(axis=0)
            
            # 去掉NaN值后计算所有符合条件股票的平均收益率
            valid_future_returns = stock_avg_future_returns.dropna()
            
            if not valid_future_returns.empty:
                momentum_effect[current_date] = valid_future_returns.mean()
            else:
                momentum_effect[current_date] = np.nan
        
        # 转换为Series
        result = pd.Series(momentum_effect)
        result.index = pd.to_datetime(result.index)
        result.name = 'momentum_profit_effect'
        
        print(f"动量赚钱效应计算完成，共 {len(result)} 个数据点")
        return result.sort_index()

    @staticmethod
    def calculate_top_gainers_avg_return(stock_data_dict: Dict[str, pd.DataFrame], lookback_days: int = 10, top_n: int = 50) -> pd.Series:
        """
        计算涨幅最大的前N只股票的平均涨幅（从个股GAIN_10D指标读取）
        
        Args:
            stock_data_dict: 股票数据字典
            lookback_days: 回看天数，默认10天（仅用于命名，实际使用GAIN_10D字段）
            top_n: 选择前N只涨幅最大的股票，默认50只
            
        Returns:
            pd.Series: 每日前N只涨幅最大股票的平均涨幅
        """
        print(f"开始计算涨幅最大{top_n}只股票的平均涨幅（从个股GAIN_10D指标读取）...")
        
        if not stock_data_dict:
            print("股票数据字典为空")
            return pd.Series()
        
        # 第一步：提取所有股票的GAIN_10D数据
        print("提取股票GAIN_10D数据...")
        all_gain_data = []
        
        for stock_code, stock_df in tqdm(stock_data_dict.items(), desc="提取GAIN_10D数据"):
            if stock_df is None or stock_df.empty or 'GAIN_10D' not in stock_df.columns:
                continue
            
            # 只提取需要的数据
            temp_df = pd.DataFrame({
                'date': pd.to_datetime(stock_df.index),
                'stock_code': stock_code,
                'gain_10d': stock_df['GAIN_10D'].values
            })
            all_gain_data.append(temp_df)
        
        if not all_gain_data:
            print("没有有效的GAIN_10D数据")
            return pd.Series()
        
        # 合并所有股票数据
        print("合并股票数据...")
        combined_df = pd.concat(all_gain_data, ignore_index=True)
        del all_gain_data  # 释放内存
        import gc
        gc.collect()
        
        # 第二步：创建日期-股票的涨幅透视表
        print("创建涨幅透视表...")
        pivot_gains = combined_df.pivot(index='date', columns='stock_code', values='gain_10d')
        del combined_df  # 释放内存
        gc.collect()
        
        # 第三步：向量化计算每日前N只股票的平均涨幅
        print(f"计算每日前{top_n}只股票平均涨幅...")
        daily_top_avg = {}
        
        for date in tqdm(pivot_gains.index, desc="计算每日平均涨幅"):
            # 获取当日所有股票的涨幅数据
            daily_gains = pivot_gains.loc[date].dropna()
            
            if len(daily_gains) >= top_n:
                # 获取前N只涨幅最大的股票
                top_gainers = daily_gains.nlargest(top_n)
                avg_return = top_gainers.mean()
                daily_top_avg[date] = avg_return
            elif len(daily_gains) > 0:
                # 如果可用股票数量少于N只，则计算所有可用股票的平均值
                avg_return = daily_gains.mean()
                daily_top_avg[date] = avg_return
        
        # 转换为Series
        result = pd.Series(daily_top_avg)
        result.index = pd.to_datetime(result.index)
        result.name = f'top_{top_n}_gainers_avg_return_{lookback_days}d'
        
        print(f"前{top_n}只涨幅最大股票平均涨幅计算完成，共 {len(result)} 个数据点")
        return result.sort_index()

    @staticmethod
    def calculate_top_10_amount_ratio(stock_data_dict: Dict[str, pd.DataFrame]) -> pd.Series:
        """
        计算每天成交额前十个股的成交额总和除以全市场的成交额总和
        
        Args:
            stock_data_dict: 股票数据字典
            
        Returns:
            pd.Series: 每日成交额前十个股成交额总和占全市场成交额总和的比例
        """
        print("开始计算每日成交额前十个股成交额占比...")
        
        if not stock_data_dict:
            print("股票数据字典为空")
            return pd.Series(dtype=float)
        
        # 提取所有股票的成交额数据
        print("提取股票成交额数据...")
        all_amount_data = []
        
        for stock_code, stock_df in tqdm(stock_data_dict.items(), desc="提取成交额数据"):
            if stock_df is None or stock_df.empty or '成交额' not in stock_df.columns:
                continue
            
            # 只提取非空的成交额数据
            amount_series = stock_df['成交额'].dropna()
            if not amount_series.empty:
                temp_df = pd.DataFrame({
                    'date': pd.to_datetime(amount_series.index),
                    'stock_code': stock_code,
                    'amount': amount_series.values
                })
                all_amount_data.append(temp_df)
        
        if not all_amount_data:
            print("没有有效的成交额数据")
            return pd.Series(dtype=float)
        
        print("合并股票数据...")
        combined_df = pd.concat(all_amount_data, ignore_index=True)
        del all_amount_data  # 释放内存
        import gc
        gc.collect()
        
        print("计算每日成交额前十个股占比...")
        # 按日期分组计算
        def calculate_top10_ratio(group):
            """计算每日前十名股票成交额占比"""
            # 获取当日所有股票的成交额
            daily_amounts = group['amount'].values
            
            # 如果股票数量不足10只，则计算所有股票的占比
            if len(daily_amounts) < 10:
                top10_sum = daily_amounts.sum()
            else:
                # 使用numpy的分区选择找到前10大成交额
                top10_indices = np.argpartition(daily_amounts, -10)[-10:]
                top10_sum = daily_amounts[top10_indices].sum()
            
            # 计算总成交额
            total_sum = daily_amounts.sum()
            
            # 计算比例
            if total_sum > 0:
                return (top10_sum / total_sum) * 100  # 转换为百分比
            else:
                return 0.0
        
        # 按日期分组计算前十名占比
        daily_top10_ratio = combined_df.groupby('date').apply(calculate_top10_ratio)
        
        # 删除中间数据释放内存
        del combined_df
        gc.collect()
        
        # 清理结果
        daily_top10_ratio = daily_top10_ratio.dropna()
        daily_top10_ratio.index = pd.to_datetime(daily_top10_ratio.index)
        daily_top10_ratio.name = 'top_10_amount_ratio'
        
        print(f"每日成交额前十个股成交额占比计算完成，共 {len(daily_top10_ratio)} 个数据点")
        return daily_top10_ratio.sort_index()

    @staticmethod
    def calculate_top_10th_gainer_return(stock_data_dict: Dict[str, pd.DataFrame], lookback_days: int = 10) -> pd.Series:
        """
        计算每天涨幅排序第10名股票的涨幅（优化版本）
        
        Args:
            stock_data_dict: 股票数据字典
            lookback_days: 回看天数，默认10天（仅用于命名，实际使用GAIN_10D字段）
            
        Returns:
            pd.Series: 每日涨幅排序第10名股票的涨幅
        """
        print(f"开始计算每日涨幅排序第10名股票的涨幅（优化版本）...")
        
        if not stock_data_dict:
            print("股票数据字典为空")
            return pd.Series()
        
        # 优化：提取所有股票的GAIN_10D数据，避免创建透视表
        print("提取股票GAIN_10D数据...")
        all_gain_data = []
        
        for stock_code, stock_df in tqdm(stock_data_dict.items(), desc="提取GAIN_10D数据"):
            if stock_df is None or stock_df.empty or 'GAIN_10D' not in stock_df.columns:
                continue
            
            # 只提取非空的GAIN_10D数据
            gain_series = stock_df['GAIN_10D'].dropna()
            if not gain_series.empty:
                temp_df = pd.DataFrame({
                    'date': pd.to_datetime(gain_series.index),
                    'stock_code': stock_code,
                    'gain_10d': gain_series.values
                })
                all_gain_data.append(temp_df)
        
        if not all_gain_data:
            print("没有有效的GAIN_10D数据")
            return pd.Series()
        
        print("合并股票数据...")
        combined_df = pd.concat(all_gain_data, ignore_index=True)
        del all_gain_data  # 释放内存
        import gc
        gc.collect()
        
        print("计算每日第10名股票涨幅（优化版本）...")
        # 优化：按日期分组，使用nlargest直接找到第10名，避免完整排序
        def get_10th_largest(group):
            """获取第10大的涨幅值"""
            gain_values = group['gain_10d'].values
            if len(gain_values) >= 10:
                # 使用numpy的分区选择，比完整排序快
                return np.partition(gain_values, -10)[-10]  # 第10大的值
            elif len(gain_values) > 0:
                return gain_values.min()  # 如果不足10只，取最小值
            else:
                return np.nan
        
        # 按日期分组计算第10名涨幅
        daily_10th_returns = combined_df.groupby('date').apply(get_10th_largest)
        
        # 删除中间数据释放内存
        del combined_df
        gc.collect()
        
        # 清理结果
        daily_10th_returns = daily_10th_returns.dropna()
        daily_10th_returns.index = pd.to_datetime(daily_10th_returns.index)
        daily_10th_returns.name = f'top_10th_gainer_return_{lookback_days}d'
        
        print(f"第10名涨幅股票涨幅计算完成，共 {len(daily_10th_returns)} 个数据点")
        return daily_10th_returns.sort_index()

    def calculate_top_gainers_avg_return_incremental(self, stock_data_dict: Dict[str, pd.DataFrame], force_recalculate=False) -> pd.Series:
        """
        增量计算前50只涨幅最大股票平均涨幅指标（基于个股GAIN_10D数据）
        """
        self.logger.info("开始前50只涨幅最大股票平均涨幅增量计算（基于个股GAIN_10D数据）...")
        
        # 尝试加载现有数据
        existing_data = self.load_top_50_gainers_avg_return(use_latest=True)
        
        if force_recalculate or existing_data is None or existing_data.empty:
            # 强制重算或没有现有数据，进行全量计算
            self.logger.info("执行前50只涨幅最大股票平均涨幅全量计算...")
            return MarketIndicators.calculate_top_gainers_avg_return(stock_data_dict)
        
        # 获取股票数据中最新的日期
        latest_stock_date = None
        for stock_df in stock_data_dict.values():
            if stock_df is not None and not stock_df.empty:
                stock_latest = pd.to_datetime(stock_df.index).max()
                if latest_stock_date is None or stock_latest > latest_stock_date:
                    latest_stock_date = stock_latest
        
        if latest_stock_date is None:
            self.logger.warning("无法获取股票数据的最新日期")
            return existing_data
            
        # 获取现有数据的最新日期
        existing_latest_date = existing_data.index.max()
        
        # 如果现有数据已经是最新的，直接返回
        # 注意：对于盘中更新，即使日期相同也需要更新当天数据
        if existing_latest_date > latest_stock_date:
            self.logger.info(f"前50只涨幅最大股票平均涨幅数据已是最新 (现有: {existing_latest_date.strftime('%Y-%m-%d')}, 股票: {latest_stock_date.strftime('%Y-%m-%d')})")
            return existing_data
        elif existing_latest_date == latest_stock_date:
            self.logger.info(f"前50只涨幅最大股票平均涨幅数据日期相同，为支持盘中更新将重新计算当天数据")
        
        # 计算需要更新的日期范围（现在不需要额外的回看窗口，因为GAIN_10D已经预计算好了）
        recalc_days = 5  # 大幅减少重新计算的天数，因为现在只需要读取GAIN_10D字段
        if len(existing_data) >= recalc_days:
            start_recalc_date = existing_data.index[-recalc_days]
            # 移除需要重新计算的部分
            base_data = existing_data[existing_data.index < start_recalc_date].copy()
            self.logger.info(f"增量模式：保留 {len(base_data)} 条历史数据，重新计算从 {start_recalc_date.strftime('%Y-%m-%d')} 开始的数据")
        else:
            # 如果历史数据不足5天，全量重新计算
            self.logger.info("历史数据不足5天，执行全量重新计算")
            return MarketIndicators.calculate_top_gainers_avg_return(stock_data_dict)
        
        # 构建需要重新计算的股票数据（现在只需要确保有GAIN_10D字段即可）
        recalc_stock_data = {}
        for stock_code, stock_df in stock_data_dict.items():
            if stock_df is None or stock_df.empty or 'GAIN_10D' not in stock_df.columns:
                continue
            
            # 过滤到需要重新计算的日期范围（不需要额外的历史数据）
            filtered_df = stock_df[stock_df.index >= start_recalc_date]
            if not filtered_df.empty:
                recalc_stock_data[stock_code] = filtered_df
        
        self.logger.info(f"重新计算前50只涨幅最大股票平均涨幅：从 {start_recalc_date.strftime('%Y-%m-%d')} 到 {latest_stock_date.strftime('%Y-%m-%d')}")
        self.logger.info(f"使用 {len(recalc_stock_data)} 只股票数据进行重新计算")
        
        # 计算新数据
        new_data = MarketIndicators.calculate_top_gainers_avg_return(recalc_stock_data)
        
        if new_data is None or new_data.empty:
            self.logger.warning("重新计算结果为空，返回原有数据")
            return existing_data
        
        # 只保留需要更新的部分
        new_data = new_data[new_data.index >= start_recalc_date]
        
        # 合并基础数据和新计算的数据
        combined_data = pd.concat([base_data, new_data]).drop_duplicates().sort_index()
        
        self.logger.info(f"前50只涨幅最大股票平均涨幅增量计算完成: 基础数据 {len(base_data)} 条 + 新计算 {len(new_data)} 条 = 总计 {len(combined_data)} 条")
        
        return combined_data

    def calculate_top_10th_gainer_return_incremental(self, stock_data_dict: Dict[str, pd.DataFrame], force_recalculate=False) -> pd.Series:
        """
        增量计算第10名涨幅股票涨幅指标（基于个股GAIN_10D数据）
        """
        self.logger.info("开始第10名涨幅股票涨幅增量计算（基于个股GAIN_10D数据）...")
        
        # 尝试加载现有数据
        existing_data = self.load_top_10th_gainer_return(use_latest=True)
        
        if force_recalculate or existing_data is None or existing_data.empty:
            # 强制重算或没有现有数据，进行全量计算
            self.logger.info("执行第10名涨幅股票涨幅全量计算...")
            return MarketIndicators.calculate_top_10th_gainer_return(stock_data_dict)
        
        # 获取股票数据中最新的日期
        latest_stock_date = None
        for stock_df in stock_data_dict.values():
            if stock_df is not None and not stock_df.empty:
                stock_latest = pd.to_datetime(stock_df.index).max()
                if latest_stock_date is None or stock_latest > latest_stock_date:
                    latest_stock_date = stock_latest
        
        if latest_stock_date is None:
            self.logger.warning("无法获取股票数据的最新日期")
            return existing_data
            
        # 获取现有数据的最新日期
        existing_latest_date = existing_data.index.max()
        
        # 如果现有数据已经是最新的，直接返回
        # 注意：对于盘中更新，即使日期相同也需要更新当天数据
        if existing_latest_date > latest_stock_date:
            self.logger.info(f"第10名涨幅股票涨幅数据已是最新 (现有: {existing_latest_date.strftime('%Y-%m-%d')}, 股票: {latest_stock_date.strftime('%Y-%m-%d')})")
            return existing_data
        elif existing_latest_date == latest_stock_date:
            self.logger.info(f"第10名涨幅股票涨幅数据日期相同，为支持盘中更新将重新计算当天数据")
        
        # 计算需要更新的日期范围（现在不需要额外的回看窗口，因为GAIN_10D已经预计算好了）
        recalc_days = 5  # 大幅减少重新计算的天数，因为现在只需要读取GAIN_10D字段
        if len(existing_data) >= recalc_days:
            start_recalc_date = existing_data.index[-recalc_days]
            # 移除需要重新计算的部分
            base_data = existing_data[existing_data.index < start_recalc_date].copy()
            self.logger.info(f"增量模式：保留 {len(base_data)} 条历史数据，重新计算从 {start_recalc_date.strftime('%Y-%m-%d')} 开始的数据")
        else:
            # 如果历史数据不足5天，全量重新计算
            self.logger.info("历史数据不足5天，执行全量重新计算")
            return MarketIndicators.calculate_top_10th_gainer_return(stock_data_dict)
        
        # 构建需要重新计算的股票数据（现在只需要确保有GAIN_10D字段即可）
        recalc_stock_data = {}
        for stock_code, stock_df in stock_data_dict.items():
            if stock_df is None or stock_df.empty or 'GAIN_10D' not in stock_df.columns:
                continue
            
            # 过滤到需要重新计算的日期范围（不需要额外的历史数据）
            filtered_df = stock_df[stock_df.index >= start_recalc_date]
            if not filtered_df.empty:
                recalc_stock_data[stock_code] = filtered_df
        
        self.logger.info(f"重新计算第10名涨幅股票涨幅：从 {start_recalc_date.strftime('%Y-%m-%d')} 到 {latest_stock_date.strftime('%Y-%m-%d')}")
        self.logger.info(f"使用 {len(recalc_stock_data)} 只股票数据进行重新计算")
        
        # 计算新数据
        new_data = MarketIndicators.calculate_top_10th_gainer_return(recalc_stock_data)
        
        if new_data is None or new_data.empty:
            self.logger.warning("重新计算结果为空，返回原有数据")
            return existing_data
        
        # 只保留需要更新的部分
        new_data = new_data[new_data.index >= start_recalc_date]
        
        # 合并基础数据和新计算的数据
        combined_data = pd.concat([base_data, new_data]).drop_duplicates().sort_index()
        
        self.logger.info(f"第10名涨幅股票涨幅增量计算完成: 基础数据 {len(base_data)} 条 + 新计算 {len(new_data)} 条 = 总计 {len(combined_data)} 条")
        
        return combined_data

    def calculate_momentum_profit_effect_incremental(self, stock_data_dict: Dict[str, pd.DataFrame], force_recalculate=False) -> pd.Series:
        """
        增量计算动量赚钱效应指标
        """
        self.logger.info("开始动量赚钱效应增量计算...")
        
        # 尝试加载现有数据
        existing_data = self.load_momentum_profit_effect(use_latest=True)
        
        if force_recalculate or existing_data is None or existing_data.empty:
            # 强制重算或没有现有数据，进行全量计算
            self.logger.info("执行动量赚钱效应全量计算...")
            return MarketIndicators.calculate_momentum_profit_effect(stock_data_dict)
        
        # 获取股票数据中最新的日期
        latest_stock_date = None
        for stock_df in stock_data_dict.values():
            if stock_df is not None and not stock_df.empty:
                stock_latest = pd.to_datetime(stock_df.index).max()
                if latest_stock_date is None or stock_latest > latest_stock_date:
                    latest_stock_date = stock_latest
        
        if latest_stock_date is None:
            self.logger.warning("无法获取股票数据的最新日期")
            return existing_data
            
        # 获取现有数据的最新日期
        existing_latest_date = existing_data.index.max()
        
        # 如果现有数据已经是最新的，直接返回
        # 注意：对于盘中更新，即使日期相同也需要更新当天数据
        if existing_latest_date > latest_stock_date:
            self.logger.info(f"动量赚钱效应数据已是最新 (现有: {existing_latest_date.strftime('%Y-%m-%d')}, 股票: {latest_stock_date.strftime('%Y-%m-%d')})")
            return existing_data
        elif existing_latest_date == latest_stock_date:
            self.logger.info(f"动量赚钱效应数据日期相同，为支持盘中更新将重新计算当天数据")
        
        # 计算需要更新的日期范围（包括重新计算最近30天确保准确性）
        recalc_days = 30
        if len(existing_data) >= recalc_days:
            start_recalc_date = existing_data.index[-recalc_days]
            # 移除需要重新计算的部分
            base_data = existing_data[existing_data.index < start_recalc_date].copy()
            self.logger.info(f"增量模式：保留 {len(base_data)} 条历史数据，重新计算从 {start_recalc_date.strftime('%Y-%m-%d')} 开始的数据")
        else:
            # 如果历史数据不足30天，全量重新计算
            self.logger.info("历史数据不足30天，执行全量重新计算")
            return MarketIndicators.calculate_momentum_profit_effect(stock_data_dict)
            
        # 构建需要重新计算的股票数据
        recalc_stock_data = {}
        for stock_code, stock_df in stock_data_dict.items():
            if stock_df is None or stock_df.empty or '收盘' not in stock_df.columns:
                continue
                
            # 只保留需要重新计算日期范围内的数据（为了计算收益率，需要前一天的数据）
            stock_df_filtered = stock_df[stock_df.index >= (start_recalc_date - pd.Timedelta(days=5))]
            if not stock_df_filtered.empty:
                recalc_stock_data[stock_code] = stock_df_filtered
        
        if not recalc_stock_data:
            self.logger.warning("没有可用于重新计算的股票数据")
            return existing_data
            
        # 计算新的动量赚钱效应数据
        self.logger.info(f"重新计算动量赚钱效应：从 {start_recalc_date.strftime('%Y-%m-%d')} 到 {latest_stock_date.strftime('%Y-%m-%d')}")
        self.logger.info(f"使用 {len(recalc_stock_data)} 只股票数据进行重新计算")
        
        # 临时修改print输出，使其通过logger输出
        import builtins
        original_print = builtins.print
        def logger_print(*args, **kwargs):
            message = ' '.join(str(arg) for arg in args)
            if '正在计算第' in message:
                # 只记录关键进度，避免日志过多
                if '第 1/' in message or '/3772' in message or '/3775' in message:
                    if int(message.split('第 ')[1].split('/')[0]) % 200 == 1:  # 每200条记录一次
                        self.logger.info(message)
            else:
                self.logger.info(message)
        
        builtins.print = logger_print
        try:
            new_data = MarketIndicators.calculate_momentum_profit_effect(recalc_stock_data)
        finally:
            builtins.print = original_print
        
        if new_data is None or new_data.empty:
            self.logger.warning("重新计算的动量赚钱效应数据为空")
            return existing_data
        
        # 只保留需要的新数据部分
        new_data_filtered = new_data[new_data.index >= start_recalc_date]
        
        if new_data_filtered.empty:
            self.logger.warning("过滤后的新计算数据为空")
            return existing_data
        
        # 合并数据
        combined_data = pd.concat([base_data, new_data_filtered]).sort_index()
        combined_data = combined_data[~combined_data.index.duplicated(keep='last')]  # 去重，保留最新的
        
        self.logger.info(f"动量赚钱效应增量计算完成: 基础数据 {len(base_data)} 条 + 新计算 {len(new_data_filtered)} 条 = 总计 {len(combined_data)} 条")
        
        return combined_data

    def calculate_indicators(self, force_recalculate=False) -> Dict[str, pd.Series]:
        """计算所有市场指标"""
        self.logger.info("开始计算市场指标...")
        
        # 加载股票数据
        stock_data = self.load_stock_data()
        
        # 计算趋势流动性和趋势流动性比例
        trend_liquidity = self.calculate_trend_liquidity(stock_data)
        trend_liquidity_ratio = self.calculate_trend_liquidity_ratio(stock_data)
        
        # 计算趋势流动性比例的KAMA
        trend_liquidity_ratio_kama = self.calculate_trend_liquidity_ratio_kama(stock_data)
        
        # 计算趋势流动性比例KAMA的MACD
        kama_macd_result = self.calculate_trend_liquidity_ratio_kama_macd(kama_data=trend_liquidity_ratio_kama)
        
        # 计算趋势流动性比例罗盘指标
        trend_liquidity_ratio_compass = self.calculate_trend_liquidity_ratio_compass(
            stock_data_dict=stock_data, macd_data=kama_macd_result)
        
        # 计算趋势个股数量
        trend_stock_count = self.calculate_trend_stock_count(stock_data)
        
        # 计算250日新高个股数量
        new_high_250_count = self.calculate_new_high_250_count(stock_data)
        
        # 计算涨停、跌停个股数量
        limit_up_count = self.calculate_limit_up_count(stock_data)
        limit_down_count = self.calculate_limit_down_count(stock_data)
        
        # 加载市场结构数据计算趋势行业数量
        try:
            market_structure_df = self.load_market_structure()
            
            # 检查第一行的industry_amounts
            first_row = market_structure_df.iloc[0]
            print(f"\n检查第一行industry_amounts:")
            print(f"日期: {first_row['date']}")
            print(f"行业成交额: {first_row['industry_amounts']}")
            
            trend_industry_count = self.calculate_trend_industry_count(market_structure_df)
            print(f"\n计算得到的趋势行业数量:\n{trend_industry_count.head()}")  # 调试信息
        except Exception as e:
            self.logger.error(f"计算趋势行业数量时出错: {e}")
            import traceback
            print(traceback.format_exc())  # 打印完整错误信息
            trend_industry_count = pd.Series()
        
        # 计算前10名个股成交额占比
        top_10_amount_ratio = MarketIndicators.calculate_top_10_amount_ratio(stock_data)
        
        indicators = {
            'trend_liquidity': trend_liquidity,
            'trend_industry_count': trend_industry_count,
            'trend_liquidity_ratio': trend_liquidity_ratio,
            'trend_liquidity_ratio_kama': trend_liquidity_ratio_kama,  # 添加趋势流动性比例KAMA指标
            'trend_liquidity_ratio_kama_macd': kama_macd_result['macd'],  # 添加KAMA-MACD线
            'trend_liquidity_ratio_kama_signal': kama_macd_result['signal'],  # 添加KAMA-MACD信号线
            'trend_liquidity_ratio_kama_histogram': kama_macd_result['histogram'],  # 添加KAMA-MACD柱状图
            'trend_liquidity_ratio_compass': trend_liquidity_ratio_compass,  # 添加趋势流动性比例罗盘指标
            'trend_stock_count': trend_stock_count,  # 添加趋势个股数量指标
            'new_high_250_count': new_high_250_count,  # 添加250日新高个股数量指标
            'limit_up_count': limit_up_count,  # 添加涨停家数指标
            'limit_down_count': limit_down_count,  # 添加跌停家数指标
            'top_10_amount_ratio': top_10_amount_ratio  # 添加前10名个股成交额占比指标
        }
        
        self.logger.info("市场指标计算完成")
        return indicators
    
    def save_indicators(self, indicators: Dict[str, pd.Series]):
        """保存市场指标"""
        self.logger.info("开始保存市场指标...")
        timestamp = datetime.now().strftime('%Y%m%d')
        
        # 保存每个指标
        for name, data in indicators.items():
            if data is not None and not data.empty:
                # 转换为小写文件名格式
                file_name = name.lower()
                latest_file = os.path.join(self.market_indicators_dir, f'{file_name}_latest.pkl')
                dated_file = os.path.join(self.market_indicators_dir, f'{file_name}_{timestamp}.pkl')
                
                # 保存最新版本
                data.to_pickle(latest_file)
                # 保存日期版本
                data.to_pickle(dated_file)
                
                self.logger.info(f"保存{name}指标完成，共{len(data)}条记录")
            else:
                self.logger.warning(f"{name}指标数据为空，跳过保存")
        
        self.logger.info("市场指标保存完成")
    
    def update_market_indicators(self, force_recalculate=False, preloaded_stock_data=None, preloaded_market_structure=None, preloaded_indicators=None):
        """更新所有市场指标的主函数（支持增量计算）"""
        try:
            self.logger.info("开始更新市场指标...")
            start_time = time.time() # 添加计时
            
            # 预加载历史指标数据，避免增量计算中的重复文件读取
            if preloaded_indicators is None:
                self.logger.info("预加载历史指标数据以避免重复读取...")
                preloaded_indicators = {
                    'trend_liquidity_ratio': self.load_trend_liquidity_ratio(use_latest=True),
                    'trend_liquidity_ratio_kama': self.load_trend_liquidity_ratio_kama(use_latest=True),
                    'trend_liquidity_ratio_kama_macd': self.load_trend_liquidity_ratio_kama_macd(use_latest=True),
                    'trend_liquidity_ratio_kama_signal': self.load_trend_liquidity_ratio_kama_signal(use_latest=True),
                    'trend_liquidity_ratio_kama_histogram': self.load_trend_liquidity_ratio_kama_histogram(use_latest=True),
                    'trend_liquidity_ratio_compass': self.load_trend_liquidity_ratio_compass(use_latest=True),
                    'absolute_winter': self.load_absolute_winter(use_latest=True),
                    'top_50_gainers_avg_return': self.load_top_50_gainers_avg_return(use_latest=True),
                    'top_10th_gainer_return': self.load_top_10th_gainer_return(use_latest=True),
                    'top_10_amount_ratio': self.load_top_10_amount_ratio(use_latest=True),
                    'momentum_profit_effect': self.load_momentum_profit_effect(use_latest=True),
                    'adx_industry_trend_ratio': self.load_adx_industry_trend_ratio(use_latest=True),
                    'market_weekly_adx_ratio': self.load_market_weekly_adx_ratio(use_latest=True),
                    'market_daily_adx_ratio': self.load_market_daily_adx_ratio(use_latest=True),
                }
                # 过滤掉为None的数据
                preloaded_indicators = {k: v for k, v in preloaded_indicators.items() if v is not None}
                self.logger.info(f"预加载了 {len(preloaded_indicators)} 个历史指标数据")
            else:
                self.logger.info("使用传入的预加载指标数据")

            stock_data_dict = preloaded_stock_data
            if stock_data_dict is None:
                self.logger.info("没有预加载数据，将从磁盘加载股票数据...")
                stock_data_dict = self.load_stock_data() # 如果没有提供，则加载
                if not stock_data_dict:
                     self.logger.error("未能加载股票数据，无法计算市场指标。")
                     return False

            # 使用预加载的市场结构数据或从文件加载
            market_structure_df = preloaded_market_structure
            if market_structure_df is None:
                self.logger.info("没有预加载的市场结构数据，从文件加载...")
                market_structure_df = self.load_market_structure()
                if market_structure_df is None or market_structure_df.empty:
                    self.logger.error("未能加载市场结构数据，部分指标可能无法计算。")
            else:
                self.logger.info("使用预加载的市场结构数据，避免重复文件读取。")

            indicators = {}
            # 更新函数列表以匹配将要优化的函数
            calculation_functions = {
                'TREND_LIQUIDITY': MarketIndicators.calculate_trend_liquidity,
                'TREND_LIQUIDITY_RATIO': self.calculate_trend_liquidity_ratio,
                'TREND_LIQUIDITY_RATIO_KAMA': self.calculate_trend_liquidity_ratio_kama,
                'TREND_LIQUIDITY_RATIO_KAMA_MACD': self.calculate_trend_liquidity_ratio_kama_macd,
                'TREND_LIQUIDITY_RATIO_COMPASS': self.calculate_trend_liquidity_ratio_compass,
                'ABSOLUTE_WINTER': self.calculate_absolute_winter,
                'NEW_HIGH_250_COUNT': MarketIndicators.calculate_new_high_250_count,
                'LIMIT_UP_COUNT': MarketIndicators.calculate_limit_up_count,
                'LIMIT_DOWN_COUNT': MarketIndicators.calculate_limit_down_count,
                'TREND_STOCK_COUNT': MarketIndicators.calculate_trend_stock_count,
                'STARTUP_BREAKTHROUGH_STOCK_COUNT': MarketIndicators.calculate_startup_breakthrough_stock_count,
                'MOMENTUM_PROFIT_EFFECT': self.calculate_momentum_profit_effect_incremental,
                'TOP_50_GAINERS_AVG_RETURN': self.calculate_top_gainers_avg_return_incremental,
                'TOP_10TH_GAINER_RETURN': self.calculate_top_10th_gainer_return_incremental,
                'TOP_10_AMOUNT_RATIO': MarketIndicators.calculate_top_10_amount_ratio,
                'ADX_INDUSTRY_TREND_RATIO': self.calculate_adx_industry_trend_ratio_incremental,
                'MARKET_WEEKLY_ADX_RATIO': self.calculate_market_weekly_adx_ratio_incremental,
                'MARKET_DAILY_ADX_RATIO': self.calculate_market_daily_adx_ratio_incremental,
            }

            # 计算不依赖 market_structure_df 的指标（支持增量计算）
            for name, func in calculation_functions.items():
                self.logger.info(f"计算指标: {name}...")
                try:
                     # 检查是否支持增量计算
                     if name in ['MOMENTUM_PROFIT_EFFECT', 'TOP_50_GAINERS_AVG_RETURN', 'TOP_10TH_GAINER_RETURN', 'ADX_INDUSTRY_TREND_RATIO', 'MARKET_WEEKLY_ADX_RATIO', 'MARKET_DAILY_ADX_RATIO']:
                         # 支持增量计算的指标
                         if name == 'MARKET_WEEKLY_ADX_RATIO':
                             indicators[name] = func(
                                 stock_data_dict,
                                 market_structure_df=market_structure_df,
                                 force_recalculate=force_recalculate
                             )
                         elif name == 'MARKET_DAILY_ADX_RATIO':
                             indicators[name] = func(stock_data_dict, force_recalculate=force_recalculate)
                         else:
                             indicators[name] = func(stock_data_dict, force_recalculate=force_recalculate)
                     elif name == 'TOP_10_AMOUNT_RATIO':
                         # TOP_10_AMOUNT_RATIO 是静态方法，不支持增量计算
                         indicators[name] = func(stock_data_dict)
                     elif name == 'TREND_LIQUIDITY_RATIO_KAMA':
                         # KAMA指标使用增量计算，可以利用已计算的趋势流动性比例
                         if 'TREND_LIQUIDITY_RATIO' in indicators and indicators['TREND_LIQUIDITY_RATIO'] is not None:
                             indicators[name] = self.calculate_trend_liquidity_ratio_kama_incremental(
                                 stock_data_dict=stock_data_dict,
                                 trend_liquidity_ratio=indicators['TREND_LIQUIDITY_RATIO'],
                                 force_recalculate=force_recalculate
                             )
                         else:
                             indicators[name] = self.calculate_trend_liquidity_ratio_kama_incremental(
                                 stock_data_dict=stock_data_dict,
                                 force_recalculate=force_recalculate
                             )
                     elif name == 'TREND_LIQUIDITY_RATIO_KAMA_MACD':
                         # MACD指标使用增量计算，可以利用已计算的KAMA数据
                         if 'TREND_LIQUIDITY_RATIO_KAMA' in indicators and indicators['TREND_LIQUIDITY_RATIO_KAMA'] is not None:
                             macd_result = self.calculate_trend_liquidity_ratio_kama_macd_incremental(
                                 stock_data_dict=stock_data_dict,
                                 kama_data=indicators['TREND_LIQUIDITY_RATIO_KAMA'],
                                 force_recalculate=force_recalculate
                             )
                         else:
                             macd_result = self.calculate_trend_liquidity_ratio_kama_macd_incremental(
                                 stock_data_dict=stock_data_dict,
                                 force_recalculate=force_recalculate
                             )
                         # MACD返回字典，需要分别存储三个组件
                         indicators['TREND_LIQUIDITY_RATIO_KAMA_MACD'] = macd_result['macd']
                         indicators['TREND_LIQUIDITY_RATIO_KAMA_SIGNAL'] = macd_result['signal']
                         indicators['TREND_LIQUIDITY_RATIO_KAMA_HISTOGRAM'] = macd_result['histogram']
                         continue  # 跳过后续的日志和验证，因为已经手动处理了
                     elif name == 'TREND_LIQUIDITY_RATIO_COMPASS':
                         # 罗盘指标使用增量计算，依赖MACD数据
                         if ('TREND_LIQUIDITY_RATIO_KAMA_MACD' in indicators and 
                             'TREND_LIQUIDITY_RATIO_KAMA_SIGNAL' in indicators and 
                             'TREND_LIQUIDITY_RATIO_KAMA_HISTOGRAM' in indicators):
                             macd_data = {
                                 'macd': indicators['TREND_LIQUIDITY_RATIO_KAMA_MACD'],
                                 'signal': indicators['TREND_LIQUIDITY_RATIO_KAMA_SIGNAL'],
                                 'histogram': indicators['TREND_LIQUIDITY_RATIO_KAMA_HISTOGRAM']
                             }
                             indicators[name] = self.calculate_trend_liquidity_ratio_compass_incremental(
                                 stock_data_dict=stock_data_dict,
                                 macd_data=macd_data
                             )
                         else:
                             indicators[name] = self.calculate_trend_liquidity_ratio_compass_incremental(
                                 stock_data_dict=stock_data_dict
                             )
                     elif name == 'ABSOLUTE_WINTER':
                         # 绝对冬季指标使用增量计算，依赖MACD数据
                         if ('TREND_LIQUIDITY_RATIO_KAMA_MACD' in indicators and 
                             'TREND_LIQUIDITY_RATIO_KAMA_SIGNAL' in indicators):
                             macd_data = {
                                 'macd': indicators['TREND_LIQUIDITY_RATIO_KAMA_MACD'],
                                 'signal': indicators['TREND_LIQUIDITY_RATIO_KAMA_SIGNAL'],
                                 'histogram': indicators.get('TREND_LIQUIDITY_RATIO_KAMA_HISTOGRAM')
                             }
                             indicators[name] = self.calculate_absolute_winter_incremental(
                                 stock_data_dict=stock_data_dict,
                                 macd_data=macd_data
                             )
                         else:
                             indicators[name] = self.calculate_absolute_winter_incremental(
                                 stock_data_dict=stock_data_dict
                             )
                     elif name == 'TREND_LIQUIDITY_RATIO':
                         # 趋势流动性比例可以利用已计算的TREND_LIQUIDITY结果
                         if 'TREND_LIQUIDITY' in indicators and indicators['TREND_LIQUIDITY'] is not None:
                             self.logger.info("使用已计算的TREND_LIQUIDITY结果，避免重复计算...")
                             # 计算总成交额（这里仍需要计算，但可以复用逻辑）
                             total_amount = self._calculate_daily_amounts(stock_data_dict, trend_only=False)
                             trend_liquidity = indicators['TREND_LIQUIDITY']
                             # 确保两个Series使用相同的索引
                             common_dates = total_amount.index.intersection(trend_liquidity.index)
                             if common_dates.empty:
                                 self.logger.warning("趋势流动性和总成交额没有共同日期，无法计算比例。")
                                 indicators[name] = pd.Series(dtype=float)
                             else:
                                 # 使用 reindex 确保对齐
                                 trend_liquidity = trend_liquidity.reindex(common_dates, fill_value=0)
                                 total_amount = total_amount.reindex(common_dates, fill_value=0)
                                 # 计算比例
                                 ratio = trend_liquidity / total_amount
                                 ratio = ratio.replace([float('inf'), -float('inf')], 0)
                                 ratio = ratio.fillna(0)
                                 indicators[name] = ratio * 100  # 转换为百分比
                                 self.logger.info(f"计算趋势流动性比例 - 最后5天数据:")
                                 # 显示最后5天的详细数据
                                 display_data = pd.DataFrame({
                                     'Trend': trend_liquidity.tail(),
                                     'Total': total_amount.tail(),
                                     'Ratio': ratio.tail() * 100
                                 })
                                 self.logger.info(f"\n{display_data}")
                                 self.logger.info("趋势流动性比例计算完成。")
                         else:
                             # 备用方案：使用原始函数
                             indicators[name] = func(stock_data_dict)
                     else:
                         # 其他指标暂时使用全量计算
                         indicators[name] = func(stock_data_dict)
                         
                     # 添加日志确认计算完成
                     if indicators.get(name) is not None:
                          self.logger.info(f"指标 {name} 计算完成，数据点: {len(indicators[name])}")
                     else:
                          self.logger.warning(f"指标 {name} 计算结果为空或失败。")
                except Exception as e:
                     self.logger.error(f"计算指标 {name} 时出错: {e}", exc_info=True)

            # 计算依赖 market_structure_df 的指标
            if market_structure_df is not None and not market_structure_df.empty:
                 self.logger.info("计算指标: TREND_INDUSTRY_COUNT...")
                 try:
                     # 直接调用优化后的函数
                     indicators['TREND_INDUSTRY_COUNT'] = self.calculate_trend_industry_count(market_structure_df)
                     if indicators.get('TREND_INDUSTRY_COUNT') is not None:
                         self.logger.info(f"指标 TREND_INDUSTRY_COUNT 计算完成，数据点: {len(indicators['TREND_INDUSTRY_COUNT'])}")
                     else:
                         self.logger.warning(f"指标 TREND_INDUSTRY_COUNT 计算结果为空或失败。")
                 except Exception as e:
                     self.logger.error(f"计算指标 TREND_INDUSTRY_COUNT 时出错: {e}", exc_info=True)
            else:
                 self.logger.warning("跳过 TREND_INDUSTRY_COUNT 计算，因为缺少市场结构数据。")


            # 保存指标并返回计算结果
            if indicators:
                # 过滤掉值为 None 的指标，避免保存失败
                valid_indicators = {k: v for k, v in indicators.items() if v is not None and not v.empty}
                if valid_indicators:
                    self.save_indicators(valid_indicators)
                    end_time = time.time() # 添加计时
                    self.logger.info(f"市场指标计算和保存完成，耗时: {end_time - start_time:.2f} 秒。")
                    # 返回计算出的指标数据，避免后续重复加载
                    return valid_indicators
                else:
                    self.logger.warning("没有成功计算出任何有效的市场指标进行保存。")
                    return None
            else:
                self.logger.warning("没有成功计算出任何市场指标。")
                return None
            
        except Exception as e:
            self.logger.error(f"更新市场指标时发生错误: {e}")
            return False

    def load_market_structure(self) -> pd.DataFrame:
        """加载市场结构数据"""
        try:
            file_path = os.path.join(self.market_structure_dir, "daily_market_structure.pkl")
            # print(f"尝试加载市场结构数据: {file_path}")  # 注释以提升性能
            if os.path.exists(file_path):
                data = self._read_pickle(file_path)
                if data is None:
                    return None
                # print(f"加载成功，数据形状: {data.shape}")  # 注释以提升性能
                return data
            else:
                # print("文件不存在")  # 注释以提升性能
                pass
        except Exception as e:
            self.logger.error(f"加载市场结构数据失败: {e}")
            # print(f"加载失败: {e}")  # 注释以提升性能
        return None

    def load_industry_stocks(self) -> pd.DataFrame:
        """加载行业个股对应关系"""
        try:
            file_path = os.path.join(self.industry_dir, "sw_industry_stocks.pkl")
            # print(f"尝试加载行业个股数据: {file_path}")  # 注释以提升性能
            if os.path.exists(file_path):
                data = self._read_pickle(file_path)
                if data is None:
                    return None
                # print(f"加载成功，数据形状: {data.shape}")  # 注释以提升性能
                return data
            else:
                # print("文件不存在")  # 注释以提升性能
                pass
        except Exception as e:
            self.logger.error(f"加载行业个股数据失败: {e}")
            # print(f"加载失败: {e}")  # 注释以提升性能
        return None

    def load_trend_liquidity(self, use_latest=True):
        """加载趋势个股流动性数据"""
        try:
            if use_latest:
                file_path = os.path.join(self.market_indicators_dir, 'trend_liquidity_latest.pkl')
            else:
                # 获取最新的日期文件
                files = glob.glob(os.path.join(self.market_indicators_dir, 'trend_liquidity_2*.pkl'))
                files = [f for f in files if not f.endswith('latest.pkl') 
                        and os.path.basename(f).startswith('trend_liquidity_')]
                if not files:
                    print("没有找到趋势个股流动性数据文件")
                    return None
                file_path = max(files, key=os.path.getctime)
            
            self.logger.debug(f"加载趋势个股流动性数据文件: {file_path}")
            data = self._read_pickle(file_path)
            self.logger.debug("趋势个股流动性数据加载完成")
            return data
        except Exception as e:
            print(f"加载趋势个股流动性数据时出错: {e}")
            import traceback
            print(traceback.format_exc())
            return None

    def load_trend_industry_count(self, use_latest=True):
        """加载趋势行业数量数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'trend_industry_count_latest.pkl')
        else:
            # 获取最新的日期文件
            files = glob.glob(os.path.join(self.market_indicators_dir, 'trend_industry_count_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getctime)
        
        try:
            return self._read_pickle(file_path)
        except Exception as e:
            print(f"加载趋势行业数量数据时出错: {e}")
            return None

    def load_trend_liquidity_ratio(self, use_latest=True):
        """加载趋势流动性比例数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'trend_liquidity_ratio_latest.pkl')
        else:
            # 获取最新的日期文件
            files = glob.glob(os.path.join(self.market_indicators_dir, 'trend_liquidity_ratio_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getctime)
        
        try:
            return self._read_pickle(file_path)
        except Exception as e:
            print(f"加载趋势流动性比例数据时出错: {e}")
            return None

    def load_trend_liquidity_ratio_kama(self, use_latest=True):
        """加载趋势流动性比例KAMA数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'trend_liquidity_ratio_kama_latest.pkl')
        else:
            # 获取最新的日期文件
            files = glob.glob(os.path.join(self.market_indicators_dir, 'trend_liquidity_ratio_kama_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getctime)
        
        try:
            return self._read_pickle(file_path)
        except Exception as e:
            print(f"加载趋势流动性比例KAMA数据时出错: {e}")
            return None

    def load_trend_liquidity_ratio_kama_macd(self, use_latest=True):
        """加载趋势流动性比例KAMA-MACD数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'trend_liquidity_ratio_kama_macd_latest.pkl')
        else:
            files = glob.glob(os.path.join(self.market_indicators_dir, 'trend_liquidity_ratio_kama_macd_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getctime)
        
        try:
            return self._read_pickle(file_path)
        except Exception as e:
            print(f"加载趋势流动性比例KAMA-MACD数据时出错: {e}")
            return None

    def load_trend_liquidity_ratio_kama_signal(self, use_latest=True):
        """加载趋势流动性比例KAMA-MACD信号线数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'trend_liquidity_ratio_kama_signal_latest.pkl')
        else:
            files = glob.glob(os.path.join(self.market_indicators_dir, 'trend_liquidity_ratio_kama_signal_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getctime)
        
        try:
            return self._read_pickle(file_path)
        except Exception as e:
            print(f"加载趋势流动性比例KAMA-MACD信号线数据时出错: {e}")
            return None

    def load_trend_liquidity_ratio_kama_histogram(self, use_latest=True):
        """加载趋势流动性比例KAMA-MACD柱状图数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'trend_liquidity_ratio_kama_histogram_latest.pkl')
        else:
            files = glob.glob(os.path.join(self.market_indicators_dir, 'trend_liquidity_ratio_kama_histogram_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getctime)
        
        try:
            return self._read_pickle(file_path)
        except Exception as e:
            print(f"加载趋势流动性比例KAMA-MACD柱状图数据时出错: {e}")
            return None

    def load_trend_liquidity_ratio_compass(self, use_latest=True):
        """加载趋势流动性比例罗盘数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'trend_liquidity_ratio_compass_latest.pkl')
        else:
            files = glob.glob(os.path.join(self.market_indicators_dir, 'trend_liquidity_ratio_compass_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getctime)
        
        try:
            return self._read_pickle(file_path)
        except Exception as e:
            print(f"加载趋势流动性比例罗盘数据时出错: {e}")
            return None

    def save_trend_liquidity_ratio_compass(self, compass_data: pd.Series):
        """保存趋势流动性比例罗盘数据"""
        try:
            # 创建目录（如果不存在）
            os.makedirs(self.market_indicators_dir, exist_ok=True)
            
            # 保存为latest文件
            latest_path = os.path.join(self.market_indicators_dir, 'trend_liquidity_ratio_compass_latest.pkl')
            compass_data.to_pickle(latest_path)
            
            # 保存为带日期的备份文件
            today = datetime.now().strftime('%Y%m%d')
            backup_path = os.path.join(self.market_indicators_dir, f'trend_liquidity_ratio_compass_{today}.pkl')
            compass_data.to_pickle(backup_path)
            
            self.logger.info(f"趋势流动性比例罗盘数据已保存到 {latest_path} 和 {backup_path}")
        except Exception as e:
            self.logger.error(f"保存趋势流动性比例罗盘数据时出错: {e}")

    def load_absolute_winter(self, use_latest=True):
        """加载绝对冬季判断指标数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'absolute_winter_latest.pkl')
        else:
            files = glob.glob(os.path.join(self.market_indicators_dir, 'absolute_winter_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getctime)
        
        try:
            return self._read_pickle(file_path)
        except Exception as e:
            print(f"加载绝对冬季判断指标数据时出错: {e}")
            return None

    def save_absolute_winter(self, winter_data: pd.Series):
        """保存绝对冬季判断指标数据"""
        try:
            # 创建目录（如果不存在）
            os.makedirs(self.market_indicators_dir, exist_ok=True)
            
            # 保存为latest文件
            latest_path = os.path.join(self.market_indicators_dir, 'absolute_winter_latest.pkl')
            winter_data.to_pickle(latest_path)
            
            # 保存为带日期的备份文件
            today = datetime.now().strftime('%Y%m%d')
            backup_path = os.path.join(self.market_indicators_dir, f'absolute_winter_{today}.pkl')
            winter_data.to_pickle(backup_path)
            
            self.logger.info(f"绝对冬季判断指标数据已保存到 {latest_path} 和 {backup_path}")
        except Exception as e:
            self.logger.error(f"保存绝对冬季判断指标数据时出错: {e}")

    def calculate_industry_free_float_mv_ratio(
        self,
        stock_data_dict: Dict[str, pd.DataFrame] = None,
        industry_data: pd.DataFrame = None,
        lookback_days: int = 1260,
        force_recalculate: bool = False,
    ) -> pd.DataFrame:
        """        计算行业自由流通市值占比及5年分位数。

        行业占比 = 行业自由流通市值 / 全市场自由流通市值
        分位数窗口使用约5年交易日（默认1260日，含当日）。

        说明：此函数支持增量更新，优先复用历史文件，避免因 processed 缺失 daily_basic 导致只计算出最近少量日期。
        """
        try:
            self.logger.info("开始计算行业自由流通市值占比...")

            if stock_data_dict is None or not stock_data_dict:
                self.logger.info("未提供预加载股票数据，尝试从磁盘加载...")
                stock_data_dict = self.load_stock_data()
                if not stock_data_dict:
                    self.logger.error("未能加载股票数据，无法计算自由流通市值占比。")
                    return None

            if industry_data is None or industry_data.empty:
                self.logger.info("未提供行业映射数据，尝试从文件加载...")
                industry_data = self.load_industry_stocks()
                if industry_data is None or industry_data.empty:
                    self.logger.error("未能获取行业映射数据，无法计算自由流通市值占比。")
                    return None

            # 增量更新：优先复用历史文件，避免因 processed 缺失 daily_basic 导致“只算出最近少量日期”
            existing_ratio_df = None
            latest_existing_date = None
            if not force_recalculate:
                existing_ratio_df = self.load_industry_free_float_mv_ratio(use_latest=True)
                if (
                    existing_ratio_df is not None
                    and not existing_ratio_df.empty
                    and 'date' in existing_ratio_df.columns
                ):
                    try:
                        existing_ratio_df = existing_ratio_df.copy()
                        existing_ratio_df['date'] = pd.to_datetime(existing_ratio_df['date'])
                        latest_existing_date = existing_ratio_df['date'].max()
                        if pd.notna(latest_existing_date):
                            self.logger.info(
                                "检测到历史行业自由流通占比数据，最新日期: %s，将执行增量补齐/更新",
                                latest_existing_date.strftime('%Y-%m-%d'),
                            )
                    except Exception:
                        existing_ratio_df = None
                        latest_existing_date = None

            industry_map = dict(zip(industry_data['代码'], industry_data['行业']))
            industry_totals: Dict[str, pd.Series] = {}
            market_total = pd.Series(dtype=float)

            for stock_code, df in tqdm(stock_data_dict.items(), desc="汇总自由流通市值"):
                industry = industry_map.get(stock_code)
                if industry is None:
                    continue
                if df is None or df.empty:
                    continue

                # 获取或计算自由流通市值
                if 'free_float_mv' in df.columns:
                    ffmv = pd.to_numeric(df['free_float_mv'], errors='coerce')
                else:
                    required_cols = ['circ_mv', 'float_share', 'free_share']
                    if not all(col in df.columns for col in required_cols):
                        continue
                    circ_mv = pd.to_numeric(df['circ_mv'], errors='coerce')
                    float_share = pd.to_numeric(df['float_share'], errors='coerce')
                    free_share = pd.to_numeric(df['free_share'], errors='coerce')
                    valid_mask = (float_share > 0) & free_share.notna() & circ_mv.notna()
                    share_ratio = pd.Series(np.nan, index=df.index)
                    share_ratio.loc[valid_mask] = free_share.loc[valid_mask] / float_share.loc[valid_mask]
                    ffmv = circ_mv * share_ratio

                ffmv = ffmv.replace([np.inf, -np.inf], np.nan).dropna()
                if ffmv.empty:
                    continue

                ffmv.index = pd.to_datetime(ffmv.index)
                ffmv = ffmv.sort_index()

                # 增量更新时，仅汇总历史最新日期（含）之后的数据
                if latest_existing_date is not None and pd.notna(latest_existing_date):
                    ffmv = ffmv[ffmv.index >= latest_existing_date]
                    if ffmv.empty:
                        continue

                # 累加行业与全市场
                industry_totals[industry] = industry_totals.get(industry, pd.Series(dtype=float)).add(
                    ffmv, fill_value=0
                )
                market_total = market_total.add(ffmv, fill_value=0) if not market_total.empty else ffmv.copy()

            if not industry_totals or market_total.empty:
                self.logger.warning("未生成有效的行业自由流通市值数据。")
                # 增量模式下若本次无法计算新数据，则直接返回历史数据（避免覆盖）
                if existing_ratio_df is not None and not existing_ratio_df.empty:
                    return existing_ratio_df
                return None

            # 组装行业数据
            industry_records = []
            for industry, series in industry_totals.items():
                temp = series.sort_index().rename('free_float_mv').to_frame()
                temp['industry'] = industry
                temp = temp.reset_index()
                temp.rename(columns={temp.columns[0]: 'date'}, inplace=True)
                industry_records.append(temp)

            if not industry_records:
                self.logger.warning("行业数据为空，无法生成自由流通市值占比。")
                if existing_ratio_df is not None and not existing_ratio_df.empty:
                    return existing_ratio_df
                return None

            new_ratio_df = pd.concat(industry_records, ignore_index=True)
            new_ratio_df['date'] = pd.to_datetime(new_ratio_df['date'])
            market_total = market_total.sort_index()
            new_ratio_df['market_free_float_mv'] = new_ratio_df['date'].map(market_total)
            new_ratio_df['ratio'] = new_ratio_df['free_float_mv'] / new_ratio_df['market_free_float_mv']
            new_ratio_df['ratio'] = new_ratio_df['ratio'].replace([np.inf, -np.inf], np.nan)
            new_ratio_df = new_ratio_df.dropna(subset=['ratio'])

            if new_ratio_df.empty:
                self.logger.warning("本次计算得到的行业占比为空。")
                if existing_ratio_df is not None and not existing_ratio_df.empty:
                    return existing_ratio_df
                return None

            from bisect import bisect_left, bisect_right, insort

            def rolling_percentile(values: np.ndarray, window: int) -> list[float]:
                result = [np.nan] * len(values)
                sorted_window: list[float] = []
                for i, val in enumerate(values):
                    if i >= window:
                        old_val = values[i - window]
                        if not np.isnan(old_val):
                            idx = bisect_left(sorted_window, old_val)
                            if idx < len(sorted_window) and sorted_window[idx] == old_val:
                                sorted_window.pop(idx)
                    if np.isnan(val):
                        result[i] = np.nan
                        continue
                    insort(sorted_window, val)
                    if sorted_window:
                        pos = bisect_right(sorted_window, val)  # <= 当前值的数量
                        result[i] = pos / len(sorted_window)
                return result

            # 合并历史数据（增量模式）
            # 注意：不能按“日期”整块删除旧数据，否则当新数据某些行业缺失时会把旧行业行也一并删掉。
            # 这里按 (industry, date) 去重，确保只覆盖已重新计算出来的行业行。
            if existing_ratio_df is not None and not existing_ratio_df.empty and not force_recalculate:
                combined_df = pd.concat([existing_ratio_df, new_ratio_df], ignore_index=True)
            else:
                combined_df = new_ratio_df

            combined_df['date'] = pd.to_datetime(combined_df['date'])
            combined_df = (
                combined_df.sort_values(['industry', 'date'])
                .drop_duplicates(subset=['industry', 'date'], keep='last')
                .reset_index(drop=True)
            )

            # 重新计算5年窗口分位数（保证与历史文件计算口径一致）
            pctile_list = []
            for _, group in combined_df.groupby('industry', sort=False):
                values = group['ratio'].to_numpy()
                pctile_values = rolling_percentile(values, lookback_days)
                pctile_list.extend(pctile_values)

            combined_df['ratio_pctile_5y'] = pctile_list

            self.logger.info(f"行业自由流通市值占比计算完成，记录数: {len(combined_df)}")
            return combined_df
        except Exception as e:
            self.logger.error(f"计算行业自由流通市值占比时出错: {e}", exc_info=True)
            return None
    def save_industry_free_float_mv_ratio(self, ratio_df: pd.DataFrame):
        """保存行业自由流通市值占比结果"""
        try:
            os.makedirs(self.market_indicators_dir, exist_ok=True)
            latest_path = os.path.join(self.market_indicators_dir, 'industry_free_float_mv_ratio_latest.pkl')
            ratio_df.to_pickle(latest_path)
            today = datetime.now().strftime('%Y%m%d')
            dated_path = os.path.join(self.market_indicators_dir, f'industry_free_float_mv_ratio_{today}.pkl')
            ratio_df.to_pickle(dated_path)
            self.logger.info(f"行业自由流通市值占比数据已保存到 {latest_path} 和 {dated_path}")
        except Exception as e:
            self.logger.error(f"保存行业自由流通市值占比数据时出错: {e}")
            return None

    def load_industry_free_float_mv_ratio(self, use_latest: bool = True) -> pd.DataFrame:
        """加载行业自由流通市值占比结果"""
        try:
            latest_path = os.path.join(self.market_indicators_dir, 'industry_free_float_mv_ratio_latest.pkl')

            # 为避免 latest 被“短窗口数据”覆盖，这里做一个保护：
            # - 默认仍优先读取 latest
            # - 若发现存在明显更大的历史文件（通常代表更完整），则改用该文件
            candidate_backup_files = glob.glob(os.path.join(self.market_indicators_dir, 'industry_free_float_mv_ratio_*.pkl'))
            candidate_backup_files = [f for f in candidate_backup_files if not f.endswith('latest.pkl')]

            def _pick_largest_backup() -> str | None:
                if not candidate_backup_files:
                    return None
                try:
                    return max(candidate_backup_files, key=os.path.getsize)
                except Exception:
                    return max(candidate_backup_files, key=os.path.getctime)

            if use_latest and os.path.exists(latest_path):
                latest_df = self._read_pickle(latest_path)

                largest_backup = _pick_largest_backup()
                if largest_backup and os.path.exists(largest_backup):
                    try:
                        latest_size = os.path.getsize(latest_path)
                        backup_size = os.path.getsize(largest_backup)
                        if latest_size > 0 and backup_size > latest_size * 2:
                            self.logger.warning(
                                "检测到 industry_free_float_mv_ratio_latest.pkl 可能不完整（%d bytes），改用更完整的历史文件：%s（%d bytes）",
                                latest_size,
                                os.path.basename(largest_backup),
                                backup_size,
                            )
                            return self._read_pickle(largest_backup)
                    except Exception:
                        pass

                return latest_df

            if not use_latest:
                files = candidate_backup_files
                if not files:
                    return None
                file_path = max(files, key=os.path.getctime)
                return self._read_pickle(file_path)

            # latest 不存在时，回退到“最大历史文件”
            largest_backup = _pick_largest_backup()
            if largest_backup:
                return self._read_pickle(largest_backup)
            return None
        except Exception as e:
            self.logger.error(f"加载行业自由流通市值占比数据时出错: {e}")
            return None

    def calculate_high_liquidity_industry_durations(self, market_structure_df: pd.DataFrame = None, threshold: float = 100e8, force_recalculate: bool = False) -> pd.DataFrame:
        """
        计算每日满足高流动性条件的行业的持续天数 (已优化)

        Args:
            market_structure_df (pd.DataFrame, optional):
                预加载的市场结构数据。如果为 None，则尝试从文件加载。
            threshold (float, optional):
                定义高流动性的成交额阈值，默认为 100 亿。
            force_recalculate (bool, optional): 
                是否强制全量重新计算，默认False（增量计算）

        Returns:
            pd.DataFrame: 包含日期、行业、排名、成交额、是否高流动性、持续天数的数据框，
                          或在出错时返回 None。
        """
        try:
            # 1. 加载数据 (如果未提供)
            if market_structure_df is None:
                self.logger.info("未提供市场结构数据，尝试从文件加载...")
                market_structure_df = self.load_market_structure()
                if market_structure_df is None or market_structure_df.empty:
                    self.logger.error("未能加载市场结构数据，无法计算持续天数。")
                    return None
            else:
                self.logger.info("使用预加载的市场结构数据。")
                market_structure_df = market_structure_df.copy()

            if market_structure_df.empty:
                 self.logger.warning("市场结构数据为空，无法计算持续天数。")
                 return None

            # 确保 'date' 列和 'industry_amounts' 列存在且类型正确
            if 'date' not in market_structure_df.columns:
                 self.logger.error("市场结构数据缺少 'date' 列。")
                 return None
            if 'industry_amounts' not in market_structure_df.columns:
                self.logger.error("市场结构数据缺少 'industry_amounts' 列。")
                return None
            market_structure_df['date'] = pd.to_datetime(market_structure_df['date'])
            market_structure_df = market_structure_df.sort_values('date').reset_index(drop=True)
            # 清理 industry_amounts 中的非字典项
            if not all(isinstance(d, dict) for d in market_structure_df['industry_amounts'] if pd.notna(d)):
                self.logger.warning("'industry_amounts' 列包含非字典元素，尝试清理...")
                market_structure_df['industry_amounts'] = market_structure_df['industry_amounts'].apply(
                    lambda d: d if isinstance(d, dict) else {}
                )

            # 2. 检查是否需要增量更新
            existing_durations_df = None
            dates_to_calculate = None

            if not force_recalculate:
                existing_durations_df = self.load_high_liquidity_industry_durations()
                if existing_durations_df is not None and not existing_durations_df.empty:
                    existing_durations_df['date'] = pd.to_datetime(existing_durations_df['date'])
                    last_existing_date = existing_durations_df['date'].max()
                    market_structure_dates = set(market_structure_df['date'])
                    existing_dates = set(existing_durations_df['date'])
                    
                    # 获取市场结构数据的最新日期
                    latest_market_date = market_structure_df['date'].max()
                    
                    # 找出需要计算的新日期
                    new_dates = market_structure_dates - existing_dates
                    
                    # 检查是否需要重新计算最新日期（适用于盘中更新）
                    need_update_latest = False
                    if latest_market_date in existing_dates:
                        # 如果最新日期已存在，但可能是盘中数据更新，需要重新计算
                        need_update_latest = True
                        new_dates.add(latest_market_date)
                        self.logger.info(f"检测到最新交易日 {latest_market_date.strftime('%Y-%m-%d')} 需要重新计算（盘中更新）")
                    
                    if new_dates:
                        dates_to_calculate = sorted(new_dates)
                        if need_update_latest and len(new_dates) == 1:
                            self.logger.info(f"将重新计算最新交易日的持续天数: {dates_to_calculate[0].strftime('%Y-%m-%d')}")
                        else:
                            self.logger.info(f"检测到 {len(dates_to_calculate)} 个日期需要计算持续天数: {dates_to_calculate[0].strftime('%Y-%m-%d')} 至 {dates_to_calculate[-1].strftime('%Y-%m-%d')}")
                        
                        # 对于持续天数计算，我们需要包含一些历史数据来确保持续计算的正确性
                        # 取新日期之前的一段时间数据，以确保持续天数计算的连续性
                        min_new_date = min(dates_to_calculate)
                        # 获取新日期之前的365天数据（确保持续天数计算的连续性，支持超过90天的持续天数）
                        buffer_days = 365
                        all_dates = sorted(market_structure_dates)
                        min_idx = next((i for i, d in enumerate(all_dates) if d >= min_new_date), 0)
                        start_idx = max(0, min_idx - buffer_days)
                        dates_to_calculate = all_dates[start_idx:]
                        
                        if need_update_latest and len(new_dates) == 1:
                            self.logger.info(f"为确保持续天数计算连续性，将从 {dates_to_calculate[0].strftime('%Y-%m-%d')} 开始重新计算（盘中更新）")
                        else:
                            self.logger.info(f"为确保持续天数计算连续性，实际将从 {dates_to_calculate[0].strftime('%Y-%m-%d')} 开始重新计算")
                    else:
                        # 检查是否需要盘中更新
                        today = pd.Timestamp.now().normalize()
                        latest_existing = pd.to_datetime(existing_durations_df['date']).max()
                        
                        if latest_existing == today:
                            self.logger.info("检测到今日数据，为支持盘中更新将重新计算今日数据")
                            # 需要重新计算今日数据
                            dates_to_calculate = [today.strftime('%Y-%m-%d')]
                        else:
                            self.logger.info("持续天数数据已是最新，无需更新。")
                            return existing_durations_df
                else:
                    self.logger.info("未找到现有持续天数数据，将进行全量计算。")
                    force_recalculate = True

            if force_recalculate:
                self.logger.info(f"开始全量计算高流动性 (阈值 > {threshold/1e8:.0f} 亿) 行业持续天数 (优化版)...")
                dates_to_calculate = list(market_structure_df['date'])
                calculation_df = market_structure_df
            else:
                self.logger.info(f"开始增量计算高流动性 (阈值 > {threshold/1e8:.0f} 亿) 行业持续天数 (优化版)...")
                # 筛选需要计算的日期数据
                calculation_df = market_structure_df[market_structure_df['date'].isin(dates_to_calculate)].copy()

            # 3. 提取每日行业和成交额
            self.logger.info("展开行业数据...")
            try:
                ranks_df = calculation_df[['date', 'industry_amounts']].copy()
                ranks_df['items'] = ranks_df['industry_amounts'].apply(lambda d: list(d.items()))
                ranks_df = ranks_df.explode('items', ignore_index=True)
                # 处理空的 'items' 产生的 NaN 行
                ranks_df = ranks_df.dropna(subset=['items'])
                ranks_df[['industry', 'amount']] = pd.DataFrame(ranks_df['items'].tolist(), index=ranks_df.index)
                ranks_df = ranks_df.drop(columns=['industry_amounts', 'items'])
                ranks_df['amount'] = pd.to_numeric(ranks_df['amount'], errors='coerce').fillna(0.0)
            except Exception as e:
                self.logger.error(f"使用 explode 方法展开行业数据失败: {e}，回退到迭代方法")
                all_daily_ranks = []
                for index, row in tqdm(calculation_df.iterrows(), total=len(calculation_df), desc="提取每日数据(迭代)"):
                    date = row['date']
                    industry_amounts = row.get('industry_amounts')
                    if not isinstance(industry_amounts, dict) or not industry_amounts: continue
                    for industry, amount in industry_amounts.items():
                        amount_float = 0.0
                        if pd.notna(amount):
                           try: amount_float = float(amount)
                           except (ValueError, TypeError): pass
                        all_daily_ranks.append({'date': date, 'industry': industry, 'amount': amount_float})
                if not all_daily_ranks:
                     self.logger.warning("未能从市场结构数据中提取有效的行业数据(迭代)。")
                     return existing_durations_df if existing_durations_df is not None else None
                ranks_df = pd.DataFrame(all_daily_ranks)

            # 4. 计算每日排名 (仍然可以计算，但非必须)
            self.logger.info("计算每日排名...")
            ranks_df['rank'] = ranks_df.sort_values(['date', 'amount'], ascending=[True, False]) \
                                       .groupby('date') \
                                       .cumcount() + 1

            # 5. 标记是否为高流动性
            ranks_df['is_high_liquidity'] = ranks_df['amount'] > threshold

            # --- 向量化计算持续天数 (基于 is_high_liquidity) ---
            self.logger.info("向量化计算持续天数...")
            ranks_df = ranks_df.sort_values(['industry', 'date']).reset_index(drop=True)

            # 识别状态变化 (基于 is_high_liquidity)
            ranks_df['status_changed'] = ranks_df.groupby('industry')['is_high_liquidity'] \
                                                 .transform(lambda x: x.ne(x.shift()).fillna(True))

            # 创建连续块标识符
            ranks_df['block'] = ranks_df.groupby('industry')['status_changed'].cumsum()

            # 只计算高流动性状态下的持续天数
            ranks_df['duration'] = 0 # 初始化为 0
            mask_high_liquidity = ranks_df['is_high_liquidity']
            # 确保分组键唯一，避免 MultiIndex 错误
            group_keys = ['industry', 'block']
            ranks_df.loc[mask_high_liquidity, 'duration'] = ranks_df[mask_high_liquidity].groupby(group_keys).cumcount() + 1
            ranks_df['duration'] = ranks_df['duration'].astype(int)

            # 6. 合并新旧数据（如果是增量更新）
            if not force_recalculate and existing_durations_df is not None:
                # 获取市场结构数据的最新日期
                latest_market_date = market_structure_df['date'].max()
                market_structure_dates = set(market_structure_df['date'])
                
                # 只保留真正新增的日期数据（排除用于连续性计算的历史数据）
                actual_new_dates = market_structure_dates - set(existing_durations_df['date'])
                
                # 如果包含最新日期的重新计算，需要先移除旧的最新日期数据
                if latest_market_date in dates_to_calculate and latest_market_date not in actual_new_dates:
                    # 这是盘中更新的情况，最新日期已存在但需要更新
                    existing_durations_df = existing_durations_df[existing_durations_df['date'] != latest_market_date]
                    actual_new_dates.add(latest_market_date)
                    self.logger.info(f"已移除现有数据中 {latest_market_date.strftime('%Y-%m-%d')} 的旧记录，将使用新计算的数据")
                
                if actual_new_dates:
                    # 合并数据：保留旧数据，添加新数据
                    new_data = ranks_df[ranks_df['date'].isin(actual_new_dates)]
                    final_durations_df = pd.concat([existing_durations_df, new_data], ignore_index=True)
                    final_durations_df = final_durations_df.sort_values(['date', 'industry']).reset_index(drop=True)
                    self.logger.info(f"增量计算完成，新增/更新 {len(new_data)} 条记录，总计 {len(final_durations_df)} 条记录。")
                else:
                    final_durations_df = existing_durations_df
                    self.logger.info("无实际新数据需要添加，返回现有数据。")
            else:
                final_durations_df = ranks_df
                self.logger.info(f"全量计算完成，共计算了 {len(final_durations_df)} 条记录。")

            self.logger.info("持续天数计算完成。")
            # 返回包含所有信息的 DataFrame
            # 移除辅助列
            result_df = final_durations_df[['date', 'industry', 'rank', 'amount', 'is_high_liquidity', 'duration']].copy()

            # 添加日志
            if not result_df.empty:
                latest_date = result_df['date'].max()
                latest_high_liq = result_df[(result_df['date'] == latest_date) & (result_df['is_high_liquidity'])].sort_values('amount', ascending=False)
                self.logger.info(f"最新日期 ({latest_date.strftime('%Y-%m-%d')}) 高流动性行业持续天数 (Top 5 by Amount):")
                log_lines = []
                for _, row in latest_high_liq.head(5).iterrows():
                     log_lines.append(f"  行业: {row['industry']}, 成交额: {row['amount']/1e8:.2f}亿, 持续 {row['duration']} 天 (排名: {row['rank']})")
                if len(latest_high_liq) > 5:
                    log_lines.append(f"  ... (共 {len(latest_high_liq)} 个高流动性行业)")
                elif len(latest_high_liq) == 0:
                     log_lines.append("  (无)")
                self.logger.info("\n".join(log_lines))

            return result_df

        except Exception as e:
            self.logger.error(f"计算高流动性行业持续天数时出错: {e}", exc_info=True)
            return None

    def save_high_liquidity_industry_durations(self, durations_df: pd.DataFrame):
        """保存高流动性行业持续天数数据"""
        if durations_df is None or durations_df.empty:
            self.logger.warning("没有有效的高流动性持续天数数据可供保存。")
            return

        # 修改保存文件名
        output_path = os.path.join(self.market_indicators_dir, "high_liquidity_industry_durations.pkl")
        try:
            # 更新要保存的列
            columns_to_save = ['date', 'industry', 'rank', 'amount', 'is_high_liquidity', 'duration']
            columns_present = [col for col in columns_to_save if col in durations_df.columns]
            if not columns_present:
                 self.logger.error("持续天数 DataFrame 中缺少必要的列，无法保存。")
                 return
            subset_df = durations_df[columns_present].copy()
            subset_df.to_pickle(output_path)
            self.logger.info(f"高流动性行业持续天数数据已保存至: {output_path}")
        except Exception as e:
            self.logger.error(f"保存高流动性行业持续天数数据时出错: {e}", exc_info=True)

    def load_high_liquidity_industry_durations(self) -> pd.DataFrame:
        """加载高流动性行业持续天数数据"""
        # 修改加载的文件名
        file_path = os.path.join(self.market_indicators_dir, "high_liquidity_industry_durations.pkl")
        try:
            if os.path.exists(file_path):
                self.logger.info(f"加载高流动性持续天数数据: {file_path}")
                data = self._read_pickle(file_path)
                return data
            else:
                self.logger.warning(f"高流动性持续天数数据文件不存在: {file_path}")
        except Exception as e:
            self.logger.error(f"加载高流动性持续天数数据时出错: {e}", exc_info=True)
        return None

    def calculate_industry_crowding(
        self,
        market_structure_df: pd.DataFrame = None,
        lookback_days: int = 750,
        smooth_days: int = 5,
        force_recalculate: bool = False,
        amounts_column: str = "industry_total_amounts",
        data_file: str = "industry_crowding.pkl",
        metric_name: str = "行业拥挤度",
        expected_amount_basis: str = "total_amount",
    ) -> pd.DataFrame:
        """
        计算行业拥挤度指标（可配置口径）

        拥挤度 = 行业占比的5日平均在过去3年中的分位数
        行业占比 = 行业成交额/全市场总成交额（默认使用 industry_total_amounts）

        Args:
            market_structure_df (pd.DataFrame, optional): 预加载的市场结构数据。如果为 None，则尝试从文件加载。
            lookback_days (int, optional): 回看天数，默认750个交易日（约3年）
            smooth_days (int, optional): 平滑天数，默认5日
            force_recalculate (bool, optional): 是否强制全量重新计算，默认False（增量计算）
            amounts_column (str, optional): 市场结构数据中行业成交额字典列名（默认 industry_total_amounts）
            data_file (str, optional): 指标文件名（默认 industry_crowding.pkl）
            metric_name (str, optional): 指标名称（用于日志展示）
            expected_amount_basis (str, optional): 口径标识（total_amount / trend_amount）

        Returns:
            pd.DataFrame: 包含日期、行业、成交额、行业占比、5日平均占比、拥挤度的数据框，或在出错时返回 None。
        """
        try:
            # 1. 加载数据 (如果未提供)
            if market_structure_df is None:
                self.logger.info("未提供市场结构数据，尝试从文件加载...")
                market_structure_df = self.load_market_structure()
                if market_structure_df is None or market_structure_df.empty:
                    self.logger.error("未能加载市场结构数据，无法计算%s。", metric_name)
                    return None
            else:
                self.logger.info("使用预加载的市场结构数据。")
                market_structure_df = market_structure_df.copy()

            if market_structure_df.empty:
                self.logger.warning("市场结构数据为空，无法计算%s。", metric_name)
                return None

            # 确保数据格式正确
            if 'date' not in market_structure_df.columns:
                self.logger.error("市场结构数据缺少必要的列: date。")
                return None

            actual_amounts_column = amounts_column
            amount_basis = expected_amount_basis

            if actual_amounts_column not in market_structure_df.columns:
                # 兼容旧结构：缺少 industry_total_amounts 时，可降级到 industry_amounts
                if actual_amounts_column == 'industry_total_amounts' and 'industry_amounts' in market_structure_df.columns:
                    self.logger.warning(
                        "市场结构数据缺少 industry_total_amounts，将使用 industry_amounts(趋势成交额) 计算%s。建议先重算市场结构数据以获得总成交额口径。",
                        metric_name,
                    )
                    actual_amounts_column = 'industry_amounts'
                    amount_basis = 'trend_amount'
                else:
                    self.logger.error("市场结构数据缺少必要的列: %s，无法计算%s。", actual_amounts_column, metric_name)
                    return None
            
            market_structure_df['date'] = pd.to_datetime(market_structure_df['date'])
            market_structure_df = market_structure_df.sort_values('date').reset_index(drop=True)

            # 2. 检查是否需要增量更新
            existing_crowding_df = None
            dates_to_calculate = None
            
            if not force_recalculate:
                existing_crowding_df = None
                existing_file_path = os.path.join(self.market_indicators_dir, data_file)

                if os.path.exists(existing_file_path):
                    self.logger.info(f"加载{metric_name}数据: {existing_file_path}")
                    existing_crowding_df = self._read_pickle(existing_file_path)
                elif data_file == "industry_trend_crowding.pkl":
                    # 迁移兼容：未生成新文件时，尝试复用旧版 industry_crowding.pkl（历史上该文件为趋势口径）
                    legacy_path = os.path.join(self.market_indicators_dir, "industry_crowding.pkl")
                    if os.path.exists(legacy_path):
                        legacy_df = self._read_pickle(legacy_path)
                        if isinstance(legacy_df, pd.DataFrame) and not legacy_df.empty:
                            legacy_basis = None
                            if 'amount_basis' in legacy_df.columns:
                                uniq = legacy_df['amount_basis'].dropna().unique()
                                if len(uniq) == 1:
                                    legacy_basis = str(uniq[0])
                            else:
                                legacy_basis = 'trend_amount'

                            if legacy_basis == 'trend_amount':
                                existing_crowding_df = legacy_df.copy()
                                if 'amount_basis' not in existing_crowding_df.columns:
                                    existing_crowding_df['amount_basis'] = 'trend_amount'
                                self.logger.info(f"未找到 {existing_file_path}，已将旧 industry_crowding.pkl 作为{metric_name}初始数据复用。")

                # 口径检查：发现旧文件/口径不一致时，强制全量重算避免混用
                if existing_crowding_df is not None and not existing_crowding_df.empty:
                    existing_basis = None
                    if 'amount_basis' in existing_crowding_df.columns:
                        uniq = existing_crowding_df['amount_basis'].dropna().unique()
                        if len(uniq) == 1:
                            existing_basis = str(uniq[0])
                    else:
                        existing_basis = 'trend_amount'

                    if existing_basis != amount_basis:
                        self.logger.warning(
                            f"检测到现有{metric_name}口径为 {existing_basis}，与当前口径 {amount_basis} 不一致，将强制全量重算。"
                        )
                        existing_crowding_df = None
                        force_recalculate = True
                if existing_crowding_df is not None and not existing_crowding_df.empty:
                    existing_crowding_df['date'] = pd.to_datetime(existing_crowding_df['date'])
                    last_existing_date = existing_crowding_df['date'].max()
                    market_structure_dates = set(market_structure_df['date'])
                    existing_dates = set(existing_crowding_df['date'])
                    
                    # 获取市场结构数据的最新日期
                    latest_market_date = market_structure_df['date'].max()
                    
                    # 找出需要计算的新日期
                    new_dates = market_structure_dates - existing_dates
                    
                    # 检查是否需要重新计算最新日期（适用于盘中更新）
                    need_update_latest = False
                    if latest_market_date in existing_dates:
                        # 如果最新日期已存在，但可能是盘中数据更新，需要重新计算
                        need_update_latest = True
                        new_dates.add(latest_market_date)
                        self.logger.info(f"检测到最新交易日 {latest_market_date.strftime('%Y-%m-%d')} 需要重新计算（盘中更新）")
                    
                    if new_dates:
                        dates_to_calculate = sorted(new_dates)
                        if need_update_latest and len(new_dates) == 1:
                            self.logger.info(f"将重新计算最新交易日的拥挤度: {dates_to_calculate[0].strftime('%Y-%m-%d')}")
                        else:
                            self.logger.info(f"检测到 {len(dates_to_calculate)} 个日期需要计算拥挤度: {dates_to_calculate[0].strftime('%Y-%m-%d')} 至 {dates_to_calculate[-1].strftime('%Y-%m-%d')}")
                        
                        # 拥挤度计算：只需要计算新日期，不需要重新计算历史数据
                        # 拥挤度使用回看窗口计算分位数，历史数据的拥挤度不会因为新数据而改变
                        if need_update_latest and len(new_dates) == 1:
                            self.logger.info(f"增量模式：将只计算最新交易日的拥挤度: {dates_to_calculate[0].strftime('%Y-%m-%d')}")
                        else:
                            self.logger.info(f"增量模式：将计算 {len(dates_to_calculate)} 个新日期的拥挤度: {dates_to_calculate[0].strftime('%Y-%m-%d')} 至 {dates_to_calculate[-1].strftime('%Y-%m-%d')}")
                    else:
                        # 检查是否需要盘中更新
                        today = pd.Timestamp.now().normalize()
                        latest_existing = pd.to_datetime(existing_crowding_df['date']).max()
                        
                        if latest_existing == today:
                            self.logger.info("检测到今日数据，为支持盘中更新将重新计算今日数据")
                            # 需要重新计算今日数据
                            dates_to_calculate = [today]
                        else:
                            self.logger.info("拥挤度数据已是最新，无需更新。")
                            return existing_crowding_df
                else:
                    self.logger.info("未找到现有拥挤度数据，将进行全量计算。")
                    force_recalculate = True

            if force_recalculate:
                self.logger.info(f"开始全量计算{metric_name}指标 (回看 {lookback_days} 个交易日, {smooth_days}日平滑, amount_basis={amount_basis})...")
                dates_to_calculate = list(market_structure_df['date'])
            else:
                self.logger.info(f"开始增量计算{metric_name}指标 (回看 {lookback_days} 个交易日, {smooth_days}日平滑, amount_basis={amount_basis})...")

            # Define `df_for_ratios` which will be used to build `ratios_df`.
            # This df needs to contain data from `min(dates_to_calculate) - lookback_days` up to `max(dates_to_calculate)`.
            # `dates_to_calculate` is the list of dates for which the final crowding score is computed.
            
            if force_recalculate:
                self.logger.info(f"全量计算模式: 将使用全部 {len(market_structure_df)} 条市场结构数据计算比率。")
                df_for_ratios = market_structure_df.copy()
                # For full recalculation, dates_to_calculate should be all dates in market_structure_df
                if not (dates_to_calculate and len(dates_to_calculate) == len(market_structure_df) and all(d in market_structure_df['date'].values for d in dates_to_calculate)) :
                    dates_to_calculate = list(market_structure_df['date'])

            else: # Incremental mode
                if not dates_to_calculate: # Should have been caught if no new_dates led to empty dates_to_calculate
                    self.logger.info("增量模式下无日期可供计算（dates_to_calculate为空），返回现有数据。")
                    return existing_crowding_df

                min_date_in_loop = min(dates_to_calculate)
                max_date_in_loop = max(dates_to_calculate)

                all_available_dates_sorted = sorted(list(market_structure_df['date'].unique()))
                
                try:
                    idx_min_loop_date = all_available_dates_sorted.index(min_date_in_loop)
                except ValueError:
                    self.logger.error(f"最小循环日期 {min_date_in_loop.strftime('%Y-%m-%d')} 不在原始市场结构数据的可用日期列表中。")
                    return existing_crowding_df # Or handle error more gracefully

                # Determine start index for the data window needed for ratios_df
                # Go back 'lookback_days' from idx_min_loop_date.
                # Add smooth_days as a small buffer, though rolling with min_periods handles sparse starts.
                ratio_data_start_idx = max(0, idx_min_loop_date - lookback_days - smooth_days) 
                
                try:
                    idx_max_loop_date = all_available_dates_sorted.index(max_date_in_loop)
                except ValueError:
                    self.logger.error(f"最大循环日期 {max_date_in_loop.strftime('%Y-%m-%d')} 不在原始市场结构数据的可用日期列表中。")
                    return existing_crowding_df

                actual_dates_for_ratio_df_construction = all_available_dates_sorted[ratio_data_start_idx : idx_max_loop_date + 1]
                
                if not actual_dates_for_ratio_df_construction:
                    self.logger.warning("增量模式下，筛选用于计算比率的日期窗口为空。")
                    return existing_crowding_df
                
                df_for_ratios = market_structure_df[market_structure_df['date'].isin(actual_dates_for_ratio_df_construction)].copy()
                self.logger.info(f"增量模式: 将使用从 {actual_dates_for_ratio_df_construction[0].strftime('%Y-%m-%d')} 到 {actual_dates_for_ratio_df_construction[-1].strftime('%Y-%m-%d')} 的 {len(df_for_ratios)} 条数据计算比率。")
                self.logger.info(f"增量模式: 最终拥挤度计算将覆盖从 {min_date_in_loop.strftime('%Y-%m-%d')} 到 {max_date_in_loop.strftime('%Y-%m-%d')} 的日期。")


            if df_for_ratios.empty:
                self.logger.warning(f"用于计算比率的 df_for_ratios 为空。{'将返回现有拥挤度数据。' if not force_recalculate else '无法继续全量计算。'}")
                return existing_crowding_df if not force_recalculate else None
            
            # 3. 首先计算所有日期的行业占比，用于后续平滑处理
            # The log message might be slightly misleading if not full history, but context is provided by previous logs.
            self.logger.info("计算所需日期窗口内的行业占比 (优化版)...")
            try:
                # USE df_for_ratios here, instead of the original full market_structure_df
                market_structure_df_copy = df_for_ratios.copy() 
                # 将行业成交额字典展开为多行，每行代表一个行业及其成交额
                # 首先，确保 amounts_column 列中的每个元素都是字典
                market_structure_df_copy.loc[:, 'temp_industry_amounts'] = market_structure_df_copy[actual_amounts_column].apply(
                    lambda x: x if isinstance(x, dict) else {}
                )

                # 使用列表推导和 concat 来构建 expanded_df，比循环追加到列表更高效
                # 但如果 market_structure_df_copy 很大，这一步仍然可能消耗较多内存
                # 先尝试一个相对清晰的 explode 类似方法
                rows = []
                for date, industry_dict in market_structure_df_copy.set_index('date')['temp_industry_amounts'].items():
                    for industry, amount in industry_dict.items():
                        rows.append({'date': date, 'industry': industry, 'amount': amount})
                
                if not rows:
                    self.logger.warning("未能从 market_structure_df 中提取有效的行业成交额数据。")
                    if force_recalculate: return None
                    else: return existing_crowding_df
                
                ratios_df = pd.DataFrame(rows)
                del rows # 释放内存
                import gc
                gc.collect()

                # 计算当日全市场总成交额
                daily_total_amounts = ratios_df.groupby('date')['amount'].sum().rename('total_market_amount')
                ratios_df = ratios_df.merge(daily_total_amounts, on='date', how='left')

                # 计算行业占比
                ratios_df.loc[:, 'market_ratio'] = ratios_df['amount'] / ratios_df['total_market_amount']
                ratios_df.replace([np.inf, -np.inf], np.nan, inplace=True)
                ratios_df.dropna(subset=['market_ratio'], inplace=True)

            except Exception as e:
                self.logger.error(f"展开行业数据并计算占比时出错: {e}", exc_info=True)
                return None

            if ratios_df.empty:
                self.logger.warning("未能计算出任何有效的行业占比数据 (优化版)。")
                if force_recalculate: return None
                else: return existing_crowding_df # In incremental, if ratio calc fails for the window, return old full data.

            # 计算5日平均占比
            self.logger.info("计算5日平均占比 (优化版)...")
            ratios_df = ratios_df.sort_values(['industry', 'date']).reset_index(drop=True)
            ratios_df['market_ratio'] = pd.to_numeric(ratios_df['market_ratio'], errors='coerce')
            
            # 使用 .groupby(...).rolling(...).mean() 计算移动平均
            #  .reset_index(level=0, drop=True) 是为了将 groupby 产生的 MultiIndex 清理掉，还原单层索引
            ratios_df.loc[:, 'market_ratio_smooth'] = (
                ratios_df.groupby('industry')['market_ratio']
                         .rolling(window=smooth_days, min_periods=1)
                         .mean()
                         .reset_index(level=0, drop=True)
            )
            ratios_df['market_ratio_smooth'] = pd.to_numeric(ratios_df['market_ratio_smooth'], errors='coerce')

            # 4. 计算指定日期的拥挤度
            all_crowding_data = []
            
            self.logger.info("为拥挤度计算准备行业查找表...")
            # 确保 ratios_df 是按行业和日期排序的，以便 .tail() 和 < current_date 正确工作
            # 这个排序应该在 ratios_df 计算 market_ratio_smooth 之前/之后已经做过
            ratios_df_sorted_for_lookup = ratios_df.sort_values(['industry', 'date'])
            industry_groups_for_lookup = ratios_df_sorted_for_lookup.groupby('industry')
            self.logger.info("行业查找表准备完毕。")

            for current_date in tqdm(dates_to_calculate, desc=f"计算{metric_name}"):
                # 获取当前日期的所有行业条目
                # 这些条目已经包含了 amount, market_ratio, market_ratio_smooth
                current_day_entries = ratios_df[ratios_df['date'] == current_date]
                if current_day_entries.empty:
                    self.logger.debug(f"日期 {current_date.strftime('%Y-%m-%d')} 在 ratios_df 中没有条目，跳过。")
                    continue

                # 使用 itertuples 以获得更好的性能
                # itertuples 返回的是 namedtuple，可以通过属性名访问
                for row_current in current_day_entries.itertuples(index=False):
                    industry = row_current.industry
                    current_smooth_ratio = row_current.market_ratio_smooth
                    current_amount = row_current.amount
                    current_raw_ratio = row_current.market_ratio # 原始的 market_ratio

                    if pd.isna(current_smooth_ratio):
                        crowding = 0.5  # 或者 np.nan，根据业务逻辑决定
                        historical_days_count = 0
                    else:
                        try:
                            # 从预分组中获取该行业的全部历史数据
                            # .get_group() 返回的是一个 DataFrame
                            industry_all_historical_df = industry_groups_for_lookup.get_group(industry)
                            
                            # 筛选出严格早于当前日期的历史平滑占比数据
                            # 并取最近的 lookback_days 条记录
                            historical_smooth_ratios_series = industry_all_historical_df[
                                industry_all_historical_df['date'] < current_date
                            ]['market_ratio_smooth'].tail(lookback_days)
                            
                            historical_days_count = len(historical_smooth_ratios_series)
                            
                            if historical_days_count > 1: # 需要至少2个历史数据点来计算有意义的分位数
                                # 计算当前平滑占比在历史平滑占比序列中的分位数
                                # .mean() on a boolean series gives the fraction of True values
                                # 使用 dropna() 来处理历史数据中可能的 NaN
                                percentile = (historical_smooth_ratios_series.dropna() < current_smooth_ratio).mean()
                                # 如果 historical_smooth_ratios_series.dropna() 为空，mean() 会是 nan，需要处理
                                if pd.isna(percentile):
                                    crowding = 0.5 # 或其他默认值
                                else:
                                    crowding = round(percentile, 4)
                            else:
                                # 如果历史数据不足 (0或1条)，则拥挤度设为中性值0.5
                                crowding = 0.5
                        except KeyError:
                            # 如果行业由于某种原因不在 industry_groups_for_lookup 中 (理论上不应该)
                            self.logger.warning(f"在查找表中未找到行业 {industry} (日期 {current_date.strftime('%Y-%m-%d')})。")
                            crowding = 0.5
                            historical_days_count = 0
                        except Exception as e_inner:
                            self.logger.error(f"为行业 {industry} 日期 {current_date.strftime('%Y-%m-%d')} 计算拥挤度时内部出错: {e_inner}", exc_info=False)
                            crowding = 0.5 # 出错时给默认值
                            historical_days_count = -1 # 标记错误
                    
                    all_crowding_data.append({
                        'date': current_date,
                        'industry': industry,
                        'amount': current_amount,
                        'market_ratio': round(current_raw_ratio, 6) if pd.notna(current_raw_ratio) else np.nan,
                        'market_ratio_smooth': round(current_smooth_ratio, 6) if pd.notna(current_smooth_ratio) else np.nan,
                        'crowding': crowding,
                        'historical_days': historical_days_count,
                        'amount_basis': amount_basis,
                    })

            if not all_crowding_data:
                if force_recalculate:
                    self.logger.warning("未能计算出任何%s数据。", metric_name)
                    return None
                else:
                    self.logger.info("无新数据需要计算，返回现有数据。")
                    return existing_crowding_df

            # 4. 转换为DataFrame
            new_crowding_df = pd.DataFrame(all_crowding_data)
            
            # 5. 合并新旧数据（如果是增量更新）
            if not force_recalculate and existing_crowding_df is not None:
                # 获取市场结构数据的最新日期，用于判断是否需要替换现有数据
                latest_market_date = market_structure_df['date'].max()
                
                # 如果包含最新日期的重新计算，需要先移除旧的最新日期数据
                if latest_market_date in dates_to_calculate:
                    # 移除现有数据中最新日期的记录
                    existing_crowding_df = existing_crowding_df[existing_crowding_df['date'] != latest_market_date]
                    self.logger.info(f"已移除现有数据中 {latest_market_date.strftime('%Y-%m-%d')} 的旧记录，将使用新计算的数据")
                
                # 合并数据
                final_crowding_df = pd.concat([existing_crowding_df, new_crowding_df], ignore_index=True)
                final_crowding_df = final_crowding_df.sort_values('date').reset_index(drop=True)
                self.logger.info(f"增量计算完成，新增/更新 {len(new_crowding_df)} 条记录，总计 {len(final_crowding_df)} 条记录。")
            else:
                final_crowding_df = new_crowding_df
                self.logger.info(f"全量计算完成，共计算了 {len(final_crowding_df)} 条记录。")
            
            # 重新计算排名（基于最终的完整数据）
            final_crowding_df['rank'] = final_crowding_df.sort_values(['date', 'amount'], ascending=[True, False]) \
                                                        .groupby('date') \
                                                        .cumcount() + 1

            # 打印最新的拥挤度信息
            if not final_crowding_df.empty:
                latest_date = final_crowding_df['date'].max()
                latest_data = final_crowding_df[final_crowding_df['date'] == latest_date].sort_values('crowding', ascending=False)
                
                self.logger.info(f"最新日期 ({latest_date.strftime('%Y-%m-%d')}) {metric_name}排名 (Top 10):")
                log_lines = []
                for i, (_, row) in enumerate(latest_data.head(10).iterrows(), 1):
                    log_lines.append(f"  {i}. {row['industry']}: {metric_name} {row['crowding']:.4f}, 当日占比 {row['market_ratio']:.4f}, {smooth_days}日平均占比 {row['market_ratio_smooth']:.4f}, 成交额 {row['amount']/1e8:.2f}亿")
                
                if len(latest_data) > 10:
                     log_lines.append(f"  ... (共 {len(latest_data)} 个行业)")
                self.logger.info("\n".join(log_lines))
                
                # 显示拥挤度说明
                actual_lookback = min(lookback_days, len(market_structure_df))
                self.logger.info(f"{metric_name}说明: 数值表示当前行业{smooth_days}日平均占比在过去{actual_lookback}个交易日中的分位数 (amount_basis={amount_basis})")
                self.logger.info(f"  - {metric_name} > 0.8: 该行业当前5日平均占比超过历史80%的水平，相对拥挤")
                self.logger.info(f"  - {metric_name} < 0.2: 该行业当前5日平均占比低于历史80%的水平，相对冷清")

            return final_crowding_df

        except Exception as e:
            self.logger.error(f"计算{metric_name}时出错: {e}", exc_info=True)
            return None

    def calculate_industry_trend_crowding(
        self,
        market_structure_df: pd.DataFrame = None,
        lookback_days: int = 750,
        smooth_days: int = 5,
        force_recalculate: bool = False,
    ) -> pd.DataFrame:
        """计算行业趋势拥挤度指标（趋势成交额口径，使用 industry_amounts）。"""
        return self.calculate_industry_crowding(
            market_structure_df=market_structure_df,
            lookback_days=lookback_days,
            smooth_days=smooth_days,
            force_recalculate=force_recalculate,
            amounts_column="industry_amounts",
            data_file="industry_trend_crowding.pkl",
            metric_name="行业趋势拥挤度",
            expected_amount_basis="trend_amount",
        )

    def save_industry_crowding(self, crowding_df: pd.DataFrame):
        """保存行业拥挤度数据"""
        if crowding_df is None or crowding_df.empty:
            self.logger.warning("没有有效的行业拥挤度数据可供保存。")
            return

        output_path = os.path.join(self.market_indicators_dir, "industry_crowding.pkl")
        try:
            crowding_df.to_pickle(output_path)
            self.logger.info(f"行业拥挤度数据已保存至: {output_path}")
        except Exception as e:
            self.logger.error(f"保存行业拥挤度数据时出错: {e}", exc_info=True)

    def load_industry_crowding(self) -> pd.DataFrame:
        """加载行业拥挤度数据"""
        file_path = os.path.join(self.market_indicators_dir, "industry_crowding.pkl")
        try:
            if os.path.exists(file_path):
                self.logger.info(f"加载行业拥挤度数据: {file_path}")
                data = self._read_pickle(file_path)
                return data
            else:
                self.logger.warning(f"行业拥挤度数据文件不存在: {file_path}")
        except Exception as e:
            self.logger.error(f"加载行业拥挤度数据时出错: {e}", exc_info=True)
        return None

    def save_industry_trend_crowding(self, crowding_df: pd.DataFrame):
        """保存行业趋势拥挤度数据"""
        if crowding_df is None or crowding_df.empty:
            self.logger.warning("没有有效的行业趋势拥挤度数据可供保存。")
            return

        output_path = os.path.join(self.market_indicators_dir, "industry_trend_crowding.pkl")
        try:
            crowding_df.to_pickle(output_path)
            self.logger.info(f"行业趋势拥挤度数据已保存至: {output_path}")
        except Exception as e:
            self.logger.error(f"保存行业趋势拥挤度数据时出错: {e}", exc_info=True)

    def load_industry_trend_crowding(self) -> pd.DataFrame:
        """加载行业趋势拥挤度数据（优先读取新文件；若不存在则尝试复用旧版 industry_crowding.pkl）。"""
        file_path = os.path.join(self.market_indicators_dir, "industry_trend_crowding.pkl")
        try:
            if os.path.exists(file_path):
                self.logger.info(f"加载行业趋势拥挤度数据: {file_path}")
                return self._read_pickle(file_path)

            legacy_path = os.path.join(self.market_indicators_dir, "industry_crowding.pkl")
            if not os.path.exists(legacy_path):
                self.logger.warning(f"行业趋势拥挤度数据文件不存在: {file_path}")
                return None

            legacy_df = self._read_pickle(legacy_path)
            if not isinstance(legacy_df, pd.DataFrame) or legacy_df.empty:
                self.logger.warning(f"行业趋势拥挤度数据文件不存在: {file_path}")
                return None

            legacy_basis = None
            if 'amount_basis' in legacy_df.columns:
                uniq = legacy_df['amount_basis'].dropna().unique()
                if len(uniq) == 1:
                    legacy_basis = str(uniq[0])
            else:
                legacy_basis = 'trend_amount'

            if legacy_basis != 'trend_amount':
                self.logger.warning(
                    f"行业趋势拥挤度数据文件不存在: {file_path}（旧 industry_crowding.pkl 口径为 {legacy_basis}，无法复用）"
                )
                return None

            df = legacy_df.copy()
            if 'amount_basis' not in df.columns:
                df['amount_basis'] = 'trend_amount'
            self.logger.info("未找到 industry_trend_crowding.pkl，已将旧 industry_crowding.pkl 作为趋势拥挤度数据复用（建议运行 update_market_structure 生成新文件）。")
            return df
        except Exception as e:
            self.logger.error(f"加载行业趋势拥挤度数据时出错: {e}", exc_info=True)
            return None

    def load_new_high_250_count(self, use_latest=True):
        """加载创250日新高个股数量数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'new_high_250_count_latest.pkl')
        else:
            # 获取最新的日期文件
            files = glob.glob(os.path.join(self.market_indicators_dir, 'new_high_250_count_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getctime)
        
        try:
            return self._read_pickle(file_path)
        except Exception as e:
            print(f"加载创250日新高个股数量数据时出错: {e}")
            return None
    
    def load_momentum_profit_effect(self, use_latest=True):
        """加载动量赚钱效应数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'momentum_profit_effect_latest.pkl')
        else:
            # 获取最新的日期文件
            files = glob.glob(os.path.join(self.market_indicators_dir, 'momentum_profit_effect_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getctime)
        
        try:
            return self._read_pickle(file_path)
        except Exception as e:
            print(f"加载动量赚钱效应数据时出错: {e}")
            return None
            
    def load_limit_up_count(self, use_latest=True):
        """加载涨停家数数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'limit_up_count_latest.pkl')
        else:
            # 获取最新的日期文件
            files = glob.glob(os.path.join(self.market_indicators_dir, 'limit_up_count_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getctime)
        
        try:
            return self._read_pickle(file_path)
        except Exception as e:
            print(f"加载涨停家数数据时出错: {e}")
            return None
             
    def load_limit_down_count(self, use_latest=True):
        """加载跌停家数指标"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'limit_down_count_latest.pkl')
        else:
            # 找最新的日期文件
            files = glob.glob(os.path.join(self.market_indicators_dir, 'limit_down_count_*.pkl'))
            if not files:
                return None
            file_path = max(files, key=os.path.getmtime)
        
        try:
            if os.path.exists(file_path):
                return self._read_pickle(file_path)
            return None
        except Exception as e:
            self.logger.error(f"加载跌停家数指标失败: {e}")
            return None

    def load_top_10_amount_ratio(self, use_latest=True):
        """加载前10名个股成交额占比数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'top_10_amount_ratio_latest.pkl')
        else:
            # 获取最新的日期文件
            files = glob.glob(os.path.join(self.market_indicators_dir, 'top_10_amount_ratio_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getmtime)
        
        try:
            if os.path.exists(file_path):
                return self._read_pickle(file_path)
            return None
        except Exception as e:
            self.logger.error(f"加载前10名个股成交额占比数据失败: {e}")
            return None

    def save_top_10_amount_ratio(self, data: pd.Series):
        """保存前10名个股成交额占比数据"""
        if data is None or data.empty:
            self.logger.warning("前10名个股成交额占比数据为空，跳过保存")
            return
        
        timestamp = datetime.now().strftime('%Y%m%d')
        
        # 保存最新版本
        latest_file = os.path.join(self.market_indicators_dir, 'top_10_amount_ratio_latest.pkl')
        data.to_pickle(latest_file)
        
        # 保存日期版本
        dated_file = os.path.join(self.market_indicators_dir, f'top_10_amount_ratio_{timestamp}.pkl')
        data.to_pickle(dated_file)
        
        self.logger.info(f"保存前10名个股成交额占比数据完成，共{len(data)}条记录")

    def load_trend_stock_count(self, use_latest=True):
        """加载趋势个股数量指标"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'trend_stock_count_latest.pkl')
        else:
            # 找最新的日期文件
            files = glob.glob(os.path.join(self.market_indicators_dir, 'trend_stock_count_*.pkl'))
            if not files:
                return None
            file_path = max(files, key=os.path.getmtime)
        
        try:
            if os.path.exists(file_path):
                return self._read_pickle(file_path)
            return None
        except Exception as e:
            self.logger.error(f"加载趋势个股数量指标失败: {e}")
            return None

    def load_startup_breakthrough_stock_count(self, use_latest=True):
        """加载启动突破个股数量指标"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'startup_breakthrough_stock_count_latest.pkl')
        else:
            # 找最新的日期文件
            files = glob.glob(os.path.join(self.market_indicators_dir, 'startup_breakthrough_stock_count_*.pkl'))
            if not files:
                return None
            file_path = max(files, key=os.path.getmtime)
        
        try:
            if os.path.exists(file_path):
                return self._read_pickle(file_path)
            return None
        except Exception as e:
            self.logger.error(f"加载启动突破个股数量指标失败: {e}")
            return None

    def load_top_50_gainers_avg_return(self, use_latest=True):
        """加载前50只涨幅最大股票平均涨幅数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'top_50_gainers_avg_return_latest.pkl')
        else:
            # 获取最新的日期文件
            files = glob.glob(os.path.join(self.market_indicators_dir, 'top_50_gainers_avg_return_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getmtime)
        
        try:
            if os.path.exists(file_path):
                return self._read_pickle(file_path)
            return None
        except Exception as e:
            self.logger.error(f"加载前50只涨幅最大股票平均涨幅数据失败: {e}")
            return None

    def load_top_10th_gainer_return(self, use_latest=True):
        """加载第10名涨幅股票涨幅数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, 'top_10th_gainer_return_latest.pkl')
        else:
            # 获取最新的日期文件
            files = glob.glob(os.path.join(self.market_indicators_dir, 'top_10th_gainer_return_*.pkl'))
            files = [f for f in files if not f.endswith('latest.pkl')]
            if not files:
                return None
            file_path = max(files, key=os.path.getmtime)
        
        try:
            if os.path.exists(file_path):
                return self._read_pickle(file_path)
            return None
        except Exception as e:
            self.logger.error(f"加载第10名涨幅股票涨幅数据失败: {e}")
            return None

    def load_market_style_ratios(self):
        """从指数策略目录加载市场风格比值数据"""
        try:
            ratios_file = os.path.join(self.market_style_dir, "market_style_ratios.csv")

            if not os.path.exists(ratios_file):
                self.logger.warning(f"市场风格数据文件不存在: {ratios_file}")
                return None

            # 尝试不同编码读取CSV文件
            for encoding in ['utf-8-sig', 'utf-8', 'gbk', 'gb2312']:
                try:
                    df = pd.read_csv(ratios_file, encoding=encoding, index_col=0, parse_dates=True)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                self.logger.error(f"无法读取市场风格数据文件: {ratios_file}")
                return None

            self.logger.info(f"成功加载市场风格数据，共{len(df)}条记录")
            return df

        except Exception as e:
            self.logger.error(f"加载市场风格数据失败: {e}")
            return None

    @staticmethod
    def calculate_adx_industry_trend_ratio(stock_data_dict: Dict[str, pd.DataFrame], industry_stocks_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        计算行业ADX趋势比例指标（优化版本）
        公式：行业内所有个股ADX总和 / (行业个股数量 * 50)
        
        Args:
            stock_data_dict: 股票数据字典 {股票代码: DataFrame}
            industry_stocks_df: 行业分类数据，如为None则自动加载
            
        Returns:
            pd.DataFrame: 按日期为索引，行业为列的ADX趋势比例数据
        """
        print("开始计算行业ADX趋势比例指标（优化版本）...")
        
        if not stock_data_dict:
            return pd.DataFrame()
        
        # 加载行业分类数据
        if industry_stocks_df is None:
            # 需要创建MarketIndicators实例来访问数据加载方法
            # 从stock_data_dict中推断数据目录
            data_dir = None
            if stock_data_dict:
                # 尝试从任意一个股票找到数据目录
                for stock_code, stock_data in stock_data_dict.items():
                    if hasattr(stock_data, 'name') and stock_data.name:
                        # 如果DataFrame有名字，可能包含路径信息
                        pass
                    # 使用默认路径结构
                    current_file_dir = os.path.dirname(os.path.abspath(__file__))
                    project_root = os.path.dirname(current_file_dir)
                    data_dir = os.path.join(project_root, 'data')
                    break
            
            if data_dir is None:
                # 后备方案：使用当前文件推断数据目录
                current_file_dir = os.path.dirname(os.path.abspath(__file__))
                project_root = os.path.dirname(current_file_dir)
                data_dir = os.path.join(project_root, 'data')
            
            temp_mi = MarketIndicators(data_dir)
            industry_stocks_df = temp_mi.load_industry_stocks()
            if industry_stocks_df is None:
                return pd.DataFrame()
        
        print("准备ADX数据合并...")
        # 优化：预处理所有股票的ADX数据并添加行业标签
        all_adx_data = []
        stock_to_industry = dict(zip(industry_stocks_df['代码'], industry_stocks_df['行业']))
        
        # 只处理有行业分类且有ADX数据的股票
        for stock_code, stock_data in tqdm(stock_data_dict.items(), desc="提取ADX数据"):
            if (stock_code in stock_to_industry and 
                stock_data is not None and 
                not stock_data.empty and 
                'ADX' in stock_data.columns):
                
                # 提取ADX非空数据
                adx_series = stock_data['ADX'].dropna()
                if not adx_series.empty:
                    temp_df = pd.DataFrame({
                        'date': pd.to_datetime(adx_series.index),
                        'stock_code': stock_code,
                        'industry': stock_to_industry[stock_code],
                        'adx': adx_series.values
                    })
                    all_adx_data.append(temp_df)
        
        if not all_adx_data:
            print("没有有效的ADX数据")
            return pd.DataFrame()
        
        print("合并ADX数据...")
        # 合并所有ADX数据
        combined_adx_df = pd.concat(all_adx_data, ignore_index=True)
        del all_adx_data  # 释放内存
        import gc
        gc.collect()
        
        print("计算行业ADX统计...")
        # 优化：使用向量化操作计算行业ADX统计
        # 按日期和行业分组，计算ADX总和和股票数量
        grouped = combined_adx_df.groupby(['date', 'industry']).agg({
            'adx': ['sum', 'count']
        }).reset_index()
        
        # 扁平化列名
        grouped.columns = ['date', 'industry', 'adx_sum', 'stock_count']
        
        # 计算ADX趋势比例
        grouped['adx_ratio'] = grouped['adx_sum'] / (grouped['stock_count'] * 50)
        
        print("构建结果DataFrame...")
        # 转换为最终格式：日期为索引，行业为列
        result_df = grouped.pivot(index='date', columns='industry', values='adx_ratio')
        
        # 确保索引是datetime类型并排序
        result_df.index = pd.to_datetime(result_df.index)
        result_df = result_df.sort_index()
        
        # 填充缺失值为0
        result_df = result_df.fillna(0.0)
        
        print(f"行业ADX趋势比例计算完成，数据维度: {result_df.shape}")
        return result_df

    def calculate_adx_industry_trend_ratio_incremental(self, stock_data_dict: Dict[str, pd.DataFrame], force_recalculate: bool = False) -> pd.DataFrame:
        """
        增量计算行业ADX趋势比例指标
        
        Args:
            stock_data_dict: 股票数据字典
            force_recalculate: 是否强制重新计算所有数据
            
        Returns:
            pd.DataFrame: 按日期为索引，行业为列的ADX趋势比例数据
        """
        if force_recalculate:
            # 强制重新计算所有数据
            return self.calculate_adx_industry_trend_ratio(stock_data_dict, self.load_industry_stocks())
        
        # 尝试加载现有数据
        existing_data = self.load_adx_industry_trend_ratio(use_latest=True)
        
        if existing_data is None or existing_data.empty:
            # 没有现有数据，全量计算
            return self.calculate_adx_industry_trend_ratio(stock_data_dict, self.load_industry_stocks())
        
        # 找到需要更新的起始日期
        last_existing_date = existing_data.index.max()
        
        # 获取股票数据的最新日期
        latest_stock_date = None
        for stock_data in stock_data_dict.values():
            if not stock_data.empty:
                stock_max_date = stock_data.index.max()
                if latest_stock_date is None or stock_max_date > latest_stock_date:
                    latest_stock_date = stock_max_date
        
        if latest_stock_date is None or latest_stock_date < last_existing_date:
            # 没有新数据需要计算
            return existing_data
        
        # 过滤股票数据，保留需要更新的日期（包括相等的最新日期，以便重新计算）
        filtered_stock_data = {}
        for code, data in stock_data_dict.items():
            if not data.empty:
                # 修改条件：包含等于最新ADX日期的数据，确保重新计算当天
                mask = data.index >= last_existing_date
                if mask.any():
                    filtered_stock_data[code] = data[mask]
        
        if not filtered_stock_data:
            return existing_data
        
        # 计算新日期的数据
        new_data = self.calculate_adx_industry_trend_ratio(filtered_stock_data, self.load_industry_stocks())
        
        if new_data.empty:
            return existing_data
        
        # 合并旧数据和新数据
        combined_data = pd.concat([existing_data, new_data])
        combined_data = combined_data[~combined_data.index.duplicated(keep='last')]
        combined_data = combined_data.sort_index()
        
        return combined_data

    def save_adx_industry_trend_ratio(self, data: pd.DataFrame):
        """保存行业ADX趋势比例数据"""
        if data is None or data.empty:
            self.logger.warning("ADX行业趋势比例数据为空，跳过保存")
            return
        
        timestamp = datetime.now().strftime('%Y%m%d')
        
        # 保存最新版本
        latest_file = os.path.join(self.market_indicators_dir, 'adx_industry_trend_ratio_latest.pkl')
        data.to_pickle(latest_file)
        
        # 保存日期版本
        dated_file = os.path.join(self.market_indicators_dir, f'adx_industry_trend_ratio_{timestamp}.pkl')
        data.to_pickle(dated_file)
        
        self.logger.info(f"保存ADX行业趋势比例数据完成，共{len(data)}条记录，{len(data.columns)}个行业")

    def load_adx_industry_trend_ratio(self, use_latest=True) -> pd.DataFrame:
        """加载行业ADX趋势比例数据"""
        try:
            if use_latest:
                file_path = os.path.join(self.market_indicators_dir, 'adx_industry_trend_ratio_latest.pkl')
            else:
                # 获取最新的日期文件
                files = glob.glob(os.path.join(self.market_indicators_dir, 'adx_industry_trend_ratio_2*.pkl'))
                files = [f for f in files if not f.endswith('latest.pkl')]
                if not files:
                    return pd.DataFrame()
                file_path = max(files, key=os.path.getmtime)
            
            if os.path.exists(file_path):
                data = self._read_pickle(file_path)
                return data
        except Exception as e:
            self.logger.error(f"加载ADX行业趋势比例数据失败: {e}")
        
        return pd.DataFrame()

    def load_market_weekly_adx_ratio(self, use_latest: bool = True) -> pd.Series:
        """加载全市场平均周线ADX/50比值（日频对齐后）"""
        try:
            if use_latest:
                file_path = os.path.join(self.market_indicators_dir, 'market_weekly_adx_ratio_latest.pkl')
            else:
                files = glob.glob(os.path.join(self.market_indicators_dir, 'market_weekly_adx_ratio_2*.pkl'))
                files = [f for f in files if not f.endswith('latest.pkl')]
                if not files:
                    return pd.Series(dtype=float)
                file_path = max(files, key=os.path.getmtime)

            if os.path.exists(file_path):
                data = self._read_pickle(file_path)
                if isinstance(data, pd.Series):
                    try:
                        data.index = pd.to_datetime(data.index)
                    except Exception:
                        pass
                    return data.sort_index()
        except Exception as e:
            self.logger.error(f"加载市场周线ADX比值失败: {e}")

        return pd.Series(dtype=float)

    def load_market_daily_adx_ratio(self, use_latest: bool = True) -> pd.Series:
        """加载全市场平均日线ADX/50比值"""
        try:
            if use_latest:
                file_path = os.path.join(self.market_indicators_dir, 'market_daily_adx_ratio_latest.pkl')
            else:
                files = glob.glob(os.path.join(self.market_indicators_dir, 'market_daily_adx_ratio_2*.pkl'))
                files = [f for f in files if not f.endswith('latest.pkl')]
                if not files:
                    return pd.Series(dtype=float)
                file_path = max(files, key=os.path.getmtime)

            if os.path.exists(file_path):
                data = self._read_pickle(file_path)
                if isinstance(data, pd.Series):
                    try:
                        data.index = pd.to_datetime(data.index)
                    except Exception:
                        pass
                    return data.sort_index()
        except Exception as e:
            self.logger.error(f"加载市场日线ADX比值失败: {e}")

        return pd.Series(dtype=float)

    def _calculate_market_weekly_adx_ratio_weekly(self, start_date: Optional[pd.Timestamp] = None) -> pd.Series:
        """从周线文件汇总：全市场平均周线ADX / 50（周频）"""
        weekly_dir = self.weekly_dir
        if not os.path.isdir(weekly_dir):
            self.logger.warning(f"周线目录不存在，无法计算市场周线ADX比值: {weekly_dir}")
            return pd.Series(dtype=float)

        weekly_files = [f for f in os.listdir(weekly_dir) if f.endswith('_weekly.pkl')]
        if not weekly_files:
            self.logger.warning(f"周线目录下没有找到 *_weekly.pkl 文件: {weekly_dir}")
            return pd.Series(dtype=float)

        adx_sum: Optional[pd.Series] = None
        adx_count: Optional[pd.Series] = None
        corrupted = 0

        for file_name in tqdm(weekly_files, desc="汇总周线ADX"):
            file_path = os.path.join(weekly_dir, file_name)
            try:
                df = self._read_pickle(file_path)
            except Exception:
                corrupted += 1
                continue

            if df is None or df.empty or 'ADX' not in df.columns:
                continue

            try:
                series = pd.to_numeric(df['ADX'], errors='coerce')
                series.index = pd.to_datetime(df.index, errors='coerce')
                if start_date is not None:
                    series = series[series.index >= start_date]
                series = series.dropna()
            except Exception:
                continue

            if series.empty:
                continue

            ones = pd.Series(1.0, index=series.index)
            if adx_sum is None:
                adx_sum = series.copy()
                adx_count = ones
            else:
                adx_sum = adx_sum.add(series, fill_value=0.0)
                adx_count = adx_count.add(ones, fill_value=0.0) if adx_count is not None else ones

        if corrupted:
            self.logger.warning(f"汇总周线ADX时跳过 {corrupted} 个损坏文件。")

        if adx_sum is None or adx_count is None or adx_sum.empty:
            return pd.Series(dtype=float)

        ratio = (adx_sum / adx_count) / 50.0
        ratio = ratio.replace([np.inf, -np.inf], np.nan).sort_index()
        ratio.name = "market_weekly_adx_ratio"
        return ratio

    @staticmethod
    def _align_weekly_series_to_daily_dates(weekly_series: pd.Series, daily_dates: pd.DatetimeIndex) -> pd.Series:
        """将周频Series对齐到指定日频交易日索引（使用最近<=当天的周值，日频ffill）。"""
        if daily_dates is None or len(daily_dates) == 0:
            return pd.Series(dtype=float)

        daily_dates = pd.DatetimeIndex(pd.to_datetime(daily_dates)).sort_values()
        daily_dates = pd.DatetimeIndex(daily_dates.unique()).sort_values()

        if weekly_series is None or weekly_series.empty:
            return pd.Series(index=daily_dates, dtype=float, name=getattr(weekly_series, "name", None))

        weekly_series = weekly_series.copy()
        weekly_series.index = pd.to_datetime(weekly_series.index, errors='coerce')
        weekly_series = weekly_series.dropna().sort_index()

        if weekly_series.empty:
            return pd.Series(index=daily_dates, dtype=float, name=getattr(weekly_series, "name", None))

        positions = daily_dates.get_indexer(weekly_series.index, method='pad')
        valid_mask = positions >= 0
        if not valid_mask.any():
            return pd.Series(index=daily_dates, dtype=float, name=getattr(weekly_series, "name", None))

        mapped_dates = daily_dates[positions[valid_mask]]
        mapped = pd.Series(weekly_series.values[valid_mask], index=mapped_dates)
        mapped = mapped[~mapped.index.duplicated(keep='last')].sort_index()

        aligned = mapped.reindex(daily_dates, method='ffill')
        aligned.name = weekly_series.name
        return aligned

    def calculate_market_weekly_adx_ratio_incremental(
        self,
        stock_data_dict: Optional[Dict[str, pd.DataFrame]] = None,
        market_structure_df: Optional[pd.DataFrame] = None,
        force_recalculate: bool = False,
    ) -> pd.Series:
        """增量计算全市场平均周线ADX/50比值（日频对齐后）"""
        # stock_data_dict 参数仅用于与 update_market_indicators 的统一签名兼容
        try:
            if market_structure_df is None:
                market_structure_df = self.load_market_structure()

            if market_structure_df is None or market_structure_df.empty or 'date' not in market_structure_df.columns:
                self.logger.warning("缺少市场结构日期，无法对齐市场周线ADX比值到日频。")
                return pd.Series(dtype=float)

            daily_dates = pd.to_datetime(market_structure_df['date']).sort_values().unique()
            daily_dates = pd.DatetimeIndex(daily_dates)

            if force_recalculate:
                weekly_ratio = self._calculate_market_weekly_adx_ratio_weekly()
                return self._align_weekly_series_to_daily_dates(weekly_ratio, daily_dates)

            existing = self.load_market_weekly_adx_ratio(use_latest=True)
            if existing is None or existing.empty:
                weekly_ratio = self._calculate_market_weekly_adx_ratio_weekly()
                return self._align_weekly_series_to_daily_dates(weekly_ratio, daily_dates)

            existing = existing.copy()
            existing.index = pd.to_datetime(existing.index, errors='coerce')
            existing = existing.dropna().sort_index()
            last_existing_date = existing.index.max()
            if pd.isna(last_existing_date):
                weekly_ratio = self._calculate_market_weekly_adx_ratio_weekly()
                return self._align_weekly_series_to_daily_dates(weekly_ratio, daily_dates)

            # 重新计算近半年（并额外带一段历史用于ffill），确保最新交易日可刷新
            recompute_start = last_existing_date - pd.Timedelta(days=180)
            calc_start = recompute_start - pd.Timedelta(days=120)

            weekly_ratio = self._calculate_market_weekly_adx_ratio_weekly(start_date=calc_start)
            daily_aligned = self._align_weekly_series_to_daily_dates(weekly_ratio, daily_dates)

            # 合并：保留旧数据，覆盖 recompute_start 之后的部分
            daily_aligned = daily_aligned[daily_aligned.index >= recompute_start]
            combined = pd.concat([existing[existing.index < recompute_start], daily_aligned])
            combined = combined[~combined.index.duplicated(keep='last')].sort_index()

            # 输出统一对齐到 market_structure 的交易日索引
            combined = combined.reindex(daily_dates).ffill()
            combined.name = "market_weekly_adx_ratio"
            return combined

        except Exception as e:
            self.logger.error(f"计算市场周线ADX比值失败: {e}", exc_info=True)
            return pd.Series(dtype=float)

    @staticmethod
    def _calculate_market_daily_adx_ratio(stock_data_dict: Dict[str, pd.DataFrame], start_date: Optional[pd.Timestamp] = None) -> pd.Series:
        """从日线数据汇总：全市场平均日线ADX / 50（日频）"""
        if not stock_data_dict:
            return pd.Series(dtype=float)

        adx_sum: Optional[pd.Series] = None
        adx_count: Optional[pd.Series] = None

        for _, df in tqdm(stock_data_dict.items(), desc="汇总日线ADX"):
            if df is None or df.empty or 'ADX' not in df.columns:
                continue

            try:
                idx = df.index
                if not isinstance(idx, pd.DatetimeIndex):
                    idx = pd.to_datetime(idx, errors='coerce')
                series = pd.to_numeric(df['ADX'], errors='coerce')
                series.index = idx
                if start_date is not None:
                    series = series[series.index >= start_date]
                series = series.dropna()
            except Exception:
                continue

            if series.empty:
                continue

            ones = pd.Series(1.0, index=series.index)
            if adx_sum is None:
                adx_sum = series.copy()
                adx_count = ones
            else:
                adx_sum = adx_sum.add(series, fill_value=0.0)
                adx_count = adx_count.add(ones, fill_value=0.0) if adx_count is not None else ones

        if adx_sum is None or adx_count is None or adx_sum.empty:
            return pd.Series(dtype=float)

        ratio = (adx_sum / adx_count) / 50.0
        ratio = ratio.replace([np.inf, -np.inf], np.nan).sort_index()
        ratio.name = "market_daily_adx_ratio"
        return ratio

    def calculate_market_daily_adx_ratio_incremental(
        self,
        stock_data_dict: Dict[str, pd.DataFrame],
        force_recalculate: bool = False,
    ) -> pd.Series:
        """增量计算全市场平均日线ADX/50比值"""
        try:
            if force_recalculate:
                return self._calculate_market_daily_adx_ratio(stock_data_dict)

            existing = self.load_market_daily_adx_ratio(use_latest=True)
            if existing is None or existing.empty:
                return self._calculate_market_daily_adx_ratio(stock_data_dict)

            existing = existing.copy()
            existing.index = pd.to_datetime(existing.index, errors='coerce')
            existing = existing.dropna().sort_index()
            last_existing_date = existing.index.max()
            if pd.isna(last_existing_date):
                return self._calculate_market_daily_adx_ratio(stock_data_dict)

            # 获取股票数据的最新日期
            latest_stock_date = None
            for df in stock_data_dict.values():
                if df is None or df.empty:
                    continue
                try:
                    stock_max = df.index.max()
                except Exception:
                    continue
                if latest_stock_date is None or stock_max > latest_stock_date:
                    latest_stock_date = stock_max

            if latest_stock_date is None or latest_stock_date < last_existing_date:
                return existing

            filtered_stock_data: Dict[str, pd.DataFrame] = {}
            for code, df in stock_data_dict.items():
                if df is None or df.empty:
                    continue
                try:
                    mask = df.index >= last_existing_date
                except Exception:
                    idx = pd.to_datetime(df.index, errors='coerce')
                    mask = idx >= last_existing_date
                    df = df.copy()
                    df.index = idx
                if getattr(mask, 'any', lambda: False)():
                    filtered_stock_data[code] = df.loc[mask]

            new_data = self._calculate_market_daily_adx_ratio(filtered_stock_data, start_date=last_existing_date)
            if new_data.empty:
                return existing

            combined = pd.concat([existing, new_data])
            combined = combined[~combined.index.duplicated(keep='last')].sort_index()
            combined.name = "market_daily_adx_ratio"
            return combined

        except Exception as e:
            self.logger.error(f"计算市场日线ADX比值失败: {e}", exc_info=True)
            return pd.Series(dtype=float)

    def calculate_industry_trend_liquidity_ratio(self, market_structure_df: pd.DataFrame = None, force_recalculate: bool = False) -> pd.DataFrame:
        """
        计算行业趋势流动性比例（支持增量更新）
        
        公式：行业趋势流动性比例 = industry_amounts(趋势成交额) / industry_total_amounts(总成交额)
        
        Args:
            market_structure_df (pd.DataFrame, optional): 预加载的市场结构数据。如果为 None，则从文件加载。
            force_recalculate (bool, optional): 是否强制全量重新计算，默认False（增量计算）
            
        Returns:
            pd.DataFrame: 包含日期、行业、趋势成交额、总成交额、趋势比例的数据框，或在出错时返回 None。
        """
        try:
            # 1. 加载数据 (如果未提供)
            if market_structure_df is None:
                self.logger.info("未提供市场结构数据，尝试从文件加载...")
                market_structure_df = self.load_market_structure()
                if market_structure_df is None or market_structure_df.empty:
                    self.logger.error("未能加载市场结构数据，无法计算行业趋势流动性比例。")
                    return None
            else:
                self.logger.info("使用预加载的市场结构数据。")
                market_structure_df = market_structure_df.copy()

            if market_structure_df.empty:
                self.logger.warning("市场结构数据为空，无法计算行业趋势流动性比例。")
                return None

            # 确保数据格式正确
            required_columns = ['date', 'industry_amounts', 'industry_total_amounts']
            missing_columns = [col for col in required_columns if col not in market_structure_df.columns]
            if missing_columns:
                self.logger.error(f"市场结构数据缺少必要的列: {missing_columns}")
                return None
            
            market_structure_df['date'] = pd.to_datetime(market_structure_df['date'])
            market_structure_df = market_structure_df.sort_values('date').reset_index(drop=True)

            # 2. 检查是否需要增量更新
            existing_ratio_df = None
            dates_to_calculate = None
            
            if not force_recalculate:
                existing_ratio_df = self.load_industry_trend_liquidity_ratio()
                if existing_ratio_df is not None and not existing_ratio_df.empty:
                    existing_ratio_df['date'] = pd.to_datetime(existing_ratio_df['date'])
                    market_structure_dates = set(market_structure_df['date'])
                    existing_dates = set(existing_ratio_df['date'])
                    
                    # 获取市场结构数据的最新日期
                    latest_market_date = market_structure_df['date'].max()
                    
                    # 找出需要计算的新日期
                    new_dates = market_structure_dates - existing_dates
                    
                    # 检查是否需要重新计算最新日期（适用于盘中更新）
                    need_update_latest = False
                    if latest_market_date in existing_dates:
                        need_update_latest = True
                        new_dates.add(latest_market_date)
                        self.logger.info(f"检测到最新交易日 {latest_market_date.strftime('%Y-%m-%d')} 需要重新计算（盘中更新）")
                    
                    if new_dates:
                        dates_to_calculate = sorted(new_dates)
                        if need_update_latest and len(new_dates) == 1:
                            self.logger.info(f"将重新计算最新交易日的行业趋势流动性比例: {dates_to_calculate[0].strftime('%Y-%m-%d')}")
                        else:
                            self.logger.info(f"检测到 {len(dates_to_calculate)} 个日期需要计算行业趋势流动性比例: {dates_to_calculate[0].strftime('%Y-%m-%d')} 至 {dates_to_calculate[-1].strftime('%Y-%m-%d')}")
                    else:
                        # 检查是否需要盘中更新
                        today = pd.Timestamp.now().normalize()
                        latest_existing = pd.to_datetime(existing_ratio_df['date']).max()
                        
                        if latest_existing == today:
                            self.logger.info("检测到今日数据，为支持盘中更新将重新计算今日数据")
                            dates_to_calculate = [today]
                        else:
                            self.logger.info("行业趋势流动性比例数据已是最新，无需更新。")
                            return existing_ratio_df
                else:
                    self.logger.info("未发现现有的行业趋势流动性比例数据，执行全量计算...")
                    force_recalculate = True

            # 3. 确定计算范围
            if force_recalculate:
                self.logger.info("执行行业趋势流动性比例全量计算...")
                df_for_calculation = market_structure_df
            else:
                # 筛选需要计算的日期数据
                df_for_calculation = market_structure_df[market_structure_df['date'].isin(dates_to_calculate)].copy()
                self.logger.info(f"执行增量计算，处理 {len(df_for_calculation)} 个日期")

            if df_for_calculation.empty:
                self.logger.warning("没有数据需要计算")
                return existing_ratio_df

            # 4. 计算行业趋势流动性比例（向量化优化版本）
            self.logger.info("开始计算行业趋势流动性比例（向量化优化）...")
            import time
            start_time = time.time()
            
            try:
                # 向量化方法：使用pandas的explode功能展开嵌套字典
                self.logger.info("展开趋势成交额数据...")
                
                # 创建趋势成交额的展开数据
                trend_data = []
                for idx, row in df_for_calculation.iterrows():
                    date = row['date']
                    industry_amounts = row['industry_amounts']
                    if isinstance(industry_amounts, dict):
                        for industry, amount in industry_amounts.items():
                            trend_data.append({
                                'date': date,
                                'industry': industry,
                                'trend_amount': float(amount) if pd.notna(amount) else 0.0
                            })
                
                # 创建总成交额的展开数据
                total_data = []
                for idx, row in df_for_calculation.iterrows():
                    date = row['date']
                    industry_total_amounts = row['industry_total_amounts']
                    if isinstance(industry_total_amounts, dict):
                        for industry, amount in industry_total_amounts.items():
                            total_data.append({
                                'date': date,
                                'industry': industry,
                                'total_amount': float(amount) if pd.notna(amount) else 0.0
                            })
                
                if not trend_data or not total_data:
                    self.logger.warning("没有有效的行业数据用于计算比例")
                    return existing_ratio_df
                
                # 转换为DataFrame
                trend_df = pd.DataFrame(trend_data)
                total_df = pd.DataFrame(total_data)
                
                self.logger.info(f"数据展开完成：趋势数据 {len(trend_df)} 条，总额数据 {len(total_df)} 条")
                
                # 使用merge进行向量化合并和计算
                self.logger.info("合并数据并计算比例...")
                new_ratio_df = pd.merge(
                    total_df, 
                    trend_df, 
                    on=['date', 'industry'], 
                    how='left'
                ).fillna({'trend_amount': 0.0})
                
                # 向量化计算比例
                new_ratio_df['trend_liquidity_ratio'] = (
                    new_ratio_df['trend_amount'] / new_ratio_df['total_amount']
                ).fillna(0.0)
                
                # 处理除零情况
                new_ratio_df.loc[new_ratio_df['total_amount'] == 0, 'trend_liquidity_ratio'] = 0.0
                
                end_time = time.time()
                self.logger.info(f"向量化计算完成，耗时: {end_time - start_time:.3f} 秒，生成 {len(new_ratio_df)} 条记录")
                
            except Exception as e:
                self.logger.error(f"向量化计算失败，回退到原始方法: {e}")
                # 回退到原始方法
                result_rows = []
                
                for _, row in df_for_calculation.iterrows():
                    date = row['date']
                    industry_amounts = row['industry_amounts']  # 趋势成交额
                    industry_total_amounts = row['industry_total_amounts']  # 总成交额
                    
                    # 确保两个字段都是字典
                    if not isinstance(industry_amounts, dict) or not isinstance(industry_total_amounts, dict):
                        self.logger.warning(f"日期 {date.strftime('%Y-%m-%d')} 的行业数据格式不正确，跳过")
                        continue
                    
                    # 计算每个行业的比例
                    for industry in industry_total_amounts.keys():
                        trend_amount = industry_amounts.get(industry, 0)  # 趋势成交额
                        total_amount = industry_total_amounts.get(industry, 0)  # 总成交额
                        
                        # 计算比例
                        if total_amount > 0:
                            ratio = trend_amount / total_amount
                        else:
                            ratio = 0.0
                        
                        result_rows.append({
                            'date': date,
                            'industry': industry,
                            'trend_amount': trend_amount,
                            'total_amount': total_amount,
                            'trend_liquidity_ratio': ratio
                        })
                
                if not result_rows:
                    self.logger.warning("没有有效数据用于计算行业趋势流动性比例")
                    return existing_ratio_df
                
                # 转换为DataFrame
                new_ratio_df = pd.DataFrame(result_rows)
            
            if new_ratio_df.empty:
                self.logger.warning("计算结果为空")
                return existing_ratio_df
            
            # 5. 合并数据（如果是增量更新）
            if not force_recalculate and existing_ratio_df is not None and not existing_ratio_df.empty:
                # 移除现有数据中与新计算日期重叠的部分
                dates_to_remove = set(new_ratio_df['date'])
                existing_filtered = existing_ratio_df[~existing_ratio_df['date'].isin(dates_to_remove)]
                
                # 合并数据
                combined_df = pd.concat([existing_filtered, new_ratio_df], ignore_index=True)
            else:
                combined_df = new_ratio_df
            
            # 按日期排序
            combined_df = combined_df.sort_values(['date', 'industry']).reset_index(drop=True)
            
            # 记录统计信息
            latest_date = combined_df['date'].max()
            latest_data = combined_df[combined_df['date'] == latest_date]
            high_ratio_industries = latest_data[latest_data['trend_liquidity_ratio'] > 0.5].sort_values('trend_liquidity_ratio', ascending=False)
            
            self.logger.info(f"行业趋势流动性比例计算完成")
            self.logger.info(f"最新日期 ({latest_date.strftime('%Y-%m-%d')}) 高趋势比例行业 (>50%, Top 5):")
            for _, row in high_ratio_industries.head(5).iterrows():
                self.logger.info(f"  {row['industry']}: {row['trend_liquidity_ratio']:.2%} (趋势: {row['trend_amount']/1e8:.1f}亿 / 总计: {row['total_amount']/1e8:.1f}亿)")
            
            return combined_df
            
        except Exception as e:
            self.logger.error(f"计算行业趋势流动性比例时出错: {e}", exc_info=True)
            return None

    def save_industry_trend_liquidity_ratio(self, ratio_df: pd.DataFrame):
        """保存行业趋势流动性比例数据"""
        if ratio_df is None or ratio_df.empty:
            self.logger.warning("没有有效的行业趋势流动性比例数据可供保存。")
            return

        timestamp = datetime.now().strftime('%Y%m%d')
        
        try:
            # 保存最新版本
            latest_path = os.path.join(self.market_indicators_dir, 'industry_trend_liquidity_ratio_latest.pkl')
            ratio_df.to_pickle(latest_path)
            
            # 保存带时间戳的备份版本
            backup_path = os.path.join(self.market_indicators_dir, f'industry_trend_liquidity_ratio_{timestamp}.pkl')
            ratio_df.to_pickle(backup_path)
            
            self.logger.info(f"行业趋势流动性比例数据已保存至: {latest_path}")
            self.logger.info(f"备份保存至: {backup_path}")
        except Exception as e:
            self.logger.error(f"保存行业趋势流动性比例数据时出错: {e}", exc_info=True)

    def load_industry_trend_liquidity_ratio(self) -> pd.DataFrame:
        """加载行业趋势流动性比例数据"""
        file_path = os.path.join(self.market_indicators_dir, "industry_trend_liquidity_ratio_latest.pkl")
        
        try:
            if os.path.exists(file_path):
                data = self._read_pickle(file_path)
                self.logger.debug(f"成功加载行业趋势流动性比例数据: {len(data)} 条记录")
                return data
            else:
                self.logger.info(f"行业趋势流动性比例数据文件不存在: {file_path}")
                return pd.DataFrame()
        except Exception as e:
            self.logger.error(f"加载行业趋势流动性比例数据时出错: {e}", exc_info=True)
            return pd.DataFrame()

    def calculate_industry_trend_stock_count(self, market_structure_df: pd.DataFrame = None, force_recalculate: bool = False) -> pd.DataFrame:
        """
        计算行业趋势个股数量（支持增量更新）

        Args:
            market_structure_df (pd.DataFrame, optional): 预加载的市场结构数据。如果为 None，则从文件加载。
            force_recalculate (bool, optional): 是否强制全量重新计算，默认 False（增量计算）

        Returns:
            pd.DataFrame: 包含日期、行业以及对应趋势个股数量的数据框，或在出错时返回 None。
        """
        try:
            # 1. 加载数据 (如果未提供)
            if market_structure_df is None:
                self.logger.info("未提供市场结构数据，尝试从文件加载以计算行业趋势个股数量...")
                market_structure_df = self.load_market_structure()
                if market_structure_df is None or market_structure_df.empty:
                    self.logger.error("未能加载市场结构数据，无法计算行业趋势个股数量。")
                    return None
            else:
                self.logger.info("使用预加载的市场结构数据计算行业趋势个股数量。")
                market_structure_df = market_structure_df.copy()

            if market_structure_df.empty:
                self.logger.warning("市场结构数据为空，无法计算行业趋势个股数量。")
                return None

            required_columns = ['date', 'industry_trend_stock_counts']
            missing_columns = [col for col in required_columns if col not in market_structure_df.columns]
            if missing_columns:
                self.logger.error(f"市场结构数据缺少必要的列: {missing_columns}")
                return None

            market_structure_df['date'] = pd.to_datetime(market_structure_df['date'])
            market_structure_df = market_structure_df.sort_values('date').reset_index(drop=True)

            # 2. 增量更新判断
            existing_count_df = None
            dates_to_calculate = None

            if not force_recalculate:
                existing_count_df = self.load_industry_trend_stock_count()
                if existing_count_df is not None and not existing_count_df.empty:
                    existing_count_df['date'] = pd.to_datetime(existing_count_df['date'])
                    market_structure_dates = set(market_structure_df['date'])
                    existing_dates = set(existing_count_df['date'])

                    latest_market_date = market_structure_df['date'].max()

                    new_dates = market_structure_dates - existing_dates

                    need_update_latest = False
                    if latest_market_date in existing_dates:
                        need_update_latest = True
                        new_dates.add(latest_market_date)
                        self.logger.info(f"检测到最新交易日 {latest_market_date.strftime('%Y-%m-%d')} 的趋势个股数量需要重新计算（盘中更新）")

                    if new_dates:
                        dates_to_calculate = sorted(new_dates)
                        if need_update_latest and len(new_dates) == 1:
                            self.logger.info(f"将重新计算最新交易日的行业趋势个股数量: {dates_to_calculate[0].strftime('%Y-%m-%d')}")
                        else:
                            self.logger.info(f"检测到 {len(dates_to_calculate)} 个日期需要更新行业趋势个股数量: {dates_to_calculate[0].strftime('%Y-%m-%d')} 至 {dates_to_calculate[-1].strftime('%Y-%m-%d')}")
                    else:
                        today = pd.Timestamp.now().normalize()
                        latest_existing = existing_count_df['date'].max()

                        if latest_existing == today:
                            self.logger.info("检测到今日行业趋势个股数量数据，为支持盘中更新将重新计算今日数据")
                            dates_to_calculate = [today]
                        else:
                            self.logger.info("行业趋势个股数量数据已是最新，无需更新。")
                            return existing_count_df
                else:
                    self.logger.info("未发现现有的行业趋势个股数量数据，执行全量计算...")
                    force_recalculate = True

            # 3. 确定计算范围
            if force_recalculate:
                self.logger.info("执行行业趋势个股数量全量计算...")
                df_for_calculation = market_structure_df
            else:
                df_for_calculation = market_structure_df[market_structure_df['date'].isin(dates_to_calculate)].copy()
                self.logger.info(f"执行行业趋势个股数量增量计算，处理 {len(df_for_calculation)} 个日期")

            if df_for_calculation.empty:
                self.logger.warning("没有数据需要计算行业趋势个股数量。")
                return existing_count_df

            # 4. 计算趋势个股数量
            self.logger.info("开始整理行业趋势个股数量数据...")
            count_records = []
            for _, row in df_for_calculation.iterrows():
                date = row['date']
                counts_dict = row['industry_trend_stock_counts']

                if isinstance(counts_dict, dict):
                    for industry, count in counts_dict.items():
                        try:
                            count_value = int(count)
                        except (TypeError, ValueError):
                            count_value = 0

                        count_records.append({
                            'date': date,
                            'industry': industry,
                            'trend_stock_count': count_value
                        })
                else:
                    self.logger.debug(f"日期 {date.strftime('%Y-%m-%d')} 的行业趋势个股数量字段不是字典，跳过。")

            if not count_records:
                self.logger.warning("没有有效数据用于计算行业趋势个股数量。")
                return existing_count_df

            new_count_df = pd.DataFrame(count_records)
            if new_count_df.empty:
                self.logger.warning("计算出的行业趋势个股数量结果为空。")
                return existing_count_df

            new_count_df['trend_stock_count'] = new_count_df['trend_stock_count'].fillna(0).astype(int)

            # 5. 合并历史数据
            if not force_recalculate and existing_count_df is not None and not existing_count_df.empty:
                dates_to_remove = set(new_count_df['date'])
                existing_filtered = existing_count_df[~existing_count_df['date'].isin(dates_to_remove)]
                combined_df = pd.concat([existing_filtered, new_count_df], ignore_index=True)
            else:
                combined_df = new_count_df

            combined_df = combined_df.sort_values(['date', 'industry']).reset_index(drop=True)

            # 6. 日志输出
            latest_date = combined_df['date'].max()
            if pd.notna(latest_date):
                latest_data = combined_df[combined_df['date'] == latest_date]
                top_industries = latest_data.sort_values('trend_stock_count', ascending=False).head(5)

                self.logger.info("行业趋势个股数量计算完成")
                self.logger.info(f"最新日期 ({latest_date.strftime('%Y-%m-%d')}) 趋势个股数量 Top 5 行业:")
                for _, info in top_industries.iterrows():
                    self.logger.info(f"  {info['industry']}: {info['trend_stock_count']} 支")
            else:
                self.logger.info("行业趋势个股数量计算完成，但未找到有效日期数据。")

            return combined_df

        except Exception as e:
            self.logger.error(f"计算行业趋势个股数量时出错: {e}", exc_info=True)
            return None

    def save_industry_trend_stock_count(self, count_df: pd.DataFrame):
        """保存行业趋势个股数量数据"""
        if count_df is None or count_df.empty:
            self.logger.warning("没有有效的行业趋势个股数量数据可供保存。")
            return

        timestamp = datetime.now().strftime('%Y%m%d')

        try:
            latest_path = os.path.join(self.market_indicators_dir, 'industry_trend_stock_count_latest.pkl')
            count_df.to_pickle(latest_path)

            backup_path = os.path.join(self.market_indicators_dir, f'industry_trend_stock_count_{timestamp}.pkl')
            count_df.to_pickle(backup_path)

            self.logger.info(f"行业趋势个股数量数据已保存至: {latest_path}")
            self.logger.info(f"备份保存至: {backup_path}")
        except Exception as e:
            self.logger.error(f"保存行业趋势个股数量数据时出错: {e}", exc_info=True)

    def load_industry_trend_stock_count(self) -> pd.DataFrame:
        """加载行业趋势个股数量数据"""
        file_path = os.path.join(self.market_indicators_dir, "industry_trend_stock_count_latest.pkl")

        try:
            if os.path.exists(file_path):
                data = self._read_pickle(file_path)
                self.logger.debug(f"成功加载行业趋势个股数量数据: {len(data)} 条记录")
                return data
            else:
                self.logger.info(f"行业趋势个股数量数据文件不存在: {file_path}")
                return pd.DataFrame()
        except Exception as e:
            self.logger.error(f"加载行业趋势个股数量数据时出错: {e}", exc_info=True)
            return pd.DataFrame()

    def calculate_industry_momentum_5d(self, stock_data_dict: Dict[str, pd.DataFrame] = None, force_recalculate: bool = False) -> pd.DataFrame:
        """
        计算行业5日动能（支持增量更新）
        
        公式：行业5日动能 = Σ(个股5日动能) 其中个股动能 = sum(成交额*涨跌幅，5)
        
        Args:
            stock_data_dict (Dict[str, pd.DataFrame], optional): 预加载的股票数据字典。如果为 None，则从文件加载。
            force_recalculate (bool, optional): 是否强制全量重新计算，默认False（增量计算）
            
        Returns:
            pd.DataFrame: 包含日期、行业、行业5日动能的数据框，或在出错时返回 None。
        """
        try:
            self.logger.info("开始计算行业5日动能...")
            
            # 1. 加载行业股票对应关系
            industry_stocks_df = self.load_industry_stocks()
            if industry_stocks_df is None or industry_stocks_df.empty:
                self.logger.error("未能加载行业股票对应关系，无法计算行业5日动能。")
                return None
                
            self.logger.info(f"加载了 {len(industry_stocks_df)} 只股票的行业分类信息")
            
            # 2. 检查是否需要增量更新
            existing_momentum_df = None
            dates_to_calculate = None
            
            if not force_recalculate:
                existing_momentum_df = self.load_industry_momentum_5d()
                if existing_momentum_df is not None and not existing_momentum_df.empty:
                    existing_momentum_df['date'] = pd.to_datetime(existing_momentum_df['date'])
                    existing_dates = set(existing_momentum_df['date'])
                    self.logger.info(f"找到现有行业动能数据，包含 {len(existing_dates)} 个交易日")
                else:
                    self.logger.info("未找到现有行业动能数据，将进行全量计算")
            
            # 3. 加载或使用预加载的股票数据
            if stock_data_dict is None:
                self.logger.info("未提供预加载数据，开始加载个股数据...")
                stock_data_dict = self.load_stock_data()
                
                if not stock_data_dict:
                    self.logger.error("未能加载任何股票数据")
                    return None
                    
                self.logger.info(f"加载了 {len(stock_data_dict)} 只股票的数据")
            
            # 4. 筛选有行业分类的股票
            industry_stock_codes = set(industry_stocks_df['代码'].astype(str))
            available_stock_codes = set(stock_data_dict.keys())
            valid_stock_codes = industry_stock_codes & available_stock_codes
            
            self.logger.info(f"有行业分类且有数据的股票: {len(valid_stock_codes)}")
            
            if len(valid_stock_codes) == 0:
                self.logger.error("没有找到既有行业分类又有数据的股票")
                return None
            
            # 5. 收集所有日期的个股动能数据
            all_momentum_data = []
            
            for stock_code in tqdm(valid_stock_codes, desc="计算个股5日动能"):
                stock_data = stock_data_dict[stock_code]
                
                # 检查是否已有MOMENTUM_5D列
                if 'MOMENTUM_5D' not in stock_data.columns:
                    self.logger.warning(f"股票 {stock_code} 缺少MOMENTUM_5D列，跳过")
                    continue
                
                # 获取股票的行业分类
                industry_info = industry_stocks_df[industry_stocks_df['代码'].astype(str) == stock_code]
                if industry_info.empty:
                    continue
                    
                industry = industry_info.iloc[0]['行业']
                
                # 提取动能数据
                momentum_data = stock_data[['MOMENTUM_5D']].copy()
                momentum_data['stock_code'] = stock_code
                momentum_data['industry'] = industry
                
                # 处理索引（日期）
                if stock_data.index.name == 'date':
                    momentum_data.reset_index(inplace=True)
                else:
                    momentum_data['date'] = stock_data.index
                
                # 确保日期格式正确
                momentum_data['date'] = pd.to_datetime(momentum_data['date'])
                
                all_momentum_data.append(momentum_data)
            
            if not all_momentum_data:
                self.logger.error("未能获取到任何有效的个股动能数据")
                return None
                
            # 6. 合并所有个股动能数据
            combined_df = pd.concat(all_momentum_data, ignore_index=True)
            self.logger.info(f"合并了 {len(combined_df)} 条个股动能记录")
            
            # 7. 按日期和行业聚合
            industry_momentum_df = combined_df.groupby(['date', 'industry'])['MOMENTUM_5D'].sum().reset_index()
            industry_momentum_df.rename(columns={'MOMENTUM_5D': 'momentum_5d'}, inplace=True)
            
            # 8. 按日期排序
            industry_momentum_df = industry_momentum_df.sort_values(['date', 'industry']).reset_index(drop=True)
            
            self.logger.info(f"计算完成，共 {len(industry_momentum_df)} 条行业动能记录")
            
            # 9. 如果是增量更新且有历史数据，合并新旧数据
            if existing_momentum_df is not None and not existing_momentum_df.empty and not force_recalculate:
                # 找到新数据的最早日期
                new_min_date = industry_momentum_df['date'].min()
                
                # 保留历史数据中早于新数据最早日期的部分
                historical_df = existing_momentum_df[existing_momentum_df['date'] < new_min_date]
                
                if not historical_df.empty:
                    # 合并历史数据和新数据
                    final_df = pd.concat([historical_df, industry_momentum_df], ignore_index=True)
                    final_df = final_df.sort_values(['date', 'industry']).reset_index(drop=True)
                    self.logger.info(f"增量更新：保留了 {len(historical_df)} 条历史记录，合并后共 {len(final_df)} 条记录")
                else:
                    final_df = industry_momentum_df
            else:
                final_df = industry_momentum_df
            
            return final_df
            
        except Exception as e:
            self.logger.error(f"计算行业5日动能时出错: {e}", exc_info=True)
            return None

    def save_industry_momentum_5d(self, momentum_df: pd.DataFrame):
        """保存行业5日动能数据"""
        if momentum_df is None or momentum_df.empty:
            self.logger.warning("没有有效的行业5日动能数据可供保存。")
            return
            
        timestamp = datetime.now().strftime('%Y%m%d')
        
        try:
            # 保存最新版本
            latest_path = os.path.join(self.market_indicators_dir, 'industry_momentum_5d_latest.pkl')
            momentum_df.to_pickle(latest_path)
            
            # 保存带时间戳的备份版本
            backup_path = os.path.join(self.market_indicators_dir, f'industry_momentum_5d_{timestamp}.pkl')
            momentum_df.to_pickle(backup_path)
            
            self.logger.info(f"行业5日动能数据已保存到 {latest_path} 和 {backup_path}")
            self.logger.info(f"保存了 {len(momentum_df)} 条记录，日期范围: {momentum_df['date'].min()} 到 {momentum_df['date'].max()}")
            
        except Exception as e:
            self.logger.error(f"保存行业5日动能数据时出错: {e}", exc_info=True)

    def load_industry_momentum_5d(self, use_latest: bool = True) -> pd.DataFrame:
        """加载行业5日动能数据"""
        if use_latest:
            file_path = os.path.join(self.market_indicators_dir, "industry_momentum_5d_latest.pkl")
        else:
            # 如果不使用最新文件，可以根据需要实现按日期查找的逻辑
            file_path = os.path.join(self.market_indicators_dir, "industry_momentum_5d_latest.pkl")
        
        try:
            if os.path.exists(file_path):
                data = self._read_pickle(file_path)
                self.logger.debug(f"成功加载行业5日动能数据: {len(data)} 条记录")
                return data
            else:
                self.logger.info(f"行业5日动能数据文件不存在: {file_path}")
                return pd.DataFrame()
        except Exception as e:
            self.logger.error(f"加载行业5日动能数据时出错: {e}", exc_info=True)
            return pd.DataFrame()

def main():
    """主函数"""
    # 获取当前文件所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 获取项目根目录
    project_root = os.path.dirname(current_dir)
    # 设置数据目录
    data_dir = os.path.join(project_root, 'data')
    
    # 创建市场指标计算器实例
    market_indicators = MarketIndicators(data_dir)
    
    # 更新市场指标
    market_indicators.update_market_indicators()

if __name__ == "__main__":
    main() 
