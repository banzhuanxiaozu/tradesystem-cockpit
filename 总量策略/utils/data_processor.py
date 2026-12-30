import pandas as pd
import numpy as np
from datetime import datetime
import os

class DataProcessor:
    def __init__(self, data_path):
        self.data_path = data_path
        self.cache_dir = os.path.join(data_path, 'cache')
        self.processed_dir = os.path.join(data_path, 'processed')
        self.weekly_dir = os.path.join(data_path, 'weekly')
        self.monthly_dir = os.path.join(data_path, 'monthly')
        
        # 创建处理后数据的存储目录
        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir)
        
        # 创建周线数据存储目录
        if not os.path.exists(self.weekly_dir):
            os.makedirs(self.weekly_dir)
        
        # 创建月线数据存储目录
        if not os.path.exists(self.monthly_dir):
            os.makedirs(self.monthly_dir)
    
    def load_stock_data(self, stock_code):
        """加载单个股票数据"""
        try:
            cache_file = os.path.join(self.cache_dir, f'{stock_code}.pkl')
            if os.path.exists(cache_file):
                return pd.read_pickle(cache_file)
            return None
        except Exception as e:
            print(f"加载股票{stock_code}数据失败: {e}")
            return None
    
    def clean_daily_data(self, data):
        """清洗日度数据"""
        if data is None or data.empty:
            return None
            
        try:
            # 1. 处理缺失值
            data = data.fillna(method='ffill')  # 向前填充
            data = data.fillna(method='bfill')  # 向后填充
            
            # 2. 异常值处理
            # 价格为0或者成交额为0的视为异常值
            data = data[data['收盘'] > 0]
            data = data[data['成交额'] > 0]
            
            # 3. 计算基本指标
            data['涨跌幅'] = data['收盘'].pct_change() * 100
            data['振幅'] = (data['最高'] - data['最低']) / data['收盘'].shift(1) * 100
            
            return data
            
        except Exception as e:
            print(f"清洗数据失败: {e}")
            return None
    
    def convert_to_weekly(self, daily_data):
        """将日度数据转换为周度数据（优化版本，支持智能日期标签）"""
        if daily_data is None or daily_data.empty:
            return None
            
        try:
            # 确保日期索引
            daily_data = daily_data.copy()
            if not isinstance(daily_data.index, pd.DatetimeIndex):
                daily_data.index = pd.to_datetime(daily_data.index)
            
            # 使用resample方法，W-FRI表示以周五为周末
            weekly_data = daily_data.resample('W-FRI').agg({
                '开盘': 'first',
                '最高': 'max',
                '最低': 'min',
                '收盘': 'last',
                '成交量': 'sum',
                '成交额': 'sum'
            })
            
            # 删除没有交易数据的周（全为NaN的行）
            weekly_data = weekly_data.dropna()
            
            if not weekly_data.empty:
                # 智能处理最后一条记录的日期标签
                weekly_data = self._adjust_current_week_date(weekly_data, daily_data)
            
            # 计算周度指标
            weekly_data['涨跌幅'] = weekly_data['收盘'].pct_change() * 100
            weekly_data['振幅'] = (weekly_data['最高'] - weekly_data['最低']) / weekly_data['收盘'].shift(1) * 100
            
            return weekly_data
            
        except Exception as e:
            print(f"转换周度数据失败: {e}")
            print("错误详情:", str(e))
            import traceback
            print(traceback.format_exc())
            return None
    
    def _adjust_current_week_date(self, weekly_data, daily_data):
        """统一调整周线数据的日期标签，确保一致性
        
        Args:
            weekly_data (pd.DataFrame): 周线数据
            daily_data (pd.DataFrame): 原始日线数据
            
        Returns:
            pd.DataFrame: 调整日期后的周线数据
        """
        try:
            if weekly_data.empty:
                return weekly_data
            
            # 获取今天的日期
            today = pd.Timestamp.now().normalize()
            current_weekday = today.weekday()  # 0=周一, 4=周五
            
            # 获取最后一条周线记录的日期和最新日线数据的日期
            last_weekly_date = weekly_data.index[-1]
            last_daily_date = daily_data.index[-1]
            
            # 判断最后一条周线记录是否为当前周
            # 计算当前周的周一和周五
            days_since_monday = current_weekday
            current_week_monday = today - pd.Timedelta(days=days_since_monday)
            current_week_friday = current_week_monday + pd.Timedelta(days=4)
            
            # 检查最后一条周线记录是否在当前周范围内
            is_current_week = (last_weekly_date >= current_week_monday and 
                             last_weekly_date <= current_week_friday)
            
            # 检查日线数据是否包含本周数据
            has_current_week_data = (last_daily_date >= current_week_monday and 
                                   last_daily_date <= today)
            
            # 为了保证一致性，对当前周统一使用周五作为标签日期
            # 如果是当前周且还未到周五，则使用当前周的周五作为标签
            if is_current_week and has_current_week_data:
                # 使用当前周的周五作为标签，确保同一周的数据标签一致
                target_date = current_week_friday
                
                # 如果周五还没到，检查是否有交易数据到周五为止
                if today < current_week_friday:
                    # 如果还没到周五，使用最新交易日作为标签
                    target_date = min(last_daily_date, current_week_friday)
                
                # 创建新的索引，将最后一条记录的日期改为目标日期
                new_index = weekly_data.index[:-1].tolist() + [target_date]
                weekly_data.index = new_index
                print(f"[INFO] 当前周数据标签统一为: {target_date.strftime('%Y-%m-%d')}")
            
            return weekly_data
            
        except Exception as e:
            print(f"[WARNING] 调整当前周日期标签失败: {e}")
            return weekly_data

    def convert_to_monthly(self, daily_data):
        """将日度数据转换为月度数据（以当月最后一个交易日为标签）"""
        if daily_data is None or daily_data.empty:
            return None
            
        try:
            monthly_records = []
            month_end_dates = []
            
            daily_data = daily_data.copy()
            if not isinstance(daily_data.index, pd.DatetimeIndex):
                daily_data.index = pd.to_datetime(daily_data.index)
            daily_data = daily_data.sort_index()
            
            # 按月分组，使用当月最后一个交易日作为索引
            try:
                month_groups = daily_data.groupby(pd.Grouper(freq='ME'))
            except ValueError:
                month_groups = daily_data.groupby(pd.Grouper(freq='M'))

            for _, month_df in month_groups:
                if month_df.empty:
                    continue
                last_trade_date = month_df.index.max()
                monthly_records.append({
                    '开盘': month_df['开盘'].iloc[0],
                    '最高': month_df['最高'].max(),
                    '最低': month_df['最低'].min(),
                    '收盘': month_df['收盘'].iloc[-1],
                    '成交量': month_df['成交量'].sum(),
                    '成交额': month_df['成交额'].sum()
                })
                month_end_dates.append(last_trade_date)
            
            if not monthly_records:
                return None
            
            monthly_data = pd.DataFrame(monthly_records, index=month_end_dates)
            monthly_data = monthly_data.sort_index()
            
            # 计算月度涨跌幅和振幅
            close_filled = monthly_data['收盘'].ffill()
            monthly_data['涨跌幅'] = close_filled.pct_change(fill_method=None) * 100
            monthly_data['振幅'] = (monthly_data['最高'] - monthly_data['最低']) / monthly_data['收盘'].shift(1) * 100
            
            return monthly_data
            
        except Exception as e:
            print(f"转换月度数据失败: {e}")
            print("错误详情:", str(e))
            import traceback
            print(traceback.format_exc())
            return None

    def _remove_duplicate_months(self, monthly_data):
        """移除重复的月线记录，每月只保留最新日期的那条"""
        try:
            if monthly_data is None or monthly_data.empty:
                return monthly_data

            # 先按索引去重，保留最后一次写入的记录，再按月度取当月最后一天
            data_dedup_index = monthly_data[~monthly_data.index.duplicated(keep='last')]
            data_dedup_index = data_dedup_index.sort_index()

            # 按月份分组，每组只保留最后一行（即当月最后交易日的数据）
            grouped = data_dedup_index.groupby(data_dedup_index.index.to_period('M'))
            result = grouped.tail(1).sort_index()

            return result
        except Exception as e:
            # 兜底逻辑：至少做一次简单的索引去重，避免失败
            print(f"[WARNING] 去重月线数据失败: {e}")
            try:
                return monthly_data[~monthly_data.index.duplicated(keep='last')].sort_index()
            except Exception:
                return monthly_data

    def update_monthly_incremental(self, stock_code, daily_data):
        """增量更新月线数据"""
        try:
            existing_monthly = self.load_monthly_data(stock_code)
            
            if existing_monthly is not None and not existing_monthly.empty:
                last_monthly_date = existing_monthly.index[-1]
                # 回溯足够天数覆盖上一个月，防止跨月残留
                start_date = last_monthly_date - pd.Timedelta(days=40)
                new_daily = daily_data[daily_data.index >= start_date]
            else:
                new_daily = daily_data
            
            if new_daily.empty:
                print(f"股票{stock_code}: 没有新的日线数据需要转换(月线)")
                return existing_monthly
            
            new_monthly = self.convert_to_monthly(new_daily)
            if new_monthly is None or new_monthly.empty:
                print(f"股票{stock_code}: 月线转换失败")
                return existing_monthly
            
            if existing_monthly is not None and not existing_monthly.empty:
                combined = pd.concat([existing_monthly, new_monthly]).sort_index()
                before_len = len(combined)
                monthly_data = self._remove_duplicate_months(combined)
                removed = before_len - len(monthly_data)
                if removed > 0:
                    print(f"[INFO] 股票{stock_code}: 月线去重移除 {removed} 条重复记录")
            else:
                monthly_data = new_monthly
            
            print(f"股票{stock_code}: 月线数据更新完成，共{len(monthly_data)}月")
            return monthly_data
            
        except Exception as e:
            print(f"增量更新股票{stock_code}月线数据失败: {e}")
            import traceback
            print(traceback.format_exc())
            return existing_monthly

    def clean_duplicate_monthly_data(self, stock_code):
        """清理指定股票的重复月线数据"""
        try:
            monthly_data = self.load_monthly_data(stock_code)
            if monthly_data is None or monthly_data.empty:
                print(f"股票{stock_code}: 没有月线数据需要清理")
                return True

            original_count = len(monthly_data)
            cleaned = self._remove_duplicate_months(monthly_data)

            if len(cleaned) != original_count:
                success = self.save_monthly_data(stock_code, cleaned)
                if success:
                    removed_count = original_count - len(cleaned)
                    print(f"股票{stock_code}: 成功清理 {removed_count} 条重复月线记录，剩余 {len(cleaned)} 条")
                    return True
                else:
                    print(f"股票{stock_code}: 保存清理后的月线数据失败")
                    return False
            else:
                print(f"股票{stock_code}: 未发现重复月线记录")
                return True
        except Exception as e:
            print(f"清理股票{stock_code}重复月线数据失败: {e}")
            return False

    def clean_all_duplicate_monthly_data(self, max_workers=4):
        """批量清理所有股票的重复月线数据"""
        try:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            from tqdm import tqdm

            print("[INFO] 开始批量清理重复月线数据...")

            monthly_files = [f for f in os.listdir(self.monthly_dir) if f.endswith('_monthly.pkl')]
            if not monthly_files:
                print("[WARNING] 没有找到月线数据文件")
                return 0, 0, []

            stock_codes = [f.replace('_monthly.pkl', '') for f in monthly_files]

            success_count = 0
            error_count = 0
            details = []

            if max_workers > 1:
                print(f"[INFO] 使用 {max_workers} 个线程并行处理")
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_stock = {executor.submit(self.clean_duplicate_monthly_data, code): code for code in stock_codes}
                    with tqdm(total=len(stock_codes), desc="清理重复月线") as pbar:
                        for future in as_completed(future_to_stock):
                            code = future_to_stock[future]
                            if future.result():
                                success_count += 1
                            else:
                                error_count += 1
                                details.append(f"{code}: 清理失败")
                            pbar.update(1)
            else:
                with tqdm(stock_codes, desc="清理重复月线") as pbar:
                    for code in pbar:
                        if self.clean_duplicate_monthly_data(code):
                            success_count += 1
                        else:
                            error_count += 1
                            details.append(f"{code}: 清理失败")

            print(f"[INFO] 月线去重完成，成功 {success_count}，失败 {error_count}")
            return success_count, error_count, details
        except Exception as e:
            print(f"批量清理重复月线数据失败: {e}")
            import traceback
            print(traceback.format_exc())
            return 0, 0, [f"批量处理失败: {str(e)}"]
    
    def process_all_stocks(self):
        """处理所有股票数据"""
        # 获取所有股票文件
        stock_files = [f for f in os.listdir(self.cache_dir) if f.endswith('.pkl')]
        
        for file in stock_files:
            stock_code = file.replace('.pkl', '')
            print(f"处理股票 {stock_code} 数据...")
            
            # 加载数据
            daily_data = self.load_stock_data(stock_code)
            if daily_data is None:
                continue
            
            # 清洗日度数据
            cleaned_daily = self.clean_daily_data(daily_data)
            if cleaned_daily is not None:
                # 保存清洗后的日度数据
                cleaned_daily.to_pickle(os.path.join(self.processed_dir, f'{stock_code}_daily.pkl'))
            
            # 转换为周度数据
            weekly_data = self.convert_to_weekly(cleaned_daily)
            if weekly_data is not None:
                # 保存周度数据
                weekly_data.to_pickle(os.path.join(self.processed_dir, f'{stock_code}_weekly.pkl'))
    
    def get_processed_data(self, stock_code, freq='daily'):
        """获取处理后的数据"""
        try:
            file_path = os.path.join(self.processed_dir, f'{stock_code}_{freq}.pkl')
            if os.path.exists(file_path):
                return pd.read_pickle(file_path)
            return None
        except Exception as e:
            print(f"获取处理后数据失败: {e}")
            return None
    
    def process_stock_data(self, stock_code, data):
        """处理股票数据，计算技术指标
        
        Args:
            stock_code (str): 股票代码
            data (pd.DataFrame): 原始股票数据
        """
        try:
            if data is None or data.empty:
                return None
            
            # 添加数据完整性检查
            latest_date = data.index.max()
            if latest_date < pd.to_datetime(datetime.now().strftime("%Y%m%d")):
                print(f"警告：股票{stock_code}数据不完整，最新日期：{latest_date}")
            
            result = data.copy()
            
            # 计算MA
            for period in [5, 20, 60]:
                result[f'MA{period}'] = result['收盘'].rolling(window=period).mean()
            
            # 计算成交量MA
            for period in [5, 20]:
                result[f'VOL_MA{period}'] = result['成交量'].rolling(window=period).mean()
            
            # 计算MACD
            exp1 = result['收盘'].ewm(span=12, adjust=False).mean()
            exp2 = result['收盘'].ewm(span=26, adjust=False).mean()
            result['MACD'] = exp1 - exp2
            result['SIGNAL'] = result['MACD'].ewm(span=9, adjust=False).mean()
            result['HIST'] = result['MACD'] - result['SIGNAL']
            
            # 计算RSI
            def calculate_rsi(data, periods=14):
                delta = data.diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=periods).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=periods).mean()
                rs = gain / loss
                return 100 - (100 / (1 + rs))
            
            result['RSI'] = calculate_rsi(result['收盘'])
            
            # 计算布林带
            result['BB_MIDDLE'] = result['收盘'].rolling(window=20).mean()
            std = result['收盘'].rolling(window=20).std()
            result['BB_UPPER'] = result['BB_MIDDLE'] + 2 * std
            result['BB_LOWER'] = result['BB_MIDDLE'] - 2 * std
            
            # 计算ADX
            def calculate_adx(high, low, close, period=14):
                """计算ADX指标"""
                try:
                    tr1 = pd.DataFrame(high - low)
                    tr2 = pd.DataFrame(abs(high - close.shift(1)))
                    tr3 = pd.DataFrame(abs(low - close.shift(1)))
                    frames = [tr1, tr2, tr3]
                    tr = pd.concat(frames, axis=1, join='inner').max(axis=1)
                    atr = tr.rolling(period).mean()
                    
                    # 计算DM
                    up_moves = high - high.shift(1)
                    down_moves = low.shift(1) - low
                    
                    # 修复类型不兼容的警告
                    pdm = pd.Series(0.0, index=up_moves.index)  # 使用float类型
                    ndm = pd.Series(0.0, index=down_moves.index)  # 使用float类型
                    
                    # 使用loc进行赋值，避免类型警告
                    pdm.loc[up_moves > down_moves] = up_moves[up_moves > down_moves]
                    pdm.loc[up_moves < 0] = 0
                    ndm.loc[down_moves > up_moves] = down_moves[down_moves > up_moves]
                    ndm.loc[down_moves < 0] = 0
                    
                    # 计算DI
                    pdi = 100 * pdm.rolling(period).mean() / atr
                    ndi = 100 * ndm.rolling(period).mean() / atr
                    
                    # 计算ADX
                    dx = 100 * abs(pdi - ndi) / (pdi + ndi)
                    adx = dx.rolling(period).mean()
                    
                    return pd.DataFrame({
                        'PDI': pdi,
                        'MDI': ndi,
                        'ADX': adx
                    })
                except Exception as e:
                    print(f"计算ADX时出错: {e}")
                    return pd.DataFrame(columns=['PDI', 'MDI', 'ADX'])
            
            adx_data = calculate_adx(result['最高'], result['最低'], result['收盘'])
            result = pd.concat([result, adx_data], axis=1)
            
            # 计算STDBIAS
            ma6 = result['收盘'].rolling(window=6).mean()
            dev = (result['收盘'] - ma6) / ma6
            std_250 = dev.rolling(window=250).std()
            result['STDBIAS'] = dev / std_250
            
            # 计算BASICTREND
            result['BASICTREND'] = ((result['PDI'] > result['MDI']) & 
                                  (result['ADX'] > result['MDI']) & 
                                  (result['收盘'] > result['MA20']) & 
                                  (result['成交额'] > 200000000)).astype(int)
            
            # 确保保留市值数据（如果存在的话）
            market_value_cols = ['总市值', '流通市值']
            for col in market_value_cols:
                if col in data.columns and col not in result.columns:
                    result[col] = data[col]
            
            return result
            
        except Exception as e:
            print(f"处理股票 {stock_code} 数据时出错: {e}")
            return None
    
    def save_stock_data(self, stock_code, data):
        """保存处理后的股票数据
        
        Args:
            stock_code (str): 股票代码
            data (pd.DataFrame): 处理后的数据
        """
        try:
            if data is None or data.empty:
                return False
            
            # 确保数据包含市值列，如果不存在则创建（填充为NaN）
            market_value_cols = ['总市值', '流通市值']
            data_to_save = data.copy()
            for col in market_value_cols:
                if col not in data_to_save.columns:
                    data_to_save[col] = np.nan
                    print(f"[INFO] 股票 {stock_code}: 添加缺失的 {col} 列")
                
            output_file = os.path.join(self.processed_dir, f'{stock_code}_daily.pkl')
            data_to_save.to_pickle(output_file)
            return True
            
        except Exception as e:
            print(f"保存股票 {stock_code} 数据时出错: {e}")
            return False
    
    def save_weekly_data(self, stock_code, data):
        """保存周线数据
        
        Args:
            stock_code (str): 股票代码
            data (pd.DataFrame): 周线数据
        """
        try:
            if data is None or data.empty:
                return False
                
            output_file = os.path.join(self.weekly_dir, f'{stock_code}_weekly.pkl')
            data.to_pickle(output_file)
            return True
            
        except Exception as e:
            print(f"保存周线数据 {stock_code} 时出错: {e}")
            return False

    def save_monthly_data(self, stock_code, data):
        """保存月线数据"""
        try:
            if data is None or data.empty:
                return False
            
            output_file = os.path.join(self.monthly_dir, f'{stock_code}_monthly.pkl')
            data.to_pickle(output_file)
            return True
        except Exception as e:
            print(f"保存月线数据 {stock_code} 时出错: {e}")
            return False
    
    def load_weekly_data(self, stock_code):
        """加载周线数据
        
        Args:
            stock_code (str): 股票代码
            
        Returns:
            pd.DataFrame or None: 周线数据
        """
        try:
            weekly_file = os.path.join(self.weekly_dir, f'{stock_code}_weekly.pkl')
            if os.path.exists(weekly_file):
                return pd.read_pickle(weekly_file)
            return None
        except Exception as e:
            print(f"加载周线数据{stock_code}失败: {e}")
            return None

    def load_monthly_data(self, stock_code):
        """加载月线数据"""
        try:
            monthly_file = os.path.join(self.monthly_dir, f'{stock_code}_monthly.pkl')
            if os.path.exists(monthly_file):
                return pd.read_pickle(monthly_file)
            return None
        except Exception as e:
            print(f"加载月线数据{stock_code}失败: {e}")
            return None
    
    def update_weekly_incremental(self, stock_code, daily_data):
        """增量更新周线数据
        
        Args:
            stock_code (str): 股票代码
            daily_data (pd.DataFrame): 日线数据
            
        Returns:
            pd.DataFrame: 更新后的周线数据
        """
        try:
            # 1. 加载已有周线数据
            existing_weekly = self.load_weekly_data(stock_code)
            
            # 2. 确定需要转换的日线数据范围
            if existing_weekly is not None and not existing_weekly.empty:
                # 获取最后一个周线的日期
                last_weekly_date = existing_weekly.index[-1]
                # 只转换这个日期之后的日线数据
                # 为了确保完整性，从最后一周的开始重新计算
                # 往前推7天以确保包含完整的最后一周
                start_date = last_weekly_date - pd.Timedelta(days=7)
                new_daily = daily_data[daily_data.index >= start_date]
            else:
                new_daily = daily_data
            
            # 3. 转换为周线数据
            if new_daily.empty:
                print(f"股票{stock_code}: 没有新的日线数据需要转换")
                return existing_weekly
                
            new_weekly = self.convert_to_weekly(new_daily)
            if new_weekly is None or new_weekly.empty:
                print(f"股票{stock_code}: 周线转换失败")
                return existing_weekly
            
            # 4. 合并数据并处理重复周记录
            if existing_weekly is not None and not existing_weekly.empty:
                # 合并数据
                combined_weekly = pd.concat([existing_weekly, new_weekly])
                combined_weekly = combined_weekly.sort_index()
                
                # 按年份和周数进行去重，只保留每周最新的记录
                weekly_data = self._remove_duplicate_weeks(combined_weekly)
            else:
                weekly_data = new_weekly
            
            print(f"股票{stock_code}: 周线数据更新完成，共{len(weekly_data)}周")
            return weekly_data
            
        except Exception as e:
            print(f"增量更新股票{stock_code}周线数据失败: {e}")
            import traceback
            print(traceback.format_exc())
            return existing_weekly
    
    def _remove_duplicate_weeks(self, weekly_data):
        """移除重复的周线记录，每周只保留最新的记录
        
        Args:
            weekly_data (pd.DataFrame): 周线数据
            
        Returns:
            pd.DataFrame: 去重后的周线数据
        """
        try:
            if weekly_data.empty:
                return weekly_data
            
            # 第一步：按索引（日期）去重，保留最后一条（最新的）
            original_len = len(weekly_data)
            weekly_data_dedup = weekly_data[~weekly_data.index.duplicated(keep='last')]
            index_dedup_count = original_len - len(weekly_data_dedup)
            
            if index_dedup_count > 0:
                print(f"[INFO] 按索引去重，移除了 {index_dedup_count} 条重复记录")
            
            # 第二步：按年份和周数进行去重
            week_records = {}
            
            for date in weekly_data_dedup.index:
                # 用 ISO 周历的年份+周数，避免跨年周（如 2025-12-31 属于 ISO 2026-W01）被错误拆成两周
                try:
                    iso = pd.Timestamp(date).isocalendar()
                    iso_year = int(getattr(iso, 'year', iso[0]))
                    iso_week = int(getattr(iso, 'week', iso[1]))
                except Exception:
                    iso_year = int(getattr(date, 'year', 0))
                    iso_week = int(getattr(date, 'isocalendar', lambda: (0, 0, 0))()[1])
                key = (iso_year, iso_week)
                
                # 如果这个周还没有记录，或者当前日期更新，则更新记录
                if key not in week_records or date > week_records[key]['date']:
                    week_records[key] = {
                        'date': date,
                        'data': weekly_data_dedup.loc[date].copy()
                    }
            
            # 重建DataFrame
            if week_records:
                sorted_records = sorted(week_records.values(), key=lambda x: x['date'])
                
                # 确保没有重复的日期索引
                dates = []
                data_list = []
                date_set = set()
                
                for record in sorted_records:
                    date = record['date']
                    # 如果日期已经存在，跳过（理论上不应该发生，但增加安全检查）
                    if date not in date_set:
                        dates.append(date)
                        data_list.append(record['data'])
                        date_set.add(date)
                
                # 重建DataFrame，确保索引唯一
                if dates:
                    result = pd.DataFrame(data_list, index=dates)
                    result = result.sort_index()  # 按日期排序
                    
                    week_dedup_count = len(weekly_data_dedup) - len(result)
                    if week_dedup_count > 0:
                        print(f"[INFO] 按周去重，移除了 {week_dedup_count} 条重复记录")
                    
                    total_removed = original_len - len(result)
                    if total_removed > 0:
                        print(f"[INFO] 总共移除了 {total_removed} 条重复的周线记录")
                    
                    return result
                else:
                    return weekly_data_dedup
            else:
                return weekly_data_dedup
                
        except Exception as e:
            print(f"[WARNING] 去重周线数据失败: {e}")
            import traceback
            print(f"[DEBUG] 错误详情: {traceback.format_exc()}")
            # 如果去重失败，至少返回按索引去重的数据
            try:
                return weekly_data[~weekly_data.index.duplicated(keep='last')]
            except:
                return weekly_data
    
    def clean_duplicate_weekly_data(self, stock_code):
        """清理指定股票的重复周线数据
        
        Args:
            stock_code (str): 股票代码
            
        Returns:
            bool: 清理是否成功
        """
        try:
            # 加载现有的周线数据
            weekly_data = self.load_weekly_data(stock_code)
            if weekly_data is None or weekly_data.empty:
                print(f"股票{stock_code}: 没有周线数据需要清理")
                return True
            
            original_count = len(weekly_data)
            
            # 去重处理
            cleaned_data = self._remove_duplicate_weeks(weekly_data)
            
            # 如果数据有变化，保存清理后的数据
            if len(cleaned_data) != original_count:
                success = self.save_weekly_data(stock_code, cleaned_data)
                if success:
                    removed_count = original_count - len(cleaned_data)
                    print(f"股票{stock_code}: 成功清理 {removed_count} 条重复记录，剩余 {len(cleaned_data)} 条")
                    return True
                else:
                    print(f"股票{stock_code}: 保存清理后数据失败")
                    return False
            else:
                print(f"股票{stock_code}: 没有发现重复记录")
                return True
                
        except Exception as e:
            print(f"清理股票{stock_code}重复周线数据失败: {e}")
            return False
    
    def clean_all_duplicate_weekly_data(self, max_workers=4):
        """批量清理所有股票的重复周线数据
        
        Args:
            max_workers (int): 并行处理线程数
            
        Returns:
            tuple: (成功数量, 失败数量, 清理详情)
        """
        try:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            from tqdm import tqdm
            
            print("[INFO] 开始批量清理重复周线数据...")
            
            # 获取所有周线数据文件
            weekly_files = [f for f in os.listdir(self.weekly_dir) if f.endswith('_weekly.pkl')]
            
            if not weekly_files:
                print("[WARNING] 没有找到周线数据文件")
                return 0, 0, []
            
            stock_codes = [f.replace('_weekly.pkl', '') for f in weekly_files]
            
            success_count = 0
            error_count = 0
            clean_details = []
            
            # 使用多线程处理
            if max_workers > 1:
                print(f"[INFO] 使用 {max_workers} 个线程并行处理")
                
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    # 提交所有任务
                    future_to_stock = {executor.submit(self.clean_duplicate_weekly_data, stock_code): stock_code 
                                     for stock_code in stock_codes}
                    
                    # 使用tqdm显示进度
                    with tqdm(total=len(stock_codes), desc="清理重复数据") as pbar:
                        for future in as_completed(future_to_stock):
                            stock_code = future_to_stock[future]
                            success = future.result()
                            
                            if success:
                                success_count += 1
                            else:
                                error_count += 1
                                clean_details.append(f"{stock_code}: 清理失败")
                            
                            pbar.update(1)
            else:
                # 单线程处理
                print("[INFO] 使用单线程处理")
                
                with tqdm(stock_codes, desc="清理重复数据") as pbar:
                    for stock_code in pbar:
                        success = self.clean_duplicate_weekly_data(stock_code)
                        
                        if success:
                            success_count += 1
                        else:
                            error_count += 1
                            clean_details.append(f"{stock_code}: 清理失败")
            
            print(f"\n[INFO] 批量清理完成")
            print(f"[INFO] 成功清理: {success_count} 只股票")
            print(f"[INFO] 清理失败: {error_count} 只股票")
            
            return success_count, error_count, clean_details
            
        except Exception as e:
            print(f"批量清理重复周线数据失败: {e}")
            import traceback
            print(traceback.format_exc())
            return 0, 0, [f"批量处理失败: {str(e)}"] 
