import pandas as pd
import numpy as np
from datetime import datetime
import os

class IndexDataProcessor:
    def __init__(self, data_path, output_path=None):
        self.data_path = data_path
        # If output_path is not specified, use data_path
        self.output_path = output_path if output_path else data_path
        
        self.weekly_dir = os.path.join(self.output_path, 'weekly')
        self.monthly_dir = os.path.join(self.output_path, 'monthly')
        
        # Create weekly data directory
        if not os.path.exists(self.weekly_dir):
            os.makedirs(self.weekly_dir)
        
        # Create monthly data directory
        if not os.path.exists(self.monthly_dir):
            os.makedirs(self.monthly_dir)
    
    def load_index_data(self, index_code, index_name):
        """Load single index data"""
        try:
            # Try different file naming patterns
            possible_files = [
                f"{index_code}-{index_name}.csv",
                f"{index_code}.csv",
                f"{index_code}_{index_name}.csv"
            ]
            
            for file_name in possible_files:
                file_path = os.path.join(self.data_path, file_name)
                if os.path.exists(file_path):
                    df = pd.read_csv(file_path)
                    if 'date' in df.columns:
                        df['date'] = pd.to_datetime(df['date'])
                        df.set_index('date', inplace=True)
                    return df
            
            # If specific file not found, search by code prefix
            for file in os.listdir(self.data_path):
                if file.startswith(str(index_code)) and file.endswith('.csv') and not file.endswith('_indicators.csv'):
                    file_path = os.path.join(self.data_path, file)
                    df = pd.read_csv(file_path)
                    if 'date' in df.columns:
                        df['date'] = pd.to_datetime(df['date'])
                        df.set_index('date', inplace=True)
                    return df
                    
            return None
        except Exception as e:
            print(f"Failed to load index {index_code} data: {e}")
            return None
    
    def convert_to_weekly(self, daily_data):
        """Convert daily data to weekly data (optimized version with smart date labeling)"""
        if daily_data is None or daily_data.empty:
            return None
            
        try:
            # Ensure datetime index
            daily_data = daily_data.copy()
            if not isinstance(daily_data.index, pd.DatetimeIndex):
                daily_data.index = pd.to_datetime(daily_data.index)
            
            # Use resample method, W-FRI means week ending on Friday
            # Map Chinese columns to English if necessary, but here we assume English input
            # Input columns: open, high, low, close, volume, amount
            
            agg_dict = {
                'open': 'first',
                'high': 'max',
                'low': 'min',
                'close': 'last',
                'volume': 'sum',
                'amount': 'sum'
            }
            
            # Only aggregate columns that exist
            agg_dict = {k: v for k, v in agg_dict.items() if k in daily_data.columns}
            
            weekly_data = daily_data.resample('W-FRI').agg(agg_dict)
            
            # Drop weeks with no trading data
            weekly_data = weekly_data.dropna()
            
            if not weekly_data.empty:
                # Smartly handle the date label of the last record
                weekly_data = self._adjust_current_week_date(weekly_data, daily_data)
            
            # Calculate weekly indicators
            if 'close' in weekly_data.columns:
                weekly_data['pct_change'] = weekly_data['close'].pct_change() * 100
                if 'high' in weekly_data.columns and 'low' in weekly_data.columns:
                    weekly_data['amplitude'] = (weekly_data['high'] - weekly_data['low']) / weekly_data['close'].shift(1) * 100
            
            return weekly_data
            
        except Exception as e:
            print(f"Failed to convert to weekly data: {e}")
            return None
    
    def _adjust_current_week_date(self, weekly_data, daily_data):
        """Unify weekly data date labels to ensure consistency"""
        try:
            if weekly_data.empty:
                return weekly_data
            
            # Get today's date
            today = pd.Timestamp.now().normalize()
            current_weekday = today.weekday()  # 0=Mon, 4=Fri
            
            # Get last weekly date and last daily date
            last_weekly_date = weekly_data.index[-1]
            last_daily_date = daily_data.index[-1]
            
            # Calculate current week's Monday and Friday
            days_since_monday = current_weekday
            current_week_monday = today - pd.Timedelta(days=days_since_monday)
            current_week_friday = current_week_monday + pd.Timedelta(days=4)
            
            # Check if last weekly record is in current week
            is_current_week = (last_weekly_date >= current_week_monday and 
                             last_weekly_date <= current_week_friday)
            
            # Check if daily data contains current week data
            has_current_week_data = (last_daily_date >= current_week_monday and 
                                   last_daily_date <= today)
            
            if is_current_week and has_current_week_data:
                # Use current week's Friday as label
                target_date = current_week_friday
                
                # If Friday hasn't arrived, check if we have data up to Friday
                if today < current_week_friday:
                    # If not Friday yet, use the latest trading day as label
                    target_date = min(last_daily_date, current_week_friday)
                
                # Create new index
                new_index = weekly_data.index[:-1].tolist() + [target_date]
                weekly_data.index = new_index
                # print(f"[INFO] Current week data label unified to: {target_date.strftime('%Y-%m-%d')}")
            
            return weekly_data
            
        except Exception as e:
            print(f"[WARNING] Failed to adjust current week date label: {e}")
            return weekly_data

    def convert_to_monthly(self, daily_data):
        """Convert daily data to monthly data (labeled by the last trading day of the month)"""
        if daily_data is None or daily_data.empty:
            return None
            
        try:
            monthly_records = []
            month_end_dates = []
            
            daily_data = daily_data.copy()
            if not isinstance(daily_data.index, pd.DatetimeIndex):
                daily_data.index = pd.to_datetime(daily_data.index)
            daily_data = daily_data.sort_index()
            
            # Group by month (month-end). 优先使用新频率 'ME'，兼容旧版 pandas 用 'M'。
            try:
                month_groups = daily_data.groupby(pd.Grouper(freq='ME'))
            except ValueError:
                month_groups = daily_data.groupby(pd.Grouper(freq='M'))

            for _, month_df in month_groups:
                if month_df.empty:
                    continue
                last_trade_date = month_df.index.max()
                
                record = {}
                if 'open' in month_df.columns: record['open'] = month_df['open'].iloc[0]
                if 'high' in month_df.columns: record['high'] = month_df['high'].max()
                if 'low' in month_df.columns: record['low'] = month_df['low'].min()
                if 'close' in month_df.columns: record['close'] = month_df['close'].iloc[-1]
                if 'volume' in month_df.columns: record['volume'] = month_df['volume'].sum()
                if 'amount' in month_df.columns: record['amount'] = month_df['amount'].sum()
                
                monthly_records.append(record)
                month_end_dates.append(last_trade_date)
            
            if not monthly_records:
                return None
            
            monthly_data = pd.DataFrame(monthly_records, index=month_end_dates)
            monthly_data = monthly_data.sort_index()
            monthly_data.index.name = 'date'
            
            # Calculate monthly indicators
            if 'close' in monthly_data.columns:
                monthly_data['pct_change'] = monthly_data['close'].pct_change() * 100
                if 'high' in monthly_data.columns and 'low' in monthly_data.columns:
                    monthly_data['amplitude'] = (monthly_data['high'] - monthly_data['low']) / monthly_data['close'].shift(1) * 100
            
            return monthly_data
            
        except Exception as e:
            print(f"Failed to convert to monthly data: {e}")
            return None

    def _remove_duplicate_months(self, monthly_data):
        """Remove duplicate monthly records, keeping only the latest for each month"""
        try:
            if monthly_data.empty:
                return monthly_data
            
            # First deduplicate by index to avoid "Reindexing only valid with uniquely valued Index objects"
            monthly_data = monthly_data[~monthly_data.index.duplicated(keep='last')]
            
            month_records = {}
            for date in monthly_data.index:
                key = (date.year, date.month)
                if key not in month_records or date > month_records[key]['date']:
                    month_records[key] = {
                        'date': date,
                        'data': monthly_data.loc[date].copy()
                    }
            
            if not month_records:
                return monthly_data
            
            sorted_records = sorted(month_records.values(), key=lambda x: x['date'])
            dates = []
            data_list = []
            for record in sorted_records:
                dates.append(record['date'])
                data_list.append(record['data'])
            
            result = pd.DataFrame(data_list, index=dates).sort_index()
            return result
        except Exception as e:
            print(f"[WARNING] Failed to deduplicate monthly data: {e}")
            return monthly_data
            
    def _remove_duplicate_weeks(self, weekly_data):
        """Remove duplicate weekly records, keeping only the latest for each week"""
        try:
            if weekly_data.empty:
                return weekly_data
            
            # Step 1: Deduplicate by index (date), keeping last
            weekly_data_dedup = weekly_data[~weekly_data.index.duplicated(keep='last')]
            
            # Step 2: Deduplicate by year-week
            week_records = {}
            
            for date in weekly_data_dedup.index:
                year = date.year
                week = date.isocalendar()[1]
                key = (year, week)
                
                if key not in week_records or date > week_records[key]['date']:
                    week_records[key] = {
                        'date': date,
                        'data': weekly_data_dedup.loc[date].copy()
                    }
            
            if week_records:
                sorted_records = sorted(week_records.values(), key=lambda x: x['date'])
                dates = []
                data_list = []
                
                for record in sorted_records:
                    dates.append(record['date'])
                    data_list.append(record['data'])
                
                if dates:
                    result = pd.DataFrame(data_list, index=dates)
                    result = result.sort_index()
                    return result
            
            return weekly_data_dedup
                
        except Exception as e:
            print(f"[WARNING] Failed to deduplicate weekly data: {e}")
            return weekly_data

    def load_weekly_data(self, index_code):
        """Load weekly data"""
        try:
            # Try CSV first then PKL
            csv_file = os.path.join(self.weekly_dir, f'{index_code}_weekly.csv')
            if os.path.exists(csv_file):
                df = pd.read_csv(csv_file)
                if 'date' in df.columns:
                    df['date'] = pd.to_datetime(df['date'])
                    df.set_index('date', inplace=True)

                # 数据完整性保护：历史曾出现过将行号写入 date 导致 1970-01-01 的伪日期，
                # 进而让“最近几周周成交量”变成只统计周末最后一天的错误结果。
                # 若检测到异常早期日期，视为文件损坏，返回 None 触发上层全量重建。
                if isinstance(df.index, pd.DatetimeIndex) and not df.empty:
                    try:
                        if (df.index < pd.Timestamp("1985-01-01")).any():
                            print(
                                f"[WARNING] Weekly data for {index_code} contains abnormal early dates (<1985). "
                                f"Treating as corrupted; will rebuild from daily."
                            )
                            return None
                    except Exception:
                        # 若比较失败（混合索引等），同样视为异常
                        print(
                            f"[WARNING] Weekly data for {index_code} has invalid date index; "
                            f"treating as corrupted; will rebuild from daily."
                        )
                        return None
                
                # Ensure index is DatetimeIndex
                if not isinstance(df.index, pd.DatetimeIndex):
                    # Try to parse index if it looks like a date
                    try:
                        df.index = pd.to_datetime(df.index)
                    except:
                        print(f"[WARNING] Weekly data for {index_code} has invalid index, ignoring.")
                        return None
                        
                return df
                
            pkl_file = os.path.join(self.weekly_dir, f'{index_code}_weekly.pkl')
            if os.path.exists(pkl_file):
                return pd.read_pickle(pkl_file)
                
            return None
        except Exception as e:
            # print(f"Failed to load weekly data for {index_code}: {e}")
            return None

    def load_monthly_data(self, index_code):
        """Load monthly data"""
        try:
            # Try CSV first then PKL
            csv_file = os.path.join(self.monthly_dir, f'{index_code}_monthly.csv')
            if os.path.exists(csv_file):
                df = pd.read_csv(csv_file)
                if 'date' in df.columns:
                    df['date'] = pd.to_datetime(df['date'])
                    df.set_index('date', inplace=True)
                
                # Ensure index is DatetimeIndex
                if not isinstance(df.index, pd.DatetimeIndex):
                    # Try to parse index if it looks like a date
                    try:
                        df.index = pd.to_datetime(df.index)
                    except:
                        print(f"[WARNING] Monthly data for {index_code} has invalid index, ignoring.")
                        return None
                        
                return df
                
            pkl_file = os.path.join(self.monthly_dir, f'{index_code}_monthly.pkl')
            if os.path.exists(pkl_file):
                return pd.read_pickle(pkl_file)
                
            return None
        except Exception as e:
            # print(f"Failed to load monthly data for {index_code}: {e}")
            return None

    def save_weekly_data(self, index_code, data):
        """Save weekly data"""
        try:
            if data is None or data.empty:
                return False
                
            # Save as CSV for better compatibility
            output_file = os.path.join(self.weekly_dir, f'{index_code}_weekly.csv')
            
            # Prepare data for saving
            data_to_save = data.copy()
            
            # Ensure index name is date
            if data_to_save.index.name != 'date':
                data_to_save.index.name = 'date'
                
            # Drop potential conflict columns if they exist
            cols_to_drop = [col for col in ['level_0', 'index'] if col in data_to_save.columns]
            if cols_to_drop:
                data_to_save = data_to_save.drop(columns=cols_to_drop)
            
            # Reset index to save date column
            data_to_save.reset_index().to_csv(output_file, index=False, encoding='utf-8-sig')
            return True
        except Exception as e:
            print(f"Failed to save weekly data for {index_code}: {e}")
            return False

    def save_monthly_data(self, index_code, data):
        """Save monthly data"""
        try:
            if data is None or data.empty:
                return False
            
            # Save as CSV
            output_file = os.path.join(self.monthly_dir, f'{index_code}_monthly.csv')
            data_to_save = data.copy()
            
            # Ensure index name is date
            if data_to_save.index.name != 'date':
                data_to_save.index.name = 'date'
                
            # Drop potential conflict columns if they exist
            cols_to_drop = [col for col in ['level_0', 'index'] if col in data_to_save.columns]
            if cols_to_drop:
                data_to_save = data_to_save.drop(columns=cols_to_drop)
                
            data_to_save.reset_index().to_csv(output_file, index=False, encoding='utf-8-sig')
            return True
        except Exception as e:
            print(f"Failed to save monthly data for {index_code}: {e}")
            return False

    def update_weekly_incremental(self, index_code, daily_data):
        """Incrementally update weekly data"""
        try:
            existing_weekly = self.load_weekly_data(index_code)
            
            if existing_weekly is not None and not existing_weekly.empty:
                last_weekly_date = existing_weekly.index[-1]
                # Go back 7 days to ensure full coverage of the last week
                start_date = last_weekly_date - pd.Timedelta(days=7)
                new_daily = daily_data[daily_data.index >= start_date]
            else:
                new_daily = daily_data
            
            if new_daily.empty:
                return existing_weekly
                
            new_weekly = self.convert_to_weekly(new_daily)
            if new_weekly is None or new_weekly.empty:
                return existing_weekly
            
            if existing_weekly is not None and not existing_weekly.empty:
                combined_weekly = pd.concat([existing_weekly, new_weekly])
                combined_weekly = combined_weekly.sort_index()
                weekly_data = self._remove_duplicate_weeks(combined_weekly)
            else:
                weekly_data = new_weekly
            
            return weekly_data
            
        except Exception as e:
            print(f"Failed to incrementally update weekly data for {index_code}: {e}")
            return None

    def update_monthly_incremental(self, index_code, daily_data):
        """Incrementally update monthly data"""
        try:
            existing_monthly = self.load_monthly_data(index_code)
            
            if existing_monthly is not None and not existing_monthly.empty:
                last_monthly_date = existing_monthly.index[-1]
                # Go back 40 days to ensure full coverage of the last month
                start_date = last_monthly_date - pd.Timedelta(days=40)
                new_daily = daily_data[daily_data.index >= start_date]
            else:
                new_daily = daily_data
            
            if new_daily.empty:
                return existing_monthly
            
            new_monthly = self.convert_to_monthly(new_daily)
            if new_monthly is None or new_monthly.empty:
                return existing_monthly
            
            if existing_monthly is not None and not existing_monthly.empty:
                combined = pd.concat([existing_monthly, new_monthly]).sort_index()
                monthly_data = self._remove_duplicate_months(combined)
            else:
                monthly_data = new_monthly
            
            return monthly_data
            
        except Exception as e:
            print(f"Failed to incrementally update monthly data for {index_code}: {e}")
            return None
