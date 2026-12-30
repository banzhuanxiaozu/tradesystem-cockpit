import pandas as pd
import os
from datetime import datetime, timedelta
from tqdm import tqdm

class DateBasedProcessor:
    def __init__(self, data_path):
        self.data_path = data_path
        self.daily_data_dir = os.path.join(data_path, 'daily_data')
        self.processed_dir = os.path.join(data_path, 'processed')
        
        # 创建按日期存储的数据目录
        if not os.path.exists(self.daily_data_dir):
            os.makedirs(self.daily_data_dir)
    
    def reorganize_stock_data(self):
        """将按股票存储的数据重组为按日期存储"""
        try:
            print("开始重组数据...")
            
            # 获取所有股票文件
            stock_files = [f for f in os.listdir(self.processed_dir) if f.endswith('_daily.pkl')]
            
            # 用于存储所有日期的数据
            date_data = {}
            
            # 处理每个股票文件
            for file in tqdm(stock_files, desc="处理股票数据"):
                stock_code = file.replace('_daily.pkl', '')
                stock_data = pd.read_pickle(os.path.join(self.processed_dir, file))
                
                if stock_data is None or stock_data.empty:
                    continue
                
                # 为每个交易日添加数据
                for date, row in stock_data.iterrows():
                    date_str = pd.to_datetime(date).strftime('%Y%m%d')
                    
                    if date_str not in date_data:
                        date_data[date_str] = {}
                    
                    # 存储该股票在该日期的数据
                    date_data[date_str][stock_code] = row.to_dict()
            
            # 保存按日期组织的数据
            print("\n保存按日期组织的数据...")
            for date_str, stocks in tqdm(date_data.items(), desc="保存日期数据"):
                output_file = os.path.join(self.daily_data_dir, f'{date_str}.pkl')
                pd.to_pickle(stocks, output_file)
            
            print(f"\n数据重组完成！数据已保存至: {self.daily_data_dir}")
            print(f"共处理了 {len(date_data)} 个交易日的数据")
            
        except Exception as e:
            print(f"重组数据时出错: {e}")
            import traceback
            print(traceback.format_exc())
    
    def update_daily_data(self, latest_stock_data):
        """更新每日数据
        
        Args:
            latest_stock_data (dict): 股票代码到最新数据的映射
        """
        try:
            today = datetime.now().strftime('%Y%m%d')
            
            # 检查今日数据是否已存在
            output_file = os.path.join(self.daily_data_dir, f'{today}.pkl')
            if os.path.exists(output_file):
                print(f"今日（{today}）数据已存在")
                return
            
            # 保存今日数据
            pd.to_pickle(latest_stock_data, output_file)
            print(f"已更新{today}的数据，包含{len(latest_stock_data)}只股票")
            
        except Exception as e:
            print(f"更新每日数据时出错: {e}")
            import traceback
            print(traceback.format_exc())
    
    def get_date_data(self, date_str):
        """获取指定日期的市场数据
        
        Args:
            date_str (str): 日期字符串，格式为'YYYYMMDD'
        """
        try:
            file_path = os.path.join(self.daily_data_dir, f'{date_str}.pkl')
            if os.path.exists(file_path):
                return pd.read_pickle(file_path)
            return None
        except Exception as e:
            print(f"获取{date_str}数据时出错: {e}")
            return None
    
    def get_latest_dates(self, n_days=5):
        """获取最近n个交易日的日期列表"""
        try:
            all_dates = [f.replace('.pkl', '') for f in os.listdir(self.daily_data_dir) if f.endswith('.pkl')]
            all_dates.sort(reverse=True)
            return all_dates[:n_days]
        except Exception as e:
            print(f"获取最近交易日列表时出错: {e}")
            return [] 