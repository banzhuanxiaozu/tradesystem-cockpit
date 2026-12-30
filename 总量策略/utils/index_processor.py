import akshare as ak
import pandas as pd
import numpy as np
import os
from datetime import datetime

class IndexProcessor:
    def __init__(self, data_path):
        self.data_path = data_path
        self.index_dir = os.path.join(data_path, 'indices')
        os.makedirs(self.index_dir, exist_ok=True)
    
    @staticmethod
    def calculate_indicators(df):
        """计算技术指标"""
        result = df.copy()
        
        # 计算MA
        for period in [5, 20, 60]:
            result[f'MA{period}'] = result['收盘'].rolling(window=period).mean()
        
        # 计算ADX
        def calculate_adx(data, n=14, m=1):
            temp = data.copy()
            
            # 计算TR
            temp['h_l'] = temp['最高'] - temp['最低']
            temp['h_c'] = abs(temp['最高'] - temp['收盘'].shift(1))
            temp['l_c'] = abs(temp['最低'] - temp['收盘'].shift(1))
            temp['TR'] = temp[['h_l', 'h_c', 'l_c']].max(axis=1)
            temp['TR14'] = temp['TR'].rolling(window=n).mean()
            
            # 计算+DM和-DM
            temp['HD'] = temp['最高'] - temp['最高'].shift(1)
            temp['LD'] = temp['最低'].shift(1) - temp['最低']
            
            temp['PDM'] = np.where((temp['HD'] > 0) & (temp['HD'] > temp['LD']), temp['HD'], 0)
            temp['MDM'] = np.where((temp['LD'] > 0) & (temp['LD'] > temp['HD']), temp['LD'], 0)
            
            temp['PDM14'] = temp['PDM'].rolling(window=n).mean()
            temp['MDM14'] = temp['MDM'].rolling(window=n).mean()
            
            # 计算PDI和MDI
            temp['PDI'] = 100 * temp['PDM14'] / temp['TR14']
            temp['MDI'] = 100 * temp['MDM14'] / temp['TR14']
            
            # 计算ADX
            temp['DX'] = 100 * abs(temp['PDI'] - temp['MDI']) / (temp['PDI'] + temp['MDI'])
            temp['ADX'] = temp['DX'].rolling(window=n).mean()
            
            return temp[['ADX', 'PDI', 'MDI']]
        
        # 计算并合并ADX指标
        adx_indicators = calculate_adx(result)
        result = pd.concat([result, adx_indicators], axis=1)
        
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
        
        return result
        
    def fetch_zz1000_data(self):
        """获取中证1000指数数据"""
        try:
            print("正在获取中证1000指数数据...")
            df = ak.stock_zh_index_daily_tx(symbol="sh000852")
            
            # 检查数据是否为空
            if df is None or df.empty:
                print("从akshare获取的数据为空")
                return None
            
            print(f"原始数据形状: {df.shape}")
            print("原始数据列名:", df.columns.tolist())
            print("原始数据前5行:")
            print(df.head())
            
            # 先设置日期索引，再统一列名
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
            df.columns = ['开盘', '收盘', '最高', '最低', '成交额']  # 注意这里调整了列的顺序
            
            # 添加成交量列（如果需要的话）
            df['成交量'] = 0  # 或者根据实际情况计算
            
            # 检查日期过滤前的数据
            print(f"\n过滤前数据范围: {df.index.min()} 至 {df.index.max()}")
            
            # 只保留2020年至今的数据
            df = df[df.index >= '2020-01-01']
            
            # 检查日期过滤后的数据
            print(f"过滤后数据范围: {df.index.min()} 至 {df.index.max()}")
            
            if df.empty:
                print("过滤后数据为空")
                return None
            
            # 计算技术指标
            result = self.calculate_indicators(df)
            
            # 检查计算结果
            if result is None or result.empty:
                print("计算技术指标后数据为空")
                return None
            
            # 保存数据
            save_path = os.path.join(self.index_dir, 'zz1000_indicators.pkl')
            result.to_pickle(save_path)
            print(f"已保存中证1000指数数据和技术指标到: {save_path}")
            
            # 显示数据基本信息
            print("\n数据概览:")
            print(f"数据时间范围: {result.index.min()} 至 {result.index.max()}")
            print(f"数据条数: {len(result)}")
            print("\n技术指标列表:")
            print(result.columns.tolist())
            
            return result
            
        except Exception as e:
            print(f"获取中证1000指数数据失败: {e}")
            import traceback
            print(traceback.format_exc())
            return None
    
    def get_zz1000_data(self):
        """获取已保存的中证1000指数数据"""
        try:
            file_path = os.path.join(self.index_dir, 'zz1000_indicators.pkl')
            if os.path.exists(file_path):
                return pd.read_pickle(file_path)
            return None
        except Exception as e:
            print(f"读取中证1000指数数据失败: {e}")
            return None

if __name__ == "__main__":
    # 获取当前文件所在目录的父目录
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data")
    
    processor = IndexProcessor(data_path)
    data = processor.fetch_zz1000_data()
    
    if data is not None:
        print("\n最近的数据和技术指标:")
        print(data.tail().round(2)) 