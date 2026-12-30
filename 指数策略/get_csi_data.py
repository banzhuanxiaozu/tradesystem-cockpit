import akshare as ak
import pandas as pd
import os
from datetime import datetime
import time
import concurrent.futures
import tqdm

def get_indices_from_excel():
    """从本地Excel文件读取指数列表"""
    try:
        excel_path = os.path.join("指数策略", "CSI_DATA", "ETF代码.xlsx")
        if not os.path.exists(excel_path):
            print(f"错误：找不到文件 {excel_path}")
            return pd.DataFrame()
        
        # 读取Excel文件
        indices_df = pd.read_excel(excel_path)
        print(f"成功从Excel文件读取了 {len(indices_df)} 个指数")
        return indices_df
    except Exception as e:
        print(f"读取Excel文件时出错: {e}")
        return pd.DataFrame()

def get_csi_indices():
    """获取所有中证指数列表 - 此函数保留但不再使用"""
    try:
        # 获取中证指数列表
        indices = ak.index_stock_info()
        # 筛选中证指数（代码以'0'开头的为上证系列，以'3'开头的为深证系列，以'9'开头的为中证系列）
        csi_indices = indices[indices['index_code'].str.startswith('3') | indices['index_code'].str.startswith('9')]
        return csi_indices
    except Exception as e:
        print(f"获取中证指数列表时出错: {e}")
        return pd.DataFrame()

def get_index_data(index_code, start_date, end_date):
    """获取单个指数的历史数据，优先使用 index_zh_a_hist"""
    df = pd.DataFrame()
    try:
        # 对于申万指数 ('8' 开头)，使用专用接口
        if index_code.startswith('8'):
            print(f"尝试使用 index_sw_history_daily 获取申万指数 {index_code}")
            df = ak.index_sw_history_daily(index_code=index_code, start_date=start_date, end_date=end_date)
            # 申万接口直接返回所需列名，但仍需检查
            if not df.empty and '日期' in df.columns:
                 df = df.rename(columns={
                        '日期': 'date', '开盘': 'open', '最高': 'high',
                        '最低': 'low', '收盘': 'close', '成交量': 'volume',
                        '成交额': 'amount'
                    })
            elif not df.empty:
                 # 如果返回非空但没有'日期'列，打印警告并视作失败
                 print(f"警告: 申万指数 {index_code} 返回数据缺少 '日期' 列。")
                 df = pd.DataFrame() # 重置为空

        # 对于其他指数 (主要为 '0', '3', '9' 开头)，使用 index_zh_a_hist
        else:
            print(f"尝试使用 index_zh_a_hist 获取指数 {index_code}")
            df = ak.index_zh_a_hist(symbol=index_code, period="daily", start_date=start_date, end_date=end_date)
            # index_zh_a_hist 返回的列名通常是 '日期', '开盘'等，需要重命名
            if not df.empty and '日期' in df.columns:
                df = df.rename(columns={
                    '日期': 'date', '开盘': 'open', '最高': 'high',
                    '最低': 'low', '收盘': 'close', '成交量': 'volume',
                    '成交额': 'amount'
                })
            elif not df.empty:
                # 如果返回非空但没有'日期'列，打印警告并视作失败
                print(f"警告: 指数 {index_code} 使用 index_zh_a_hist 获取的数据缺少 '日期' 列。")
                df = pd.DataFrame() # 重置为空

        # 如果数据获取失败 (df为空)
        if df.empty:
            print(f"指数 {index_code} 没有获取到有效数据。")
            return pd.DataFrame()

        # 添加指数代码列
        df['指数代码'] = index_code
        
        # 打印成功获取后的列名（调试用）
        print(f"成功获取并处理指数 {index_code} 的数据，列名: {df.columns.tolist()}")

        # --- 日期筛选逻辑保持不变 --- 
        if start_date and end_date:
            try:
                # 确保date列是datetime类型
                if not pd.api.types.is_datetime64_any_dtype(df['date']):
                    df['date'] = pd.to_datetime(df['date'], errors='coerce')
                
                start_date_dt = pd.to_datetime(start_date, format='%Y%m%d')
                end_date_dt = pd.to_datetime(end_date, format='%Y%m%d')
                
                # 过滤无效的日期值
                df = df.dropna(subset=['date'])
                
                # 筛选日期范围
                df = df[(df['date'] >= start_date_dt) & (df['date'] <= end_date_dt)]
            except Exception as e:
                print(f"筛选指数 {index_code} 的日期范围时出错: {e}")
        
        return df

    except Exception as e:
        print(f"获取或处理指数 {index_code} 时发生意外错误: {e}")
        return pd.DataFrame()

def fetch_and_save_index(index_code, index_name, start_date, end_date, output_dir, i, total):
    """获取单个指数数据并保存"""
    try:
        # 获取单个指数的历史数据
        df = get_index_data(index_code, start_date, end_date)
        
        if not df.empty:
            # 单独保存每个指数的数据，使用代码-名称的文件命名格式
            output_file = os.path.join(output_dir, f"{index_code}-{index_name}.csv")
            df.to_csv(output_file, index=False, encoding='utf-8-sig')
            return df, index_code
        return None, index_code
    except Exception as e:
        print(f"处理指数 {index_code} 时出错: {e}")
        return None, index_code

def main():
    # 创建保存数据的目录
    output_dir = "指数策略/csi_data"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 设置日期范围
    start_date = "20000101"
    end_date = "20250414"
    
    # 从Excel文件读取指数列表
    indices_df = get_indices_from_excel()
    
    if indices_df.empty:
        print("未能从Excel文件获取指数列表，请检查文件是否存在且格式正确")
        return
    
    print(f"共找到 {len(indices_df)} 个需要获取的指数")
    
    # 获取Excel文件中指数代码和名称的列名
    code_column = '指数代码'
    name_column = indices_df.columns[1]  # 获取第二列作为指数名称列
    
    print(f"使用 '{name_column}' 作为指数名称列")
    
    # 提取所有指数代码和名称
    index_info = [(str(row[code_column]), str(row[name_column])) for _, row in indices_df.iterrows()]
    total = len(index_info)
    
    # 创建一个用于保存所有指数数据的列表
    all_data = []
    
    # 使用线程池并行获取数据
    max_workers = 10  # 可以根据你的网络和系统性能调整此值
    print(f"使用 {max_workers} 个线程并行获取数据...")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_index = {
            executor.submit(fetch_and_save_index, code, name, start_date, end_date, output_dir, i, total): code
            for i, (code, name) in enumerate(index_info)
        }
        
        # 使用tqdm创建进度条
        with tqdm.tqdm(total=total, desc="获取指数数据") as pbar:
            for future in concurrent.futures.as_completed(future_to_index):
                index_code = future_to_index[future]
                try:
                    result, index_code = future.result()
                    if result is not None:
                        all_data.append(result)
                        print(f"已保存指数 {index_code} 的数据")
                except Exception as e:
                    print(f"处理指数 {index_code} 时发生异常: {e}")
                finally:
                    pbar.update(1)
    
    # 合并所有数据并保存
    if all_data:
        combined_data = pd.concat(all_data, ignore_index=True)
        combined_file = os.path.join(output_dir, "all_custom_indices_data.csv")
        combined_data.to_csv(combined_file, index=False, encoding='utf-8-sig')
        print(f"已保存所有指数数据到 {combined_file}")
    else:
        print("没有获取到任何数据")

if __name__ == "__main__":
    main() 