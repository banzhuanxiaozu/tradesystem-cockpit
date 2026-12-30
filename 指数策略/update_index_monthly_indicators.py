import os
import sys
import pandas as pd
import numpy as np
from tqdm import tqdm
import concurrent.futures
import multiprocessing
import traceback

# Add parent directory to path to access utils
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

# Import TechnicalIndicators from the shared utils
from 总量策略.utils.technical_indicators import TechnicalIndicators

def calculate_future_max_gains(close_prices):
    """Calculate future maximum gains (60 periods)"""
    length = len(close_prices)
    future_max_gains = np.zeros(length)
    
    max_prices = np.zeros(length)
    shifted = np.zeros(length)
    
    for i in range(1, 61):
        np.copyto(shifted, close_prices)
        shifted = np.roll(shifted, -i)
        shifted[-i:] = -np.inf
        np.maximum(max_prices, shifted, out=max_prices)
    
    np.divide(max_prices - close_prices, close_prices, out=future_max_gains, where=close_prices>0)
    future_max_gains *= 100
    future_max_gains[-1] = 0
    
    return future_max_gains

def process_single_index(file_path):
    """Process indicators for a single index file"""
    try:
        index_code = os.path.basename(file_path).replace('_monthly.csv', '')
        
        # Read CSV
        df = pd.read_csv(file_path)

        # 兼容旧文件：可能只有 index/level_0 列，没有 date
        if 'date' not in df.columns:
            if 'index' in df.columns:
                df.rename(columns={'index': 'date'}, inplace=True)
            if 'level_0' in df.columns:
                df.drop(columns=['level_0'], inplace=True)

        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
        else:
            return index_code, False, "Missing date column after normalization"
            
        if df.empty:
            return index_code, False, "Empty data"
            
        # Map English columns to Chinese for TechnicalIndicators
        calc_df = df.copy()
        column_map = {
            'open': '开盘',
            'high': '最高',
            'low': '最低',
            'close': '收盘',
            'volume': '成交量',
            'amount': '成交额'
        }
        calc_df.rename(columns=column_map, inplace=True)
        
        # Calculate Future Max Gains
        if '收盘' in calc_df.columns:
            close_prices = calc_df['收盘'].values
            df['FUTURE_MAX_GAIN'] = calculate_future_max_gains(close_prices)
            
        # Calculate Amount Change
        if 'amount' in df.columns:
            df['AMOUNT_CHANGE'] = df['amount'].pct_change() * 100
            df['AMOUNT_CHANGE_MA5'] = df['AMOUNT_CHANGE'].rolling(window=5).mean()
            
        # Calculate Technical Indicators
        ti = TechnicalIndicators()
        try:
            result_df = ti.calculate_all(calc_df)

            # 覆盖写回所有指标列（跳过基础价量列），避免已有空列被跳过
            base_cols = set(list(column_map.keys()) + list(column_map.values()))
            for col in result_df.columns:
                if col in base_cols:
                    continue
                df[col] = result_df[col]

        except Exception as e:
            return index_code, False, f"Indicator calc error: {str(e)}"
            
        # Ensure required columns exist
        required_columns = ['ADX', 'DMP', 'DMN', 'TR']
        for col in required_columns:
            if col not in df.columns:
                df[col] = 0
                
        # Save back to CSV
        df.reset_index().to_csv(file_path, index=False, encoding='utf-8-sig')
        
        return index_code, True, "Success"
        
    except Exception as e:
        return index_code, False, f"Error: {str(e)}"

def main():
    print("="*50)
    print("Starting Index Monthly Indicators Update")
    print("="*50)
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    monthly_dir = os.path.join(script_dir, "monthly")
    
    if not os.path.exists(monthly_dir):
        print(f"Error: Monthly directory not found: {monthly_dir}")
        return
        
    files = [f for f in os.listdir(monthly_dir) if f.endswith('_monthly.csv')]
    print(f"Found {len(files)} monthly files")
    
    max_workers = max(multiprocessing.cpu_count(), 4)
    success_count = 0
    fail_count = 0
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_single_index, os.path.join(monthly_dir, f)): f 
            for f in files
        }
        
        with tqdm(total=len(files), desc="Calculating Indicators") as pbar:
            for future in concurrent.futures.as_completed(futures):
                file_name = futures[future]
                try:
                    code, success, msg = future.result()
                    if success:
                        success_count += 1
                    else:
                        fail_count += 1
                        # print(f"Failed {file_name}: {msg}")
                except Exception as e:
                    fail_count += 1
                    print(f"Exception processing {file_name}: {e}")
                
                pbar.update(1)
                
    print("\n" + "="*50)
    print(f"Monthly Indicators Update Complete")
    print(f"Total: {len(files)}, Success: {success_count}, Failed: {fail_count}")
    print("="*50)

if __name__ == "__main__":
    main()
