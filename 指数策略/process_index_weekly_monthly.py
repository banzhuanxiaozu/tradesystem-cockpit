import os
import sys
import pandas as pd
from datetime import datetime
from tqdm import tqdm
import concurrent.futures
import multiprocessing

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from index_data_processor import IndexDataProcessor

def process_single_index(index_code, index_name, data_dir, output_dir):
    """Process single index conversion"""
    try:
        processor = IndexDataProcessor(data_dir, output_dir)
        
        # Load daily data
        daily_data = processor.load_index_data(index_code, index_name)
        if daily_data is None or daily_data.empty:
            return index_code, False, "Daily data empty or not found"
            
        # Update weekly data
        weekly_data = processor.update_weekly_incremental(index_code, daily_data)
        weekly_success = processor.save_weekly_data(index_code, weekly_data)
        
        # Update monthly data
        monthly_data = processor.update_monthly_incremental(index_code, daily_data)
        monthly_success = processor.save_monthly_data(index_code, monthly_data)
        
        if weekly_success and monthly_success:
            return index_code, True, f"Success (Weekly: {len(weekly_data)}, Monthly: {len(monthly_data)})"
        else:
            return index_code, False, "Save failed"
            
    except Exception as e:
        return index_code, False, f"Error: {str(e)}"

def get_available_indices(data_dir):
    """Get list of available indices"""
    indices = []
    
    # Try to read mapping file
    mapping_file = os.path.join(data_dir, "index_names_mapping.csv")
    name_dict = {}
    
    if os.path.exists(mapping_file):
        try:
            mapping_df = pd.read_csv(mapping_file, encoding='gbk')
            name_dict = dict(zip(mapping_df['指数代码'].astype(str), mapping_df['指数名称']))
        except:
            pass
            
    # Scan directory
    for file in os.listdir(data_dir):
        if file.endswith('.csv') and not file.startswith('all_') and file != 'index_names_mapping.csv':
            if '-' in file:
                parts = file.split('-', 1)
                index_code = parts[0]
                index_name = parts[1].replace('.csv', '')
            else:
                parts = file.split('_')
                index_code = parts[0]
                if index_code in name_dict:
                    index_name = name_dict[index_code]
                elif len(parts) > 1:
                    index_name = '_'.join(parts[1:]).replace('.csv', '')
                else:
                    index_name = index_code
            
            indices.append((index_code, index_name))
            
    return sorted(list(set(indices)), key=lambda x: x[0])

def main():
    print("="*50)
    print(f"Starting Index Weekly/Monthly Data Update: {datetime.now()}")
    print("="*50)
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "csi_data")
    output_dir = script_dir  # Output to current directory (will create weekly/monthly subdirs)
    
    if not os.path.exists(data_dir):
        print(f"Error: Data directory not found: {data_dir}")
        return
        
    indices = get_available_indices(data_dir)
    print(f"Found {len(indices)} indices to process")
    
    max_workers = max(multiprocessing.cpu_count(), 4)
    success_count = 0
    fail_count = 0
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(process_single_index, code, name, data_dir, output_dir): (code, name)
            for code, name in indices
        }
        
        with tqdm(total=len(indices), desc="Processing") as pbar:
            for future in concurrent.futures.as_completed(future_to_index):
                code, name = future_to_index[future]
                try:
                    idx_code, success, msg = future.result()
                    if success:
                        success_count += 1
                    else:
                        fail_count += 1
                        # print(f"Failed {code}: {msg}")
                except Exception as e:
                    fail_count += 1
                    print(f"Exception processing {code}: {e}")
                
                pbar.update(1)
                pbar.set_description(f"Success: {success_count}, Fail: {fail_count}")
                
    print("\n" + "="*50)
    print(f"Update Complete: {datetime.now()}")
    print(f"Total: {len(indices)}, Success: {success_count}, Failed: {fail_count}")
    print("="*50)

if __name__ == "__main__":
    main()
