import pandas as pd
import numpy as np
import os
import shutil
from datetime import datetime, timedelta
import sys

# Add parent directory to path to import the module
sys.path.append('/Users/alan/Downloads/交易系统V0.82-20251113')
from 指数策略.index_data_processor import IndexDataProcessor

def test_fixes():
    print("Starting verification...")
    
    # Setup temporary directory
    test_dir = 'test_data_processor'
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
    os.makedirs(test_dir)
    
    processor = IndexDataProcessor(test_dir)
    
    # 1. Test 'int - Timedelta' fix
    print("\nTest 1: Verifying 'int - Timedelta' fix...")
    # Create a dummy weekly file with NO date column (simulating bad data)
    bad_weekly_file = os.path.join(processor.weekly_dir, 'TEST001_weekly.csv')
    df_bad = pd.DataFrame({'close': [100, 101, 102]})
    df_bad.to_csv(bad_weekly_file, index=False) # No index, so read_csv will give RangeIndex
    
    # Create some daily data to trigger update
    dates = pd.date_range(end=datetime.now(), periods=10)
    daily_df = pd.DataFrame({
        'open': [100]*10, 'high': [105]*10, 'low': [95]*10, 'close': [102]*10,
        'volume': [1000]*10, 'amount': [10000]*10
    }, index=dates)
    
    try:
        # This should now handle the bad file gracefully (ignore it or return None) instead of crashing
        result = processor.update_weekly_incremental('TEST001', daily_df)
        print("Success: update_weekly_incremental ran without crash.")
    except Exception as e:
        print(f"Failed: update_weekly_incremental crashed with: {e}")

    # 2. Test FutureWarning fix
    print("\nTest 2: Verifying FutureWarning fix (M -> ME)...")
    # We can't easily catch the warning programmatically without warnings filter, 
    # but we can check if convert_to_monthly runs successfully.
    try:
        monthly_result = processor.convert_to_monthly(daily_df)
        print("Success: convert_to_monthly ran successfully.")
    except Exception as e:
        print(f"Failed: convert_to_monthly crashed with: {e}")

    # 3. Test Reindexing warning fix
    print("\nTest 3: Verifying Reindexing warning fix...")
    # Create monthly data with DUPLICATE indices
    dates_dup = [datetime(2023, 1, 31), datetime(2023, 1, 31), datetime(2023, 2, 28)]
    monthly_dup = pd.DataFrame({
        'close': [100, 101, 102]
    }, index=dates_dup)
    monthly_dup.index.name = 'date'
    
    try:
        # This calls _remove_duplicate_months internally
        deduped = processor._remove_duplicate_months(monthly_dup)
        print(f"Success: _remove_duplicate_months ran. Input len: {len(monthly_dup)}, Output len: {len(deduped)}")
        if len(deduped) == 2:
            print("Verification passed: Duplicates removed correctly.")
        else:
            print(f"Verification failed: Expected 2 records, got {len(deduped)}")
    except Exception as e:
        print(f"Failed: _remove_duplicate_months crashed with: {e}")

    # Cleanup
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)

if __name__ == "__main__":
    test_fixes()
