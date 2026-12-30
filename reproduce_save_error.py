import pandas as pd
import os
import sys

# Add parent directory to path
sys.path.append('/Users/alan/Downloads/交易系统V0.82-20251113')
from 指数策略.index_data_processor import IndexDataProcessor

def reproduce_save_error():
    print("Attempting to reproduce 'cannot insert level_0' error...")
    
    processor = IndexDataProcessor('test_save_error')
    if not os.path.exists(processor.weekly_dir):
        os.makedirs(processor.weekly_dir)
        
    # Scenario: DataFrame has 'level_0' column and unnamed index
    df = pd.DataFrame({'close': [100, 101]}, index=[0, 1])
    df['level_0'] = [0, 1] # Explicitly add level_0 column
    
    # Try to save
    print("Testing save with 'level_0' column and unnamed index...")
    try:
        # This mimics what save_weekly_data does: data.reset_index()
        # If index is unnamed, reset_index tries to create 'index' column.
        # If 'index' column exists, it might try 'level_0'.
        # If 'level_0' also exists...
        
        # Let's try to force the collision
        df.index.name = None
        # If I have a column named 'index' and 'level_0'
        df['index'] = [0, 1]
        
        processor.save_weekly_data('TEST_SAVE', df)
        print("Save successful (unexpected if we wanted to fail)")
    except Exception as e:
        print(f"Caught expected error: {e}")
        
    # Another scenario: Index name is 'level_0' and column 'level_0' exists
    print("\nTesting save with index name 'level_0' and column 'level_0'...")
    df2 = pd.DataFrame({'close': [100, 101]}, index=[0, 1])
    df2.index.name = 'level_0'
    df2['level_0'] = [10, 11]
    
    try:
        processor.save_weekly_data('TEST_SAVE_2', df2)
        print("Save successful")
    except Exception as e:
        print(f"Caught expected error: {e}")

if __name__ == "__main__":
    reproduce_save_error()
