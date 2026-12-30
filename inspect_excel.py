
import pandas as pd

file_path = 'sw2_growth_scores_composite_2015.xlsx'
try:
    xls = pd.ExcelFile(file_path)
    print(f"Sheet names: {xls.sheet_names}")
    
    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet_name, nrows=5)
        print(f"\n--- Sheet: {sheet_name} ---")
        print(f"Columns: {df.columns.tolist()}")
        print(df.head())
except Exception as e:
    print(f"Error reading excel: {e}")
