# -*- coding: utf-8 -*-
import pandas as pd
import glob
import os
from pathlib import Path

base_dir = Path(__file__).resolve().parent
csi_data_dir = base_dir / "csi_data"

# 处理所有申万指数文件（默认使用本目录下的 csi_data）
files = glob.glob(str(csi_data_dir / "801*.csv"))
print(f'Found {len(files)} files')

for f in files:
    try:
        df = pd.read_csv(f, encoding='utf-8-sig')
        if 'amount' in df.columns:
            max_val = df['amount'].max()
            if max_val < 10000:  # 单位是亿
                print(f'Converting {os.path.basename(f)} (max={max_val:.2f} billion)')
                df['amount'] = df['amount'] * 100000000
                df.to_csv(f, index=False, encoding='utf-8-sig')
            else:
                print(f'Skip {os.path.basename(f)} (already in yuan)')
    except Exception as e:
        print(f'Error: {f} - {e}')

# 处理合并文件
combined = str(csi_data_dir / "all_custom_indices_data.csv")
try:
    df = pd.read_csv(combined, encoding='utf-8-sig')
    mask = (df['指数代码'].astype(str).str.startswith('801')) & (df['amount'] < 10000)
    count = mask.sum()
    if count > 0:
        print(f'\nConverting {count} records in combined file')
        df.loc[mask, 'amount'] = df.loc[mask, 'amount'] * 100000000
        df.to_csv(combined, index=False, encoding='utf-8-sig')
        print('Combined file done')
except Exception as e:
    print(f'Combined file error: {e}')

print('\nAll done!')
