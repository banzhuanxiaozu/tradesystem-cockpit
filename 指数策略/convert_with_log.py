# -*- coding: utf-8 -*-
import pandas as pd
import glob
import sys
from pathlib import Path

base_dir = Path(__file__).resolve().parent
csi_data_dir = base_dir / "csi_data"
log_file = open(base_dir / "convert_log.txt", 'w', encoding='utf-8')

def log(msg):
    print(msg, file=log_file, flush=True)
    print(msg, flush=True)

try:
    # 处理所有申万指数文件
    files = glob.glob(str(csi_data_dir / "801*.csv"))
    log(f'Found {len(files)} files')

    converted = 0
    for f in files:
        try:
            df = pd.read_csv(f, encoding='utf-8-sig')
            if 'amount' in df.columns:
                max_val = df['amount'].max()
                log(f'File: {f.split(chr(92))[-1]}, max amount: {max_val}')
                if max_val < 10000:  # 单位是亿
                    log(f'  -> Converting to yuan...')
                    df['amount'] = df['amount'] * 100000000
                    df.to_csv(f, index=False, encoding='utf-8-sig')
                    converted += 1
                    log(f'  -> Done. New max: {df["amount"].max()}')
                else:
                    log(f'  -> Already in yuan')
        except Exception as e:
            log(f'Error with {f}: {e}')

    log(f'\nConverted {converted} files')

    # 处理合并文件
    combined = str(csi_data_dir / "all_custom_indices_data.csv")
    log(f'\nProcessing combined file...')
    df = pd.read_csv(combined, encoding='utf-8-sig')
    mask = (df['指数代码'].astype(str).str.startswith('801')) & (df['amount'] < 10000)
    count = mask.sum()
    log(f'Found {count} SW index records to convert')
    if count > 0:
        df.loc[mask, 'amount'] = df.loc[mask, 'amount'] * 100000000
        df.to_csv(combined, index=False, encoding='utf-8-sig')
        log('Combined file updated')

    log('\nAll done!')

except Exception as e:
    log(f'Fatal error: {e}')
    import traceback
    log(traceback.format_exc())

log_file.close()
