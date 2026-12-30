"""
转换申万指数成交额单位：从亿转换为元
"""
import pandas as pd
import os
from pathlib import Path
import sys

def convert_sw_amount():
    """转换申万指数的成交额单位"""
    # 数据目录
    csi_data_dir = Path(__file__).parent / "csi_data"

    # 获取所有801开头的申万指数文件
    sw_files = list(csi_data_dir.glob("801*.csv"))

    print(f"[INFO] Found {len(sw_files)} SW index files", flush=True)

    converted_count = 0
    for file_path in sw_files:
        try:
            # 读取文件
            df = pd.read_csv(file_path, encoding='utf-8-sig')

            # 检查是否有amount列
            if 'amount' in df.columns:
                # 检查数据范围，判断是否已经转换过
                # 如果amount的最大值小于10000，说明单位是亿，需要转换
                max_amount = df['amount'].max()
                if max_amount < 10000:
                    print(f"[INFO] Converting {file_path.name} (max={max_amount:.2f})", flush=True)
                    df['amount'] = df['amount'] * 100000000  # 转换为元
                    df.to_csv(file_path, index=False, encoding='utf-8-sig')
                    converted_count += 1
                else:
                    print(f"[OK] {file_path.name} already in yuan (max={max_amount:.2f})", flush=True)
            else:
                print(f"[WARNING] {file_path.name} has no amount column", flush=True)
        except Exception as e:
            print(f"[ERROR] Error processing {file_path.name}: {e}", flush=True)

    print(f"\n[INFO] Converted {converted_count} files", flush=True)

    # 转换合并文件
    combined_file = csi_data_dir / "all_custom_indices_data.csv"
    if combined_file.exists():
        try:
            print(f"\n[INFO] Converting combined file {combined_file.name}", flush=True)
            df = pd.read_csv(combined_file, encoding='utf-8-sig')

            # 只转换申万指数的数据（指数代码以801开头）
            sw_mask = df['指数代码'].astype(str).str.startswith('801')
            amount_small = df.loc[sw_mask, 'amount'] < 10000

            convert_mask = sw_mask & amount_small
            convert_count = convert_mask.sum()

            if convert_count > 0:
                print(f"[INFO] Converting {convert_count} SW index records", flush=True)
                df.loc[convert_mask, 'amount'] = df.loc[convert_mask, 'amount'] * 100000000
                df.to_csv(combined_file, index=False, encoding='utf-8-sig')
                print(f"[OK] Combined file converted", flush=True)
            else:
                print(f"[OK] SW indices in combined file already in yuan", flush=True)
        except Exception as e:
            print(f"[ERROR] Error processing combined file: {e}", flush=True)

if __name__ == "__main__":
    convert_sw_amount()