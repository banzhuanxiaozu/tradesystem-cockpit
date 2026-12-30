#!/usr/bin/env python3
"""检查数据文件中的列名，特别是动量相关的指标"""

import pandas as pd
import os
import sys
from pathlib import Path

def check_data_columns():
    """检查数据文件中有哪些列"""

    # 支持从命令行或环境变量指定 DATA_PATH（总量策略数据根目录）。
    # 用法示例：
    #   python check_data_columns.py D:\\TradeData
    #   set DATA_PATH=D:\\TradeData
    # 默认：<repo>/总量策略/data
    if len(sys.argv) > 1:
        data_root = Path(sys.argv[1]).expanduser()
    else:
        env_data_path = os.environ.get("DATA_PATH")
        if env_data_path:
            data_root = Path(env_data_path).expanduser()
        else:
            repo_root = Path(__file__).resolve().parents[1]
            data_root = repo_root / "总量策略" / "data"

    processed_dir = (data_root / "processed").resolve()
    sample_file = processed_dir / "000001_daily.pkl"
    
    if not sample_file.exists():
        print(f"文件不存在: {sample_file}")
        return
    
    try:
        df = pd.read_pickle(sample_file)
        print(f"数据文件: {sample_file}")
        print(f"数据行数: {len(df)}")
        print(f"数据列数: {len(df.columns)}")
        print("\n所有列名:")
        for i, col in enumerate(df.columns):
            print(f"{i+1:2d}. {col}")
        
        print("\n动量相关的列:")
        momentum_cols = [col for col in df.columns if 'momentum' in col.lower() or 'MOMENTUM' in col or '动量' in col]
        if momentum_cols:
            for col in momentum_cols:
                print(f"  - {col}")
        else:
            print("  未找到明确的动量相关列")
        
        print("\n止损相关的列:")
        stop_cols = [col for col in df.columns if 'stop' in col.lower() or 'STOP' in col or '止损' in col]
        if stop_cols:
            for col in stop_cols:
                print(f"  - {col}")
        else:
            print("  未找到明确的止损相关列")
        
        print("\n最后5行数据预览:")
        print(df.tail().to_string())
        
    except Exception as e:
        print(f"读取文件失败: {e}")

if __name__ == '__main__':
    check_data_columns()
