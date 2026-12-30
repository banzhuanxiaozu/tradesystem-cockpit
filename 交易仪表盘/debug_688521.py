#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import pandas as pd
import sys
from pathlib import Path

def debug_stock_data():
    """调试股票数据文件结构"""
    print("=== 调试688521数据文件结构 ===\n")
    
    # 数据文件路径
    if len(sys.argv) > 1:
        data_root = Path(sys.argv[1]).expanduser()
    else:
        env_data_path = os.environ.get("DATA_PATH")
        if env_data_path:
            data_root = Path(env_data_path).expanduser()
        else:
            repo_root = Path(__file__).resolve().parents[1]
            data_root = repo_root / "总量策略" / "data"

    file_path = (data_root / "processed" / "688521_daily.pkl").resolve()
    
    if not file_path.exists():
        print(f"文件不存在: {file_path}")
        return
    
    try:
        df = pd.read_pickle(file_path)
        print(f"数据文件加载成功，行数: {len(df)}")
        
        print(f"\n数据列: {list(df.columns)}")
        
        print(f"\n索引类型: {type(df.index)}")
        print(f"索引前5行: {df.index[:5].tolist()}")
        print(f"索引后5行: {df.index[-5:].tolist()}")
        
        # 检查启动突破策略持有时间列
        if '启动突破策略持有时间' in df.columns:
            holding_col = df['启动突破策略持有时间']
            print(f"\n启动突破策略持有时间列:")
            print(f"  数据类型: {holding_col.dtype}")
            print(f"  唯一值: {sorted(holding_col.unique())}")
            print(f"  非零值数量: {len(holding_col[holding_col > 0])}")
            
            # 找到持有时间=1的记录
            holding_1_data = df[df['启动突破策略持有时间'] == 1]
            print(f"\n持有时间=1的记录数: {len(holding_1_data)}")
            
            if not holding_1_data.empty:
                print(f"持有时间=1的索引: {holding_1_data.index.tolist()}")
                
                # 显示最近几个持有时间=1的记录
                print(f"\n最近5个持有时间=1的记录:")
                recent_holdings = holding_1_data.tail(5)
                
                for idx, row in recent_holdings.iterrows():
                    print(f"  索引 {idx}: 启动突破策略持有时间 = {row['启动突破策略持有时间']}")
                    
                    # 检查是否有收盘价
                    close_cols = ['close', 'Close', '收盘']
                    for col in close_cols:
                        if col in df.columns:
                            print(f"    {col} = {row[col]}")
                            break
                
                # 获取最新的持有时间=1记录
                latest_idx = holding_1_data.index[-1]
                print(f"\n最新持有时间=1记录:")
                print(f"  索引: {latest_idx}")
                print(f"  索引类型: {type(latest_idx)}")
                
                if hasattr(df.index, 'to_pydatetime'):
                    print(f"  索引是日期时间类型")
                    try:
                        date_value = df.index[latest_idx]
                        print(f"  日期值: {date_value}")
                        print(f"  格式化日期: {date_value.strftime('%Y/%m/%d')}")
                    except Exception as e:
                        print(f"  日期提取错误: {e}")
                else:
                    print(f"  索引不是日期时间类型")
                    print(f"  索引值: {latest_idx}")
                    
                    # 尝试其他方式获取日期
                    if 'date' in df.columns:
                        date_value = df.loc[latest_idx, 'date']
                        print(f"  date列值: {date_value}")
                    elif 'Date' in df.columns:
                        date_value = df.loc[latest_idx, 'Date']
                        print(f"  Date列值: {date_value}")
            else:
                print("没有找到持有时间=1的记录")
        else:
            print("数据文件中没有'启动突破策略持有时间'列")
            
        print(f"\n数据样本 (前5行):")
        print(df.head())
        
    except Exception as e:
        print(f"读取数据文件失败: {e}")

if __name__ == '__main__':
    debug_stock_data()
