#!/usr/bin/env python3
"""检查交易仪表盘中的数据"""

import sys
import os
import csv

def check_dashboard_data():
    """检查仪表盘数据文件"""
    data_file = os.path.join(os.path.dirname(__file__), 'dashboard_data.csv')
    
    if not os.path.exists(data_file):
        print(f"数据文件不存在: {data_file}")
        return
    
    print("=" * 60)
    print("检查交易仪表盘数据")
    print("=" * 60)
    
    try:
        with open(data_file, 'r', newline='', encoding='utf-8-sig') as f:
            reader = csv.reader(f)
            header = next(reader)
            
            print("表头:")
            for i, col in enumerate(header):
                print(f"{i+1:2d}. {col}")
            
            print("\n查找688521相关数据:")
            found_688521 = False
            
            for row_num, row in enumerate(reader, start=2):
                if len(row) > 0 and '688521' in row[0]:
                    found_688521 = True
                    print(f"\n找到688521 (第{row_num}行):")
                    for i, (col_name, value) in enumerate(zip(header, row)):
                        print(f"  {col_name}: '{value}'")
                    break
            
            if not found_688521:
                print("  未找到688521的数据")
                
                # 显示所有行的股票代码
                f.seek(0)
                reader = csv.reader(f)
                next(reader)  # 跳过表头
                print("\n所有股票代码:")
                for row_num, row in enumerate(reader, start=2):
                    if len(row) > 0:
                        print(f"  第{row_num}行: {row[0]}")
    
    except Exception as e:
        print(f"读取文件失败: {e}")

if __name__ == '__main__':
    check_dashboard_data()