#!/usr/bin/env python
# -*- coding: utf-8 -*-

import csv
import os
import sys

def refresh_portfolio_impact():
    """强制刷新组合影响计算 - 清空现有值让程序重新计算"""
    
    default_csv = os.path.join(os.path.dirname(__file__), "dashboard_data.csv")
    csv_file = sys.argv[1] if len(sys.argv) > 1 else default_csv
    csv_file = os.path.abspath(csv_file)
    
    if not os.path.exists(csv_file):
        print(f"文件不存在: {csv_file}")
        return
    
    # 读取现有数据
    rows = []
    with open(csv_file, 'r', encoding='utf-8-sig', newline='') as file:
        reader = csv.reader(file)
        rows = list(reader)
    
    if len(rows) < 2:
        print("CSV文件没有数据行")
        return
        
    headers = rows[0]
    print(f"表头: {headers}")
    
    # 查找个股预期回撤列（兼容旧的"组合影响"列名）
    if '个股预期回撤' in headers:
        impact_col_idx = headers.index('个股预期回撤')
        print(f"个股预期回撤列索引: {impact_col_idx}")
    elif '组合影响' in headers:
        impact_col_idx = headers.index('组合影响')
        print(f"找到旧的组合影响列，索引: {impact_col_idx}")
        # 更新表头名称
        headers[impact_col_idx] = '个股预期回撤'
        print("已更新列名为: 个股预期回撤")
    else:
        print("未找到个股预期回撤列或组合影响列")
        return
    
    # 清空个股预期回撤列的值，让程序重新计算
    modified_count = 0
    for i in range(1, len(rows)):  # 跳过表头
        if len(rows[i]) > impact_col_idx:
            old_value = rows[i][impact_col_idx]
            if old_value and old_value != "—":
                rows[i][impact_col_idx] = ""  # 清空让程序重新计算
                modified_count += 1
                print(f"第{i}行: 清空 '{old_value}' -> 待重新计算")
    
    if modified_count > 0:
        # 写回文件
        with open(csv_file, 'w', encoding='utf-8-sig', newline='') as file:
            writer = csv.writer(file)
            writer.writerows(rows)
        
        print(f"\n已清空 {modified_count} 行的个股预期回撤值")
        print("请重新打开交易仪表盘，程序会自动重新计算")
    else:
        print("没有需要清空的个股预期回撤值")

if __name__ == '__main__':
    refresh_portfolio_impact()
