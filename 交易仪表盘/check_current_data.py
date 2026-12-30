#!/usr/bin/env python
# -*- coding: utf-8 -*-

import csv
import os
import sys

def check_current_calculations():
    """检查当前数据的计算结果"""
    
    default_csv = os.path.join(os.path.dirname(__file__), "dashboard_data.csv")
    csv_file = sys.argv[1] if len(sys.argv) > 1 else default_csv
    csv_file = os.path.abspath(csv_file)
    
    if not os.path.exists(csv_file):
        print(f"文件不存在: {csv_file}")
        return
    
    # 读取现有数据
    with open(csv_file, 'r', encoding='utf-8-sig', newline='') as file:
        reader = csv.reader(file)
        rows = list(reader)
    
    if len(rows) < 2:
        print("CSV文件没有数据行")
        return
        
    headers = rows[0]
    
    # 获取关键列的索引
    try:
        strategy_idx = headers.index('策略阶段')
        position_idx = headers.index('现有仓位') 
        current_price_idx = headers.index('当前价')
        cost_idx = headers.index('成本价')
        ma30_idx = headers.index('MA30止盈位')
        impact_idx = headers.index('个股预期回撤')
    except ValueError as e:
        print(f"找不到必要的列: {e}")
        return
    
    print("=== 检查当前数据的计算 ===\n")
    
    # 检查每一行的数据
    for i, row in enumerate(rows[1:], 1):  # 跳过表头
        if len(row) <= max(strategy_idx, position_idx, current_price_idx, cost_idx, ma30_idx, impact_idx):
            continue
            
        strategy = row[strategy_idx]
        position = row[position_idx]
        current_price = row[current_price_idx]
        cost = row[cost_idx]
        ma30 = row[ma30_idx]
        impact = row[impact_idx]
        
        print(f"第{i}行:")
        print(f"  策略阶段: {strategy}")
        print(f"  现有仓位: {position}")
        print(f"  当前价: {current_price}")
        print(f"  成本价: {cost}")
        print(f"  MA30止盈位: {ma30}")
        print(f"  组合影响: {impact}")
        
        # 如果是"已减仓等MA30清仓"，手动计算验证
        if strategy == "已减仓等MA30清仓" and all([position, current_price, ma30]):
            try:
                pos_pct = float(position.replace('%', '')) / 100
                cur_price = float(current_price)
                ma30_price = float(ma30)
                
                # 新公式
                ma30_exit = ma30_price * 0.98
                price_change = (cur_price - ma30_exit) / cur_price
                expected_impact = pos_pct * price_change * 100
                
                print(f"  手动计算:")
                print(f"    MA30*0.98 = {ma30_exit:.3f}")
                print(f"    价格变化 = ({cur_price} - {ma30_exit:.3f}) / {cur_price} = {price_change:.4f}")
                print(f"    预期影响 = {pos_pct*100}% × {price_change:.4f} = {expected_impact:.3f}%")
                
                if impact:
                    actual_impact = float(impact.replace('%', ''))
                    print(f"    实际影响: {actual_impact:.3f}%")
                    if abs(actual_impact - expected_impact) < 0.01:
                        print(f"    ✓ 计算正确")
                    else:
                        print(f"    ✗ 计算不一致，差异: {abs(actual_impact - expected_impact):.3f}%")
                else:
                    print(f"    影响值为空，等待重新计算")
                    
            except (ValueError, TypeError) as e:
                print(f"    计算错误: {e}")
        
        print()

if __name__ == '__main__':
    check_current_calculations()
