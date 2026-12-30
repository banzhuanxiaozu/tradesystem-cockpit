#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 验证MA30计算公式
def verify_ma30_calculation():
    print("=== 验证MA30计算公式修正 ===")
    
    # 示例数据（巨人网络）
    current_price = 9.50
    ma30_price = 10.20
    position_pct = 0.03  # 3%
    
    # 新公式：3% * (当前价格 - MA30*0.98) / 当前价格
    ma30_exit_price = ma30_price * 0.98
    price_change_pct = (current_price - ma30_exit_price) / current_price
    portfolio_impact = position_pct * price_change_pct * 100
    
    print(f"当前价格: {current_price}")
    print(f"MA30价格: {ma30_price}")
    print(f"MA30*0.98: {ma30_exit_price:.3f}")
    print(f"仓位: {position_pct*100}%")
    print(f"价格变化: ({current_price} - {ma30_exit_price:.3f}) / {current_price} = {price_change_pct:.4f}")
    print(f"组合影响: {position_pct*100}% × {price_change_pct:.4f} = {portfolio_impact:.3f}%")
    
    print(f"\n结果: {portfolio_impact:.2f}%")
    print("解释: 由于当前价格({})低于MA30*0.98({:.3f})，组合影响为负值".format(current_price, ma30_exit_price))
    print("这符合用户期望：巨人网络已减仓但组合影响仍为负")

if __name__ == '__main__':
    verify_ma30_calculation()