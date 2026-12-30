#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
策略对比系统启动脚本

使用方法:
python run_strategy_comparison.py

主要功能:
1. 在同一指数上对比不同策略的回测效果
2. 可视化策略对比结果
3. 支持自定义交易条件
4. 提供详细的回测统计信息
"""

import sys
import os

# 确保能找到相关模块
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from PyQt6.QtWidgets import QApplication
from strategy_comparison_ui import StrategyComparisonUI

def main():
    """主函数"""
    print("正在启动策略对比系统...")
    
    # 创建应用程序
    app = QApplication(sys.argv)
    
    # 设置应用程序信息
    app.setApplicationName("策略对比系统")
    app.setApplicationVersion("1.0")
    app.setOrganizationName("量化投资工具")
    
    # 创建主窗口
    window = StrategyComparisonUI()
    window.show()
    
    print("策略对比系统已启动")
    print("功能说明:")
    print("1. 左侧面板: 选择指数和设置回测参数")
    print("2. 中间面板: 配置多个策略的买入卖出条件")
    print("3. 右侧面板: 查看策略对比结果和图表")
    print("4. 默认已配置POSITION和POSITIONTEST策略对比")
    
    # 运行应用程序
    sys.exit(app.exec())

if __name__ == "__main__":
    main() 