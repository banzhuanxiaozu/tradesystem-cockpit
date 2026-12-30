#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import pandas as pd
from datetime import datetime
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                            QHBoxLayout, QListWidget, QLabel, QSplitter, 
                            QComboBox, QLineEdit, QListWidgetItem, QScrollArea,
                            QTableWidget, QTableWidgetItem, QHeaderView,
                            QDialog, QCheckBox, QPushButton, QGroupBox, QSizePolicy,
                            QRadioButton, QButtonGroup, QTabWidget)
from PyQt6.QtCore import Qt, QRect, QSettings, QTimer, QCoreApplication
from PyQt6.QtGui import QColor, QScreen, QFont
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.dates as mdates
import numpy as np
from font_config import ensure_chinese_font

# 获取当前脚本所在目录作为基础路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from utils.market_indicators import MarketIndicators
from market_structure_viewer import MarketStructureViewer
from industry_stock_viewer import IndustryStockViewer
from trend_liquidity_hmm_viewer import TrendLiquidityHMMViewer

# 设置matplotlib的中文字体和基本样式
ensure_chinese_font()
plt.rcParams.update({
    'figure.facecolor': '#FFFBE6',
    'axes.facecolor': '#FFFBE6',
    'axes.grid': True,
    'grid.color': '#E0E0E0',
    'axes.labelcolor': 'black',
    'xtick.color': 'black',
    'ytick.color': 'black',
    'font.size': 9,  # 为720P适配调整字体大小
    'lines.linewidth': 2,
})

class CompactMarketViewer(QWidget):
    """720P优化的市场结构查看器"""
    
    def __init__(self):
        super().__init__()
        self.market_indicators = MarketIndicators()
        self.current_date = None
        self.industry_data = {}
        self.stock_data = {}
        
        # 720P显示优化设置
        self.setFont(QFont("Arial", 9))
        
        # 设置matplotlib figure配置 - 720P优化
        self.figure = Figure(figsize=(8, 4), dpi=80)
        self.figure.patch.set_facecolor('#FFFBE6')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setParent(self)
        
        self.init_ui()
        self.load_data()
        
    def init_ui(self):
        """初始化用户界面"""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)
        
        # 创建主分割器
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # 创建第二列和第三列
        second_column = self.create_second_column()
        third_column = self.create_third_column()
        
        main_splitter.addWidget(second_column)
        main_splitter.addWidget(third_column)
        
        # 设置分割器比例（720P优化）
        main_splitter.setSizes([350, 450])
        
        layout.addWidget(main_splitter)
        
    def create_second_column(self):
        """创建第二列 - 包含日期选择、行业排名和市场结构筛选"""
        second_column = QWidget()
        layout = QVBoxLayout(second_column)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(3)
        
        # 创建垂直分割器
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        # 第一部分：日期选择区域
        date_widget = QWidget()
        date_layout = QVBoxLayout(date_widget)
        date_layout.setContentsMargins(3, 3, 3, 3)
        
        # 搜索框
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("搜索日期 (YYYY-MM-DD)")
        self.search_box.setMaximumHeight(25)
        self.search_box.setFont(QFont("Arial", 9))
        date_layout.addWidget(self.search_box)
        
        # 日期列表
        self.date_list = QListWidget()
        self.date_list.setMaximumHeight(120)
        self.date_list.setFont(QFont("Arial", 9))
        date_layout.addWidget(self.date_list)
        
        # 第二部分：行业排名区域
        industry_widget = QWidget()
        industry_layout = QVBoxLayout(industry_widget)
        industry_layout.setContentsMargins(3, 3, 3, 3)
        
        # 标题和导出按钮
        industry_header = QWidget()
        industry_header_layout = QHBoxLayout(industry_header)
        industry_header_layout.setContentsMargins(0, 0, 0, 0)
        
        industry_title = QLabel("行业排名")
        industry_title.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        
        self.export_industry_btn = QPushButton("导出CSV")
        self.export_industry_btn.setMaximumSize(60, 25)
        self.export_industry_btn.setFont(QFont("Arial", 8))
        
        industry_header_layout.addWidget(industry_title)
        industry_header_layout.addStretch()
        industry_header_layout.addWidget(self.export_industry_btn)
        
        industry_layout.addWidget(industry_header)
        
        # 行业排名表格 (6列)
        self.industry_table = QTableWidget()
        self.industry_table.setColumnCount(6)
        self.industry_table.setHorizontalHeaderLabels([
            "排名", "行业", "趋势流动性(亿)", "比例(%)", "持续天数", "拥挤度"
        ])
        # 设置表格字体大小
        self.industry_table.setFont(QFont("Arial", 8))
        self.industry_table.horizontalHeader().setFont(QFont("Arial", 8))
        
        # 设置列宽
        header = self.industry_table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)  # 排名
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)  # 行业
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)  # 趋势流动性
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)  # 比例
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)  # 持续天数
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)  # 拥挤度
        
        self.industry_table.setColumnWidth(0, 40)   # 排名
        self.industry_table.setColumnWidth(2, 100)  # 趋势流动性
        self.industry_table.setColumnWidth(3, 60)   # 比例
        self.industry_table.setColumnWidth(4, 60)   # 持续天数
        self.industry_table.setColumnWidth(5, 50)   # 拥挤度
        
        self.industry_table.setMaximumHeight(200)
        self.industry_table.setRowHeight(0, 20)  # 设置行高
        industry_layout.addWidget(self.industry_table)
        
        # 第三部分：市场结构Top20筛选区域
        filter_widget = QWidget()
        filter_layout = QVBoxLayout(filter_widget)
        filter_layout.setContentsMargins(3, 3, 3, 3)
        
        filter_title = QLabel("市场结构Top20筛选")
        filter_title.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        filter_layout.addWidget(filter_title)
        
        # 筛选表格 (4列)
        self.filter_table = QTableWidget()
        self.filter_table.setColumnCount(4)
        self.filter_table.setHorizontalHeaderLabels([
            "行业", "趋势流动性(亿)", "比例(%)", "持续天数"
        ])
        # 设置表格字体大小
        self.filter_table.setFont(QFont("Arial", 8))
        self.filter_table.horizontalHeader().setFont(QFont("Arial", 8))
        
        # 设置列宽
        filter_header = self.filter_table.horizontalHeader()
        filter_header.setStretchLastSection(False)
        filter_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)  # 行业
        filter_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)    # 趋势流动性
        filter_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)    # 比例
        filter_header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)    # 持续天数
        
        self.filter_table.setColumnWidth(1, 100)  # 趋势流动性
        self.filter_table.setColumnWidth(2, 60)   # 比例
        self.filter_table.setColumnWidth(3, 60)   # 持续天数
        
        self.filter_table.setRowHeight(0, 20)  # 设置行高
        filter_layout.addWidget(self.filter_table)
        
        # 添加到分割器
        splitter.addWidget(date_widget)
        splitter.addWidget(industry_widget)
        splitter.addWidget(filter_widget)
        
        # 设置分割器比例 (适合720P)
        splitter.setSizes([100, 200, 150])
        
        layout.addWidget(splitter)
        return second_column
        
    def create_third_column(self):
        """创建第三列 - 包含个股列表和历史排名图表"""
        third_column = QWidget()
        layout = QVBoxLayout(third_column)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(3)
        
        # 创建垂直分割器
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        # 第一部分：个股列表区域
        stock_widget = QWidget()
        stock_layout = QVBoxLayout(stock_widget)
        stock_layout.setContentsMargins(3, 3, 3, 3)
        
        stock_title = QLabel("个股列表")
        stock_title.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        stock_layout.addWidget(stock_title)
        
        # 个股表格 (8列)
        self.stock_table = QTableWidget()
        self.stock_table.setColumnCount(8)
        self.stock_table.setHorizontalHeaderLabels([
            "代码", "名称", "成交额(亿)", "趋势系数", "流动性排名", "持续天数", "上市天数", "拥挤度"
        ])
        # 设置表格字体大小
        self.stock_table.setFont(QFont("Arial", 8))
        self.stock_table.horizontalHeader().setFont(QFont("Arial", 8))
        
        # 设置列宽
        stock_header = self.stock_table.horizontalHeader()
        stock_header.setStretchLastSection(False)
        stock_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)   # 代码
        stock_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch) # 名称
        stock_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)   # 成交额
        stock_header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)   # 趋势系数
        stock_header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)   # 流动性排名
        stock_header.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)   # 持续天数
        stock_header.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)   # 上市天数
        stock_header.setSectionResizeMode(7, QHeaderView.ResizeMode.Fixed)   # 拥挤度
        
        self.stock_table.setColumnWidth(0, 60)  # 代码
        self.stock_table.setColumnWidth(2, 80)  # 成交额
        self.stock_table.setColumnWidth(3, 60)  # 趋势系数
        self.stock_table.setColumnWidth(4, 70)  # 流动性排名
        self.stock_table.setColumnWidth(5, 60)  # 持续天数
        self.stock_table.setColumnWidth(6, 60)  # 上市天数
        self.stock_table.setColumnWidth(7, 50)  # 拥挤度
        
        self.stock_table.setRowHeight(0, 20)  # 设置行高
        stock_layout.addWidget(self.stock_table)
        
        # 第二部分：历史排名图表区域
        chart_widget = QWidget()
        chart_layout = QVBoxLayout(chart_widget)
        chart_layout.setContentsMargins(3, 3, 3, 3)
        
        chart_title = QLabel("历史排名走势")
        chart_title.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        chart_layout.addWidget(chart_title)
        
        # 创建matplotlib图表
        self.figure = Figure(figsize=(8, 4), dpi=80)
        self.figure.patch.set_facecolor('#FFFBE6')
        self.canvas = FigureCanvas(self.figure)
        chart_layout.addWidget(self.canvas)
        
        # 添加到分割器
        splitter.addWidget(stock_widget)
        splitter.addWidget(chart_widget)
        
        # 设置分割器比例 (适合720P)
        splitter.setSizes([250, 200])
        
        layout.addWidget(splitter)
        return third_column
        
    def connect_signals(self):
        """连接信号"""
        self.date_list.itemClicked.connect(self.on_date_selected)
        self.search_box.textChanged.connect(self.filter_dates)
        self.industry_table.itemClicked.connect(self.on_industry_selected)
        self.export_industry_btn.clicked.connect(self.export_industry_ranking)
        
    def load_data(self):
        """加载数据"""
        try:
            # 使用市场指标工具加载数据
            self.market_indicators.load_market_structure_data()
            
            # 获取可用日期
            dates = self.market_indicators.get_available_dates()
            if dates:
                for date in sorted(dates, reverse=True):
                    item = QListWidgetItem(date)
                    self.date_list.addItem(item)
                    
                # 默认选择最新日期
                self.date_list.setCurrentRow(0)
                self.current_date = dates[0] if dates else None
                
            self.connect_signals()
            
        except Exception as e:
            print(f"加载数据时出错: {e}")
            
    def filter_dates(self, text):
        """过滤日期列表"""
        for i in range(self.date_list.count()):
            item = self.date_list.item(i)
            item.setHidden(text not in item.text())
            
    def on_date_selected(self, item):
        """日期选择事件"""
        self.current_date = item.text()
        self.update_industry_ranking()
        self.update_market_structure_filter()
        
    def on_industry_selected(self, item):
        """行业选择事件"""
        row = item.row()
        if row < self.industry_table.rowCount():
            industry_item = self.industry_table.item(row, 1)  # 行业名称在第2列
            if industry_item:
                industry_name = industry_item.text()
                self.update_stock_list(industry_name)
                self.update_history_chart(industry_name)
                
    def update_industry_ranking(self):
        """更新行业排名"""
        if not self.current_date:
            return
            
        try:
            # 获取行业排名数据
            ranking_data = self.market_indicators.get_industry_ranking(self.current_date)
            
            self.industry_table.setRowCount(len(ranking_data))
            for row, data in enumerate(ranking_data):
                # 排名
                self.industry_table.setItem(row, 0, QTableWidgetItem(str(row + 1)))
                # 行业
                self.industry_table.setItem(row, 1, QTableWidgetItem(data.get('industry', '')))
                # 趋势流动性
                self.industry_table.setItem(row, 2, QTableWidgetItem(f"{data.get('liquidity', 0):.2f}"))
                # 比例
                self.industry_table.setItem(row, 3, QTableWidgetItem(f"{data.get('ratio', 0):.2f}"))
                # 持续天数
                self.industry_table.setItem(row, 4, QTableWidgetItem(str(data.get('duration', 0))))
                # 拥挤度
                self.industry_table.setItem(row, 5, QTableWidgetItem(f"{data.get('crowding', 0):.2f}"))
                
        except Exception as e:
            print(f"更新行业排名时出错: {e}")
            
    def update_market_structure_filter(self):
        """更新市场结构筛选"""
        if not self.current_date:
            return
            
        try:
            # 获取Top20数据
            top20_data = self.market_indicators.get_top20_structure(self.current_date)
            
            self.filter_table.setRowCount(len(top20_data))
            for row, data in enumerate(top20_data):
                # 行业
                self.filter_table.setItem(row, 0, QTableWidgetItem(data.get('industry', '')))
                # 趋势流动性
                self.filter_table.setItem(row, 1, QTableWidgetItem(f"{data.get('liquidity', 0):.2f}"))
                # 比例
                self.filter_table.setItem(row, 2, QTableWidgetItem(f"{data.get('ratio', 0):.2f}"))
                # 持续天数
                self.filter_table.setItem(row, 3, QTableWidgetItem(str(data.get('duration', 0))))
                
        except Exception as e:
            print(f"更新市场结构筛选时出错: {e}")
            
    def update_stock_list(self, industry_name):
        """更新个股列表"""
        if not self.current_date or not industry_name:
            return
            
        try:
            # 获取个股数据
            stock_data = self.market_indicators.get_industry_stocks(industry_name, self.current_date)
            
            self.stock_table.setRowCount(len(stock_data))
            for row, data in enumerate(stock_data):
                # 代码
                self.stock_table.setItem(row, 0, QTableWidgetItem(data.get('code', '')))
                # 名称
                self.stock_table.setItem(row, 1, QTableWidgetItem(data.get('name', '')))
                # 成交额
                self.stock_table.setItem(row, 2, QTableWidgetItem(f"{data.get('amount', 0):.2f}"))
                # 趋势系数
                self.stock_table.setItem(row, 3, QTableWidgetItem(f"{data.get('trend_coef', 0):.2f}"))
                # 流动性排名
                self.stock_table.setItem(row, 4, QTableWidgetItem(str(data.get('liquidity_rank', 0))))
                # 持续天数
                self.stock_table.setItem(row, 5, QTableWidgetItem(str(data.get('duration', 0))))
                # 上市天数
                self.stock_table.setItem(row, 6, QTableWidgetItem(str(data.get('listed_days', 0))))
                # 拥挤度
                self.stock_table.setItem(row, 7, QTableWidgetItem(f"{data.get('crowding', 0):.2f}"))
                
        except Exception as e:
            print(f"更新个股列表时出错: {e}")
            
    def update_history_chart(self, industry_name):
        """更新历史排名图表"""
        if not industry_name:
            return
            
        try:
            # 清除之前的图表
            self.figure.clear()
            
            # 获取历史排名数据
            history_data = self.market_indicators.get_industry_history(industry_name)
            
            if not history_data:
                return
                
            # 创建子图
            ax = self.figure.add_subplot(111)
            
            # 准备数据
            dates = [datetime.strptime(d['date'], '%Y-%m-%d') for d in history_data]
            rankings = [d['ranking'] for d in history_data]
            
            # 绘制图表
            ax.plot(dates, rankings, marker='o', markersize=3, linewidth=1.5)
            ax.set_title(f'{industry_name} - 历史排名走势', fontsize=10)
            ax.set_xlabel('日期', fontsize=9)
            ax.set_ylabel('排名', fontsize=9)
            ax.grid(True, alpha=0.3)
            
            # 设置日期格式
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
            
            # 反转Y轴（排名越小越好）
            ax.invert_yaxis()
            
            # 调整布局
            self.figure.tight_layout()
            
            # 刷新画布
            self.canvas.draw()
            
        except Exception as e:
            print(f"更新历史图表时出错: {e}")
            
    def export_industry_ranking(self):
        """导出行业排名CSV"""
        try:
            if not self.current_date:
                return
                
            # 获取表格数据
            data = []
            for row in range(self.industry_table.rowCount()):
                row_data = {}
                for col in range(self.industry_table.columnCount()):
                    item = self.industry_table.item(row, col)
                    if item:
                        header = self.industry_table.horizontalHeaderItem(col).text()
                        row_data[header] = item.text()
                data.append(row_data)
                
            # 保存CSV
            df = pd.DataFrame(data)
            filename = f"行业排名_{self.current_date}.csv"
            df.to_csv(filename, index=False, encoding='utf-8-sig')
            print(f"已导出: {filename}")
            
        except Exception as e:
            print(f"导出CSV时出错: {e}")


class TradingSystemMain(QMainWindow):
    """交易系统主窗口"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("交易系统平台")
        self.setGeometry(100, 100, 1280, 720)  # 720P优化
        
        # 设置窗口样式
        self.setStyleSheet("""
            QMainWindow {
                background-color: #FFFBE6;
            }
            QTabWidget::pane {
                border: 1px solid #C0C0C0;
                background-color: #FFFBE6;
            }
            QTabBar::tab {
                background-color: #E0E0E0;
                padding: 8px 16px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background-color: #FFFBE6;
                border-bottom: 2px solid #0078D4;
            }
        """)
        
        self.init_ui()
        
    def init_ui(self):
        """初始化用户界面"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(10, 10, 10, 10)
        
        # 创建标签页
        self.tab_widget = QTabWidget()
        
        # 第一个标签页：原始市场结构查看器
        self.market_viewer = MarketStructureViewer()
        self.tab_widget.addTab(self.market_viewer, "市场结构查看")
        
        # 第二个标签页：720P适配查看
        self.compact_viewer = CompactMarketViewer()
        self.tab_widget.addTab(self.compact_viewer, "720P适配查看")
        
        # 第三个标签页：行业个股查看器
        self.industry_stock_viewer = IndustryStockViewer()
        self.tab_widget.addTab(self.industry_stock_viewer, "行业个股查看")
        
        self.hmm_viewer = TrendLiquidityHMMViewer()
        self.tab_widget.addTab(self.hmm_viewer, "趋势流动性 HMM")
        
        layout.addWidget(self.tab_widget)


def main():
    """主函数"""
    app = QApplication(sys.argv)
    window = TradingSystemMain()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
