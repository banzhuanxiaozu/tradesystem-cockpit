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
                            QRadioButton, QButtonGroup, QGridLayout, QTextEdit)
from PyQt6.QtCore import Qt, QRect, QSettings, QTimer, QCoreApplication
from PyQt6.QtGui import QColor, QScreen
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.dates as mdates
import numpy as np
import math
from font_config import ensure_chinese_font

# Custom FigureCanvas to forward unhandled wheel events to the parent QScrollArea
class ScrollForwardingCanvas(FigureCanvas):
    def wheelEvent(self, event):
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            # If Ctrl key is pressed, let Matplotlib handle the event (e.g., for zooming)
            super().wheelEvent(event)
        else:
            # If Ctrl key is NOT pressed, we want the parent QScrollArea to handle scrolling.
            # By ignoring the event here, it should propagate to the parent.
            event.ignore()

# 设置matplotlib的中文字体和基本样式
ensure_chinese_font()
plt.rcParams.update({
    'figure.facecolor': '#FFFBE6',  # 修改为淡黄色
    'axes.facecolor': '#FFFBE6',    # 修改为淡黄色
    'axes.grid': True,
    'grid.color': '#E0E0E0',        # 调整网格线颜色
    'axes.labelcolor': 'black',
    'xtick.color': 'black',
    'ytick.color': 'black',
    'font.size': 10,
    'lines.linewidth': 2,
})

# 自定义排序的QTableWidgetItem类
class SortableTableWidgetItem(QTableWidgetItem):
    """支持自定义排序的表格项基类"""
    def __init__(self, text, sort_key=None):
        super().__init__(text)
        self.sort_key = sort_key

    def __lt__(self, other):
        if hasattr(other, 'sort_key') and self.sort_key is not None and other.sort_key is not None:
            return self.sort_key < other.sort_key
        return super().__lt__(other)

class NumericTableWidgetItem(SortableTableWidgetItem):
    """数值格式的表格项，支持纯数字或包含-的格式"""
    def __init__(self, text):
        # 提取数值用于排序
        try:
            if text == '-' or text == '':
                sort_value = -999  # 无效值排在最后
            else:
                sort_value = float(text)
        except (ValueError, AttributeError):
            sort_value = -999
        super().__init__(text, sort_value)

class IndexObservationDashboard(QMainWindow):
    def __init__(self):
        super().__init__()

        # 设置窗口标题
        self.setWindowTitle("指数观察看板")

        # 初始化数据属性
        self.chart_data = {}

        # 存储图表组件
        self.chart_figures = {}
        self.chart_canvases = {}
        self.chart_widgets = {}

        # 图表标题列表（空白画布）
        self.chart_titles = ["", "", "", ""]

        # 初始化窗口尺寸调整的节流定时器
        self.resize_debounce_timer = QTimer(self)
        self.resize_debounce_timer.setSingleShot(True)
        self.resize_debounce_timer.setInterval(200)
        self.resize_debounce_timer.timeout.connect(self.handle_resize_timeout)

        # 初始化设置
        self.settings = QSettings('IndexObservationDashboard', 'WindowState')

        # 设置窗口尺寸
        self.window_width = 1800
        self.window_height = 1000
        self.setGeometry(100, 100, self.window_width, self.window_height)

        # 设置窗口背景色和样式
        self.setStyleSheet("""
            QMainWindow {
                background-color: #FFFBE6;
            }
            QWidget {
                background-color: #FFFBE6;
            }
            QLabel {
                color: black;
                font-size: 12px;
            }
            QComboBox {
                background-color: white;
                color: black;
                border: 1px solid #CCCCCC;
                padding: 5px;
                border-radius: 3px;
            }
            QPushButton {
                background-color: #F0F0F0;
                color: black;
                border: 1px solid #CCCCCC;
                padding: 5px 10px;
                border-radius: 3px;
                min-width: 60px;
            }
            QPushButton:hover {
                background-color: #E0E0E0;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #CCCCCC;
                border-radius: 5px;
                margin-top: 1ex;
                padding-top: 5px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QTextEdit {
                background-color: white;
                border: 1px solid #CCCCCC;
                border-radius: 3px;
            }
        """)

        # 初始化用户界面
        self.init_ui()

        # 初始化日期列表
        self.init_date_list()

        # 测试加载Position数据
        from datetime import datetime
        today_str = datetime.now().strftime('%Y-%m-%d')
        try:
            self.update_position_signals(today_str)
            print(f"[INFO] 加载Position数据完成，日期: {today_str}")
        except Exception as e:
            print(f"[WARN] 测试加载Position数据失败: {e}")

    def init_ui(self):
        """初始化用户界面"""
        # 创建中央窗口部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 创建主布局
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(5, 5, 5, 5)

        # 创建主分割器
        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        # 创建第一列（Position表格列）
        first_column = self.create_position_column()
        main_splitter.addWidget(first_column)

        # 创建第二列（图表网格列）
        second_column = self.create_chart_grid_column()
        main_splitter.addWidget(second_column)

        # 创建第三列（分析工具列）
        third_column = self.create_analysis_tools_column()
        main_splitter.addWidget(third_column)

        # 设置分割器的初始比例（Position列20%，图表列50%，工具列30%）
        total_width = self.window_width - 50
        first_width = int(total_width * 0.2)
        second_width = int(total_width * 0.5)
        third_width = int(total_width * 0.3)
        main_splitter.setSizes([first_width, second_width, third_width])

        # 将主分割器添加到主布局
        main_layout.addWidget(main_splitter)

    def create_chart_grid_column(self):
        """创建图表网格列（空白）"""
        chart_column = QWidget()
        chart_layout = QVBoxLayout(chart_column)
        chart_layout.setContentsMargins(0, 0, 0, 0)

        # 创建网格容器
        grid_container = QWidget()
        grid_container.setStyleSheet("background-color: #FFFBE6;")
        chart_layout.addWidget(grid_container)

        # 创建图表网格布局
        self.create_chart_grid(grid_container)

        return chart_column

    def create_chart_grid(self, container):
        """创建图表网格布局（2x2网格）"""
        # 创建网格布局
        grid_layout = QGridLayout(container)
        grid_layout.setContentsMargins(12, 12, 12, 12)
        grid_layout.setSpacing(10)

        # 存储布局引用
        self.chart_grid_layout = grid_layout
        self.chart_grid_container = container

        # 创建4个空白图表（2x2网格）
        for i in range(4):
            row = i // 2
            col = i % 2

            chart_widget = self.create_single_chart(self.chart_titles[i], i)
            grid_layout.addWidget(chart_widget, row, col)

        # 计算容器尺寸
        single_chart_height = 300
        self.chart_min_height = single_chart_height

        total_height = 2 * single_chart_height + 10 + 24  # 2行 + 间距 + 边距
        container.setMinimumHeight(total_height)
        container.setMinimumWidth(800)

        print(f"[INFO] 创建2x2图表网格，共4个空白画布")

    def create_single_chart(self, title, chart_index):
        """创建单个图表组件"""
        chart_widget = QWidget()
        chart_layout = QVBoxLayout(chart_widget)
        chart_layout.setContentsMargins(1, 1, 1, 1)

        # 创建图表
        figure = Figure(figsize=(6, 4))
        figure.patch.set_facecolor('#FFFBE6')
        canvas = ScrollForwardingCanvas(figure)

        # 存储图表组件
        self.chart_figures[chart_index] = figure
        self.chart_canvases[chart_index] = canvas

        # 添加到布局
        chart_layout.addWidget(canvas)

        # 设置尺寸
        chart_widget.setMinimumWidth(380)
        chart_widget.setMinimumHeight(300)
        chart_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.chart_widgets[chart_index] = chart_widget

        # 初始化空白图表
        self.init_blank_chart(chart_index, "")

        return chart_widget

    def init_blank_chart(self, chart_index, title):
        """初始化空白图表"""
        try:
            figure = self.chart_figures[chart_index]
            canvas = self.chart_canvases[chart_index]

            # 清除图表
            figure.clear()
            figure.patch.set_facecolor('#FFFBE6')

            # 创建子图
            ax = figure.add_subplot(111)
            ax.set_facecolor('#FFFBE6')

            # 隐藏坐标轴
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.spines['left'].set_visible(False)

            # 调整布局
            figure.subplots_adjust(left=0, right=1, top=1, bottom=0)

            # 刷新画布
            canvas.draw()

        except Exception as e:
            print(f"[ERROR] 初始化空白图表 {chart_index} 失败: {e}")

    def create_position_column(self):
        """创建指数Position信号列"""
        position_widget = QWidget()
        position_layout = QVBoxLayout(position_widget)

        # 添加日期选择控件
        date_widget = QWidget()
        date_layout = QHBoxLayout(date_widget)
        date_layout.addWidget(QLabel("选择日期:"))

        self.date_combo = QComboBox()
        self.date_combo.setMinimumWidth(120)
        self.date_combo.currentTextChanged.connect(self.on_date_changed)
        date_layout.addWidget(self.date_combo)

        # 刷新按钮
        refresh_btn = QPushButton("刷新")
        refresh_btn.clicked.connect(self.refresh_position_data)
        date_layout.addWidget(refresh_btn)

        position_layout.addWidget(date_widget)

        # 创建主要指数Position表格
        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)
        self.main_label = QLabel("主要指数Position")
        main_layout.addWidget(self.main_label)

        self.main_table = QTableWidget()
        self.main_table.setColumnCount(3)
        self.main_table.setHorizontalHeaderLabels(["指数代码", "指数名称", "Position"])
        self.main_table.setColumnWidth(0, 80)   # 指数代码列
        self.main_table.setColumnWidth(1, 180)  # 指数名称列
        self.main_table.horizontalHeader().setStretchLastSection(True)
        # 启用排序功能
        self.main_table.setSortingEnabled(True)
        main_layout.addWidget(self.main_table)

        position_layout.addWidget(main_widget)

        return position_widget

    def create_analysis_tools_column(self):
        """创建分析工具列（空白区域）"""
        tools_column = QWidget()
        tools_column.setStyleSheet("background-color: #FFFBE6;")

        return tools_column

    def load_indices_position_data(self):
        """加载所有指数的position数据"""
        try:
            indices_data = {}
            # 获取指数策略目录
            indices_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), '指数策略', 'processed_data')

            # 遍历所有indicators文件
            for file in os.listdir(indices_dir):
                if file.endswith('_indicators.csv'):
                    file_path = os.path.join(indices_dir, file)
                    try:
                        df = pd.read_csv(file_path, encoding='utf-8-sig')
                        df['date'] = pd.to_datetime(df['date'])
                        df.set_index('date', inplace=True)

                        # 提取指数代码和名称
                        index_code = file.split('-')[0]
                        index_name = file.split('-')[1].replace('_indicators.csv', '')

                        indices_data[index_code] = {
                            'name': index_name,
                            'data': df[['POSITION']].copy() if 'POSITION' in df.columns else pd.DataFrame()
                        }
                    except Exception as e:
                        print(f"[ERROR] 读取指数文件 {file} 时出错: {e}")
                        continue

            return indices_data
        except Exception as e:
            print(f"[ERROR] 加载指数position数据时出错: {e}")
            return {}

    def update_position_signals(self, current_date):
        """更新主要指数Position信号显示"""
        try:
            # 加载指数数据
            indices_data = self.load_indices_position_data()
            if not indices_data:
                return

            current_dt = pd.to_datetime(current_date)

            # 获取昨天日期
            yesterday_dt = current_dt - pd.Timedelta(days=1)
            # 向前查找最近的交易日（最多查找7天）
            for i in range(7):
                test_date = current_dt - pd.Timedelta(days=i+1)
                if any(test_date in data['data'].index for data in indices_data.values() if not data['data'].empty):
                    yesterday_dt = test_date
                    break

            # 指定的主要指数代码
            main_indices_codes = ['980017', '930651', '399673', '000813', '931079', '000300', '000905', '000852']

            # 主要指数数据
            main_indices = []

            for index_code, index_info in indices_data.items():
                if index_info['data'].empty:
                    continue

                # 只处理主要指数
                if index_code not in main_indices_codes:
                    continue

                # 获取今天的position值
                today_position = None
                yesterday_position = None

                if current_dt in index_info['data'].index:
                    today_position = index_info['data'].loc[current_dt, 'POSITION']

                if yesterday_dt in index_info['data'].index:
                    yesterday_position = index_info['data'].loc[yesterday_dt, 'POSITION']

                # 只有今天有position值才显示
                if today_position is not None:
                    main_indices.append({
                        'code': index_code,
                        'name': index_info['name'],
                        'position': today_position,
                        'yesterday_position': yesterday_position
                    })

            # 更新主要指数表格
            self.update_main_position_table(main_indices, main_indices_codes)

        except Exception as e:
            import traceback
            print(f"[ERROR] 更新Position信号时出错: {e}")
            print(traceback.format_exc())

    def update_main_position_table(self, indices_data, sort_order):
        """更新主要指数Position表格"""
        try:
            self.main_table.setRowCount(len(indices_data))

            # 按指定顺序排列
            sorted_indices = sorted(indices_data, key=lambda x: sort_order.index(x['code']))

            for i, index_info in enumerate(sorted_indices):
                # 设置基本信息
                self.main_table.setItem(i, 0, SortableTableWidgetItem(index_info['code']))
                self.main_table.setItem(i, 1, SortableTableWidgetItem(index_info['name']))

                # 设置Position值
                position_value = index_info['position']
                if position_value is not None:
                    position_item = NumericTableWidgetItem(f"{position_value:.1f}")

                    # 应用颜色逻辑
                    today_pos = index_info.get('position')
                    yesterday_pos = index_info.get('yesterday_position')
                    if today_pos is not None and yesterday_pos is not None:
                        if today_pos >= 50 and yesterday_pos >= 50:
                            position_item.setForeground(QColor('orange'))  # 持续强势
                        elif today_pos <= 20 and yesterday_pos <= 20:
                            position_item.setForeground(QColor('green'))   # 持续弱势
                        elif yesterday_pos <= 20 and today_pos >= 50:
                            position_item.setForeground(QColor('red'))     # 转强信号

                    self.main_table.setItem(i, 2, position_item)
                else:
                    self.main_table.setItem(i, 2, NumericTableWidgetItem('-'))

        except Exception as e:
            print(f"[ERROR] 更新主要指数表格时出错: {e}")

    def init_date_list(self):
        """初始化日期列表"""
        try:
            # 生成最近30天的日期列表
            from datetime import datetime, timedelta
            current_date = datetime.now()
            dates = []

            for i in range(30):
                date = current_date - timedelta(days=i)
                date_str = date.strftime('%Y-%m-%d')
                dates.append(date_str)

            self.date_combo.addItems(dates)
            print(f"[INFO] 初始化日期列表完成，共{len(dates)}个日期")

        except Exception as e:
            print(f"[ERROR] 初始化日期列表失败: {e}")

    def on_date_changed(self, date_str):
        """日期改变事件处理"""
        if date_str:
            try:
                self.update_position_signals(date_str)
                print(f"[INFO] 切换到日期: {date_str}")
            except Exception as e:
                print(f"[ERROR] 切换日期失败: {e}")

    def refresh_position_data(self):
        """刷新Position数据"""
        try:
            current_date = self.date_combo.currentText()
            if current_date:
                self.update_position_signals(current_date)
                print(f"[INFO] 刷新Position数据完成，日期: {current_date}")
            else:
                print("[WARN] 没有选择日期")
        except Exception as e:
            print(f"[ERROR] 刷新Position数据失败: {e}")

    def handle_resize_timeout(self):
        """窗口尺寸调整节流后的回调"""
        try:
            self.update_chart_sizes()
        except Exception as e:
            print(f"[WARN] 延迟更新图表尺寸失败: {e}")

    def update_chart_sizes(self):
        """更新图表尺寸"""
        if not hasattr(self, 'chart_widgets') or not self.chart_widgets:
            return

        try:
            # 计算可用空间
            available_height = self.height() - 50
            available_width = int((self.width() * 0.5) - 50)  # 中间50%宽度

            # 更新图表尺寸
            chart_height = max(280, available_height // 2 - 20)
            chart_width = max(350, available_width // 2 - 20)

            for widget in self.chart_widgets.values():
                widget.setMinimumHeight(chart_height)
                widget.setMinimumWidth(chart_width)
                widget.updateGeometry()

        except Exception as e:
            print(f"[WARN] 更新图表尺寸时出错: {e}")

    def resizeEvent(self, event):
        """窗口尺寸改变事件"""
        super().resizeEvent(event)
        if hasattr(self, 'resize_debounce_timer'):
            self.resize_debounce_timer.start(240)

def main():
    print("[INFO] 启动指数观察看板...")

    try:
        app = QApplication(sys.argv)

        # 设置应用程序图标和名称
        app.setApplicationName("指数观察看板")
        app.setApplicationVersion("1.0")

        print("[INFO] 创建主窗口...")
        # 创建主窗口
        window = IndexObservationDashboard()
        print("[INFO] 显示主窗口...")
        window.show()

        print("[INFO] 进入主事件循环...")
        sys.exit(app.exec())

    except Exception as e:
        import traceback
        print(f"[ERROR] 程序启动失败: {e}")
        print(traceback.format_exc())

if __name__ == '__main__':
    main()
