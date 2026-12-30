import os
import sys
import time
import threading
from contextlib import suppress
from collections import OrderedDict
import pandas as pd
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                            QHBoxLayout, QListWidget, QLabel, QSplitter, 
                            QComboBox, QLineEdit, QListWidgetItem, QScrollArea,
                            QTableWidget, QTableWidgetItem, QHeaderView,
                            QDialog, QCheckBox, QPushButton, QGroupBox, QSizePolicy,
                            QRadioButton, QButtonGroup, QGridLayout, QToolButton, QStyle,
                            QMessageBox)
from PyQt6.QtCore import Qt, QRect, QSettings, QTimer, QCoreApplication, QSize, QDate
from PyQt6.QtGui import QColor, QScreen
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.dates as mdates
import numpy as np
import warnings

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Use direct import for utils, assuming it's findable via sys.path modification
from utils.market_indicators import MarketIndicators
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from font_config import ensure_chinese_font
from ui_scaling import apply_screen_scaling

# 自定义工具栏样式，让缩放/平移等按钮在按下时有明显高亮
def apply_toolbar_style(toolbar):
    toolbar.setStyleSheet("""
        QToolBar {
            background-color: #FFFBE6;
            border: none;
        }
        QToolButton {
            background: transparent;
        }
        QToolButton:hover {
            background: #FFEFD5;
        }
        QToolButton:checked {
            background: #FFD54F;
            border: 1px solid #F57C00;
            border-radius: 3px;
        }
    """)

def add_liquidity_ratio_reference_lines(ax, levels=(20, 60, 80)):
    """在趋势流动性比例图上添加参考横线（如 20/60/80）。"""
    if ax is None:
        return
    try:
        style_map = {
            20: {"color": "#1565C0", "alpha": 0.55},  # 低位
            60: {"color": "#FB8C00", "alpha": 0.55},  # 中位
            80: {"color": "#C62828", "alpha": 0.55},  # 高位
        }
        for level in levels:
            style = style_map.get(level, {"color": "#546E7A", "alpha": 0.45})
            ax.axhline(
                y=level,
                color=style["color"],
                linestyle="--",
                linewidth=1.0,
                alpha=style["alpha"],
                zorder=0.6,
                label="_nolegend_",
            )
            ax.text(
                0.995,
                level,
                f"{level}%",
                transform=ax.get_yaxis_transform(),  # x: axes coords, y: data coords
                ha="right",
                va="bottom",
                fontsize=9,
                color=style["color"],
                alpha=0.85,
            )
    except Exception as e:
        print(f"添加流动性比例参考线失败: {e}")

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

class PercentageTableWidgetItem(SortableTableWidgetItem):
    """百分比格式的表格项，支持 12.3%、↑12.3%、↓12.3% 等格式"""
    def __init__(self, text):
        # 提取数值用于排序
        try:
            # 移除箭头和百分号，提取数值
            clean_text = text.replace('↑', '').replace('↓', '').replace('%', '')
            sort_value = float(clean_text)
        except (ValueError, AttributeError):
            sort_value = 0.0
        super().__init__(text, sort_value)

class AmountTableWidgetItem(SortableTableWidgetItem):
    """金额格式的表格项，支持 123.4亿 等格式"""
    def __init__(self, text):
        # 提取数值用于排序
        try:
            clean_text = text.replace('亿', '')
            sort_value = float(clean_text)
        except (ValueError, AttributeError):
            sort_value = 0.0
        super().__init__(text, sort_value)

class RankChangeTableWidgetItem(SortableTableWidgetItem):
    """排名变化格式的表格项，支持 +3、-2、新、0 等格式"""
    def __init__(self, text):
        # 转换为数值用于排序：新=1000（最大），正数为正，负数为负，0为0
        try:
            if text == '新':
                sort_value = 1000  # 新上榜排在最前
            elif text.startswith('+'):
                sort_value = int(text[1:])  # 正数提升
            elif text.startswith('-'):
                sort_value = -int(text[1:])  # 负数下降
            elif text == '0':
                sort_value = 0
            else:
                sort_value = int(text)
        except (ValueError, AttributeError):
            sort_value = -999  # 无效值排在最后
        super().__init__(text, sort_value)

class CodeNameTableWidgetItem(SortableTableWidgetItem):
    """代码名称格式的表格项，支持 🔥000001 - 平安银行 (15) 等格式"""
    def __init__(self, text):
        # 提取股票代码用于排序
        try:
            # 移除标记符号，提取代码部分
            clean_text = text.replace('🔥', '').replace('  ', '').strip()
            if ' - ' in clean_text:
                code_part = clean_text.split(' - ')[0].strip()
                sort_value = code_part
            else:
                sort_value = clean_text
        except (ValueError, AttributeError):
            sort_value = text
        super().__init__(text, sort_value)

class DurationTableWidgetItem(SortableTableWidgetItem):
    """持续天数格式的表格项，支持 15天、空字符串 等格式"""
    def __init__(self, text):
        # 提取天数用于排序
        try:
            if text and '天' in text:
                sort_value = int(text.replace('天', ''))
            else:
                sort_value = 0  # 空字符串为0天
        except (ValueError, AttributeError):
            sort_value = 0
        super().__init__(text, sort_value)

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

class ModuleSelectionDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("选择显示模块")
        self.setStyleSheet("""
            QDialog, QGroupBox {
                background-color: #FFFBE6;
            }
            QCheckBox {
                color: black;
            }
            QPushButton {
                background-color: #E0E0E0;
                border: 1px solid #A0A0A0;
                padding: 5px;
                min-width: 80px;
            }
            QPushButton:hover {
                background-color: #D0D0D0;
            }
        """)
        
        layout = QVBoxLayout(self)
        
        # 创建模块选择组
        group_box = QGroupBox("可用模块")
        group_layout = QVBoxLayout()
        
        # 添加各个模块的复选框（移除日期选择器和持续天数图）
        self.trend_chart_cb = QCheckBox("趋势个股流动性图表")
        self.industry_rank_cb = QCheckBox("行业排名")
        self.stock_list_cb = QCheckBox("个股列表")
        self.history_chart_cb = QCheckBox("历史排名走势")
        self.kline_chart_cb = QCheckBox("指数Position信号")
        
        # 默认全选
        for cb in [self.trend_chart_cb, self.industry_rank_cb, 
                  self.stock_list_cb, self.history_chart_cb, 
                  self.kline_chart_cb]:
            cb.setChecked(True)
            group_layout.addWidget(cb)
        
        group_box.setLayout(group_layout)
        layout.addWidget(group_box)
        
        # 添加按钮
        button_layout = QHBoxLayout()
        ok_button = QPushButton("确定")
        cancel_button = QPushButton("取消")
        
        ok_button.clicked.connect(self.accept)
        cancel_button.clicked.connect(self.reject)
        
        button_layout.addWidget(ok_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)
    
    def get_selected_modules(self):
        """返回选中的模块列表"""
        return {
            'trend_chart': self.trend_chart_cb.isChecked(),
            'date_selector': True,  # 日期选择器始终为True
            'industry_rank': self.industry_rank_cb.isChecked(),
            'stock_list': self.stock_list_cb.isChecked(),
            'history_chart': self.history_chart_cb.isChecked(),
            'kline_chart': self.kline_chart_cb.isChecked()
        }

class DataExportDialog(QDialog):
    """数据导出选择对话框"""
    def __init__(self, parent=None, available_data=None):
        super().__init__(parent)
        self.setWindowTitle("数据导出")
        self.setStyleSheet("""
            QDialog, QGroupBox {
                background-color: #FFFBE6;
            }
            QCheckBox, QRadioButton {
                color: black;
                margin: 2px;
            }
            QPushButton {
                background-color: #E0E0E0;
                border: 1px solid #A0A0A0;
                padding: 5px;
                min-width: 80px;
            }
            QPushButton:hover {
                background-color: #D0D0D0;
            }
        """)
        
        self.available_data = available_data or {}
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout(self)
        
        # 数据类型选择组
        data_group = QGroupBox("选择要导出的数据")
        data_layout = QVBoxLayout()
        
        self.data_checkboxes = {}
        
        # 行业排名数据
        if self.available_data.get('industry_ranking', False):
            self.data_checkboxes['industry_ranking'] = QCheckBox("当前日期行业排名数据")
            self.data_checkboxes['industry_ranking'].setChecked(True)
            data_layout.addWidget(self.data_checkboxes['industry_ranking'])
        
        # 趋势流动性比例数据
        if self.available_data.get('trend_liquidity_ratio', False):
            self.data_checkboxes['trend_liquidity_ratio'] = QCheckBox("趋势流动性比例历史数据")
            self.data_checkboxes['trend_liquidity_ratio'].setChecked(True)
            data_layout.addWidget(self.data_checkboxes['trend_liquidity_ratio'])
            
        # 趋势流动性金额数据
        if self.available_data.get('trend_liquidity_data', False):
            self.data_checkboxes['trend_liquidity_data'] = QCheckBox("趋势流动性金额历史数据")
            self.data_checkboxes['trend_liquidity_data'].setChecked(True)
            data_layout.addWidget(self.data_checkboxes['trend_liquidity_data'])
            
        # 趋势行业数量数据
        if self.available_data.get('trend_industry_count', False):
            self.data_checkboxes['trend_industry_count'] = QCheckBox("趋势行业数量历史数据")
            self.data_checkboxes['trend_industry_count'].setChecked(True)
            data_layout.addWidget(self.data_checkboxes['trend_industry_count'])
            
        # 启动突破个股数量数据
        if self.available_data.get('startup_breakthrough_count', False):
            self.data_checkboxes['startup_breakthrough_count'] = QCheckBox("启动突破个股数量历史数据")
            self.data_checkboxes['startup_breakthrough_count'].setChecked(True)
            data_layout.addWidget(self.data_checkboxes['startup_breakthrough_count'])
            
        # 个股列表数据
        if self.available_data.get('stock_list', False):
            self.data_checkboxes['stock_list'] = QCheckBox("当前日期个股列表数据")
            self.data_checkboxes['stock_list'].setChecked(True)
            data_layout.addWidget(self.data_checkboxes['stock_list'])
        
        data_group.setLayout(data_layout)
        layout.addWidget(data_group)
        
        # 导出格式选择组
        format_group = QGroupBox("导出格式")
        format_layout = QVBoxLayout()
        
        self.format_group = QButtonGroup()
        self.csv_radio = QRadioButton("CSV格式 (推荐)")
        self.excel_radio = QRadioButton("Excel格式")
        
        self.csv_radio.setChecked(True)
        self.format_group.addButton(self.csv_radio)
        self.format_group.addButton(self.excel_radio)
        
        format_layout.addWidget(self.csv_radio)
        format_layout.addWidget(self.excel_radio)
        format_group.setLayout(format_layout)
        layout.addWidget(format_group)
        
        # 导出选项组
        options_group = QGroupBox("导出选项")
        options_layout = QVBoxLayout()
        
        self.separate_files_cb = QCheckBox("分别保存为独立文件")
        self.separate_files_cb.setChecked(False)
        self.include_charts_cb = QCheckBox("包含图表截图 (仅Excel)")
        self.include_charts_cb.setChecked(False)
        
        options_layout.addWidget(self.separate_files_cb)
        options_layout.addWidget(self.include_charts_cb)
        options_group.setLayout(options_layout)
        layout.addWidget(options_group)
        
        # 按钮
        button_layout = QHBoxLayout()
        self.export_button = QPushButton("导出")
        self.cancel_button = QPushButton("取消")
        
        self.export_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        
        button_layout.addWidget(self.export_button)
        button_layout.addWidget(self.cancel_button)
        layout.addLayout(button_layout)
        
        # 连接信号
        self.excel_radio.toggled.connect(self.on_format_changed)
        self.on_format_changed()
        
    def on_format_changed(self):
        """格式改变时的处理"""
        self.include_charts_cb.setEnabled(self.excel_radio.isChecked())
        
    def get_selected_data_types(self):
        """获取选中的数据类型"""
        selected = []
        for data_type, checkbox in self.data_checkboxes.items():
            if checkbox.isChecked():
                selected.append(data_type)
        return selected
        
    def get_export_format(self):
        """获取导出格式"""
        return 'excel' if self.excel_radio.isChecked() else 'csv'
        
    def should_separate_files(self):
        """是否分别保存为独立文件"""
        return self.separate_files_cb.isChecked()
        
    def should_include_charts(self):
        """是否包含图表"""
        return self.include_charts_cb.isChecked() and self.excel_radio.isChecked()

class ChartWindow(QMainWindow):
    """单独的图表窗口"""
    def __init__(self, title, figure_data, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.bg_color = "#FFFBE6"
        
        # 保存父窗口引用
        self.parent_window = parent
        
        # 创建主窗口部件
        main_widget = QWidget()
        main_widget.setStyleSheet(f"background-color: {self.bg_color};")
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        
        # 创建水平布局以放置图表和日期信息
        h_layout = QHBoxLayout()
        
        # 创建左侧图表区域的垂直布局
        chart_layout = QVBoxLayout()
        
        # 创建新的Figure和Canvas
        self.figure = Figure(figsize=(12, 8))
        self.figure.set_facecolor(self.bg_color)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet(f"background-color: {self.bg_color};")
        self.toolbar = NavigationToolbar(self.canvas, self)
        apply_toolbar_style(self.toolbar)
        
        # 添加到图表布局
        chart_layout.addWidget(self.toolbar)
        chart_layout.addWidget(self.canvas)
        
        # 创建右侧日期信息面板
        date_info_widget = QWidget()
        date_info_widget.setStyleSheet(f"background-color: {self.bg_color};")
        date_info_layout = QVBoxLayout(date_info_widget)
        date_info_widget.setMaximumWidth(200)
        
        # 添加日期标签
        date_info_layout.addWidget(QLabel("日期信息"))
        self.start_date_label = QLabel("起始日期: ")
        self.end_date_label = QLabel("终止日期: ")
        date_info_layout.addWidget(self.start_date_label)
        date_info_layout.addWidget(self.end_date_label)
        
        # 添加发送到回测系统的按钮
        self.send_to_backtest_btn = QPushButton("发送到回测系统")
        self.send_to_backtest_btn.clicked.connect(self.send_dates_to_backtest)
        date_info_layout.addWidget(self.send_to_backtest_btn)
        
        date_info_layout.addStretch()
        
        # 将图表和日期信息添加到水平布局
        h_layout.addLayout(chart_layout)
        h_layout.addWidget(date_info_widget)
        
        # 将水平布局添加到主布局
        layout.addLayout(h_layout)
        
        # 复制图表数据
        self.figure_data = figure_data
        self.plot_data()
        
        # 设置窗口大小
        screen = QApplication.primaryScreen().geometry()
        self.resize(int(screen.width() * 0.8), int(screen.height() * 0.8))
        
        # 添加十字线功能
        self.crosshair_visible = False
        self.horizontal_line = None
        self.vertical_line = None
        self.text_annotation = None
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('axes_enter_event', self.on_axes_enter)
        self.canvas.mpl_connect('axes_leave_event', self.on_axes_leave)
        
        # 连接放大缩小事件
        self.canvas.mpl_connect('draw_event', self.on_draw)
        
    def send_dates_to_backtest(self):
        """将当前显示的日期范围发送到指数回测系统"""
        try:
            # 获取当前日期范围
            start_date = self.start_date_label.text().replace("起始日期: ", "")
            end_date = self.end_date_label.text().replace("终止日期: ", "")
            
            if not start_date or not end_date:
                print("无法获取有效的日期范围")
                return
                
            # 找到主应用窗口
            main_app = self.find_main_app_window()
            if not main_app:
                print("无法找到主应用窗口")
                return
                
            # 发送日期到回测系统
            success = main_app.send_dates_to_backtest(start_date, end_date)
            
            if success:
                # 创建一个小弹窗提示用户操作成功
                from PyQt6.QtWidgets import QMessageBox
                QMessageBox.information(self, "操作成功", f"已将日期范围 {start_date} 至 {end_date} 发送到回测系统")
            
        except Exception as e:
            import traceback
            print(f"发送日期到回测系统时出错: {e}")
            print(traceback.format_exc())
            
    def find_main_app_window(self):
        """查找主应用窗口"""
        # 如果有直接的父窗口引用，检查是否为MarketStructureViewer
        if self.parent_window and hasattr(self.parent_window, 'send_dates_to_backtest'):
            return self.parent_window
            
        # 否则查找应用程序中的所有顶级窗口
        from PyQt6.QtWidgets import QApplication
        for widget in QApplication.topLevelWidgets():
            # 查找名为TradeSystemMain的窗口
            if widget.__class__.__name__ == 'TradeSystemMain':
                return widget
                
        return None
    
    def on_axes_enter(self, event):
        """鼠标进入坐标轴区域时显示十字线"""
        self.crosshair_visible = True
        
    def on_axes_leave(self, event):
        """鼠标离开坐标轴区域时隐藏十字线"""
        self.crosshair_visible = False
        self.remove_crosshair()
        self.canvas.draw_idle()
        
    def on_mouse_move(self, event):
        """处理鼠标移动事件，更新十字线位置"""
        if not event.inaxes or not self.crosshair_visible:
            return
            
        ax = event.inaxes
        x, y = event.xdata, event.ydata
        
        # 移除旧的十字线
        self.remove_crosshair()
        
        # 绘制新的十字线
        self.horizontal_line = ax.axhline(y=y, color='gray', linestyle='--', alpha=0.5, zorder=1)
        self.vertical_line = ax.axvline(x=x, color='gray', linestyle='--', alpha=0.5, zorder=1)
        
        # 添加坐标文本
        # 获取数据点的实际值
        data_value = None
        date_str = None
        
        # 尝试获取日期和数据值
        for label, data in self.figure_data.items():
            if 'format_date' in data:
                try:
                    date_str = data['format_date'](x, None)
                except:
                    date_str = ""
                    
            # 尝试找到最接近的数据点
            if 'x' in data and 'y' in data:
                x_data = data['x']
                y_data = data['y']
                if len(x_data) > 0:
                    # 找到最接近的x索引
                    idx = min(max(0, int(round(x))), len(x_data)-1)
                    if 0 <= idx < len(y_data):
                        data_value = y_data[idx]
                        break
        
        # 创建注释文本
        text = f"日期: {date_str}\n值: {data_value:.2f}" if data_value is not None else f"x: {x:.2f}, y: {y:.2f}"
        
        # 确定文本位置（避免超出图表边界）
        bbox = ax.get_position()
        fig_width, fig_height = self.figure.get_size_inches() * self.figure.dpi
        
        # 计算相对位置
        rel_x = event.x / fig_width
        rel_y = event.y / fig_height
        
        # 根据鼠标位置调整文本位置
        if rel_x > 0.5:
            # 鼠标在右侧，文本放左侧
            text_x = x - (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.15
            ha = 'right'
        else:
            # 鼠标在左侧，文本放右侧
            text_x = x + (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.02
            ha = 'left'
            
        if rel_y > 0.5:
            # 鼠标在上方，文本放下方
            text_y = y - (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.1
            va = 'top'
        else:
            # 鼠标在下方，文本放上方
            text_y = y + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02
            va = 'bottom'
        
        self.text_annotation = ax.text(text_x, text_y, text, 
                                      bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
                                      ha=ha, va=va, fontsize=9)
                                      
        self.canvas.draw_idle()
    
    def on_draw(self, event):
        """图表重绘时更新日期范围信息"""
        self.update_date_range()
    
    def update_date_range(self):
        """更新日期范围标签"""
        try:
            # 获取当前坐标轴
            ax = self.figure.axes[0]
            if not ax:
                return
                
            # 获取当前x轴显示范围
            x_min, x_max = ax.get_xlim()
            
            # 将x轴范围转换为日期字符串
            start_date_str = ""
            end_date_str = ""
            
            # 获取格式化日期的函数
            format_date_func = None
            for label, data in self.figure_data.items():
                if 'format_date' in data:
                    format_date_func = data['format_date']
                    break
            
            if format_date_func:
                try:
                    start_date_str = format_date_func(x_min, None)
                    end_date_str = format_date_func(x_max, None)
                except Exception as e:
                    print(f"转换日期时出错: {e}")
            
            # 更新标签
            if start_date_str:
                self.start_date_label.setText(f"起始日期: {start_date_str}")
            if end_date_str:
                self.end_date_label.setText(f"终止日期: {end_date_str}")
        except Exception as e:
            import traceback
            print(f"更新日期范围时出错: {e}")
            print(traceback.format_exc())
            
    def remove_crosshair(self):
        """移除十字线和注释"""
        if self.horizontal_line:
            self.horizontal_line.remove()
            self.horizontal_line = None
        if self.vertical_line:
            self.vertical_line.remove()
            self.vertical_line = None
        if self.text_annotation:
            self.text_annotation.remove()
            self.text_annotation = None
        
    def plot_data(self):
        """绘制图表"""
        # 清除旧图
        self.figure.clear()
        
        # 创建子图并绘制数据
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(self.bg_color)
        
        # 绘制数据
        if isinstance(self.figure_data, dict):
            for label, data in self.figure_data.items():
                if data.get('is_duration_chart'):  # 特殊处理持续天数图表
                    df = data['data']
                    industries = data['industries']
                    colors = plt.cm.tab20(np.linspace(0, 1, len(industries)))
                    
                    for industry, color in zip(industries, colors):
                        industry_data = df[df['industry'] == industry]
                        
                        # 绘制所有数据点（透明度较低）
                        ax.plot(industry_data['trading_day'], industry_data['duration'],
                               color=color, alpha=0.3, linewidth=1)
                        
                        # 绘制TOP3部分（透明度较高）
                        top3_data = industry_data[industry_data['is_top3']]
                        if not top3_data.empty:
                            ax.plot(top3_data['trading_day'], top3_data['duration'],
                                   color=color, alpha=0.8, linewidth=2.5,
                                   label=f"{industry}")
                else:
                    # 原有的绘图代码
                    if 'x' in data and 'y' in data:
                        # 检查是否是柱状图
                        if data.get('bar', False):
                            # 绘制柱状图
                            ax.bar(data['x'], data['y'], 
                                  color=data.get('color', 'blue'),
                                  alpha=0.7)
                        else:
                            # 绘制线图
                            ax.plot(data['x'], data['y'], 
                                   color=data.get('color', 'blue'),
                                   linewidth=data.get('linewidth', 1.5))
                        
                        # 如果有标记点
                        if 'current_point' in data:
                            x, y = data['current_point']
                            ax.scatter([x], [y], color='red', s=50, zorder=5)
                            if 'annotation' in data:
                                ax.annotate(data['annotation'], 
                                          (x, y),
                                          xytext=(0, 5),
                                          textcoords='offset points',
                                          ha='center',
                                          color='red')
                    # 特殊处理涨跌停数据（有两条线）
                    elif 'x' in data and 'y_up' in data:
                        # 绘制涨停线
                        ax.plot(data['x'], data['y_up'], 
                               color=data.get('color_up', 'red'),
                               linewidth=data.get('linewidth', 1.5),
                               label='涨停')
                        
                        # 绘制跌停线（如果有的话）
                        if 'y_down' in data:
                            ax.plot(data['x'], data['y_down'], 
                                   color=data.get('color_down', 'green'),
                                   linewidth=data.get('linewidth', 1.5),
                                   label='跌停')
                        
                        # 如果有标记点
                        if 'current_point' in data:
                            x, y = data['current_point']
                            ax.scatter([x], [y], color='red', s=50, zorder=5)
                            if 'annotation' in data:
                                ax.annotate(data['annotation'], 
                                          (x, y),
                                          xytext=(0, 5),
                                          textcoords='offset points',
                                          ha='center',
                                          color='red')
            
            # 设置标题和标签
            ax.set_title(self.windowTitle(), pad=10, fontsize=12)
            if 'ylabel' in data:
                ax.set_ylabel(data['ylabel'], fontsize=10)
            
            # 设置网格
            ax.grid(True, linestyle='--', alpha=0.3)

            # 趋势流动性比例图：添加 20/60/80 参考线
            try:
                if any('流动性比例' in str(label) for label in self.figure_data.keys()):
                    add_liquidity_ratio_reference_lines(ax)
            except Exception as e:
                print(f"添加流动性比例参考线失败: {e}")
            
            # 设置x轴格式化函数
            if 'format_date' in data:
                ax.xaxis.set_major_formatter(plt.FuncFormatter(data['format_date']))
                ax.tick_params(axis='x', rotation=45)
            
            # 如果有图例，则显示 - 但仅对持续天数图表等需要图例的情况
            if ax.get_legend_handles_labels()[0]:  # 如果有图例项
                # 检查是否为持续天数图表
                has_duration_chart = False
                for d in self.figure_data.values():
                    if d.get('is_duration_chart'):
                        has_duration_chart = True
                        break
                
                if has_duration_chart:
                    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 调整布局 - 使用固定布局参数，配合滚动区域
        self.figure.subplots_adjust(left=0.08, right=0.95, top=0.96, bottom=0.08, hspace=0.4)
        self.canvas.draw()
        
        # 初始更新日期范围
        self.update_date_range()


class CombinedChartWindow(QMainWindow):
    """组合图表窗口：主图和副图"""
    def __init__(self, title, main_data, sub_data, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.bg_color = "#FFFBE6"
        
        # 保存父窗口引用
        self.parent_window = parent
        
        # 保存图表数据
        self.main_data = main_data  # 主图数据（趋势流动性比例+KAMA）
        self.sub_data = sub_data    # 副图数据（MACD）
        
        # 创建主窗口部件
        main_widget = QWidget()
        main_widget.setStyleSheet(f"background-color: {self.bg_color};")
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        
        # 创建水平布局以放置图表和日期信息
        h_layout = QHBoxLayout()
        
        # 创建左侧图表区域的垂直布局
        chart_layout = QVBoxLayout()
        
        # 创建新的Figure和Canvas
        self.figure = Figure(figsize=(12, 10), dpi=100)
        self.figure.set_facecolor(self.bg_color)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet(f"background-color: {self.bg_color};")
        self.toolbar = NavigationToolbar(self.canvas, self)
        apply_toolbar_style(self.toolbar)
        
        # 添加到图表布局
        chart_layout.addWidget(self.toolbar)
        chart_layout.addWidget(self.canvas)
        
        # 创建右侧日期信息面板
        date_info_widget = QWidget()
        date_info_widget.setStyleSheet(f"background-color: {self.bg_color};")
        date_info_layout = QVBoxLayout(date_info_widget)
        date_info_widget.setMaximumWidth(200)
        
        # 添加日期标签
        date_info_layout.addWidget(QLabel("日期信息"))
        self.start_date_label = QLabel("起始日期: ")
        self.end_date_label = QLabel("终止日期: ")
        date_info_layout.addWidget(self.start_date_label)
        date_info_layout.addWidget(self.end_date_label)
        
        # 添加发送到回测系统的按钮
        self.send_to_backtest_btn = QPushButton("发送到回测系统")
        self.send_to_backtest_btn.clicked.connect(self.send_dates_to_backtest)
        date_info_layout.addWidget(self.send_to_backtest_btn)
        
        date_info_layout.addStretch()
        
        # 将图表和日期信息添加到水平布局
        h_layout.addLayout(chart_layout)
        h_layout.addWidget(date_info_widget)
        
        # 将水平布局添加到主布局
        layout.addLayout(h_layout)
        
        # 绘制图表
        self.plot_combined_data()
        
        # 设置窗口大小
        screen = QApplication.primaryScreen().geometry()
        self.resize(int(screen.width() * 0.8), int(screen.height() * 0.8))
        
        # 添加十字线功能
        self.crosshair_visible = False
        self.horizontal_line = None
        self.vertical_line = None
        self.text_annotation = None
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('axes_enter_event', self.on_axes_enter)
        self.canvas.mpl_connect('axes_leave_event', self.on_axes_leave)
        
        # 连接放大缩小事件
        self.canvas.mpl_connect('draw_event', self.on_draw)

    def plot_combined_data(self):
        """绘制组合图表"""
        # 清除旧图
        self.figure.clear()
        
        # 创建主图和副图 (2:1比例)
        gs = self.figure.add_gridspec(2, 1, height_ratios=[2, 1], hspace=0.3)
        
        # 主图：趋势流动性比例+KAMA
        self.ax_main = self.figure.add_subplot(gs[0])
        self.ax_main.set_title('趋势流动性比例 & KAMA', fontsize=12, pad=10)
        self.ax_main.set_facecolor(self.bg_color)
        
        # 副图：MACD (与主图共享X轴实现联动)
        self.ax_sub = self.figure.add_subplot(gs[1], sharex=self.ax_main)
        self.ax_sub.set_title('MACD', fontsize=12, pad=10)
        self.ax_sub.set_facecolor(self.bg_color)
        
        # 收集所有数据的Y值用于自动调整Y轴
        all_main_y_values = []
        all_sub_y_values = []
        
        # 绘制主图数据
        if isinstance(self.main_data, dict):
            for label, data in self.main_data.items():
                if 'x' in data and 'y' in data:
                    self.ax_main.plot(data['x'], data['y'], 
                                   color=data.get('color', 'blue'),
                                   linewidth=data.get('linewidth', 1.5),
                                   label=label)
                    
                    # 收集Y值用于自动调整
                    all_main_y_values.extend(data['y'])
                    
                    # 如果有标记点
                    if 'current_point' in data:
                        x, y = data['current_point']
                        self.ax_main.scatter([x], [y], color='red', s=50, zorder=5)
                        if 'annotation' in data:
                            self.ax_main.annotate(data['annotation'], 
                                              (x, y),
                                              xytext=(0, 5),
                                              textcoords='offset points',
                                              ha='center',
                                              color='red')
        
        # 绘制副图数据
        if isinstance(self.sub_data, dict):
            for label, data in self.sub_data.items():
                if 'x' in data and 'y' in data:
                    # 收集Y值用于自动调整
                    all_sub_y_values.extend(data['y'])
                    
                    # 检查是否是柱状图
                    if data.get('bar', False):
                        # 绘制柱状图
                        colors = ['green' if v >= 0 else 'red' for v in data['y']]
                        self.ax_sub.bar(data['x'], data['y'], 
                                      color=colors,
                                      alpha=0.7,
                                      width=0.8)
                    else:
                        # 绘制线图
                        self.ax_sub.plot(data['x'], data['y'], 
                                       color=data.get('color', 'blue'),
                                       linewidth=data.get('linewidth', 1.5),
                                       label=label)
                    
                    # 如果有标记点
                    if 'current_point' in data:
                        x, y = data['current_point']
                        self.ax_sub.scatter([x], [y], color='red', s=50, zorder=5)
                        if 'annotation' in data:
                            self.ax_sub.annotate(data['annotation'], 
                                              (x, y),
                                              xytext=(0, 5),
                                              textcoords='offset points',
                                              ha='center',
                                              color='red')
        
        # 自动调整Y轴范围，确保最高点和最低点都能看清楚
        self.auto_adjust_y_axes(all_main_y_values, all_sub_y_values)
        
        # 设置图表属性
        self.ax_main.legend()
        self.ax_main.grid(True, alpha=0.3)
        self.ax_main.set_ylabel('比例(%)')
        add_liquidity_ratio_reference_lines(self.ax_main)
        
        self.ax_sub.legend()
        self.ax_sub.grid(True, alpha=0.3)
        self.ax_sub.set_ylabel('MACD')
        self.ax_sub.set_xlabel('时间')
        
        # 隐藏主图的X轴标签（因为副图会显示）
        self.ax_main.tick_params(axis='x', labelbottom=False)
        
        # 设置时间轴格式化函数
        self.setup_time_axis_formatting()
        
        # 连接缩放事件以实现联动
        self.ax_main.callbacks.connect('xlim_changed', self.on_xlim_changed)
        self.ax_sub.callbacks.connect('xlim_changed', self.on_xlim_changed)
        
        # 调整布局
        self.figure.tight_layout()
        self.canvas.draw()
        
        # 初始更新日期范围
        self.update_date_range()

    def auto_adjust_y_axes(self, main_y_values, sub_y_values):
        """自动调整Y轴范围，确保最高点和最低点都能看清楚"""
        try:
            # 主图Y轴调整
            if main_y_values:
                main_min = min(main_y_values)
                main_max = max(main_y_values)
                main_range = main_max - main_min
                main_margin = main_range * 0.1  # 10%边距
                
                self.ax_main.set_ylim(main_min - main_margin, main_max + main_margin)
            
            # 副图Y轴调整
            if sub_y_values:
                sub_min = min(sub_y_values)
                sub_max = max(sub_y_values)
                sub_range = sub_max - sub_min
                sub_margin = sub_range * 0.1  # 10%边距
                
                self.ax_sub.set_ylim(sub_min - sub_margin, sub_max + sub_margin)
                
        except Exception as e:
            print(f"Y轴自动调整时出错: {e}")

    def setup_time_axis_formatting(self):
        """设置时间轴格式化"""
        try:
            # 为副图设置时间轴格式化（主图X轴标签已隐藏）
            if hasattr(self, 'main_data') and isinstance(self.main_data, dict):
                # 查找第一个有format_date函数的数据集
                for label, data in self.main_data.items():
                    if 'format_date' in data:
                        # 设置X轴格式化函数
                        def format_func(x, pos):
                            return data['format_date'](x, pos)
                        
                        from matplotlib.ticker import FuncFormatter
                        self.ax_sub.xaxis.set_major_formatter(FuncFormatter(format_func))
                        
                        # 自动旋转X轴标签以避免重叠
                        self.figure.autofmt_xdate(rotation=45)
                        break
                        
        except Exception as e:
            print(f"时间轴格式化设置时出错: {e}")

    def on_xlim_changed(self, ax):
        """X轴范围改变时的回调函数，实现联动缩放"""
        try:
            if not hasattr(self, '_updating_xlim'):
                self._updating_xlim = True
                
                # 获取当前改变的轴的X范围
                xlim = ax.get_xlim()
                
                # 同步到另一个轴
                if ax == self.ax_main:
                    self.ax_sub.set_xlim(xlim)
                elif ax == self.ax_sub:
                    self.ax_main.set_xlim(xlim)
                
                # 重新绘制
                self.canvas.draw_idle()
                
                delattr(self, '_updating_xlim')
                
        except Exception as e:
            print(f"X轴联动时出错: {e}")
            if hasattr(self, '_updating_xlim'):
                delattr(self, '_updating_xlim')

    def on_mouse_move(self, event):
        """鼠标移动事件"""
        # 十字线功能（简化版）
        pass

    def on_axes_enter(self, event):
        """鼠标进入图表区域"""
        pass

    def on_axes_leave(self, event):
        """鼠标离开图表区域"""
        pass

    def on_draw(self, event):
        """绘制完成事件"""
        pass

    def update_date_range(self):
        """更新日期范围显示"""
        # 获取数据的日期范围
        start_date = "N/A"
        end_date = "N/A"
        
        try:
            # 从主图数据获取日期范围
            if isinstance(self.main_data, dict):
                for label, data in self.main_data.items():
                    if 'format_date' in data and 'x' in data and len(data['x']) > 0:
                        start_date = data['format_date'](0, None)
                        end_date = data['format_date'](len(data['x'])-1, None)
                        break
        except:
            pass
        
        self.start_date_label.setText(f"起始日期: {start_date}")
        self.end_date_label.setText(f"终止日期: {end_date}")

    def send_dates_to_backtest(self):
        """发送日期到回测系统"""
        if self.parent_window:
            try:
                # 获取日期范围
                start_date = None
                end_date = None
                
                if isinstance(self.main_data, dict):
                    for label, data in self.main_data.items():
                        if 'format_date' in data and 'x' in data and len(data['x']) > 0:
                            start_date = data['format_date'](0, None)
                            end_date = data['format_date'](len(data['x'])-1, None)
                            break
                
                if start_date and end_date:
                    self.parent_window.send_dates_to_backtest(start_date, end_date)
            except Exception as e:
                print(f"发送日期到回测系统时出错: {e}")


class MarketStructureViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        
        # 默认选择所有模块，无需显示选择对话框
        self.selected_modules = {
            'trend_chart': True,
            'date_selector': True,
            'industry_rank': True,
            'stock_list': True,
            'history_chart': True,
            'kline_chart': True
        }
        
        self.setWindowTitle("市场结构查看器")
        apply_screen_scaling(self, width_ratio=0.9, height_ratio=0.9, min_width=1400, min_height=900)
        
        # 初始化数据属性
        self.market_structure_df = None
        self.industry_stocks_df = None
        self.industry_total_stock_counts = {}
        self.trend_liquidity_data = None
        self.trend_industry_count = None
        self.trend_liquidity_ratio = None
        self.trend_liquidity_ratio_kama = None
        self.trend_liquidity_ratio_kama_macd = None
        self.trend_liquidity_ratio_kama_signal = None
        self.trend_liquidity_ratio_kama_histogram = None
        self.absolute_winter = None
        self.market_weekly_adx_ratio = None  # 新增：全市场周线ADX均值/50（日频对齐）
        self.market_daily_adx_ratio = None   # 新增：全市场日线ADX均值/50（日频）
        self.index_metrics_df = None  # 新增：用于存储指数回测指标
        self.allowed_index_codes = None  # ETF代码清单中的指数代码集合
        
        # 添加存储趋势图表数据的属性
        self.saved_chart_data = None
        self._chart_data = []
        
        # 当前选择的行业（用于第四列联动）
        self.current_selected_industry = None
        self._table_last_user_sort = {}  # 记录用户触发的表格排序（避免刷新时行移动导致重复/残留）
        
        # === 数据缓存机制 ===
        self.stock_data_cache = OrderedDict()  # 股票数据缓存 {stock_code: dataframe}
        self.stock_cache_lock = threading.Lock()
        self.stock_cache_evictions = 0
        self.industry_cache = {}    # 行业数据缓存 {industry_name: OrderedDict({date: processed_data})}
        self.industry_cache_lock = threading.Lock()
        self.industry_cache_per_industry_limit = 6
        self.history_ranking_cache = {}  # 历史排名缓存 {industry_name: OrderedDict({end_date: chart_data})}
        self.history_cache_lock = threading.Lock()
        self.history_cache_per_industry_limit = 12
        self.industry_breakthrough_cache = {}  # 行业突破个数缓存 {date: {industry_name: count}}
        self.breakthrough_cache_lock = threading.Lock()
        self.cache_hit_count = 0    # 缓存命中计数
        self.cache_miss_count = 0   # 缓存未命中计数
        self.max_cache_size = 6000  # 最大缓存股票数量（覆盖全部股票，避免频繁换出）
        self.cache_enabled = True   # 缓存开关
        self.stock_columns_needed = [
            'BASICTREND', '成交额', 'AMOUNT_CHANGE', 'AMOUNT_CHANGE_MA5',
            'ADX', 'STDBIAS', 'FUTURE_MAX_GAIN', '启动突破策略持有时间',
            '行业持有时间排名', 'AMOUNT_RANK', '启动突破信号', '成交额MA5分位数'
        ]
        self.perf_log_enabled = True  # 性能观察开关
        self._indices_data_cache = None  # 指数position数据缓存
        self.current_stock_info = []  # 当前显示在个股列表中的数据
        self.open_stock_viewers = []  # 已打开的StockViewer窗口引用
        
        # 初始化调试标志，避免重复输出调试信息
        self._debug_printed = False
        self._ratio_debug_printed = False
        self._ratio_detail_printed = False
        self._chart_draw_printed = False
        self._current_date_printed = False
        self._ratio_found_printed = False
        self._last_chart_date = None
        self._chart_initialized = False
        self._debug_printed_ld_source_missing = False  # Add this flag

        # 趋势列布局/缩放相关状态
        self.trend_resize_timer = QTimer(self)
        self.trend_resize_timer.setSingleShot(True)
        self.trend_resize_timer.setInterval(200)
        self.trend_resize_timer.timeout.connect(self.update_chart_sizes)
        self.chart_titles = [
            '总量趋势流动性变化',
            '趋势行业数量变化',
            '趋势流动性比例变化',
            '趋势个股数量变化',
            '涨跌停数量变化',
            '250日新高数量变化',
            '启动突破个股数量变化',
            '动量赚钱效应变化',
            '趋势流动性比例KAMA-MACD',
            '前50涨幅最大股票平均涨幅变化',
            '第10名涨幅股票涨幅变化',
            '全市场周线ADX/50比值变化',
            '全市场日线ADX/50比值变化'
        ]
        self.chart_figures = {}
        self.chart_canvases = {}
        self.chart_widgets = {}
        self.chart_title_labels = {}
        self.chart_zoom_buttons = {}
        
        # 获取程序所在目录
        if getattr(sys, 'frozen', False):
            # 如果是打包后的exe
            base_dir = os.path.dirname(sys.executable)
        else:
            # 如果是python脚本
            base_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 设置数据目录
        self.data_dir = os.path.join(base_dir, "data")
        self.processed_dir = os.path.join(self.data_dir, "processed")
        
        # 创建市场指标计算器实例
        self.market_indicators = MarketIndicators(self.data_dir)
        
        # 初始化设置
        self.settings = QSettings('MarketStructureViewer', 'WindowState')
        
        # 获取屏幕尺寸
        screen = QApplication.primaryScreen().geometry()
        screen_width = screen.width()
        screen_height = screen.height()
        
        # 根据屏幕尺寸设置窗口大小
        if screen_width >= 2400:
            self.window_width = 2400
        else:
            self.window_width = min(1800, screen_width - 50)  # 留出一些边距
        
        self.window_height = min(800, screen_height - 100)  # 留出任务栏等空间
        
        # 计算窗口位置使其居中
        x = (screen_width - self.window_width) // 2
        y = (screen_height - self.window_height) // 2
        
        # 设置窗口几何属性（位置和大小）
        self.setGeometry(x, y, self.window_width, self.window_height)
        
        # 设置整体背景色为淡黄色
        self.setStyleSheet("""
            QMainWindow, QWidget, QTableWidget, QListWidget, QHeaderView::section {
                background-color: #FFFBE6;
            }
            QTableWidget {
                gridline-color: #E0E0E0;
                border: 1px solid #E0E0E0;
            }
            QHeaderView::section {
                border: 1px solid #E0E0E0;
            }
            QListWidget {
                border: 1px solid #E0E0E0;
            }
            QComboBox, QLineEdit {
                background-color: #FFFBE6;
                border: 1px solid #E0E0E0;
                padding: 2px;
            }
            QLabel {
                background-color: transparent;
            }
        """)
        
        # 添加缓存属性
        self.all_dates = None
        self.date_to_idx = None
        
        # 创建UI组件
        self.create_ui_components()
        
        # 先连接信号和槽，确保在设置数据时信号能正常工作
        self.connect_signals()
        
        # 加载数据（此时信号已连接，设置当前行会自动触发更新）
        self.load_data()
        
        # 延迟恢复窗口状态，确保窗口完全初始化
        QTimer.singleShot(100, self.restore_window_state)
        
        # 设置缓存管理快捷键
        self.setup_cache_shortcuts()
    
    def create_ui_components(self):
        """创建UI组件"""
        # 创建主窗口部件
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        
        # 创建水平布局作为主布局
        main_layout = QHBoxLayout(main_widget)
        
        # 创建主分割器
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter = main_splitter
        main_splitter.splitterMoved.connect(self._on_main_splitter_moved)
        
        # 根据选择的模块创建相应的组件
        columns = []
        
        if self.selected_modules['trend_chart']:
            columns.append(self.create_trend_column())
        
        if self.selected_modules['date_selector'] or self.selected_modules['industry_rank']:
            columns.append(self.create_second_column())
        
        if self.selected_modules['stock_list'] or self.selected_modules['history_chart']:
            columns.append(self.create_third_column())
        
        if self.selected_modules['kline_chart']:
            columns.append(self.create_position_column())
        
        # 将列添加到分割器
        for column in columns:
            main_splitter.addWidget(column)
        
        # 设置分割器的初始比例
        total_width = self.window_width - 50
        column_count = len(columns)
        if column_count > 0:
            # 根据列数设置不同的宽度分配，第1列让20%宽度给第2列
            if column_count == 4:
                # 4列：均分宽度 1:1:1:1
                widths = [total_width // 4] * 4
            elif column_count == 3:
                # 3列：第1列25%，第2列45%，第3列30%
                widths = [int(total_width * 0.25), int(total_width * 0.45), 
                         int(total_width * 0.3)]
            elif column_count == 2:
                # 2列：第1列35%，第2列65%
                widths = [int(total_width * 0.35), int(total_width * 0.65)]
            else:
                # 单列或其他情况，平均分配
                column_width = total_width // column_count
                widths = [column_width] * column_count
            
            main_splitter.setSizes(widths)
        
        # 将主分割器添加到主布局
        main_layout.addWidget(main_splitter)
    
    def create_trend_column(self):
        """创建趋势图表列"""
        trend_column = QWidget()
        trend_layout = QVBoxLayout(trend_column)
        trend_layout.setContentsMargins(0, 0, 0, 0)
        trend_layout.setSpacing(6)
        
        if not self.selected_modules['trend_chart']:
            return trend_column

        control_panel = QWidget()
        control_panel.setMinimumHeight(44)
        control_panel.setMaximumHeight(48)
        control_layout = QHBoxLayout(control_panel)
        control_layout.setContentsMargins(8, 6, 8, 6)
        control_layout.setSpacing(8)

        title_label = QLabel("趋势图表网格")
        title_label.setStyleSheet("font-weight: bold; font-size: 12px;")
        control_layout.addWidget(title_label)
        control_layout.addStretch()

        zoom_all_btn = QPushButton("全部放大")
        zoom_all_btn.setFixedWidth(80)
        zoom_all_btn.clicked.connect(self.show_zoom_dialog)
        control_layout.addWidget(zoom_all_btn)

        export_btn = QPushButton("导出数据")
        export_btn.setFixedWidth(80)
        export_btn.clicked.connect(self.export_data_comprehensive)
        control_layout.addWidget(export_btn)

        trend_layout.addWidget(control_panel)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setStyleSheet("QScrollArea { border: 1px solid #CCCCCC; background-color: #FFFBE6; }")

        trend_layout.addWidget(scroll_area)
        self.trend_scroll_area = scroll_area

        grid_container = QWidget()
        grid_container.setStyleSheet("background-color: #FFFBE6;")
        scroll_area.setWidget(grid_container)
        self.trend_grid_container = grid_container

        self.create_trend_charts_grid(grid_container)

        QTimer.singleShot(0, self.update_chart_sizes)

        return trend_column

    def create_trend_charts_grid(self, container):
        """创建趋势图表网格布局"""
        grid_layout = QGridLayout(container)
        grid_layout.setContentsMargins(6, 12, 12, 12)
        grid_layout.setHorizontalSpacing(10)
        grid_layout.setVerticalSpacing(10)

        self.trend_grid_layout = grid_layout
        self.chart_figures.clear()
        self.chart_canvases.clear()
        self.chart_widgets.clear()
        self.chart_title_labels.clear()
        self.chart_zoom_buttons.clear()

        for row, title in enumerate(self.chart_titles):
            chart_widget = self.create_single_trend_chart_widget(title, row)
            grid_layout.addWidget(chart_widget, row, 0)

        screen = QApplication.primaryScreen()
        if screen:
            geometry = screen.availableGeometry()
            screen_height = geometry.height()
            screen_width = geometry.width()
        else:
            screen_height = 1080
            screen_width = 1920

        self.chart_rows = len(self.chart_titles)
        self.chart_spacing = grid_layout.verticalSpacing()
        margins = grid_layout.contentsMargins()
        self.chart_margin_total = margins.top() + margins.bottom()
        self.chart_min_height = max(260, int(screen_height * 0.24))
        # 允许第一列更灵活缩放，降低最小宽度
        min_width = 200

        container.setMinimumWidth(min_width)
        estimated_height = (self.chart_min_height * self.chart_rows +
                            self.chart_spacing * max(self.chart_rows - 1, 0) +
                            self.chart_margin_total)
        container.setMinimumHeight(estimated_height)

    def create_single_trend_chart_widget(self, title, chart_index):
        """创建单个趋势图表容器"""
        chart_widget = QWidget()
        chart_layout = QVBoxLayout(chart_widget)
        chart_layout.setContentsMargins(1, 1, 1, 1)
        chart_layout.setSpacing(4)

        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(4, 2, 4, 2)
        header_layout.setSpacing(4)

        title_label = QLabel(title)
        title_label.setStyleSheet("font-weight: bold; font-size: 11px; color: #202020;")

        zoom_button = QToolButton()
        zoom_button.setAutoRaise(True)
        zoom_button.setCursor(Qt.CursorShape.PointingHandCursor)
        zoom_button.setToolTip("放大查看")
        zoom_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarMaxButton))
        zoom_button.setIconSize(QSize(16, 16))
        zoom_button.setFixedSize(QSize(22, 22))
        zoom_button.clicked.connect(lambda _=False, idx=chart_index: self.show_chart_window(idx))

        header_layout.addWidget(title_label)
        header_layout.addStretch()
        header_layout.addWidget(zoom_button)
        chart_layout.addWidget(header_widget)

        figure = Figure(figsize=(4.5, 3.2))
        figure.patch.set_facecolor('#FFFBE6')
        canvas = ScrollForwardingCanvas(figure)
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # 双击图表快速放大（打开独立窗口，支持工具栏缩放/平移）
        canvas.mpl_connect(
            'button_press_event',
            lambda evt, idx=chart_index: self._on_trend_chart_button_press(evt, idx)
        )
        chart_layout.addWidget(canvas)

        # 允许第一列自适应缩放，降低单个图表容器最小宽度
        chart_widget.setMinimumWidth(200)
        chart_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        self.chart_figures[chart_index] = figure
        self.chart_canvases[chart_index] = canvas
        self.chart_widgets[chart_index] = chart_widget
        self.chart_title_labels[chart_index] = title_label
        self.chart_zoom_buttons[chart_index] = zoom_button

        return chart_widget

    def _on_trend_chart_button_press(self, event, chart_index: int):
        """趋势图表交互：双击放大。"""
        try:
            if event is None:
                return
            if getattr(event, 'dblclick', False) and getattr(event, 'button', None) == 1:
                self.show_chart_window(chart_index)
        except Exception as exc:
            print(f"处理趋势图表双击放大事件失败: {exc}")

    def schedule_trend_chart_resize(self, delay=200):
        """节流触发趋势列尺寸调整"""
        timer = getattr(self, 'trend_resize_timer', None)
        if timer is not None:
            timer.start(delay)

    def update_chart_sizes(self):
        """根据可用空间动态调整趋势图表尺寸"""
        if not getattr(self, 'chart_widgets', None):
            return

        try:
            rows = max(1, len(self.chart_widgets))
            layout = getattr(self, 'trend_grid_layout', None)
            spacing = layout.verticalSpacing() if layout else 10
            if layout:
                margins = layout.contentsMargins()
                margin_total = margins.top() + margins.bottom()
            else:
                margin_total = 24

            base_height = getattr(self, 'chart_min_height', 280)
            scroll_area = getattr(self, 'trend_scroll_area', None)
            if scroll_area is not None and scroll_area.viewport() is not None:
                viewport_height = scroll_area.viewport().height()
            else:
                viewport_height = self.height()

            if viewport_height <= 0:
                viewport_height = rows * base_height + spacing * (rows - 1) + margin_total

            usable_height = viewport_height - spacing * (rows - 1) - margin_total
            per_row_height = max(base_height, usable_height // rows) if usable_height > 0 else base_height

            container = getattr(self, 'trend_grid_container', None)
            if container is not None:
                total_height = per_row_height * rows + spacing * (rows - 1) + margin_total
                container.setMinimumHeight(total_height)

            for widget in self.chart_widgets.values():
                widget.setMinimumHeight(per_row_height)
                widget.setMaximumHeight(per_row_height + 80)

            for canvas in self.chart_canvases.values():
                canvas.updateGeometry()

        except Exception as e:
            print(f"调整趋势图表尺寸失败: {e}")

    def _build_trading_day_map(self, chart_data):
        """获取交易日映射表，以便在图表中使用连续索引"""
        all_dates = []
        for series_data in chart_data.values():
            if not isinstance(series_data, dict):
                continue
            dates = self._extract_datetime_values(series_data.get('x'))
            if dates:
                all_dates.extend(dates)

        if not all_dates:
            return {}, []

        unique_dates = sorted(set(all_dates))
        date_position_map = {date: idx for idx, date in enumerate(unique_dates)}
        return date_position_map, unique_dates

    def _apply_trading_day_ticks(self, ax, ordered_dates):
        """按交易日序列设置X轴刻度标签"""
        if not ordered_dates:
            return

        total = len(ordered_dates)
        if total == 0:
            return

        max_ticks = 6
        interval = max(1, total // max_ticks)
        tick_positions = list(range(0, total, interval))
        if tick_positions[-1] != total - 1:
            tick_positions.append(total - 1)

        tick_labels = [ordered_dates[pos].strftime('%Y-%m-%d') for pos in tick_positions]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=7)
        ax.set_xlim(-0.5, total - 0.5)

    def _extract_datetime_values(self, x_values):
        """从x序列提取日期列表"""
        if x_values is None:
            return []

        try:
            if isinstance(x_values, (pd.DatetimeIndex, pd.PeriodIndex)):
                return [pd.Timestamp(val) for val in x_values if pd.notna(val)]
        except Exception:
            pass

        try:
            if isinstance(x_values, pd.Index) and hasattr(x_values, 'dtype'):
                if np.issubdtype(x_values.dtype, np.datetime64):
                    return [pd.Timestamp(val) for val in x_values if pd.notna(val)]
        except Exception:
            pass

        if isinstance(x_values, pd.Series) and hasattr(x_values, 'dtype'):
            if np.issubdtype(x_values.dtype, np.datetime64):
                return [pd.Timestamp(val) for val in x_values if pd.notna(val)]

        if isinstance(x_values, np.ndarray) and np.issubdtype(x_values.dtype, np.datetime64):
            return [pd.Timestamp(val) for val in x_values if pd.notna(val)]

        if isinstance(x_values, (list, tuple)):
            if not x_values:
                return []
            first = x_values[0]
            if isinstance(first, (pd.Timestamp, datetime)):
                return [pd.Timestamp(val) for val in x_values if pd.notna(val)]

        return []

    def plot_series_data(self, ax, series_name, series_data, date_position_map=None):
        """绘制单个数据序列"""
        if not isinstance(series_data, dict):
            return

        x_values = series_data.get('x')
        if x_values is None:
            return

        datetime_values = self._extract_datetime_values(x_values) if date_position_map else []
        positions = []
        position_lookup = None

        if date_position_map and datetime_values:
            positions = []
            fallback = False
            for dt in datetime_values:
                pos = date_position_map.get(dt)
                if pos is None:
                    fallback = True
                    break
                positions.append(pos)
            if fallback:
                positions = list(range(len(datetime_values)))
                position_lookup = {dt: idx for idx, dt in enumerate(datetime_values)}
            else:
                position_lookup = date_position_map
        else:
            if isinstance(x_values, (pd.Index, pd.Series)):
                positions = list(range(len(x_values)))
            elif hasattr(x_values, 'tolist'):
                positions = x_values.tolist()
            else:
                positions = list(x_values)

        if 'y_up' in series_data:
            y_up = series_data.get('y_up')
            y_up_values = y_up.values if hasattr(y_up, 'values') else y_up
            ax.plot(positions, y_up_values,
                    color=series_data.get('color_up', series_data.get('color', 'red')),
                    linewidth=series_data.get('linewidth', 1.5),
                    label=f'{series_name}(涨停)')

            if 'y_down' in series_data:
                y_down = series_data.get('y_down')
                y_down_values = y_down.values if hasattr(y_down, 'values') else y_down
                ax.plot(positions, y_down_values,
                        color=series_data.get('color_down', 'green'),
                        linewidth=series_data.get('linewidth', 1.5),
                        label=f'{series_name}(跌停)')
        elif series_data.get('bar', False):
            y_values = series_data.get('y')
            if y_values is None:
                return
            y_plot = y_values.values if hasattr(y_values, 'values') else y_values
            ax.bar(positions, y_plot,
                   color=series_data.get('color', 'blue'),
                   alpha=series_data.get('alpha', 0.3),
                   label=series_name)
        else:
            y_values = series_data.get('y')
            if y_values is None:
                return
            y_plot = y_values.values if hasattr(y_values, 'values') else y_values
            ax.plot(positions, y_plot,
                    color=series_data.get('color', 'blue'),
                    linewidth=series_data.get('linewidth', 1.5),
                    label=series_name)

        if 'current_point' in series_data:
            current_x, current_y = series_data['current_point']
            plot_x = current_x
            if position_lookup is not None:
                try:
                    plot_x = position_lookup.get(pd.Timestamp(current_x))
                except Exception:
                    try:
                        plot_x = position_lookup.get(pd.Timestamp(str(current_x)))
                    except Exception:
                        plot_x = None
            if plot_x is not None:
                ax.plot([plot_x], [current_y], 'ro', markersize=6, zorder=5)
                if 'annotation' in series_data:
                    ax.annotate(series_data['annotation'],
                                xy=(plot_x, current_y),
                                xytext=(8, 8),
                                textcoords='offset points',
                                bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.7),
                                fontsize=8)

    def render_all_trend_charts(self):
        """将当前趋势数据渲染到各个图表"""
        if not getattr(self, 'chart_figures', None):
            return

        try:
            for chart_index, _ in enumerate(self.chart_titles):
                self.render_chart_at_position(chart_index)

            self.update_chart_sizes()
            self.saved_chart_data = self._chart_data.copy() if self._chart_data else None
        except Exception as e:
            import traceback
            print(f"渲染趋势图表时出错: {e}")
            print(traceback.format_exc())

    def render_chart_at_position(self, chart_index):
        """渲染指定索引的趋势图表"""
        figure = self.chart_figures.get(chart_index)
        canvas = self.chart_canvases.get(chart_index)
        if figure is None or canvas is None:
            return

        figure.clear()
        ax = figure.add_subplot(111)
        ax.set_facecolor('#FFFBE6')

        chart_data = None
        if chart_index < len(getattr(self, '_chart_data', [])):
            chart_data = self._chart_data[chart_index]

        if not chart_data:
            ax.text(0.5, 0.5, '暂无数据',
                    transform=ax.transAxes,
                    ha='center', va='center',
                    fontsize=10, color='gray')
            ax.set_title(self.chart_titles[chart_index], fontsize=10, pad=8)
            ax.set_xticks([])
            ax.set_yticks([])
            canvas.draw_idle()
            return

        date_position_map, ordered_dates = self._build_trading_day_map(chart_data)

        for series_name, series_data in chart_data.items():
            self.plot_series_data(ax, series_name, series_data, date_position_map)

        if ordered_dates:
            self._apply_trading_day_ticks(ax, ordered_dates)

        elif chart_data:
            try:
                from matplotlib.dates import DateFormatter, MonthLocator
                has_dates = False
                for data in chart_data.values():
                    x_vals = data.get('x')
                    if isinstance(x_vals, (pd.DatetimeIndex, pd.Series)):
                        has_dates = True
                        break
                    if isinstance(x_vals, np.ndarray):
                        if x_vals.size > 0:
                            if np.issubdtype(x_vals.dtype, np.datetime64):
                                has_dates = True
                                break
                            first_elem = x_vals.flat[0]
                            if isinstance(first_elem, (pd.Timestamp, datetime)):
                                has_dates = True
                                break
                    if isinstance(x_vals, (list, tuple)):
                        if len(x_vals) > 0 and isinstance(x_vals[0], (pd.Timestamp, datetime)):
                            has_dates = True
                            break
                if has_dates:
                    ax.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
                    ax.xaxis.set_major_locator(MonthLocator(interval=1))
                    for label in ax.get_xticklabels():
                        label.set_rotation(45)
                        label.set_ha('right')
                        label.set_fontsize(7)
            except Exception as e:
                print(f"设置日期刻度失败: {e}")

        ax.set_title(self.chart_titles[chart_index], fontsize=10, pad=8)
        ax.tick_params(axis='both', which='major', labelsize=8)
        ax.grid(True, alpha=0.3)

        legend = ax.legend(loc='upper left', fontsize=7)
        if legend:
            legend.set_frame_on(True)
            legend.get_frame().set_facecolor('white')
            legend.get_frame().set_alpha(0.8)

        figure.subplots_adjust(left=0.15, right=0.95, top=0.90, bottom=0.20)
        canvas.draw_idle()
    
    def create_second_column(self):
        """创建日期选择和行业排名列"""
        second_column = QWidget()
        second_column_layout = QVBoxLayout(second_column)
        
        # 创建垂直分割器来控制三个区域的比例
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        # 日期选择区域（上半部分，减小高度）
        date_widget = QWidget()
        date_layout = QVBoxLayout(date_widget)
        
        # 添加日期筛选控件
        date_filter_widget = QWidget()
        date_filter_layout = QVBoxLayout(date_filter_widget)
        
        # 日期搜索（保留）
        search_widget = QWidget()
        search_layout = QHBoxLayout(search_widget)
        search_layout.addWidget(QLabel("搜索:"))
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("输入日期 (如: 2024-01)")
        search_layout.addWidget(self.search_edit)
        date_filter_layout.addWidget(search_widget)
        
        date_layout.addWidget(date_filter_widget)
        
        # 创建日期列表
        self.date_list = QListWidget()
        # 设置日期列表的最大高度，进一步限制其占用空间
        self.date_list.setMaximumHeight(200)
        date_layout.addWidget(self.date_list)
        
        # 将日期选择区域添加到分割器
        splitter.addWidget(date_widget)
        
        # 行业排名区域（下半部分）
        industry_widget = QWidget()
        industry_layout = QVBoxLayout(industry_widget)
        
        # 添加标题和导出按钮的水平布局
        industry_header = QWidget()
        industry_header_layout = QHBoxLayout(industry_header)
        industry_header_layout.setContentsMargins(0, 0, 0, 0)
        
        industry_label = QLabel("行业排名")
        industry_header_layout.addWidget(industry_label)
        
        # 添加综合导出按钮
        export_btn = QPushButton("导出数据")
        export_btn.setFixedWidth(80)
        export_btn.clicked.connect(self.export_data_comprehensive)
        industry_header_layout.addWidget(export_btn)
        industry_header_layout.addStretch()
        
        industry_layout.addWidget(industry_header)
        
        # 创建行业表格
        self.industry_table = QTableWidget()
        self.industry_table.setColumnCount(8)  # 8列：行业名称、成交额、突破数、持续天数、趋势个股、排名变化、拥挤度、起始日期
        self.industry_table.setHorizontalHeaderLabels(['行业名称', '成交额', '突破数', '持续天数', '趋势个股', '排名变化', '拥挤度', '起始日期'])
        self.industry_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # 设置为只读
        
        # 设置滚动条策略，确保滚动条正常显示
        self.industry_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.industry_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        
        # 设置大小策略
        self.industry_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        
        # 设置表格样式
        font = QApplication.font()
        self.industry_table.setFont(font)  # 使用与个股列表相同的字体
        
        # 设置列宽
        header = self.industry_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.Fixed)
        
        self.industry_table.setColumnWidth(0, 108)  # 行业名称列宽
        self.industry_table.setColumnWidth(1, 70)   # 成交额列宽
        self.industry_table.setColumnWidth(2, 60)   # 突破数列宽
        self.industry_table.setColumnWidth(3, 60)   # 持续天数列宽
        self.industry_table.setColumnWidth(4, 70)   # 趋势个股列宽
        self.industry_table.setColumnWidth(5, 60)   # 排名变化列宽
        self.industry_table.setColumnWidth(6, 60)   # 拥挤度列宽
        self.industry_table.setColumnWidth(7, 80)   # 起始日期列宽
        
        # 启用排序功能
        self.industry_table.setSortingEnabled(True)
        
        industry_layout.addWidget(self.industry_table, 3)

        # 短期行业排名（新增维度：MA5向上且收盘>MA10）
        short_header = QWidget()
        short_header_layout = QHBoxLayout(short_header)
        short_header_layout.setContentsMargins(0, 4, 0, 0)

        short_label = QLabel("短期行业排名 (MA5向上 & 收盘>MA10)")
        short_label.setStyleSheet("font-weight: bold; color: #1565C0; font-size: 12px;")
        short_header_layout.addWidget(short_label)
        short_header_layout.addStretch()
        industry_layout.addWidget(short_header)

        self.short_industry_table = QTableWidget()
        self.short_industry_table.setColumnCount(3)  # 行业名称、短期趋势成交额、排名变化
        self.short_industry_table.setHorizontalHeaderLabels(['行业名称', '短期成交额(亿)', '排名变化'])
        self.short_industry_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.short_industry_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.short_industry_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.short_industry_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.short_industry_table.setFont(font)

        short_table_header = self.short_industry_table.horizontalHeader()
        short_table_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        short_table_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        short_table_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.short_industry_table.setColumnWidth(0, 108)
        self.short_industry_table.setColumnWidth(1, 90)
        self.short_industry_table.setColumnWidth(2, 60)
        self.short_industry_table.setSortingEnabled(True)

        industry_layout.addWidget(self.short_industry_table, 2)
        
        # 将行业排名区域添加到分割器
        splitter.addWidget(industry_widget)
        
        # 创建水平容器，包含市场结构前20筛选和新进入100亿行业两个表格
        tables_container = QWidget()
        tables_horizontal_layout = QHBoxLayout(tables_container)
        tables_horizontal_layout.setContentsMargins(0, 0, 0, 0)
        
        # 左侧：市场结构行业筛选区域
        market_structure_widget = QWidget()
        market_structure_layout = QVBoxLayout(market_structure_widget)
        
        # 添加标题
        market_structure_header = QWidget()
        market_structure_header_layout = QHBoxLayout(market_structure_header)
        market_structure_header_layout.setContentsMargins(0, 0, 0, 0)
        
        market_structure_title = QLabel("市场结构前20筛选")
        market_structure_title.setStyleSheet("font-weight: bold; color: #2E7D32; font-size: 12px;")
        market_structure_header_layout.addWidget(market_structure_title)
        
        market_structure_header_layout.addStretch()
        market_structure_layout.addWidget(market_structure_header)
        
        # 创建市场结构行业表格
        self.market_structure_table = QTableWidget()
        self.market_structure_table.setColumnCount(4)
        self.market_structure_table.setHorizontalHeaderLabels(["行业名称", "成交额(亿)", "今日排名", "排名变化"])
        self.market_structure_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # 设置为只读
        
        # 设置滚动条策略，确保滚动条正常显示
        self.market_structure_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.market_structure_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        
        # 设置大小策略
        self.market_structure_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        
        # 设置表格样式（与原有industry_table保持一致）
        font = QApplication.font()
        self.market_structure_table.setFont(font)  # 使用与个股列表相同的字体
        
        # 设置表格列宽
        header = self.market_structure_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)    # 行业名称列固定
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)    # 成交额列固定
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)    # 今日排名列固定
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)    # 排名变化列固定
        
        self.market_structure_table.setColumnWidth(0, 108)  # 行业名称列宽
        self.market_structure_table.setColumnWidth(1, 70)   # 成交额列宽
        self.market_structure_table.setColumnWidth(2, 60)   # 今日排名列宽
        self.market_structure_table.setColumnWidth(3, 60)   # 排名变化列宽
        
        # 启用排序功能
        self.market_structure_table.setSortingEnabled(True)
        
        market_structure_layout.addWidget(self.market_structure_table)
        
        # 右侧：新进入100亿行业区域
        new_entry_widget = QWidget()
        new_entry_layout = QVBoxLayout(new_entry_widget)
        
        # 添加标题
        new_entry_header = QWidget()
        new_entry_header_layout = QHBoxLayout(new_entry_header)
        new_entry_header_layout.setContentsMargins(0, 0, 0, 0)
        
        new_entry_title = QLabel("今日新进入100亿行业")
        new_entry_title.setStyleSheet("font-weight: bold; color: #2E7D32; font-size: 12px;")
        new_entry_header_layout.addWidget(new_entry_title)
        
        new_entry_header_layout.addStretch()
        new_entry_layout.addWidget(new_entry_header)
        
        # 创建新进入100亿行业表格
        self.new_entry_table = QTableWidget()
        self.new_entry_table.setColumnCount(3)
        self.new_entry_table.setHorizontalHeaderLabels(["行业名称", "成交额(亿)", "起始日期"])
        self.new_entry_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # 设置为只读
        
        # 设置滚动条策略，确保滚动条正常显示
        self.new_entry_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.new_entry_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        
        # 设置大小策略
        self.new_entry_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        
        # 设置表格样式
        self.new_entry_table.setFont(font)  # 使用与其他表格相同的字体
        
        # 设置表格列宽
        new_entry_header = self.new_entry_table.horizontalHeader()
        new_entry_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)    # 行业名称列固定
        new_entry_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)    # 成交额列固定
        new_entry_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)    # 起始日期列固定
        
        self.new_entry_table.setColumnWidth(0, 108)  # 行业名称列宽
        self.new_entry_table.setColumnWidth(1, 70)   # 成交额列宽
        self.new_entry_table.setColumnWidth(2, 80)   # 起始日期列宽
        
        # 启用排序功能
        self.new_entry_table.setSortingEnabled(True)
        
        new_entry_layout.addWidget(self.new_entry_table)
        
        # 将两个表格添加到水平布局中
        tables_horizontal_layout.addWidget(market_structure_widget)
        tables_horizontal_layout.addWidget(new_entry_widget)
        
        # 将水平容器添加到分割器
        splitter.addWidget(tables_container)
        
        # 设置分割器的比例：日期选择占1份，行业排名占4份，市场结构前20占3份
        # 这样日期选择区域占用更少的空间
        splitter.setSizes([80, 400, 300])
        
        # 将分割器添加到第二列布局
        second_column_layout.addWidget(splitter)
        
        return second_column
    
    def create_third_column(self):
        """创建个股列表和历史排名列"""
        third_column = QWidget()
        third_column_layout = QVBoxLayout(third_column)
        
        # 创建一个垂直分割器来控制上下两部分的比例
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        # 个股列表（上半部分）
        stock_widget = QWidget()
        stock_layout = QVBoxLayout(stock_widget)
        self.stock_label = QLabel("个股列表")
        
        # 创建个股表格
        self.stock_table = QTableWidget()
        self.stock_table.setColumnCount(9)  # 增加成交额MA5分位数列：从8列改为9列
        self.stock_table.setHorizontalHeaderLabels(['代码-名称', '成交额排名', 'ADX', '60日最大涨幅', '成交额', 'MA5分位', '环比', 'BIAS', '行业排名'])
        self.stock_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # 设置为只读
        
        # 设置表格样式
        font = QApplication.font()
        font.setFamily("Courier New")
        self.stock_table.setFont(font)
        
        # 设置列宽
        header = self.stock_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.Fixed)
        
        self.stock_table.setColumnWidth(0, 220)  # 代码名称列宽，增加到 220 以显示括号内容
        self.stock_table.setColumnWidth(1, 72)   # 成交额排名列宽 (缩小1/5: 90 -> 72)
        self.stock_table.setColumnWidth(2, 36)   # ADX列宽 (减少2/3: 108 -> 36)
        self.stock_table.setColumnWidth(3, 85)   # 60日最大涨幅列宽
        self.stock_table.setColumnWidth(4, 70)   # 成交额列宽
        self.stock_table.setColumnWidth(5, 65)   # MA5分位列宽
        self.stock_table.setColumnWidth(6, 60)   # 环比列宽
        self.stock_table.setColumnWidth(7, 55)   # BIAS列宽
        self.stock_table.setColumnWidth(8, 60)   # 行业排名列宽
        
        # 启用排序功能
        self.stock_table.setSortingEnabled(True)
        stock_vertical_header = self.stock_table.verticalHeader()
        stock_vertical_header.setSectionsClickable(True)
        stock_vertical_header.sectionDoubleClicked.connect(self.on_stock_row_header_double_clicked)
        self.stock_table.itemDoubleClicked.connect(self.on_stock_table_item_double_clicked)
        
        stock_layout.addWidget(self.stock_label)
        stock_layout.addWidget(self.stock_table)
        
        # 历史排名图表（下半部分）
        history_widget = QWidget()
        history_layout = QVBoxLayout(history_widget)
        self.history_label = QLabel("历史排名走势（近30天）")
        history_layout.addWidget(self.history_label)
        
        self.figure = Figure(figsize=(8, 8))
        self.canvas = FigureCanvas(self.figure)
        history_layout.addWidget(self.canvas)
        
        # 将两个组件添加到分割器中
        splitter.addWidget(stock_widget)
        splitter.addWidget(history_widget)
        
        # 设置分割器的比例为2:3
        total_height = 500  # 假设总高度
        splitter.setSizes([total_height * 2 // 5, total_height * 3 // 5])  # 2:3比例
        
        # 将分割器添加到第三列布局
        third_column_layout.addWidget(splitter)
        
        return third_column
    
    def create_position_column(self):
        """创建指数Position信号列"""
        position_widget = QWidget()
        position_layout = QVBoxLayout(position_widget)
        
        # 创建上部分：主要指数position数值
        top_widget = QWidget()
        top_layout = QVBoxLayout(top_widget)
        self.top_label = QLabel("主要指数Position")
        top_layout.addWidget(self.top_label)
        
        self.top_table = QTableWidget()
        self.top_table.setColumnCount(5)
        self.top_table.setHorizontalHeaderLabels(["指数代码", "指数名称", "Position", "胜率(%)", "预期盈利"])
        self.top_table.setColumnWidth(1, 180)  # 拉长指数名称列
        self.top_table.horizontalHeader().setStretchLastSection(True)
        # 启用排序功能
        self.top_table.setSortingEnabled(True)
        top_layout.addWidget(self.top_table)
        
        # 创建中部分：position>20的指数
        middle_widget = QWidget()
        middle_layout = QVBoxLayout(middle_widget)
        self.middle_label = QLabel("Position > 20 的指数")
        middle_layout.addWidget(self.middle_label)
        
        self.middle_table = QTableWidget()
        self.middle_table.setColumnCount(5)
        self.middle_table.setHorizontalHeaderLabels(["指数代码", "指数名称", "Position", "胜率(%)", "预期盈利"])
        self.middle_table.setColumnWidth(1, 180)  # 拉长指数名称列
        self.middle_table.horizontalHeader().setStretchLastSection(True)
        # 启用排序功能
        self.middle_table.setSortingEnabled(True)
        middle_layout.addWidget(self.middle_table)
        
        # 创建下部分：昨天position<50且今天>20的指数
        bottom_widget = QWidget()
        bottom_layout = QVBoxLayout(bottom_widget)
        self.bottom_label = QLabel("昨天Position<50且今天>20的指数")
        bottom_layout.addWidget(self.bottom_label)

        self.bottom_table = QTableWidget()
        self.bottom_table.setColumnCount(4)
        self.bottom_table.setHorizontalHeaderLabels(["指数代码", "指数名称", "胜率(%)", "预期盈利"])
        self.bottom_table.setColumnWidth(1, 180)  # 拉长指数名称列
        self.bottom_table.horizontalHeader().setStretchLastSection(True)
        # 启用排序功能
        self.bottom_table.setSortingEnabled(True)
        bottom_layout.addWidget(self.bottom_table)

        # 创建第四部分：昨天position>20且今天<50的指数
        reverse_widget = QWidget()
        reverse_layout = QVBoxLayout(reverse_widget)
        self.reverse_label = QLabel("昨天Position>20且今天<50的指数")
        reverse_layout.addWidget(self.reverse_label)

        self.reverse_table = QTableWidget()
        self.reverse_table.setColumnCount(4)
        self.reverse_table.setHorizontalHeaderLabels(["指数代码", "指数名称", "胜率(%)", "预期盈利"])
        self.reverse_table.setColumnWidth(1, 180)  # 拉长指数名称列
        self.reverse_table.horizontalHeader().setStretchLastSection(True)
        self.reverse_table.setSortingEnabled(True)
        reverse_layout.addWidget(self.reverse_table)

        # 创建分割器
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(top_widget)
        splitter.addWidget(middle_widget)
        splitter.addWidget(bottom_widget)
        splitter.addWidget(reverse_widget)
        splitter.setSizes([25, 25, 25, 25])

        position_layout.addWidget(splitter)
        
        return position_widget
    
    def connect_signals(self):
        """连接信号和槽"""
        if self.selected_modules['date_selector']:
            self.date_list.currentItemChanged.connect(self.on_date_selected)
            self.search_edit.textChanged.connect(self.on_search_changed)
        
        if self.selected_modules['industry_rank']:
            self.industry_table.itemClicked.connect(self.on_industry_clicked)
            # 连接市场结构表格的点击事件
            self.market_structure_table.itemClicked.connect(self.on_market_structure_clicked)
            # 连接新进入100亿行业表格的点击事件
            self.new_entry_table.itemClicked.connect(self.on_new_entry_clicked)
        
        if self.selected_modules['stock_list']:
            self.stock_table.itemClicked.connect(self.on_stock_table_clicked)

        # 记录用户排序状态：若在排序状态下逐行 setItem，会导致行移动从而出现“重复/残留行”
        with suppress(Exception):
            self.industry_table.horizontalHeader().sortIndicatorChanged.connect(
                lambda col, order: self._on_table_sort_changed("industry_table", col, order)
            )
        with suppress(Exception):
            self.short_industry_table.horizontalHeader().sortIndicatorChanged.connect(
                lambda col, order: self._on_table_sort_changed("short_industry_table", col, order)
            )
        with suppress(Exception):
            self.market_structure_table.horizontalHeader().sortIndicatorChanged.connect(
                lambda col, order: self._on_table_sort_changed("market_structure_table", col, order)
            )
        with suppress(Exception):
            self.new_entry_table.horizontalHeader().sortIndicatorChanged.connect(
                lambda col, order: self._on_table_sort_changed("new_entry_table", col, order)
            )
        with suppress(Exception):
            self.stock_table.horizontalHeader().sortIndicatorChanged.connect(
                lambda col, order: self._on_table_sort_changed("stock_table", col, order)
            )
        
        # if self.selected_modules['trend_chart']:
            # 修改工具栏home按钮的信号连接方式
            # home_btn = self.trend_toolbar.actions()[0]  # home按钮是第一个action
            # home_btn.triggered.connect(self.on_home_clicked)

    def _on_table_sort_changed(self, table_key: str, column: int, order) -> None:
        """记录用户最近一次排序列与方向，用于刷新后恢复排序。"""
        self._table_last_user_sort[table_key] = (column, order)

    def _begin_table_batch_update(self, table: QTableWidget, table_key: str):
        """刷新 QTableWidget 时禁用排序，避免排序导致行移动产生脏数据。"""
        sorting_enabled = table.isSortingEnabled()
        sort_state = self._table_last_user_sort.get(table_key)
        table.blockSignals(True)
        table.setUpdatesEnabled(False)
        table.setSortingEnabled(False)
        return sorting_enabled, sort_state

    def _end_table_batch_update(self, table: QTableWidget, sorting_enabled: bool, sort_state):
        """结束批量刷新并按需恢复用户排序。"""
        table.setSortingEnabled(sorting_enabled)
        table.setUpdatesEnabled(True)
        table.blockSignals(False)
        if sorting_enabled and sort_state:
            col, order = sort_state
            table.sortItems(col, order)
    
    def init_date_filters(self):
        """初始化日期筛选器"""
        try:
            # 优先使用趋势数据的日期，因为它是最新的
            if self.trend_industry_count is not None:
                # 使用趋势行业数量数据的日期作为基准（因为它有最新的数据）
                dates = self.trend_industry_count.index
            elif self.market_structure_df is not None:
                # 如果趋势数据不可用，才使用市场结构数据
                dates = pd.to_datetime(self.market_structure_df['date'])
            else:
                return
            
            # 更新日期列表
            self.date_list.clear()
            for date in sorted(dates, reverse=True):
                date_str = date.strftime('%Y-%m-%d')
                try:
                    # 尝试获取趋势行业数量
                    industry_count = self.trend_industry_count.get(date, None)
                    if industry_count is None:
                        # 尝试精确匹配
                        mask = self.trend_industry_count.index == date
                        if mask.any():
                            industry_count = self.trend_industry_count[mask].iloc[0]
                        else:
                            industry_count = 0
                except Exception:
                    industry_count = 0
                
                item_text = f"{date_str}  [趋势行业: {industry_count}个]"
                self.date_list.addItem(item_text)
            
        
        except Exception as e:
            import traceback
            print(f"初始化日期选择器时出错: {e}")
            print(traceback.format_exc())
    
    def populate_date_list(self, search_text=None):
        """填充日期列表"""
        # 优先使用趋势数据的日期，因为它是最新的
        if self.trend_industry_count is not None:
            # 使用趋势行业数量数据的日期作为基准（因为它有最新的数据）
            dates = self.trend_industry_count.index
        elif self.market_structure_df is not None:
            # 如果趋势数据不可用，才使用市场结构数据
            dates = pd.to_datetime(self.market_structure_df['date'])
        else:
            return
            
        # 应用搜索筛选
        if search_text:
            dates = dates[dates.strftime('%Y-%m-%d').str.contains(search_text)]
        
        # 更新列表
        self.date_list.clear()
        for date in sorted(dates, reverse=True):
            date_str = date.strftime('%Y-%m-%d')
            try:
                industry_count = self.trend_industry_count.get(date, None)
                if industry_count is None:
                    mask = self.trend_industry_count.index == date
                    if mask.any():
                        industry_count = self.trend_industry_count[mask].iloc[0]
                    else:
                        industry_count = 0
            except Exception as e:
                industry_count = 0
            
            item_text = f"{date_str}  [趋势行业: {industry_count}个]"
            self.date_list.addItem(item_text)
    
    
    def on_search_changed(self, text):
        """搜索框文本变化时的处理"""
        self.populate_date_list(search_text=text)
        
    def update_market_structure_table(self, current_date):
        """更新市场结构行业筛选表格"""
        ms_sorting_enabled = None
        ms_sort_state = None
        try:
            if self.market_structure_df is None:
                return
                
            # 获取当前日期和前一日期的数据
            current_dt = pd.to_datetime(current_date)
            
            # 获取所有日期并找到前一个交易日
            all_dates = pd.to_datetime(self.market_structure_df['date']).sort_values()
            current_index = all_dates[all_dates <= current_dt].index[-1] if any(all_dates <= current_dt) else None
            
            if current_index is None:
                # 如果没有找到对应的市场结构数据，清空表格并显示提示
                if hasattr(self, 'industry_rank_table'):
                    self.industry_rank_table.setRowCount(0)
                    print(f"市场结构数据中没有找到 {current_date} 或更早的数据")
                return
                
            # 获取当前日期数据
            current_row = self.market_structure_df.iloc[current_index]
            current_industry_amounts = current_row['industry_amounts']
            
            # 获取前一个交易日数据
            prev_industry_amounts = {}
            if current_index > 0:
                prev_row = self.market_structure_df.iloc[current_index - 1]
                prev_industry_amounts = prev_row['industry_amounts']
            
            # 计算当前排名
            current_sorted = sorted(current_industry_amounts.items(), key=lambda x: x[1], reverse=True)
            current_ranks = {industry: rank + 1 for rank, (industry, amount) in enumerate(current_sorted)}
            
            # 计算前一日排名
            prev_ranks = {}
            if prev_industry_amounts:
                prev_sorted = sorted(prev_industry_amounts.items(), key=lambda x: x[1], reverse=True)
                prev_ranks = {industry: rank + 1 for rank, (industry, amount) in enumerate(prev_sorted)}
            
            # 筛选条件：市场结构前20且排名有正向变化的行业
            filtered_industries = []
            
            for rank, (industry, amount) in enumerate(current_sorted[:20], 1):  # 前20名
                amount_yi = amount / 100000000  # 转换为亿
                
                prev_rank = prev_ranks.get(industry, 999)  # 如果前一日没有该行业，设为999
                current_rank = rank
                
                # 计算排名变化
                if prev_rank != 999:
                    if current_rank < prev_rank:
                        rank_change = f"+{prev_rank - current_rank}"  # 正数表示提升
                        # 只添加排名有正向变化的行业
                        filtered_industries.append({
                            'industry': industry,
                            'amount': amount_yi,
                            'current_rank': current_rank,
                            'rank_change': rank_change
                        })
                    # 不显示排名下降或无变化的行业
                else:
                    # 新上榜也算正向变化
                    rank_change = "新"
                    filtered_industries.append({
                        'industry': industry,
                        'amount': amount_yi,
                        'current_rank': current_rank,
                        'rank_change': rank_change
                    })
            
            # 按当前排名正序排列（1,2,3...）
            filtered_industries.sort(key=lambda x: x['current_rank'])
            
            # 更新表格
            ms_sorting_enabled, ms_sort_state = self._begin_table_batch_update(self.market_structure_table, "market_structure_table")
            self.market_structure_table.clearContents()
            self.market_structure_table.setRowCount(len(filtered_industries))
            
            for row_idx, industry_data in enumerate(filtered_industries):
                # 行业名称
                self.market_structure_table.setItem(row_idx, 0, SortableTableWidgetItem(industry_data['industry']))
                
                # 成交额（亿）
                amount_item = NumericTableWidgetItem(f"{industry_data['amount']:.1f}")
                amount_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.market_structure_table.setItem(row_idx, 1, amount_item)
                
                # 今日排名
                rank_item = NumericTableWidgetItem(str(industry_data['current_rank']))
                rank_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.market_structure_table.setItem(row_idx, 2, rank_item)
                
                # 排名变化
                change_item = RankChangeTableWidgetItem(industry_data['rank_change'])
                change_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                # 设置颜色：提升为绿色，下降为红色，无变化为黑色，新上榜根据排名设置颜色
                rank_change = industry_data['rank_change']
                current_rank = industry_data['current_rank']
                
                if rank_change.startswith('+'):
                    change_item.setForeground(QColor('#2E7D32'))  # 绿色（提升）
                elif rank_change.startswith('-'):
                    change_item.setForeground(QColor('#D32F2F'))  # 红色（下降）
                elif rank_change == '新':
                    # 新上榜：前10为红色，前20为蓝色
                    if current_rank <= 10:
                        change_item.setForeground(QColor('#D32F2F'))  # 红色（新进前10）
                    elif current_rank <= 20:
                        change_item.setForeground(QColor('#1976D2'))  # 蓝色（新进前20）
                    else:
                        change_item.setForeground(QColor('#1976D2'))  # 蓝色（其他新上榜）
                else:
                    change_item.setForeground(QColor('#000000'))  # 黑色（无变化）
                self.market_structure_table.setItem(row_idx, 3, change_item)
            
            # 调整表格行高
            for i in range(len(filtered_industries)):
                self.market_structure_table.setRowHeight(i, 25)
            
            # 强制刷新表格布局和滚动条
            self.market_structure_table.resizeRowsToContents()
            self.market_structure_table.viewport().update()
            self.market_structure_table.updateGeometry()
            self._end_table_batch_update(self.market_structure_table, ms_sorting_enabled, ms_sort_state)
            ms_sorting_enabled, ms_sort_state = None, None
                
        except Exception as e:
            with suppress(Exception):
                if ms_sorting_enabled is not None:
                    self._end_table_batch_update(self.market_structure_table, ms_sorting_enabled, ms_sort_state)
            import traceback
            print(f"更新市场结构表格时出错: {e}")
            print(traceback.format_exc())

    def update_short_term_industry_table(self, current_date):
        """更新短期行业排名表格（MA5向上且收盘>MA10 的行业短期趋势成交额）"""
        short_sorting_enabled = None
        short_sort_state = None
        try:
            if not hasattr(self, 'short_industry_table'):
                return
            if self.market_structure_df is None or self.market_structure_df.empty:
                self.short_industry_table.setRowCount(0)
                return

            current_dt = pd.to_datetime(current_date)
            all_dates = pd.to_datetime(self.market_structure_df['date']).sort_values()
            current_index = all_dates[all_dates <= current_dt].index[-1] if any(all_dates <= current_dt) else None

            if current_index is None:
                self.short_industry_table.setRowCount(0)
                return

            current_row = self.market_structure_df.iloc[current_index]
            current_amounts = current_row.get('industry_short_trend_amounts', {})
            if not isinstance(current_amounts, dict) or pd.isna(current_amounts):
                current_amounts = {}

            prev_amounts = {}
            if current_index > 0:
                prev_row = self.market_structure_df.iloc[current_index - 1]
                prev_amounts = prev_row.get('industry_short_trend_amounts', {})
                if not isinstance(prev_amounts, dict) or pd.isna(prev_amounts):
                    prev_amounts = {}

            current_sorted = sorted(current_amounts.items(), key=lambda x: x[1], reverse=True)
            prev_ranks = {}
            if prev_amounts:
                prev_sorted = sorted(prev_amounts.items(), key=lambda x: x[1], reverse=True)
                prev_ranks = {industry: rank + 1 for rank, (industry, _) in enumerate(prev_sorted)}

            short_sorting_enabled, short_sort_state = self._begin_table_batch_update(self.short_industry_table, "short_industry_table")
            self.short_industry_table.clearContents()
            self.short_industry_table.setRowCount(len(current_sorted))
            for i, (industry, amount) in enumerate(current_sorted):
                # 行业名称
                self.short_industry_table.setItem(i, 0, SortableTableWidgetItem(industry))

                # 短期趋势成交额（亿）
                amount_yi = (amount or 0) / 100000000
                amount_item = NumericTableWidgetItem(f"{amount_yi:.1f}")
                amount_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.short_industry_table.setItem(i, 1, amount_item)

                # 排名变化（相对前一交易日）
                prev_rank = prev_ranks.get(industry)
                current_rank = i + 1
                if prev_rank is None:
                    rank_change = '新'
                else:
                    delta = prev_rank - current_rank
                    if delta > 0:
                        rank_change = f"+{delta}"
                    elif delta < 0:
                        rank_change = f"{delta}"
                    else:
                        rank_change = "0"

                change_item = RankChangeTableWidgetItem(rank_change)
                change_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if rank_change.startswith('+') or rank_change == '新':
                    change_item.setForeground(QColor('#2E7D32'))  # 绿色（提升/新）
                elif rank_change.startswith('-'):
                    change_item.setForeground(QColor('#D32F2F'))  # 红色（下降）
                else:
                    change_item.setForeground(QColor('#000000'))  # 黑色（无变化）

                self.short_industry_table.setItem(i, 2, change_item)

            # 行高
            for i in range(len(current_sorted)):
                self.short_industry_table.setRowHeight(i, 22)

            # 强制刷新
            self.short_industry_table.resizeRowsToContents()
            self.short_industry_table.viewport().update()
            self.short_industry_table.updateGeometry()
            self._end_table_batch_update(self.short_industry_table, short_sorting_enabled, short_sort_state)
            short_sorting_enabled, short_sort_state = None, None

        except Exception as e:
            with suppress(Exception):
                if short_sorting_enabled is not None:
                    self._end_table_batch_update(self.short_industry_table, short_sorting_enabled, short_sort_state)
            import traceback
            print(f"更新短期行业排名表格时出错: {e}")
            print(traceback.format_exc())
    
    def update_new_entry_table(self, current_date):
        """更新今日新进入100亿行业表格"""
        new_entry_sorting_enabled = None
        new_entry_sort_state = None
        try:
            if self.market_structure_df is None:
                return
            
            # 获取当前日期数据
            current_dt = pd.to_datetime(current_date)
            
            # 获取所有日期并找到对应的日期索引
            all_dates = pd.to_datetime(self.market_structure_df['date']).sort_values()
            current_index = all_dates[all_dates <= current_dt].index[-1] if any(all_dates <= current_dt) else None
            
            if current_index is None:
                # 如果没有找到对应的数据，清空表格
                self.new_entry_table.setRowCount(0)
                print(f"新进入100亿行业数据中没有找到 {current_date} 或更早的数据")
                return
            
            # 获取当前日期数据
            current_row = self.market_structure_df.iloc[current_index]
            industry_amounts = current_row['industry_amounts']
            industry_durations = current_row.get('industry_durations', {})
            industry_start_dates = current_row.get('industry_liquidity_start_dates', {})
            
            # 确保数据类型正确
            if not isinstance(industry_durations, dict) or pd.isna(industry_durations):
                industry_durations = {}
            if not isinstance(industry_start_dates, dict) or pd.isna(industry_start_dates):
                industry_start_dates = {}
            
            # 筛选条件：持续天数=1（新进入）且成交额>=100亿
            new_entry_industries = []
            
            for industry, amount in industry_amounts.items():
                duration = industry_durations.get(industry, 0)
                amount_yi = amount / 100000000  # 转换为亿
                
                # 筛选条件：持续天数=1且成交额>=100亿
                if duration == 1 and amount_yi >= 100:
                    start_date = industry_start_dates.get(industry, '/')
                    new_entry_industries.append({
                        'industry': industry,
                        'amount': amount_yi,
                        'start_date': start_date
                    })
            
            # 按成交额降序排列
            new_entry_industries.sort(key=lambda x: x['amount'], reverse=True)
            
            # 更新表格
            new_entry_sorting_enabled, new_entry_sort_state = self._begin_table_batch_update(self.new_entry_table, "new_entry_table")
            self.new_entry_table.clearContents()
            self.new_entry_table.setRowCount(len(new_entry_industries))
            
            for row_idx, industry_data in enumerate(new_entry_industries):
                # 行业名称
                name_item = SortableTableWidgetItem(industry_data['industry'])
                self.new_entry_table.setItem(row_idx, 0, name_item)
                
                # 成交额（亿）
                amount_item = NumericTableWidgetItem(f"{industry_data['amount']:.1f}")
                amount_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                # 新进入的行业用红色高亮
                amount_item.setForeground(QColor('#D32F2F'))
                self.new_entry_table.setItem(row_idx, 1, amount_item)
                
                # 起始日期
                date_item = SortableTableWidgetItem(str(industry_data['start_date']))
                date_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.new_entry_table.setItem(row_idx, 2, date_item)
            
            # 调整表格行高
            for i in range(len(new_entry_industries)):
                self.new_entry_table.setRowHeight(i, 25)
            
            # 强制刷新表格布局和滚动条
            self.new_entry_table.resizeRowsToContents()
            self.new_entry_table.viewport().update()
            self.new_entry_table.updateGeometry()
            self._end_table_batch_update(self.new_entry_table, new_entry_sorting_enabled, new_entry_sort_state)
            new_entry_sorting_enabled, new_entry_sort_state = None, None
                
        except Exception as e:
            with suppress(Exception):
                if new_entry_sorting_enabled is not None:
                    self._end_table_batch_update(self.new_entry_table, new_entry_sorting_enabled, new_entry_sort_state)
            import traceback
            print(f"更新新进入100亿行业表格时出错: {e}")
            print(traceback.format_exc())
    
    def get_cached_stock_data(self, stock_code):
        """获取缓存的股票数据"""
        if not self.cache_enabled:
            return None

        with self.stock_cache_lock:
            data = self.stock_data_cache.get(stock_code)
            if data is not None:
                # 访问即续命，避免频繁换出
                self.stock_data_cache.move_to_end(stock_code)
                self.cache_hit_count += 1
                return data

        self.cache_miss_count += 1
        return None
    
    def cache_stock_data(self, stock_code, data):
        """缓存股票数据"""
        if not self.cache_enabled:
            return

        with self.stock_cache_lock:
            # 插入或更新，并将最新使用的放到队尾
            self.stock_data_cache[stock_code] = data
            self.stock_data_cache.move_to_end(stock_code)

            # 如果缓存超过上限，按LRU驱逐
            while len(self.stock_data_cache) > self.max_cache_size:
                evicted_key, _ = self.stock_data_cache.popitem(last=False)
                self.stock_cache_evictions += 1
                # 避免命中率统计被驱逐影响
    
    def get_cached_industry_data(self, industry_name, date):
        """获取缓存的行业数据"""
        if not self.cache_enabled:
            return None

        with self.industry_cache_lock:
            bucket = self.industry_cache.get(industry_name)
            if bucket and date in bucket:
                self.cache_hit_count += 1
                bucket.move_to_end(date)
                return bucket[date]

        self.cache_miss_count += 1
        return None
    
    def get_previous_trading_day(self, current_date):
        """获取前一个交易日"""
        try:
            current_dt = pd.to_datetime(current_date)
            # 向前查找最近的交易日（最多查找7天）
            for i in range(1, 8):
                test_date = current_dt - pd.Timedelta(days=i)
                # 检查是否存在交易数据（通过检查market_structure_df中是否有该日期的数据）
                if self.market_structure_df is not None and not self.market_structure_df.empty:
                    dates = pd.to_datetime(self.market_structure_df['date'])
                    if test_date in dates.values:
                        return test_date
            return None
        except Exception as e:
            print(f"获取前一交易日失败: {e}")
            return None
    
    def cache_industry_data(self, industry_name, date, data):
        """缓存行业数据"""
        if not self.cache_enabled:
            return

        with self.industry_cache_lock:
            bucket = self.industry_cache.setdefault(industry_name, OrderedDict())
            bucket[date] = data
            bucket.move_to_end(date)

            # 限制单个行业的缓存数量
            while len(bucket) > self.industry_cache_per_industry_limit:
                bucket.popitem(last=False)
    
    def get_industry_breakthrough_count(self, industry_name, current_date):
        """获取指定行业在指定日期的突破（标红）个股数量"""
        try:
            if not industry_name or not current_date:
                return 0
            
            # 优先从缓存获取
            if self.cache_enabled:
                with self.breakthrough_cache_lock:
                    date_cache = self.industry_breakthrough_cache.setdefault(current_date, {})
                    if industry_name in date_cache:
                        return date_cache[industry_name]
            
            breakthrough_count = None
            
            # 尝试使用已有的行业缓存数据
            cached_industry_data = self.get_cached_industry_data(industry_name, current_date)
            if cached_industry_data is not None:
                breakthrough_count = sum(
                    1 for stock in cached_industry_data
                    if stock.get('startup_signal', 0) and pd.notna(stock.get('startup_signal', 0))
                    and stock.get('startup_signal', 0) > 0
                )
            
            # 如果行业数据未缓存，则直接计算
            if breakthrough_count is None:
                breakthrough_count = self._compute_breakthrough_count_direct(industry_name, current_date)
            
            # 记录缓存并返回
            if self.cache_enabled:
                with self.breakthrough_cache_lock:
                    date_cache = self.industry_breakthrough_cache.setdefault(current_date, {})
                    date_cache[industry_name] = breakthrough_count
            return breakthrough_count
        
        except Exception as e:
            print(f"计算行业突破数量出错 ({industry_name}, {current_date}): {e}")
            return 0
    
    def _compute_breakthrough_count_direct(self, industry_name, current_date):
        """直接遍历个股数据计算突破数量（当行业缓存不存在时调用）"""
        if self.industry_stocks_df is None or self.industry_stocks_df.empty:
            return 0
        
        if not self.processed_dir or not os.path.exists(self.processed_dir):
            return 0
        
        try:
            industry_stocks = self.industry_stocks_df[self.industry_stocks_df['行业'] == industry_name]
        except Exception:
            return 0
        
        if industry_stocks.empty:
            return 0
        
        breakthrough_count = 0

        for _, row in industry_stocks.iterrows():
            try:
                stock_code = str(row.get('代码', '')).strip()
                if not stock_code:
                    continue
                
                # 优先使用缓存的股票数据
                stock_data = self.get_cached_stock_data(stock_code)
                if stock_data is None:
                    stock_file = os.path.join(self.processed_dir, f"{stock_code}_daily.pkl")
                    if not os.path.exists(stock_file):
                        continue
                    stock_data = self._shrink_stock_dataframe(pd.read_pickle(stock_file))
                    self.cache_stock_data(stock_code, stock_data)
                
                if stock_data is None or stock_data.empty:
                    continue
                
                if current_date not in stock_data.index:
                    continue
                
                current_row = stock_data.loc[current_date]
                signal_value = current_row.get('启动突破信号', 0)
                
                if pd.notna(signal_value) and signal_value > 0:
                    breakthrough_count += 1
            
            except Exception:
                continue
        
        return breakthrough_count
    
    def get_cached_history_ranking(self, industry_name, end_date):
        """获取缓存的历史排名数据"""
        if not self.cache_enabled:
            return None

        with self.history_cache_lock:
            bucket = self.history_ranking_cache.get(industry_name)
            if bucket and end_date in bucket:
                self.cache_hit_count += 1
                bucket.move_to_end(end_date)
                return bucket[end_date]

        self.cache_miss_count += 1
        return None
    
    def cache_history_ranking(self, industry_name, end_date, chart_data):
        """缓存历史排名数据"""
        if not self.cache_enabled:
            return

        with self.history_cache_lock:
            bucket = self.history_ranking_cache.setdefault(industry_name, OrderedDict())
            bucket[end_date] = chart_data
            bucket.move_to_end(end_date)

            # 限制每个行业的缓存数量，保留最近 N 个日期的数据
            while len(bucket) > self.history_cache_per_industry_limit:
                bucket.popitem(last=False)
    
    def clear_cache(self):
        """清空缓存"""
        with self.stock_cache_lock:
            self.stock_data_cache.clear()
            self.stock_cache_evictions = 0
        with self.industry_cache_lock:
            self.industry_cache.clear()
        with self.history_cache_lock:
            self.history_ranking_cache.clear()
        with self.breakthrough_cache_lock:
            self.industry_breakthrough_cache.clear()
        self.cache_hit_count = 0
        self.cache_miss_count = 0
        print("缓存已清空")
    
    def print_cache_stats(self):
        """打印缓存统计信息"""
        total_requests = self.cache_hit_count + self.cache_miss_count
        hit_rate = (self.cache_hit_count / total_requests * 100) if total_requests > 0 else 0
        
        # 计算历史排名缓存数量
        history_cache_count = sum(len(dates) for dates in self.history_ranking_cache.values())
        
        print(f"缓存统计: 命中率 {hit_rate:.1f}% ({self.cache_hit_count}/{total_requests})")
        print(f"  股票数据缓存: {len(self.stock_data_cache)} 个, 驱逐 {self.stock_cache_evictions} 次")
        print(f"  行业数据缓存: {len(self.industry_cache)} 个行业")
        print(f"  历史排名缓存: {len(self.history_ranking_cache)} 行业, {history_cache_count} 个图表")

    def _shrink_stock_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """仅保留界面需要的列并尝试降精度，减少内存占用"""
        try:
            if df is None or df.empty:
                return df

            cols = [c for c in self.stock_columns_needed if c in df.columns]
            if cols:
                df = df.loc[:, cols].copy()
            else:
                return df

            # 下采样浮点与整数精度，减少内存
            for col in df.columns:
                if pd.api.types.is_float_dtype(df[col]):
                    df[col] = df[col].astype('float32')
                elif pd.api.types.is_integer_dtype(df[col]):
                    df[col] = pd.to_numeric(df[col], downcast='integer')
            return df
        except Exception:
            return df

    def _log_perf(self, label: str, start_ts: float, extra: str = ""):
        """轻量性能日志，便于观察耗时"""
        if not self.perf_log_enabled:
            return
        elapsed = (time.perf_counter() - start_ts) * 1000
        suffix = f" | {extra}" if extra else ""
        print(f"[PERF] {label}: {elapsed:.1f} ms{suffix}")

    def load_allowed_index_codes(self, force_reload=False):
        """加载ETF代码清单，返回允许展示的指数代码集合"""
        if not force_reload and self.allowed_index_codes is not None:
            return self.allowed_index_codes

        try:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidates = [
                os.path.join(project_root, "指数策略", "代码清单", "ETF代码.xlsx"),
                os.path.join(project_root, "代码清单", "ETF代码.xlsx"),
            ]

            for path in candidates:
                if os.path.isfile(path):
                    etf_df = pd.read_excel(path)
                    if etf_df.empty:
                        continue

                    code_column = "指数代码" if "指数代码" in etf_df.columns else etf_df.columns[0]
                    codes = (
                        etf_df[code_column]
                        .dropna()
                        .astype(str)
                        .str.strip()
                    )
                    codes = codes[codes != ""]
                    self.allowed_index_codes = set(codes.tolist())
                    print(f"ETF代码清单加载成功，共 {len(self.allowed_index_codes)} 个指数代码")
                    return self.allowed_index_codes

            print("未找到ETF代码.xlsx，指数过滤将跳过")
            self.allowed_index_codes = None
        except Exception as e:
            print(f"加载ETF代码清单时出错: {e}")
            self.allowed_index_codes = None

        return self.allowed_index_codes
    
    def load_data(self):
        """加载市场结构数据和行业个股对应关系"""
        try:
            # 重置调试标志，允许在数据重新加载时显示调试信息
            self._debug_printed = False
            self._ratio_debug_printed = False
            self._ratio_detail_printed = False
            self._chart_draw_printed = False
            self._current_date_printed = False
            self._ratio_found_printed = False
            self._last_chart_date = None
            self._chart_initialized = False
            self._debug_printed_ld_source_missing = False # Add this flag
            self._indices_data_cache = None
            self.allowed_index_codes = None
            self.saved_chart_data = None
            self._chart_data = []
            # 重置延迟加载的数据缓存，确保重新加载时能够刷新
            self.trend_liquidity_ratio = None
            self.trend_liquidity_ratio_kama = None
            self.trend_liquidity_ratio_kama_macd = None
            self.trend_liquidity_ratio_kama_signal = None
            self.trend_liquidity_ratio_kama_histogram = None
            self.limit_up_count = None
            self.limit_down_count = None
            self.new_high_250_count = None
            self.startup_breakthrough_count = None
            self.momentum_profit_effect = None
            self.top_50_gainers_avg_return = None
            self.top_10th_gainer_return = None
            self.market_weekly_adx_ratio = None
            self.market_daily_adx_ratio = None
            self.index_metrics_df = None
            
            # 获取程序所在目录
            if getattr(sys, 'frozen', False):
                base_dir = os.path.dirname(sys.executable)
            else:
                base_dir = os.path.dirname(os.path.abspath(__file__))
            
            # 创建市场指标计算器实例
            data_dir = os.path.join(base_dir, "data")
            self.market_indicators = MarketIndicators(data_dir)
            
            # 加载市场结构数据
            self.market_structure_df = self.market_indicators.load_market_structure()
            # 兼容：market_structure_df 的 date 既可能是 datetime，也可能是字符串。
            # 本 UI 的多处逻辑依赖 '%Y-%m-%d' 字符串比较，因此统一规范化为字符串格式。
            if self.market_structure_df is not None and not self.market_structure_df.empty:
                try:
                    ms_df = self.market_structure_df.copy()
                    ms_df['date'] = pd.to_datetime(ms_df['date'], errors='coerce')
                    ms_df = ms_df.dropna(subset=['date'])
                    ms_df['date'] = ms_df['date'].dt.strftime('%Y-%m-%d')
                    self.market_structure_df = ms_df
                except Exception as date_err:
                    print(f"市场结构数据 date 字段标准化失败: {date_err}")
            
            # 加载行业个股对应关系
            self.industry_stocks_df = self.market_indicators.load_industry_stocks()
            if self.industry_stocks_df is not None and not self.industry_stocks_df.empty:
                try:
                    grouped = (
                        self.industry_stocks_df
                        .dropna(subset=['行业', '代码'])
                        .astype({'行业': str, '代码': str})
                        .groupby('行业', observed=False)['代码']
                        .nunique()
                    )
                    self.industry_total_stock_counts = grouped.to_dict()
                except Exception as count_err:
                    print(f"统计行业总个股数量时出错: {count_err}")
                    self.industry_total_stock_counts = {}
            else:
                self.industry_total_stock_counts = {}
            
            # 加载趋势个股流动性数据
            self.trend_liquidity_data = self.market_indicators.load_trend_liquidity(use_latest=True)
            
            # 加载趋势行业数量数据
            self.trend_industry_count = self.market_indicators.load_trend_industry_count(use_latest=True)
            
            # 加载趋势个股数量数据
            self.trend_stock_count = self.market_indicators.load_trend_stock_count(use_latest=True)
            
            # 预处理日期索引
            date_mask = self.trend_liquidity_data.index >= pd.Timestamp('2014-01-01')
            plot_data = self.trend_liquidity_data[date_mask]
            self.all_dates = sorted(plot_data.index)
            self.date_to_idx = {date: idx for idx, date in enumerate(self.all_dates)}
            
            # 初始化日期筛选器
            self.init_date_filters()
            
            # 自动选择最新日期（通过信号机制自动更新图表）
            if self.date_list.count() > 0:
                self.date_list.setCurrentRow(0)  # 选择第一项（最新日期），会自动触发on_date_selected
            
            # 启动预加载（在后台线程中进行，避免阻塞UI）
            self.start_preload_cache()
            
        except Exception as e:
            import traceback
            print(f"加载数据出错: {e}")
            print(traceback.format_exc())

    def _lazy_get(self, cache_attr: str, loader, label: str):
        """Load heavy datasets on demand and log the elapsed time once."""
        value = getattr(self, cache_attr, None)
        if value is None and loader is not None:
            start = time.perf_counter()
            value = loader()
            setattr(self, cache_attr, value)
            if value is not None:
                elapsed = time.perf_counter() - start
                print(f"[LAZY] {label} 数据加载完成，用时 {elapsed:.2f}s")
        return value

    # ---- Lazy-loaded datasets -------------------------------------------------
    @property
    def trend_liquidity_ratio(self):
        return self._lazy_get(
            '_trend_liquidity_ratio',
            lambda: self.market_indicators.load_trend_liquidity_ratio(use_latest=True),
            '趋势流动性比例'
        )

    @trend_liquidity_ratio.setter
    def trend_liquidity_ratio(self, value):
        self._trend_liquidity_ratio = value

    @property
    def trend_liquidity_ratio_kama(self):
        return self._lazy_get(
            '_trend_liquidity_ratio_kama',
            lambda: self.market_indicators.load_trend_liquidity_ratio_kama(use_latest=True),
            '趋势流动性比例KAMA'
        )

    @trend_liquidity_ratio_kama.setter
    def trend_liquidity_ratio_kama(self, value):
        self._trend_liquidity_ratio_kama = value

    @property
    def trend_liquidity_ratio_kama_macd(self):
        return self._lazy_get(
            '_trend_liquidity_ratio_kama_macd',
            lambda: self.market_indicators.load_trend_liquidity_ratio_kama_macd(use_latest=True),
            '趋势流动性比例KAMA-MACD'
        )

    @trend_liquidity_ratio_kama_macd.setter
    def trend_liquidity_ratio_kama_macd(self, value):
        self._trend_liquidity_ratio_kama_macd = value

    @property
    def trend_liquidity_ratio_kama_signal(self):
        return self._lazy_get(
            '_trend_liquidity_ratio_kama_signal',
            lambda: self.market_indicators.load_trend_liquidity_ratio_kama_signal(use_latest=True),
            '趋势流动性比例KAMA信号'
        )

    @trend_liquidity_ratio_kama_signal.setter
    def trend_liquidity_ratio_kama_signal(self, value):
        self._trend_liquidity_ratio_kama_signal = value

    @property
    def trend_liquidity_ratio_kama_histogram(self):
        return self._lazy_get(
            '_trend_liquidity_ratio_kama_histogram',
            lambda: self.market_indicators.load_trend_liquidity_ratio_kama_histogram(use_latest=True),
            '趋势流动性比例KAMA柱状图'
        )

    @trend_liquidity_ratio_kama_histogram.setter
    def trend_liquidity_ratio_kama_histogram(self, value):
        self._trend_liquidity_ratio_kama_histogram = value

    @property
    def limit_up_count(self):
        return self._lazy_get(
            '_limit_up_count',
            lambda: self.market_indicators.load_limit_up_count(use_latest=True),
            '涨停家数'
        )

    @limit_up_count.setter
    def limit_up_count(self, value):
        self._limit_up_count = value

    @property
    def limit_down_count(self):
        return self._lazy_get(
            '_limit_down_count',
            lambda: self.market_indicators.load_limit_down_count(use_latest=True),
            '跌停家数'
        )

    @limit_down_count.setter
    def limit_down_count(self, value):
        self._limit_down_count = value

    @property
    def new_high_250_count(self):
        return self._lazy_get(
            '_new_high_250_count',
            lambda: self.market_indicators.load_new_high_250_count(use_latest=True),
            '250日新高数量'
        )

    @new_high_250_count.setter
    def new_high_250_count(self, value):
        self._new_high_250_count = value

    @property
    def startup_breakthrough_count(self):
        return self._lazy_get(
            '_startup_breakthrough_count',
            lambda: self.market_indicators.load_startup_breakthrough_stock_count(use_latest=True),
            '启动突破个股数量'
        )

    @startup_breakthrough_count.setter
    def startup_breakthrough_count(self, value):
        self._startup_breakthrough_count = value

    @property
    def momentum_profit_effect(self):
        return self._lazy_get(
            '_momentum_profit_effect',
            lambda: self.market_indicators.load_momentum_profit_effect(use_latest=True),
            '动量赚钱效应'
        )

    @momentum_profit_effect.setter
    def momentum_profit_effect(self, value):
        self._momentum_profit_effect = value

    @property
    def top_50_gainers_avg_return(self):
        return self._lazy_get(
            '_top_50_gainers_avg_return',
            lambda: self.market_indicators.load_top_50_gainers_avg_return(use_latest=True),
            '前50涨幅平均值'
        )

    @top_50_gainers_avg_return.setter
    def top_50_gainers_avg_return(self, value):
        self._top_50_gainers_avg_return = value

    @property
    def top_10th_gainer_return(self):
        return self._lazy_get(
            '_top_10th_gainer_return',
            lambda: self.market_indicators.load_top_10th_gainer_return(use_latest=True),
            '第10名涨幅'
        )

    @top_10th_gainer_return.setter
    def top_10th_gainer_return(self, value):
        self._top_10th_gainer_return = value

    @property
    def market_weekly_adx_ratio(self):
        return self._lazy_get(
            '_market_weekly_adx_ratio',
            lambda: self.market_indicators.load_market_weekly_adx_ratio(use_latest=True),
            '全市场周线ADX/50比值'
        )

    @market_weekly_adx_ratio.setter
    def market_weekly_adx_ratio(self, value):
        self._market_weekly_adx_ratio = value

    @property
    def market_daily_adx_ratio(self):
        return self._lazy_get(
            '_market_daily_adx_ratio',
            lambda: self.market_indicators.load_market_daily_adx_ratio(use_latest=True),
            '全市场日线ADX/50比值'
        )

    @market_daily_adx_ratio.setter
    def market_daily_adx_ratio(self, value):
        self._market_daily_adx_ratio = value

    def _load_index_metrics(self):
        try:
            metrics_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                '指数策略', 'processed_data', 'multi_index_backtest_metrics.csv'
            )
            if not os.path.exists(metrics_path):
                print(f"指数回测指标文件未找到: {metrics_path}")
                return None

            metrics_df = pd.read_csv(metrics_path)
            metrics_df['index_code'] = metrics_df['index_code'].astype(str).str.strip()

            allowed_codes = self.load_allowed_index_codes()
            if allowed_codes:
                before_count = len(metrics_df)
                metrics_df = metrics_df[metrics_df['index_code'].isin(allowed_codes)]
                if len(metrics_df) != before_count:
                    print(f"指数回测指标数据已按ETF代码清单过滤: {len(metrics_df)}/{before_count}")
            print(f"成功加载指数回测指标数据，共 {len(metrics_df)} 条记录")
            return metrics_df
        except Exception as exc:
            print(f"加载指数回测指标时出错: {exc}")
            return None

    @property
    def index_metrics_df(self):
        return self._lazy_get('_index_metrics_df', self._load_index_metrics, '指数回测指标')

    @index_metrics_df.setter
    def index_metrics_df(self, value):
        self._index_metrics_df = value

    def start_preload_cache(self):
        """启动缓存预加载"""
        try:
            import threading
            
            def preload_worker():
                """预加载工作线程"""
                try:
                    total_start = time.perf_counter()
                    print("开始预加载热门行业数据...")
                    
                    # 获取最新日期
                    if not hasattr(self, 'all_dates') or not self.all_dates:
                        return
                    
                    latest_date = self.all_dates[0]  # 最新日期
                    
                    # 获取当日的行业数据，选择成交额前10的行业进行预加载
                    if self.market_structure_df is not None:
                        latest_row = self.market_structure_df[self.market_structure_df['date'] == latest_date]
                        if not latest_row.empty:
                            industry_amounts = latest_row.iloc[0]['industry_amounts']
                            if isinstance(industry_amounts, dict):
                                # 按成交额排序，取前10个行业
                                top_industries = sorted(industry_amounts.items(), 
                                                       key=lambda x: x[1], reverse=True)[:10]
                                
                                for industry_name, _ in top_industries:
                                    try:
                                        # 预加载行业股票数据
                                        if self.get_cached_industry_data(industry_name, latest_date) is None:
                                            self.preload_industry_data(industry_name, latest_date)
                                        
                                        # 预加载历史排名数据
                                        if self.get_cached_history_ranking(industry_name, latest_date) is None:
                                            self.preload_history_ranking(industry_name, latest_date)
                                            
                                    except Exception as e:
                                        print(f"预加载行业 {industry_name} 失败: {e}")
                                
                                print(f"预加载完成，缓存了 {len(top_industries)} 个热门行业的数据")
                                self._log_perf("preload.hot_industries", total_start, f"count={len(top_industries)}")
                                self.print_cache_stats()
                    
                except Exception as e:
                    print(f"预加载过程出错: {e}")
            
            # 在后台线程中运行预加载
            preload_thread = threading.Thread(target=preload_worker, daemon=True)
            preload_thread.start()
            
        except Exception as e:
            print(f"启动预加载失败: {e}")

    
    def preload_industry_data(self, industry_name, current_date):
        """预加载指定行业的数据"""
        try:
            total_start = time.perf_counter()
            if self.industry_stocks_df is None or self.industry_stocks_df.empty:
                return
                
            industry_stocks = self.industry_stocks_df[self.industry_stocks_df['行业'] == industry_name]
            if industry_stocks.empty:
                return
            
            stock_info = []
            loaded_count = 0
            previous_date = self.get_previous_trading_day(current_date)
            
            # 预加载股票数据
            for _, row in industry_stocks.iterrows():
                try:
                    stock_code = str(row['代码']).strip()
                    stock_name = str(row['名称']).strip()
                    
                    if not stock_code or not stock_name:
                        continue
                    
                    # 检查缓存
                    stock_data = self.get_cached_stock_data(stock_code)
                    if stock_data is None:
                        # 从文件加载并缓存
                        stock_file = os.path.join(self.processed_dir, f"{stock_code}_daily.pkl")
                        if os.path.exists(stock_file):
                            stock_data = self._shrink_stock_dataframe(pd.read_pickle(stock_file))
                            self.cache_stock_data(stock_code, stock_data)
                            loaded_count += 1
                    
                    # 处理当日数据
                    if stock_data is not None and not stock_data.empty and current_date in stock_data.index:
                        current_data = stock_data.loc[current_date]
                        
                        # 获取昨日AMOUNT_RANK数据
                        yesterday_amount_rank = 0
                        if previous_date is not None and previous_date in stock_data.index:
                            previous_data = stock_data.loc[previous_date]
                            yesterday_amount_rank = previous_data['AMOUNT_RANK'] if 'AMOUNT_RANK' in previous_data else 0
                        
                        stock_info.append({
                            'code': stock_code,
                            'name': stock_name,
                            'trend': current_data['BASICTREND'] if 'BASICTREND' in current_data else 0,
                            'amount': current_data['成交额'] if '成交额' in current_data else 0,
                            'amount_change_pct': current_data['AMOUNT_CHANGE'] if 'AMOUNT_CHANGE' in current_data else 0,
                            'amount_change_ma5': current_data['AMOUNT_CHANGE_MA5'] if 'AMOUNT_CHANGE_MA5' in current_data else 0,
                            'adx': current_data['ADX'] if 'ADX' in current_data else 0,
                            'stdbias': current_data['STDBIAS'] if 'STDBIAS' in current_data else 0,
                            'max_gain': current_data['FUTURE_MAX_GAIN'] if 'FUTURE_MAX_GAIN' in current_data else 0,
                            'strategy_holding_days': current_data['启动突破策略持有时间'] if '启动突破策略持有时间' in current_data else 0,
                            'industry_rank': current_data['行业持有时间排名'] if '行业持有时间排名' in current_data else 0,
                            'amount_rank': current_data['AMOUNT_RANK'] if 'AMOUNT_RANK' in current_data else 0,
                            'yesterday_amount_rank': yesterday_amount_rank,
                            'startup_signal': current_data['启动突破信号'] if '启动突破信号' in current_data else 0,
                            'volume_ma5_percentile': current_data['成交额MA5分位数'] if '成交额MA5分位数' in current_data else None
                        })
                        
                except Exception:
                    continue
            
            # 排序并缓存处理后的数据：趋势优先，其次启动突破信号，最后按成交额
            sort_key = lambda x: (-x['trend'], -(1 if x['startup_signal'] > 0 else 0), -x['amount'])
            stock_info.sort(key=sort_key)
            self.cache_industry_data(industry_name, current_date, stock_info)
            
            print(f"预加载行业 {industry_name}: 加载了 {loaded_count} 个新股票，处理了 {len(stock_info)} 只股票")
            self._log_perf("preload.industry", total_start, f"{industry_name} stocks={len(stock_info)}")
            
        except Exception as e:
            print(f"预加载行业 {industry_name} 数据失败: {e}")
    
    def preload_history_ranking(self, industry_name, current_date):
        """预加载指定行业的历史排名数据"""
        try:
            total_start = time.perf_counter()
            if self.market_structure_df is None or self.market_structure_df.empty:
                return
            
            # 将当前日期转换为datetime
            current_dt = pd.to_datetime(current_date)
            
            # 获取最近30个交易日的数据
            dates = pd.to_datetime(self.market_structure_df['date'])
            recent_dates = dates[dates <= current_dt].sort_values(ascending=False)[:30]
            recent_dates = recent_dates.sort_values()  # 按时间正序排列用于绘图
            
            # 准备数据
            ranks = []
            amounts = []
            crowding_values = []
            date_list = []
            
            for date in recent_dates:
                date_str = date.strftime('%Y-%m-%d')
                matching_rows = self.market_structure_df[self.market_structure_df['date'] == date_str]
                if matching_rows.empty:
                    continue
                    
                row = matching_rows.iloc[0]
                industry_amounts = row['industry_amounts']
                industry_crowding = row.get('industry_crowding', {})
                
                # 获取行业排名
                sorted_industries = sorted(industry_amounts.items(), key=lambda x: x[1], reverse=True)
                rank = next((i + 1 for i, (ind, _) in enumerate(sorted_industries) if ind == industry_name), 0)
                
                if rank > 0:
                    amount = industry_amounts.get(industry_name, 0) / 100000000  # 转换为亿
                    crowding = industry_crowding.get(industry_name, 0) * 100 if isinstance(industry_crowding, dict) else 0  # 转换为百分比
                    
                    ranks.append(rank)
                    amounts.append(amount)
                    crowding_values.append(crowding)
                    date_list.append(date)
            
            # 准备图表数据
            chart_data = {
                'ranks': ranks,
                'amounts': amounts,
                'crowding_values': crowding_values,
                'date_list': date_list
            }
            
            # 缓存处理后的数据
            self.cache_history_ranking(industry_name, current_date, chart_data)
            
            print(f"预加载历史排名 {industry_name}: 处理了 {len(date_list)} 个日期的数据")
            self._log_perf("preload.history", total_start, f"{industry_name} days={len(date_list)}")
            
        except Exception as e:
            print(f"预加载行业 {industry_name} 历史排名失败: {e}")
    
    def setup_cache_shortcuts(self):
        """设置缓存管理快捷键"""
        try:
            from PyQt6.QtGui import QAction, QKeySequence
            from PyQt6.QtCore import Qt
            
            # 清除缓存快捷键 Ctrl+Shift+C
            clear_cache_action = QAction("清除缓存", self)
            clear_cache_action.setShortcut(QKeySequence("Ctrl+Shift+C"))
            clear_cache_action.triggered.connect(self.clear_cache_with_message)
            self.addAction(clear_cache_action)
            
            # 显示缓存统计快捷键 Ctrl+Shift+S
            show_stats_action = QAction("显示缓存统计", self)
            show_stats_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
            show_stats_action.triggered.connect(self.print_cache_stats)
            self.addAction(show_stats_action)
            
            # 切换缓存开关快捷键 Ctrl+Shift+T
            toggle_cache_action = QAction("切换缓存", self)
            toggle_cache_action.setShortcut(QKeySequence("Ctrl+Shift+T"))
            toggle_cache_action.triggered.connect(self.toggle_cache)
            self.addAction(toggle_cache_action)
            
            print("缓存管理快捷键已设置:")
            print("  Ctrl+Shift+C: 清除缓存")
            print("  Ctrl+Shift+S: 显示缓存统计")
            print("  Ctrl+Shift+T: 切换缓存开关")
            
        except Exception as e:
            print(f"设置缓存快捷键失败: {e}")
    
    def clear_cache_with_message(self):
        """清除缓存并显示消息"""
        with self.stock_cache_lock:
            stock_count = len(self.stock_data_cache)
        with self.industry_cache_lock:
            industry_count = len(self.industry_cache)
        with self.history_cache_lock:
            history_count = sum(len(dates) for dates in self.history_ranking_cache.values())
        total_count = stock_count + industry_count + history_count
        self.clear_cache()
        print(f"已清除 {total_count} 个缓存项 (股票:{stock_count}, 行业:{industry_count}, 历史排名:{history_count})")
    
    def toggle_cache(self):
        """切换缓存开关"""
        self.cache_enabled = not self.cache_enabled
        status = "启用" if self.cache_enabled else "禁用"
        print(f"缓存已{status}")
    
    def on_date_selected(self, current, previous):
        """日期选择变化时的处理"""
        industry_sorting_enabled = None
        industry_sort_state = None
        try:
            # 从列表项文本中提取日期（去掉趋势行业数量部分）
            current_date = current.text().split('[')[0].strip()
            
            # 更新趋势个股流动性图表
            self.update_trend_liquidity_chart(current_date)
            
            # 更新市场结构行业筛选表格
            self.update_market_structure_table(current_date)
            
            # 更新新进入100亿行业表格
            self.update_new_entry_table(current_date)

            # 更新短期行业排名表格（新增维度）
            self.update_short_term_industry_table(current_date)
            
            # 获取当前日期的市场结构数据
            market_rows = self.market_structure_df[self.market_structure_df['date'] == current_date]
            if market_rows.empty:
                # 如果没有找到当前日期的数据，查找最近的历史数据
                current_dt = pd.to_datetime(current_date)
                all_dates = pd.to_datetime(self.market_structure_df['date']).sort_values()
                available_dates = all_dates[all_dates <= current_dt]
                if available_dates.empty:
                    print(f"没有找到 {current_date} 或更早的市场结构数据")
                    return
                latest_available_date = available_dates.iloc[-1]
                market_rows = self.market_structure_df[self.market_structure_df['date'] == latest_available_date.strftime('%Y-%m-%d')]
                print(f"使用 {latest_available_date.strftime('%Y-%m-%d')} 的市场结构数据（最接近 {current_date}）")
            
            row = market_rows.iloc[0]
            industry_amounts = row['industry_amounts']
            industry_durations = row.get('industry_durations', {})
            industry_start_dates = row.get('industry_liquidity_start_dates', {})
            industry_crowding = row.get('industry_crowding', {})  # 获取拥挤度数据
            industry_trend_crowding = row.get('industry_trend_crowding', {})  # 趋势拥挤度（旧口径，趋势成交额）
            industry_trend_counts = row.get('industry_trend_stock_counts', {})  # 获取趋势个股数量
            
            # 确保 industry_durations 是字典类型
            if not isinstance(industry_durations, dict) or pd.isna(industry_durations):
                industry_durations = {}
                
            # 确保 industry_start_dates 是字典类型
            if not isinstance(industry_start_dates, dict) or pd.isna(industry_start_dates):
                industry_start_dates = {}
                
            # 确保 industry_crowding 是字典类型
            if not isinstance(industry_crowding, dict) or pd.isna(industry_crowding):
                industry_crowding = {}

            # 确保 industry_trend_crowding 是字典类型
            if not isinstance(industry_trend_crowding, dict) or pd.isna(industry_trend_crowding):
                industry_trend_crowding = {}

            # 确保趋势个股数量为字典
            if not isinstance(industry_trend_counts, dict) or pd.isna(industry_trend_counts):
                industry_trend_counts = {}
            
            # 计算排名变化（用于显示在持续天数后）
            current_sorted = sorted(industry_amounts.items(), key=lambda x: x[1], reverse=True)
            current_ranks = {industry: rank + 1 for rank, (industry, amount) in enumerate(current_sorted)}
            
            # 获取前一个交易日数据来计算排名变化
            prev_ranks = {}
            prev_industry_trend_counts = {}
            if self.market_structure_df is not None:
                current_dt = pd.to_datetime(current_date)
                all_dates = pd.to_datetime(self.market_structure_df['date']).sort_values()
                current_index = all_dates[all_dates <= current_dt].index[-1] if any(all_dates <= current_dt) else None
                
                if current_index is not None and current_index > 0:
                    prev_row = self.market_structure_df.iloc[current_index - 1]
                    prev_industry_amounts = prev_row['industry_amounts']
                    if isinstance(prev_industry_amounts, dict):
                        prev_sorted = sorted(prev_industry_amounts.items(), key=lambda x: x[1], reverse=True)
                        prev_ranks = {industry: rank + 1 for rank, (industry, amount) in enumerate(prev_sorted)}
                    prev_industry_trend_counts = prev_row.get('industry_trend_stock_counts', {})
                    if not isinstance(prev_industry_trend_counts, dict) or pd.isna(prev_industry_trend_counts):
                        prev_industry_trend_counts = {}
                    else:
                        try:
                            if not getattr(self, '_debug_prev_trend_logged', False):
                                sample_items = list(prev_industry_trend_counts.items())[:10]
                                print(f"[趋势颜色调试] 前一日样本: {sample_items}")
                                self._debug_prev_trend_logged = True
                        except Exception:
                            pass
            
            # 转换为列表并排序（按成交额排序），同时计算排名变化
            industry_list = []
            for ind, amt in industry_amounts.items():
                duration = industry_durations.get(ind, 0)
                start_date = industry_start_dates.get(ind, '/')
                crowding = industry_crowding.get(ind, 0)
                trend_stock_count = industry_trend_counts.get(ind, 0)
                try:
                    trend_stock_count = int(trend_stock_count)
                except (TypeError, ValueError):
                    trend_stock_count = 0
                total_stock_count = self.industry_total_stock_counts.get(ind, 0)
                try:
                    total_stock_count = int(total_stock_count)
                except (TypeError, ValueError):
                    total_stock_count = 0
                breakthrough_count = self.get_industry_breakthrough_count(ind, current_date)
                prev_trend_count = prev_industry_trend_counts.get(ind, None)
                try:
                    prev_trend_count = int(prev_trend_count)
                except (TypeError, ValueError):
                    prev_trend_count = None
                trend_diff = None
                
                # 计算排名变化
                current_rank = current_ranks.get(ind, 999)
                prev_rank = prev_ranks.get(ind, 999)
                
                if prev_rank != 999:
                    if current_rank < prev_rank:
                        rank_change = f"+{prev_rank - current_rank}"
                    elif current_rank > prev_rank:
                        rank_change = f"-{current_rank - prev_rank}"
                    else:
                        rank_change = "0"
                else:
                    rank_change = "新"
                
                industry_list.append((ind, amt, breakthrough_count, duration, trend_stock_count, total_stock_count, start_date, crowding, rank_change, prev_trend_count))
            
            industry_list.sort(key=lambda x: x[1], reverse=True)
            
            # 更新行业表格（避免排序状态下逐行 setItem 导致行移动/残留）
            industry_sorting_enabled, industry_sort_state = self._begin_table_batch_update(self.industry_table, "industry_table")
            self.industry_table.clearContents()
            self.industry_table.setRowCount(len(industry_list))
            self.industry_table.setColumnCount(8)
            self.industry_table.setHorizontalHeaderLabels(['行业名称', '成交额', '突破数', '持续天数', '趋势个股', '排名变化', '拥挤度', '起始日期'])
            
            for i, (industry, amount, breakthrough_count, duration, trend_stock_count, total_stock_count, start_date, crowding, rank_change, prev_trend_count) in enumerate(industry_list):
                # 行业名称
                name_item = SortableTableWidgetItem(industry)
                self.industry_table.setItem(i, 0, name_item)
                
                # 成交额
                amount_in_billions = amount/100000000
                amount_item = AmountTableWidgetItem(f"{amount_in_billions:.1f}亿")
                amount_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.industry_table.setItem(i, 1, amount_item)
                
                # 突破数
                breakthrough_item = NumericTableWidgetItem(str(int(breakthrough_count)))
                breakthrough_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if breakthrough_count > 0:
                    breakthrough_item.setForeground(QColor('red'))
                else:
                    breakthrough_item.setForeground(QColor('#555555'))
                self.industry_table.setItem(i, 2, breakthrough_item)
                
                # 持续天数 - 只显示成交额大于100亿且持续天数大于0的行业持续天数
                if amount_in_billions >= 100 and duration > 0:
                    duration_item = DurationTableWidgetItem(f"{duration}天")
                    duration_item.setForeground(QColor('red'))
                else:
                    duration_item = DurationTableWidgetItem("")
                duration_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.industry_table.setItem(i, 3, duration_item)
                
                # 趋势个股数量
                total_display = total_stock_count if total_stock_count else 0
                trend_text = f"{int(trend_stock_count)}/{int(total_display)}" if total_display else f"{int(trend_stock_count)}/-"
                trend_sort_key = trend_stock_count if total_display else trend_stock_count
                trend_count_item = SortableTableWidgetItem(trend_text, trend_sort_key)
                trend_count_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if prev_trend_count is not None:
                    trend_diff = trend_stock_count - prev_trend_count
                    if trend_diff > 0:
                        trend_count_item.setForeground(QColor('#C62828'))  # 红色：数量增加
                    elif trend_diff == 0:
                        trend_count_item.setForeground(QColor('#1565C0'))  # 蓝色：数量持平
                    else:
                        trend_count_item.setForeground(QColor('#2E7D32'))  # 绿色：数量减少
                else:
                    if trend_stock_count > 0:
                        trend_count_item.setForeground(QColor('#1565C0'))  # 蓝色强调（无昨日数据）
                    else:
                        trend_count_item.setForeground(QColor('#555555'))
                tooltip_total = total_stock_count if total_stock_count > 0 else "未知"
                if prev_trend_count is not None and trend_diff is not None:
                    trend_count_item.setToolTip(
                        f"趋势个股: {trend_stock_count} / 总个股: {tooltip_total}\n昨日: {prev_trend_count} (Δ{trend_diff:+d})"
                    )
                else:
                    trend_count_item.setToolTip(f"趋势个股: {trend_stock_count} / 总个股: {tooltip_total}")
                self.industry_table.setItem(i, 4, trend_count_item)

                # 排名变化列
                rank_change_item = RankChangeTableWidgetItem(rank_change)
                rank_change_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                # 根据排名变化设置颜色
                if rank_change.startswith('+') or rank_change == '新':
                    rank_change_item.setForeground(QColor('#2E7D32'))  # 绿色（提升）
                elif rank_change.startswith('-'):
                    rank_change_item.setForeground(QColor('#D32F2F'))  # 红色（下降）
                else:
                    rank_change_item.setForeground(QColor('#000000'))  # 黑色（无变化）
                self.industry_table.setItem(i, 5, rank_change_item)
                
                # 拥挤度 - 显示拥挤度数值并根据数值添加颜色标识
                if crowding > 0:
                    crowding_item = PercentageTableWidgetItem(f"{crowding*100:.1f}%")
                    # 根据拥挤度数值设置颜色
                    if crowding >= 0.98:
                        crowding_item.setForeground(QColor('green'))  # 98%以上用绿色
                    elif crowding >= 0.9:
                        crowding_item.setForeground(QColor('red'))  # 90-98%用红色
                    elif crowding >= 0.5:
                        crowding_item.setForeground(QColor('orange'))  # 50-90%用橙色
                    else:
                        crowding_item.setForeground(QColor('black'))  # 50%以下用黑色
                else:
                    crowding_item = NumericTableWidgetItem("")
                try:
                    trend_crowding_value = industry_trend_crowding.get(industry, 0.0) if isinstance(industry_trend_crowding, dict) else 0.0
                    if crowding > 0 or trend_crowding_value > 0:
                        crowding_item.setToolTip(
                            f"总成交额口径: {crowding*100:.1f}%\n趋势成交额口径: {trend_crowding_value*100:.1f}%"
                        )
                except Exception:
                    pass
                crowding_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.industry_table.setItem(i, 6, crowding_item)
                
                # 起始日期（最后一列）
                start_date_item = SortableTableWidgetItem(start_date if start_date != '/' else "")
                start_date_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if start_date != '/':
                    start_date_item.setForeground(QColor('blue'))
                self.industry_table.setItem(i, 7, start_date_item)
                
                # 设置行号颜色标识（前10名且成交额>100亿，区分新进行业与原有行业）
                prev_rank_value = prev_ranks.get(industry, 999)
                is_new_top10 = (
                    i < 10
                    and amount_in_billions > 100
                    and bool(prev_ranks)
                    and (prev_rank_value == 999 or prev_rank_value > 10)
                )

                if i < 10 and amount_in_billions > 100:  # 前10名且成交额>100亿
                    row_color = QColor('#FF9800') if is_new_top10 else QColor('red')
                    for col in range(self.industry_table.columnCount()):
                        item = self.industry_table.item(i, col)
                        if item and item.text():  # 只对有内容的单元格设置颜色
                            if col == 3 and duration > 0:  # 持续天数列已经有自己的红色，不覆盖
                                continue
                            elif col == 4:  # 趋势个股列已有颜色
                                continue
                            elif col == 5:  # 排名变化列已经有自己的颜色逻辑，不覆盖
                                continue
                            elif col == 6 and crowding > 0:  # 拥挤度列已有颜色
                                continue
                            elif col == 7 and start_date != '/':  # 起始日期列已经有自己的蓝色，不覆盖
                                continue
                            else:
                                if col in [0, 1]:
                                    item.setForeground(row_color)
            
            # 调整列宽
            self.industry_table.setColumnWidth(0, 108)  # 行业名称列宽
            self.industry_table.setColumnWidth(1, 70)   # 成交额列宽
            self.industry_table.setColumnWidth(2, 60)   # 突破数列宽
            self.industry_table.setColumnWidth(3, 60)   # 持续天数列宽
            self.industry_table.setColumnWidth(4, 70)   # 趋势个股列宽
            self.industry_table.setColumnWidth(5, 60)   # 排名变化列宽
            self.industry_table.setColumnWidth(6, 60)   # 拥挤度列宽
            self.industry_table.setColumnWidth(7, 80)   # 起始日期列宽
            
            # 强制刷新行业表格布局
            self.industry_table.resizeRowsToContents()
            self.industry_table.viewport().update()
            self.industry_table.updateGeometry()
            self._end_table_batch_update(self.industry_table, industry_sorting_enabled, industry_sort_state)
            industry_sorting_enabled, industry_sort_state = None, None
            
            # 如果有当前选择的行业，自动更新第四列个股列表（实现第四列与第二列数据联动）
            if self.current_selected_industry and self.current_selected_industry in industry_amounts:
                self.update_stock_list(self.current_selected_industry, current_date, update_trend_chart=False)
            # 如果还没有选择行业，自动选择成交额最大的行业（默认显示最新一天数据）
            elif not self.current_selected_industry and industry_list:
                # 选择成交额最大的行业（已经按成交额排序，第一个就是最大的）
                top_industry = industry_list[0][0]  # 获取行业名称
                self.current_selected_industry = top_industry
                self.update_stock_list(top_industry, current_date, update_trend_chart=False)

            self.schedule_trend_chart_resize()

        except Exception as e:
            with suppress(Exception):
                if industry_sorting_enabled is not None:
                    self._end_table_batch_update(self.industry_table, industry_sorting_enabled, industry_sort_state)
            import traceback
            print(f"更新数据时出错: {e}")
            print(traceback.format_exc())
            


    def update_stock_list(self, industry_name, current_date, update_trend_chart=True):
        """
        更新个股列表

        参数:
        industry_name: 行业名称
        current_date: 当前日期
        update_trend_chart: 是否更新趋势图表
        """
        try:
            print(f"开始更新个股列表 - 行业: {industry_name}, 日期: {current_date}")
            total_start = time.perf_counter()
            sort_key = lambda x: (-x['trend'], -(1 if x['startup_signal'] > 0 else 0), -x['amount'])

            cached_data = self.get_cached_industry_data(industry_name, current_date)
            if cached_data is not None:
                print(f"使用缓存数据 - 行业: {industry_name}, 日期: {current_date}")
                # 缓存中已按排序键存储，这里直接复用顺序，避免重复排序
                self.populate_stock_table(list(cached_data))
                self.print_cache_stats()
                self._log_perf("stock_list.cached", total_start, f"{industry_name} cached_count={len(cached_data)}")
                # 缓存命中时仍需刷新依赖当前日期的数据展示
                self.update_history_ranking(industry_name, current_date)
                self.update_position_signals(current_date)
                return

            if not self.processed_dir or not os.path.exists(self.processed_dir):
                print(f"数据目录不存在: {self.processed_dir}")
                return

            if not industry_name or pd.isna(industry_name) or str(industry_name).strip() == '':
                print(f"无效的行业名称: {industry_name}")
                return

            if update_trend_chart:
                self.update_trend_liquidity_chart(current_date)

            if self.industry_stocks_df is None or self.industry_stocks_df.empty:
                print("行业股票数据为空")
                return

            try:
                industry_stocks = self.industry_stocks_df[self.industry_stocks_df['行业'] == industry_name]
                print(f"找到 {len(industry_stocks)} 只股票属于行业: {industry_name}")
                if industry_stocks.empty:
                    print(f"警告: 行业 '{industry_name}' 没有找到对应的股票")
                    self.stock_table.setRowCount(0)
                    return
            except Exception as e:
                print(f"筛选行业股票时出错: {e}")
                return

            stock_entries = []
            cached_stock_data = {}
            missing_entries = []

            for idx, row in industry_stocks.iterrows():
                try:
                    stock_code = row['代码']
                    stock_name = row['名称']

                    if pd.isna(stock_code) or pd.isna(stock_name):
                        print(f"跳过无效股票数据: 代码={stock_code}, 名称={stock_name}")
                        continue

                    stock_code = str(stock_code).strip()
                    stock_name = str(stock_name).strip()

                    if not stock_code or not stock_name:
                        print(f"跳过空的股票数据: 代码={stock_code}, 名称={stock_name}")
                        continue

                    stock_file = os.path.join(self.processed_dir, f"{stock_code}_daily.pkl")
                    if not os.path.exists(stock_file):
                        continue

                    stock_entries.append({'code': stock_code, 'name': stock_name, 'file_path': stock_file})

                    stock_data = self.get_cached_stock_data(stock_code)
                    cached_stock_data[stock_code] = stock_data
                    if stock_data is None:
                        missing_entries.append((stock_code, stock_file))

                except Exception as err:
                    print(f"处理股票数据时出错 (索引 {idx}): {err}")
                    continue

            if missing_entries:
                max_workers = min(8, max(2, (os.cpu_count() or 4)))
                io_start = time.perf_counter()
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_map = {
                        executor.submit(pd.read_pickle, file_path): (code, file_path)
                        for code, file_path in missing_entries
                    }
                    for future in as_completed(future_map):
                        code, file_path = future_map[future]
                        try:
                            data = self._shrink_stock_dataframe(future.result())
                            if data is not None:
                                cached_stock_data[code] = data
                                self.cache_stock_data(code, data)
                        except Exception as load_exc:
                            print(f"加载股票 {code} 数据失败: {load_exc}")
                            cached_stock_data[code] = None
                self._log_perf("stock_list.load_missing", io_start, f"missing={len(missing_entries)}")

            previous_date = self.get_previous_trading_day(current_date)
            build_start = time.perf_counter()
            stock_info = []
            for entry in stock_entries:
                stock_code = entry['code']
                stock_name = entry['name']
                stock_data = cached_stock_data.get(stock_code)

                if stock_data is None or stock_data.empty:
                    continue

                try:
                    if current_date not in stock_data.index:
                        continue
                    current_data = stock_data.loc[current_date]
                except Exception:
                    continue

                yesterday_amount_rank = 0
                try:
                    if previous_date is not None and previous_date in stock_data.index:
                        previous_data = stock_data.loc[previous_date]
                        yesterday_amount_rank = previous_data['AMOUNT_RANK'] if 'AMOUNT_RANK' in previous_data else 0
                except Exception:
                    yesterday_amount_rank = 0

                try:
                    stock_info.append({
                        'code': stock_code,
                        'name': stock_name,
                        'trend': current_data['BASICTREND'] if 'BASICTREND' in current_data else 0,
                        'amount': current_data['成交额'] if '成交额' in current_data else 0,
                        'amount_change_pct': current_data['AMOUNT_CHANGE'] if 'AMOUNT_CHANGE' in current_data else 0,
                        'amount_change_ma5': current_data['AMOUNT_CHANGE_MA5'] if 'AMOUNT_CHANGE_MA5' in current_data else 0,
                        'adx': current_data['ADX'] if 'ADX' in current_data else 0,
                        'stdbias': current_data['STDBIAS'] if 'STDBIAS' in current_data else 0,
                        'max_gain': current_data['FUTURE_MAX_GAIN'] if 'FUTURE_MAX_GAIN' in current_data else 0,
                        'strategy_holding_days': current_data['启动突破策略持有时间'] if '启动突破策略持有时间' in current_data else 0,
                        'industry_rank': current_data['行业持有时间排名'] if '行业持有时间排名' in current_data else 0,
                        'amount_rank': current_data['AMOUNT_RANK'] if 'AMOUNT_RANK' in current_data else 0,
                        'yesterday_amount_rank': yesterday_amount_rank,
                        'startup_signal': current_data['启动突破信号'] if '启动突破信号' in current_data else 0,
                        'volume_ma5_percentile': current_data['成交额MA5分位数'] if '成交额MA5分位数' in current_data else None
                    })
                except Exception:
                    continue
            self._log_perf("stock_list.build", build_start, f"count={len(stock_info)}")

            # 排序并缓存处理后的数据：趋势优先，其次启动突破信号，最后按成交额
            stock_info.sort(key=sort_key)
            self.cache_industry_data(industry_name, current_date, stock_info)

            # 填充表格
            self.populate_stock_table(stock_info)

            # 更新历史排名
            self.update_history_ranking(industry_name, current_date)

            # 更新指数Position信号显示
            self.update_position_signals(current_date)

            # 强制刷新所有表格的布局和滚动条
            QCoreApplication.processEvents()

            if hasattr(self, 'market_structure_table'):
                self.market_structure_table.viewport().update()
                self.market_structure_table.updateGeometry()

            if hasattr(self, 'industry_table'):
                self.industry_table.viewport().update()
                self.industry_table.updateGeometry()

            print(f"成功完成行业 '{industry_name}' 的个股列表更新，显示了 {len(stock_info)} 只股票")
            self.print_cache_stats()
            self._log_perf("stock_list.total", total_start, f"{industry_name} {current_date} count={len(stock_info)}")

        except Exception as e:
            import traceback
            print(f"更新个股列表时出错 (行业: {industry_name}): {e}")
            print(traceback.format_exc())
    def populate_stock_table(self, stock_info):
        """填充股票表格"""
        try:
            # 安全地清除和重建表格
            try:
                stock_sorting_enabled, stock_sort_state = False, None
                stock_sorting_enabled, stock_sort_state = self._begin_table_batch_update(self.stock_table, "stock_table")
                # 清除旧的内容
                self.stock_table.clearContents()
                self.stock_table.setRowCount(0)  # 清空表格
                self.current_stock_info = []
                
                if not stock_info:
                    print(f"没有有效的股票数据")
                    return
                    
                print(f"准备显示 {len(stock_info)} 只股票")
                self.stock_table.setRowCount(len(stock_info))
                self.current_stock_info = list(stock_info)
                
                # 定义更深的绿色
                dark_green = QColor(0, 128, 0)  # RGB值，可以调整为更深的绿色
                
                # 更新个股列表
                for row, stock in enumerate(stock_info):
                    try:
                        # 代码名称列 (包含策略持有时间)
                        trend_mark = "🔥" if stock['trend'] > 0 else "  "
                        # 添加策略持有时间
                        holding_time_str = f"({stock['strategy_holding_days']:.0f})" if stock['strategy_holding_days'] > 0 else ""
                        code_name = CodeNameTableWidgetItem(f"{trend_mark}{stock['code']} - {stock['name']} {holding_time_str}")
                        code_name.setData(Qt.ItemDataRole.UserRole, stock['code'])
                        code_name.setData(Qt.ItemDataRole.UserRole + 1, stock['name'])
                        code_name.setData(Qt.ItemDataRole.UserRole + 2, stock)
                        
                        # 根据启动突破信号设置名称颜色
                        if stock['startup_signal'] > 0:
                            code_name.setForeground(QColor('red'))  # 有启动突破信号时名称显示红色
                        
                        self.stock_table.setItem(row, 0, code_name)
                        
                        # 成交额排名列 (显示格式: 当日排名|昨日排名↑/↓)
                        if stock['amount_rank'] > 0:
                            today_rank = int(stock['amount_rank'])
                            yesterday_rank = int(stock['yesterday_amount_rank']) if stock['yesterday_amount_rank'] > 0 else 0
                            
                            # 计算排名变动
                            if yesterday_rank > 0:
                                if yesterday_rank > today_rank:
                                    change_symbol = "↑"
                                    rank_text = f"{today_rank}|{yesterday_rank}{change_symbol}"
                                    rank_color = QColor('red')  # 排名上升用红色
                                elif yesterday_rank < today_rank:
                                    change_symbol = "↓"
                                    rank_text = f"{today_rank}|{yesterday_rank}{change_symbol}"
                                    rank_color = QColor('green')  # 排名下降用绿色
                                else:
                                    rank_text = f"{today_rank}|{yesterday_rank}="
                                    rank_color = QColor('black')  # 排名不变用黑色
                            else:
                                # 昨日无排名数据，只显示今日排名
                                rank_text = f"{today_rank}|-"
                                rank_color = QColor('blue')  # 新上榜用蓝色
                        else:
                            rank_text = "-"
                            rank_color = QColor('gray')
                        
                        # 为复杂排名格式创建自定义排序项
                        if stock['amount_rank'] > 0:
                            amount_rank = NumericTableWidgetItem(f"{int(stock['amount_rank'])}")
                            amount_rank.setText(rank_text)  # 显示复杂格式，但按当日排名数值排序
                        else:
                            amount_rank = NumericTableWidgetItem(rank_text)
                        amount_rank.setForeground(rank_color)
                        amount_rank.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 1, amount_rank)
                        
                        # ADX列 (移到第2列)
                        adx = NumericTableWidgetItem(f"{stock['adx']:.0f}")
                        adx.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 2, adx)
                        
                        # 60日最大涨幅列 (移到第3列)
                        max_gain = PercentageTableWidgetItem(f"{stock['max_gain']:.1f}%")
                        if stock['max_gain'] > 0:
                            max_gain.setForeground(QColor('red'))
                        max_gain.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 3, max_gain)
                        
                        # 成交额列 (移到第4列)
                        amount = AmountTableWidgetItem(f"{stock['amount'] / 100000000:.2f}亿")
                        amount.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 4, amount)
                        
                        # 成交额MA5分位数列 (第5列)
                        if 'volume_ma5_percentile' in stock and not pd.isna(stock['volume_ma5_percentile']):
                            percentile_text = f"{stock['volume_ma5_percentile']:.0f}%"
                            percentile = PercentageTableWidgetItem(percentile_text)
                            # 根据分位数设置颜色：>80%红色，<20%绿色
                            if stock['volume_ma5_percentile'] > 80:
                                percentile.setForeground(QColor('red'))
                            elif stock['volume_ma5_percentile'] < 20:
                                percentile.setForeground(QColor('green'))
                        else:
                            percentile = NumericTableWidgetItem("-")
                            percentile.setForeground(QColor('gray'))
                        percentile.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 5, percentile)
                        
                        # 环比列 (移到第6列)
                        if stock['amount_change_pct'] > 0:
                            change_text = f"↑{stock['amount_change_pct']:.1f}%"
                            change = PercentageTableWidgetItem(change_text)
                            change.setForeground(QColor('red'))
                        elif stock['amount_change_pct'] < 0:
                            change_text = f"↓{abs(stock['amount_change_pct']):.1f}%"
                            change = PercentageTableWidgetItem(change_text)
                            change.setForeground(dark_green)
                        else:
                            change = PercentageTableWidgetItem("0.0%")
                        change.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 6, change)
                        
                        # BIAS列 (移到第7列)
                        bias = NumericTableWidgetItem(f"{stock['stdbias']:.1f}")
                        if stock['stdbias'] > 2:
                            bias.setForeground(QColor('red'))
                        elif stock['stdbias'] < -1:
                            bias.setForeground(dark_green)
                        bias.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 7, bias)
                        
                        # 行业排名列 (移到第8列)
                        industry_rank = NumericTableWidgetItem(f"{stock['industry_rank']:.0f}" if stock['industry_rank'] > 0 else "-")
                        if stock['industry_rank'] > 0:
                            # 根据排名设置颜色：前3名红色，4-10名橙色，其他黑色
                            if stock['industry_rank'] <= 3:
                                industry_rank.setForeground(QColor('red'))
                            elif stock['industry_rank'] <= 10:
                                industry_rank.setForeground(QColor('orange'))
                            else:
                                industry_rank.setForeground(QColor('black'))
                        else:
                            industry_rank.setForeground(QColor('gray'))
                        industry_rank.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 8, industry_rank)
                        
                    except Exception as e:
                        print(f"更新股票表格第 {row} 行时出错 ({stock.get('code', 'unknown')}): {e}")
                        continue
                        
            except Exception as e:
                print(f"设置股票表格时出错: {e}")
                return
            finally:
                with suppress(Exception):
                    self._end_table_batch_update(self.stock_table, stock_sorting_enabled, stock_sort_state)
                
        except Exception as e:
            print(f"填充股票表格时出错: {e}")
            # 发生错误时清空表格，避免显示不完整的数据
            try:
                self.stock_table.setRowCount(0)
            except:
                pass

    def on_stock_table_clicked(self, item):
        """当点击股票列表时的处理"""
        # 不再更新K线图，保持原有的Position信号显示
        pass

    def on_stock_row_header_double_clicked(self, row):
        """双击个股列表序号时打开K线查看器"""
        try:
            if row < 0 or not hasattr(self, 'stock_table'):
                return

            stock_item = self.stock_table.item(row, 0)
            if stock_item is None:
                QMessageBox.warning(self, "提示", "无法获取该行的股票信息")
                return

            stock_data = stock_item.data(Qt.ItemDataRole.UserRole + 2)
            if not stock_data:
                stock_data = {
                    'code': stock_item.data(Qt.ItemDataRole.UserRole),
                    'name': stock_item.data(Qt.ItemDataRole.UserRole + 1)
                }

            if not stock_data or not stock_data.get('code'):
                QMessageBox.warning(self, "提示", "当前行没有有效的股票代码")
                return

            self._open_stock_viewer_window(stock_data)
        except Exception as e:
            print(f"双击个股序号时出错: {e}")
            QMessageBox.warning(self, "提示", f"打开股票查看器时发生错误: {e}")

    def on_stock_table_item_double_clicked(self, item):
        """双击代码-名称单元格时打开K线查看器"""
        try:
            if item is None or item.column() != 0:
                return
            self.on_stock_row_header_double_clicked(item.row())
        except Exception as e:
            print(f"双击个股单元格时出错: {e}")

    def _open_stock_viewer_window(self, stock_data):
        """使用StockViewer显示选中个股的K线图"""
        try:
            from utils.stock_viewer import StockViewer
        except ImportError as import_error:
            QMessageBox.critical(self, "错误", f"无法导入StockViewer模块: {import_error}")
            return

        stock_code = str(stock_data.get('code', '')).strip()
        stock_name = stock_data.get('name', '')

        if not stock_code:
            QMessageBox.warning(self, "提示", "没有有效的股票代码，无法打开K线图。")
            return

        # 清理已关闭的窗口引用
        self.open_stock_viewers = [viewer for viewer in self.open_stock_viewers if viewer]

        # 如果窗口已存在，则直接激活
        for viewer in self.open_stock_viewers:
            try:
                if viewer.isVisible() and viewer.stock_code_entry.text().strip() == stock_code:
                    viewer.raise_()
                    viewer.activateWindow()
                    return
            except Exception:
                continue

        try:
            stock_viewer = StockViewer(self.data_dir)
        except Exception as init_error:
            QMessageBox.critical(self, "错误", f"创建股票查看器失败: {init_error}")
            return

        stock_viewer.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        stock_viewer.stock_code_entry.setText(stock_code)

        # 根据当前选择的日期设置查看范围（若可用）
        current_item = getattr(self, 'date_list', None).currentItem() if hasattr(self, 'date_list') and self.date_list else None
        if current_item:
            date_text = current_item.text().split('[')[0].strip()
            selected_date = QDate.fromString(date_text, "yyyy-MM-dd")
            if selected_date.isValid():
                stock_viewer.end_date.setDate(selected_date)
                stock_viewer.start_date.setDate(selected_date.addYears(-1))

        stock_viewer.show()
        stock_viewer.raise_()
        stock_viewer.activateWindow()

        try:
            stock_viewer.query_stock()
        except Exception as query_error:
            print(f"自动查询股票 {stock_code} 数据时出错: {query_error}")

        self._register_stock_viewer(stock_viewer)

    def _register_stock_viewer(self, viewer):
        """登记新打开的StockViewer窗口，防止被回收"""
        if viewer not in self.open_stock_viewers:
            self.open_stock_viewers.append(viewer)
            viewer.destroyed.connect(lambda _=None, ref=viewer: self._unregister_stock_viewer(ref))

    def _unregister_stock_viewer(self, viewer):
        """移除已经关闭的StockViewer引用"""
        try:
            if viewer in self.open_stock_viewers:
                self.open_stock_viewers.remove(viewer)
        except Exception:
            pass

    def load_indices_position_data(self, force_reload=False):
        """加载所有指数的position数据，带内存缓存"""
        if not force_reload and self._indices_data_cache is not None:
            return self._indices_data_cache

        try:
            indices_data = {}
            indices_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), '指数策略', 'processed_data')
            if not os.path.isdir(indices_dir):
                print(f"指数策略目录不存在: {indices_dir}")
                self._indices_data_cache = {}
                return self._indices_data_cache

            for file in os.listdir(indices_dir):
                if not file.endswith('_indicators.csv'):
                    continue
                file_path = os.path.join(indices_dir, file)
                try:
                    df = pd.read_csv(file_path, encoding='utf-8-sig')
                    df['date'] = pd.to_datetime(df['date'])
                    df.set_index('date', inplace=True)

                    index_code = file.split('-')[0]
                    index_name = file.split('-')[1].replace('_indicators.csv', '')

                    indices_data[index_code] = {
                        'name': index_name,
                        'data': df[['POSITION']].copy() if 'POSITION' in df.columns else pd.DataFrame()
                    }
                except Exception as read_exc:
                    print(f"读取指数文件 {file} 时出错: {read_exc}")
                    continue

            self._indices_data_cache = indices_data
            return self._indices_data_cache
        except Exception as e:
            print(f"加载指数position数据时出错: {e}")
            if self._indices_data_cache is None:
                self._indices_data_cache = {}
            return self._indices_data_cache

    def update_position_signals(self, current_date):
        """更新指数Position信号显示，并合并回测指标"""
        try:
            def _exp_profit_value(info):
                val = info.get('expected_profit')
                return val if isinstance(val, (int, float)) else float('-inf')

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
            
            # 指定的主要指数代码（主要指数 Position）
            # 4个宽基 + 4个行业指数，按固定顺序展示
            main_indices_codes = ["399673", "000300", "000905", "000852", "931079", "H30590", "000813", "930713"]

            allowed_codes = self.allowed_index_codes if self.allowed_index_codes is not None else self.load_allowed_index_codes()
            
            # 上部分：主要指数
            top_indices = []
            # 中部分：position>20的指数
            middle_indices = []
            # 下部分：昨天position<50且今天>20的指数
            bottom_indices = []
            # 第四部分：昨天position>20且今天<50的指数
            reverse_indices = []
            
            for index_code, index_info in indices_data.items():
                if allowed_codes is not None and index_code not in allowed_codes:
                    continue

                if index_info['data'].empty:
                    continue
                    
                # 获取今天的position值
                today_position = None
                yesterday_position = None
                
                if current_dt in index_info['data'].index:
                    today_position = index_info['data'].loc[current_dt, 'POSITION']
                
                if yesterday_dt in index_info['data'].index:
                    yesterday_position = index_info['data'].loc[yesterday_dt, 'POSITION']

                # 新增：获取胜率和预期盈利
                win_rate = '-'
                expected_profit = '-'
                if self.index_metrics_df is not None and not self.index_metrics_df.empty:
                    metric_row = self.index_metrics_df[self.index_metrics_df['index_code'] == index_code]
                    if not metric_row.empty:
                        win_rate = metric_row.iloc[0]['win_rate_pct']
                        expected_profit = metric_row.iloc[0]['expected_profit_pct']

                # 创建包含所有信息的字典
                full_info = {
                    'code': index_code,
                    'name': index_info['name'],
                    'position': today_position,
                    'yesterday_position': yesterday_position,
                    'win_rate': win_rate,
                    'expected_profit': expected_profit
                }
                
                # 上部分：主要指数（无论position值如何都显示）
                if index_code in main_indices_codes and today_position is not None:
                    top_indices.append(full_info)
                
                # 中部分：今天position>20的指数（排除主要指数）
                if (today_position is not None and today_position > 20 and 
                    index_code not in main_indices_codes):
                    middle_indices.append(full_info)
                
                # 下部分：昨天position<50且今天>20的指数（排除主要指数）
                if (yesterday_position is not None and yesterday_position < 50 and
                    today_position is not None and today_position > 20 and
                    index_code not in main_indices_codes):
                    bottom_indices.append(full_info)

                # 第四部分：昨天position>20且今天<50的指数（排除主要指数）
                if (yesterday_position is not None and yesterday_position > 20 and
                    today_position is not None and today_position < 50 and
                    index_code not in main_indices_codes):
                    reverse_indices.append(full_info)

            # 更新上部分表格（主要指数按指定顺序显示）
            self.top_table.setRowCount(len(top_indices))
            sorted_top_indices = sorted(top_indices, key=lambda x: main_indices_codes.index(x['code']))
            
            for i, index_info in enumerate(sorted_top_indices):
                self.top_table.setItem(i, 0, SortableTableWidgetItem(index_info['code']))
                self.top_table.setItem(i, 1, SortableTableWidgetItem(index_info['name']))
                position_item = NumericTableWidgetItem(f"{index_info['position']:.1f}")
                
                # 应用颜色逻辑
                today_pos = index_info.get('position')
                yesterday_pos = index_info.get('yesterday_position')
                if today_pos is not None and yesterday_pos is not None:
                    if today_pos >= 50 and yesterday_pos >= 50:
                        position_item.setForeground(QColor('orange'))
                    elif today_pos <= 20 and yesterday_pos <= 20:
                        position_item.setForeground(QColor('green'))
                    elif yesterday_pos <= 20 and today_pos >= 50:
                        position_item.setForeground(QColor('red'))

                self.top_table.setItem(i, 2, position_item)
                # 新增列
                win_rate_val = index_info['win_rate']
                win_rate_item = NumericTableWidgetItem(f'{win_rate_val:.2f}' if isinstance(win_rate_val, (int, float)) else '-')
                self.top_table.setItem(i, 3, win_rate_item)

                exp_profit_val = index_info['expected_profit']
                exp_profit_item = NumericTableWidgetItem(f'{exp_profit_val:.2f}' if isinstance(exp_profit_val, (int, float)) else '-')
                self.top_table.setItem(i, 4, exp_profit_item)

            # 更新中部分表格
            self.middle_table.setRowCount(len(middle_indices))
            for i, index_info in enumerate(sorted(middle_indices, key=_exp_profit_value, reverse=True)):
                self.middle_table.setItem(i, 0, SortableTableWidgetItem(index_info['code']))
                name_item = SortableTableWidgetItem(index_info['name'])
                position_item = NumericTableWidgetItem(f"{index_info['position']:.1f}")

                # 应用颜色逻辑
                today_pos = index_info.get('position')
                yesterday_pos = index_info.get('yesterday_position')
                if today_pos is not None and yesterday_pos is not None:
                    if today_pos >= 50 and yesterday_pos >= 50:
                        position_item.setForeground(QColor('orange'))
                    elif today_pos <= 20 and yesterday_pos <= 20:
                        position_item.setForeground(QColor('green'))
                    elif yesterday_pos <= 20 and today_pos >= 50:
                        position_item.setForeground(QColor('red'))

                self.middle_table.setItem(i, 1, name_item)
                self.middle_table.setItem(i, 2, position_item)
                # 新增列
                win_rate_val = index_info['win_rate']
                win_rate_item = NumericTableWidgetItem(f'{win_rate_val:.2f}' if isinstance(win_rate_val, (int, float)) else '-')
                self.middle_table.setItem(i, 3, win_rate_item)

                exp_profit_val = index_info['expected_profit']
                exp_profit_item = NumericTableWidgetItem(f'{exp_profit_val:.2f}' if isinstance(exp_profit_val, (int, float)) else '-')
                if isinstance(exp_profit_val, (int, float)) and exp_profit_val > 1:
                    name_item.setForeground(QColor('red'))
                self.middle_table.setItem(i, 4, exp_profit_item)

            # 更新下部分表格
            self.bottom_table.setRowCount(len(bottom_indices))
            for i, index_info in enumerate(sorted(bottom_indices, key=_exp_profit_value, reverse=True)):
                self.bottom_table.setItem(i, 0, SortableTableWidgetItem(index_info['code']))
                name_item = SortableTableWidgetItem(index_info['name'])
                self.bottom_table.setItem(i, 1, name_item)

                # 新增列
                win_rate_val = index_info['win_rate']
                win_rate_item = NumericTableWidgetItem(f'{win_rate_val:.2f}' if isinstance(win_rate_val, (int, float)) else '-')
                self.bottom_table.setItem(i, 2, win_rate_item)

                exp_profit_val = index_info['expected_profit']
                exp_profit_item = NumericTableWidgetItem(f'{exp_profit_val:.2f}' if isinstance(exp_profit_val, (int, float)) else '-')
                if isinstance(exp_profit_val, (int, float)) and exp_profit_val > 1:
                    name_item.setForeground(QColor('red'))
                self.bottom_table.setItem(i, 3, exp_profit_item)

            # 更新第四部分表格
            self.reverse_table.setRowCount(len(reverse_indices))
            for i, index_info in enumerate(sorted(reverse_indices, key=_exp_profit_value, reverse=True)):
                self.reverse_table.setItem(i, 0, SortableTableWidgetItem(index_info['code']))
                name_item = SortableTableWidgetItem(index_info['name'])
                self.reverse_table.setItem(i, 1, name_item)

                win_rate_val = index_info['win_rate']
                win_rate_item = NumericTableWidgetItem(f'{win_rate_val:.2f}' if isinstance(win_rate_val, (int, float)) else '-')
                self.reverse_table.setItem(i, 2, win_rate_item)

                exp_profit_val = index_info['expected_profit']
                exp_profit_item = NumericTableWidgetItem(f'{exp_profit_val:.2f}' if isinstance(exp_profit_val, (int, float)) else '-')
                if isinstance(exp_profit_val, (int, float)) and exp_profit_val > 1:
                    name_item.setForeground(QColor('red'))
                self.reverse_table.setItem(i, 3, exp_profit_item)

        except Exception as e:
            import traceback
            print(f"更新Position信号时出错: {e}")
            print(traceback.format_exc())

    def on_industry_clicked(self, item):
        """当点击行业表格时的处理"""
        row = item.row()
        industry_item = self.industry_table.item(row, 0)
        if industry_item:
            industry_name = industry_item.text()
            # 记录当前选择的行业
            self.current_selected_industry = industry_name
            current_item = self.date_list.currentItem()
            if current_item:
                current_date = current_item.text().split('[')[0].strip()
                # 调用更新方法，但避免重新绘制趋势图
                self.update_stock_list(industry_name, current_date, update_trend_chart=False)
                # 更新历史排名图表
                self.update_history_ranking(industry_name, current_date)

    def on_market_structure_clicked(self, item):
        """当点击市场结构筛选表格时的处理"""
        row = item.row()
        industry_item = self.market_structure_table.item(row, 0)
        if industry_item:
            industry_name = industry_item.text()
            # 记录当前选择的行业
            self.current_selected_industry = industry_name
            current_item = self.date_list.currentItem()
            if current_item:
                current_date = current_item.text().split('[')[0].strip()
                # 调用更新方法，联动第三列显示该行业的个股列表和历史排名
                self.update_stock_list(industry_name, current_date, update_trend_chart=False)
                # 更新历史排名图表
                self.update_history_ranking(industry_name, current_date)

    def on_new_entry_clicked(self, item):
        """当点击新进入100亿行业表格时的处理"""
        row = item.row()
        industry_item = self.new_entry_table.item(row, 0)
        if industry_item:
            industry_name = industry_item.text()
            # 记录当前选择的行业
            self.current_selected_industry = industry_name
            current_item = self.date_list.currentItem()
            if current_item:
                current_date = current_item.text().split('[')[0].strip()
                # 调用更新方法，联动第三列显示该行业的个股列表和历史排名
                self.update_stock_list(industry_name, current_date, update_trend_chart=False)
                # 更新历史排名图表
                self.update_history_ranking(industry_name, current_date)

    def update_history_ranking(self, industry_name, current_date):
        """更新行业历史排名图表"""
        try:
            print(f"开始更新历史排名图表 - 行业: {industry_name}, 日期: {current_date}")
            total_start = time.perf_counter()
            
            # 首先检查缓存
            cached_chart_data = self.get_cached_history_ranking(industry_name, current_date)
            if cached_chart_data is not None:
                print(f"使用缓存的历史排名数据 - 行业: {industry_name}, 日期: {current_date}")
                self.render_history_ranking_chart(industry_name, cached_chart_data)
                self._log_perf("history.cached", total_start, f"{industry_name}")
                return
            
            # 将当前日期转换为datetime
            current_dt = pd.to_datetime(current_date)
            
            # 获取最近30个交易日的数据
            dates = pd.to_datetime(self.market_structure_df['date'])
            recent_dates = dates[dates <= current_dt].sort_values(ascending=False)[:30]
            recent_dates = recent_dates.sort_values()  # 按时间正序排列用于绘图
            
            # 准备数据
            ranks = []
            amounts = []
            crowding_values = []  # 新增拥挤度数据
            trend_crowding_values = []  # 趋势拥挤度（趋势成交额口径）
            date_list = []
            
            trend_counts = []

            for date in recent_dates:
                date_str = date.strftime('%Y-%m-%d')
                row = self.market_structure_df[self.market_structure_df['date'] == date_str].iloc[0]
                industry_amounts = row['industry_amounts']
                industry_crowding = row.get('industry_crowding', {})  # 获取拥挤度数据
                industry_trend_crowding = row.get('industry_trend_crowding', {})
                industry_trend_counts = row.get('industry_trend_stock_counts', {})
                if not isinstance(industry_trend_counts, dict) or pd.isna(industry_trend_counts):
                    industry_trend_counts = {}
                
                # 获取行业排名
                sorted_industries = sorted(industry_amounts.items(), key=lambda x: x[1], reverse=True)
                rank = next((i + 1 for i, (ind, _) in enumerate(sorted_industries) if ind == industry_name), 0)
                
                if rank > 0:
                    amount = industry_amounts.get(industry_name, 0) / 100000000  # 转换为亿
                    crowding = industry_crowding.get(industry_name, 0) * 100 if isinstance(industry_crowding, dict) else 0  # 转换为百分比
                    trend_crowding = (
                        industry_trend_crowding.get(industry_name, 0) * 100
                        if isinstance(industry_trend_crowding, dict)
                        else 0
                    )
                    trend_count = 0
                    if isinstance(industry_trend_counts, dict):
                        trend_count = industry_trend_counts.get(industry_name, 0) or 0
                    try:
                        trend_count = int(trend_count)
                    except (TypeError, ValueError):
                        trend_count = 0
                    
                    ranks.append(rank)
                    amounts.append(amount)
                    crowding_values.append(crowding)
                    trend_crowding_values.append(trend_crowding)
                    trend_counts.append(trend_count)
                    date_list.append(date)
            
            # 准备图表数据
            chart_data = {
                'ranks': ranks,
                'amounts': amounts,
                'crowding_values': crowding_values,
                'trend_crowding_values': trend_crowding_values,
                'trend_counts': trend_counts,
                'date_list': date_list
            }
            
            # 缓存处理后的数据
            self.cache_history_ranking(industry_name, current_date, chart_data)
            
            # 渲染图表
            self.render_history_ranking_chart(industry_name, chart_data)
            self._log_perf("history.build", total_start, f"{industry_name} days={len(date_list)}")
            
        except Exception as e:
            import traceback
            print(f"更新历史排名图表时出错: {e}")
            print(traceback.format_exc())
    
    def render_history_ranking_chart(self, industry_name, chart_data):
        """渲染历史排名图表"""
        try:
            ranks = chart_data['ranks']
            amounts = chart_data['amounts']
            crowding_values = chart_data.get('crowding_values', [])
            trend_crowding_values = chart_data.get('trend_crowding_values', [])
            trend_counts = chart_data.get('trend_counts', [])
            date_list = chart_data['date_list']
            
            # 更新标签
            self.history_label.setText(f"历史排名走势 - {industry_name}（近30天）")
            
            # 清除旧图
            self.figure.clear()
            self.figure.patch.set_facecolor('#FFFBE6')  # 设置图形背景色
            
            # 创建四个子图（上中下排列）
            ax1 = self.figure.add_subplot(411)  # 排名走势
            ax2 = self.figure.add_subplot(412, sharex=ax1)  # 成交额走势
            ax3 = self.figure.add_subplot(413, sharex=ax1)  # 趋势个股数量走势
            ax4 = self.figure.add_subplot(414, sharex=ax1)  # 拥挤度走势
            
            # 设置子图背景色
            ax1.set_facecolor('#FFFBE6')
            ax2.set_facecolor('#FFFBE6')
            ax3.set_facecolor('#FFFBE6')
            ax4.set_facecolor('#FFFBE6')
            
            # 使用索引作为X轴，而不是实际日期，避免非交易日间隔变大问题
            indices = np.arange(len(date_list))
            
            # 绘制排名走势（第一个子图）
            ax1.plot(indices, ranks, color='gray', linewidth=1.5)
            
            # 分别绘制前10名和其他排名的点
            for i, rank in enumerate(ranks):
                color = 'red' if rank <= 10 else 'gray'
                ax1.scatter(indices[i], rank, color=color, s=50, zorder=5)
                # 添加排名标签
                ax1.annotate(f'{rank}', 
                            (indices[i], rank),
                            xytext=(0, 5), 
                            textcoords='offset points',
                            ha='center',
                            color=color,
                            weight='bold' if rank <= 10 else 'normal')
            
            ax1.set_ylabel('排名', fontsize=10)
            ax1.set_title(f'{industry_name} - 排名走势', pad=10, fontsize=12)
            ax1.invert_yaxis()
            ax1.grid(True, linestyle='--', alpha=0.3)
            
            # 添加前10名分界线
            ax1.axhline(y=10.5, color='red', linestyle='--', alpha=0.3)
            ax1.text(indices[0], 10.5, 'TOP 10', color='red', alpha=0.8, 
                    verticalalignment='bottom', horizontalalignment='left')
            
            # 绘制成交额走势（第二个子图）
            ax2.plot(indices, amounts, color='orange', linewidth=2)  # 成交额连线
            ax2.scatter(indices, amounts, color='orange', s=50, zorder=5)
            
            # 只在最后一天显示成交额标签
            if len(amounts) > 0:
                last_idx = indices[-1]
                last_amount = amounts[-1]
                last_rank = ranks[-1]
                
                # 根据排名设置标签颜色
                label_color = 'red' if last_rank <= 10 else 'gray'
                weight = 'bold' if last_rank <= 10 else 'normal'
                
                # 只在最后一天添加标签
                ax2.annotate(f'{last_amount:.1f}', 
                           (last_idx, last_amount),
                           xytext=(0, 10), 
                           textcoords='offset points',
                           ha='center',
                           color=label_color,
                           weight=weight,
                           fontsize=10)
            
            ax2.set_ylabel('成交额(亿)', fontsize=10)
            ax2.set_title(f'{industry_name} - 成交额走势', pad=10, fontsize=12)
            ax2.grid(True, linestyle='--', alpha=0.3)
            
            # 移除原来的循环标签代码，因为我们只显示最后一天的数据
            
            # 绘制趋势个股数量走势（第三个子图）
            total_stocks_in_industry = self.industry_total_stock_counts.get(industry_name, 0)
            if trend_counts and len(trend_counts) == len(indices):
                ax3.plot(indices, trend_counts, color='#1565C0', linewidth=2)
                ax3.scatter(indices, trend_counts, color='#1565C0', s=45, zorder=5)

                last_idx = indices[-1]
                last_trend = trend_counts[-1]
                trend_label = f'{last_trend}/{total_stocks_in_industry}' if total_stocks_in_industry else f'{last_trend}'
                ax3.annotate(trend_label,
                             (last_idx, last_trend),
                             xytext=(0, 10),
                             textcoords='offset points',
                             ha='center',
                             color='#0D47A1',
                             weight='bold' if last_trend > 0 else 'normal',
                             fontsize=10)
            else:
                ax3.text(0.5, 0.5, '暂无趋势个股数据',
                         horizontalalignment='center', verticalalignment='center',
                         transform=ax3.transAxes, color='gray')

            ax3.set_ylabel('趋势个股(支)', fontsize=10)
            ax3.set_title(f'{industry_name} - 趋势个股数量', pad=10, fontsize=12)
            ax3.grid(True, linestyle='--', alpha=0.3)

            # 绘制拥挤度走势（第四个子图）
            has_total = bool(crowding_values) and any(c > 0 for c in crowding_values)
            has_trend = bool(trend_crowding_values) and len(trend_crowding_values) == len(indices)
            if has_total or has_trend:
                if has_total:
                    ax4.plot(indices, crowding_values, color='purple', linewidth=2, label='总口径')
                if has_trend:
                    ax4.plot(indices, trend_crowding_values, color='gray', linewidth=1.5, linestyle='--', alpha=0.85, label='趋势口径')
                
                # 根据拥挤度值设置不同颜色的散点
                if has_total:
                    for i, crowding in enumerate(crowding_values):
                        if crowding >= 98:
                            color = 'green'  # 98%以上用绿色
                        elif crowding >= 90:
                            color = 'red'  # 90-98%用红色
                        elif crowding >= 50:
                            color = 'orange'  # 50-90%用橙色
                        else:
                            color = 'black'  # 50%以下用黑色
                        ax4.scatter(indices[i], crowding, color=color, s=50, zorder=5)
                if has_trend:
                    ax4.scatter(indices, trend_crowding_values, color='gray', s=20, zorder=4, alpha=0.6)
                
                if has_total and len(crowding_values) > 0:
                    last_idx = indices[-1]
                    last_crowding = crowding_values[-1]
                    
                    if last_crowding >= 98:
                        label_color = 'green'
                    elif last_crowding >= 90:
                        label_color = 'red'
                    elif last_crowding >= 50:
                        label_color = 'orange'
                    else:
                        label_color = 'black'
                    
                    weight = 'bold' if last_crowding >= 90 else 'normal'
                    
                    ax4.annotate(f'{last_crowding:.1f}', 
                               (last_idx, last_crowding),
                               xytext=(0, 10), 
                               textcoords='offset points',
                               ha='center',
                               color=label_color,
                               weight=weight,
                               fontsize=10)
                
                ax4.axhline(y=50, color='gray', linestyle='--', alpha=0.3)
                ax4.axhline(y=90, color='orange', linestyle='--', alpha=0.3)
                ax4.axhline(y=98, color='red', linestyle='--', alpha=0.3)
                if has_total and has_trend:
                    ax4.legend(loc='upper left', fontsize=8, frameon=False)
            else:
                ax4.text(0.5, 0.5, '暂无拥挤度数据', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=ax4.transAxes, color='gray')
            
            ax4.set_ylabel('拥挤度(%)', fontsize=10)
            ax4.set_title(f'{industry_name} - 拥挤度走势', pad=10, fontsize=12)
            ax4.grid(True, linestyle='--', alpha=0.3)
            
            # 优化X轴标签显示
            if len(indices) <= 5:
                tick_indices = indices
            elif len(indices) <= 15:
                tick_indices = indices[::2]
            else:
                step = max(1, len(indices) // 8)
                tick_indices = indices[::step]
                if tick_indices[-1] != indices[-1]:
                    tick_indices = np.append(tick_indices, indices[-1])
            
            tick_labels = [date_list[i].strftime('%m-%d') for i in tick_indices]
            
            # 设置X轴刻度和标签
            ax1.set_xticks(tick_indices)
            ax1.set_xticklabels(tick_labels, rotation=45)
            ax2.set_xticks(tick_indices)
            ax2.set_xticklabels(tick_labels, rotation=45)
            ax3.set_xticks(tick_indices)
            ax3.set_xticklabels(tick_labels, rotation=45)
            ax4.set_xticks(tick_indices)
            ax4.set_xticklabels(tick_labels, rotation=45)
            
            # 在前几个图表中隐藏X轴标签
            ax1.tick_params(axis='x', labelbottom=False)
            ax2.tick_params(axis='x', labelbottom=False)
            ax3.tick_params(axis='x', labelbottom=False)
            
            # 调整布局
            try:
                self.figure.tight_layout()
            except:
                # 如果tight_layout失败，使用subplots_adjust
                self.figure.subplots_adjust(left=0.1, right=0.95, top=0.95, bottom=0.1, hspace=0.3)
            self.canvas.draw()
            
        except Exception as e:
            import traceback
            print(f"渲染历史排名图表时出错: {e}")
            print(traceback.format_exc())

    def update_trend_liquidity_chart(self, current_date, force=False, skip_geometry=False):
        """更新趋势个股流动性图表"""
        try:
            # 防止重复调用：如果当前日期和数据没有变化，直接返回
            if (not force and hasattr(self, '_last_chart_date') and 
                self._last_chart_date == current_date and 
                hasattr(self, '_chart_initialized') and 
                self._chart_initialized):
                return
            
            # 记录当前日期
            self._last_chart_date = current_date
            self._chart_initialized = True
            
            # 清除之前的图表数据，并为每个图表预留占位
            self._chart_data = [{} for _ in range(len(self.chart_titles))]
            
            # 将日期字符串转换为datetime对象
            current_dt = pd.to_datetime(current_date)
            
            # 预处理日期索引 - 只包含2014年之后的数据
            date_mask = self.trend_liquidity_data.index >= pd.Timestamp('2014-01-01')
            plot_data = self.trend_liquidity_data[date_mask]
            
            # 找到有效日期的公共交集
            common_dates = plot_data.index.intersection(self.trend_industry_count.index)
            
            if len(common_dates) == 0:
                print("没有找到公共日期")
                return
            
            # 排序日期，确保按时间顺序
            common_dates = common_dates.sort_values()
            
            # 打印调试信息 - 只在首次调用或数据更新时打印
            if not hasattr(self, '_debug_printed') or not self._debug_printed:
                print("--------------------")
                print(f"Tail of common_dates (after intersection 1):")
                print(common_dates[-5:])  # 使用切片而不是tail()方法
                print("--------------------")
                self._debug_printed = True
            
            # 仅在当前日期显示的数据上使用公共日期
            plot_data = plot_data[common_dates]
            trading_days = np.arange(len(plot_data))
            
            # 创建第一个图表数据：趋势个股流动性
            chart_data_1 = {
                '趋势个股流动性': {
                    'x': trading_days,
                    'y': plot_data.values / 100000000,  # 转换为亿元
                    'color': 'blue',
                    'linewidth': 1.5,
                    'ylabel': '流动性(亿元)',
                    'format_date': lambda x, p: plot_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(plot_data) else ''
                }
            }
            # 标记当前日期
            if current_dt in plot_data.index:
                current_idx = plot_data.index.get_loc(current_dt)
                current_value = plot_data.iloc[current_idx] / 100000000
                chart_data_1['趋势个股流动性']['current_point'] = (current_idx, current_value)
                chart_data_1['趋势个股流动性']['annotation'] = f'{current_value:.0f}亿'
            self._chart_data[0] = chart_data_1
            
            # 创建第二个图表数据：趋势行业数量
            chart_data_2 = {
                '趋势行业数量': {
                    'x': trading_days,
                    'y': self.trend_industry_count[common_dates].values,
                    'color': 'green',
                    'linewidth': 1.5,
                    'ylabel': '数量(个)',
                    'format_date': lambda x, p: plot_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(plot_data) else ''
                }
            }
            if current_dt in self.trend_industry_count.index:
                current_idx = plot_data.index.get_loc(current_dt) if current_dt in plot_data.index else None
                if current_idx is not None:
                    current_count = self.trend_industry_count[current_dt]
                    chart_data_2['趋势行业数量']['current_point'] = (current_idx, current_count)
                    chart_data_2['趋势行业数量']['annotation'] = f'{current_count}个'
            self._chart_data[1] = chart_data_2
            
            # 处理趋势流动性比例数据
            ratio_data = None
            if self.trend_liquidity_ratio is not None and not self.trend_liquidity_ratio.empty:
                if hasattr(self.trend_liquidity_ratio.index, 'intersection'):
                    ratio_common_dates = self.trend_liquidity_ratio.index.intersection(common_dates)
                    
                    # 只在首次调用或数据更新时打印调试信息
                    if not hasattr(self, '_ratio_debug_printed') or not self._ratio_debug_printed:
                        print("--------------------")
                        print(f"Tail of ratio_common_dates (after intersection 2):")
                        print(ratio_common_dates[-5:])  # 使用切片而不是tail()方法
                        print("--------------------")
                        self._ratio_debug_printed = True

                    if len(ratio_common_dates) > 0:
                        # 排序日期，确保按时间顺序
                        ratio_common_dates = ratio_common_dates.sort_values()
                        ratio_data = self.trend_liquidity_ratio[ratio_common_dates]
                        
                        # 只在首次调用时显示详细调试信息
                        if not hasattr(self, '_ratio_detail_printed') or not self._ratio_detail_printed:
                            print(f"趋势流动性比例数据: 共 {len(ratio_data)} 条记录，最后日期: {ratio_data.index[-1]}")
                            if current_dt in ratio_data.index:
                                print(f"当前日期 {current_dt} 在比例数据中，值为: {ratio_data[current_dt]:.2f}%")
                            else:
                                print(f"当前日期 {current_dt} 不在比例数据中，最靠近的日期: {ratio_data.index[-1]}")
                            self._ratio_detail_printed = True
                            
                        ratio_chart_data = {
                            '流动性比例': {
                                'x': np.arange(len(ratio_data)),  # 创建新的x轴索引
                                'y': ratio_data.values,
                                'color': 'purple',
                                'linewidth': 1.5,
                                'ylabel': '比例(%)',
                                'format_date': lambda x, p: ratio_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(ratio_data) else ''
                            }
                        }
                        
                        # 添加KAMA数据到同一张图
                        if hasattr(self, 'trend_liquidity_ratio_kama') and self.trend_liquidity_ratio_kama is not None and not self.trend_liquidity_ratio_kama.empty:
                            kama_common_dates = self.trend_liquidity_ratio_kama.index.intersection(ratio_common_dates)
                            if len(kama_common_dates) > 0:
                                kama_common_dates = kama_common_dates.sort_values()
                                kama_data = self.trend_liquidity_ratio_kama[kama_common_dates]
                                
                                # 将KAMA数据添加到图表
                                ratio_chart_data['流动性比例KAMA'] = {
                                    'x': np.arange(len(kama_data)),
                                    'y': kama_data.values,
                                    'color': 'orange',
                                    'linewidth': 2.0,
                                    'ylabel': '比例(%)',
                                    'format_date': lambda x, p: kama_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(kama_data) else ''
                                }
                                
                                # 添加当前点
                                if current_dt in kama_data.index:
                                    current_kama_idx = kama_data.index.get_loc(current_dt)
                                    current_kama = kama_data.iloc[current_kama_idx]
                                    ratio_chart_data['流动性比例KAMA']['current_point'] = (current_kama_idx, current_kama)
                                    ratio_chart_data['流动性比例KAMA']['annotation'] = f'{current_kama:.1f}%'
                        if current_dt in ratio_data.index:
                            current_ratio_idx = ratio_data.index.get_loc(current_dt)
                            current_ratio = ratio_data.iloc[current_ratio_idx]
                            ratio_chart_data['流动性比例']['current_point'] = (current_ratio_idx, current_ratio)
                            ratio_chart_data['流动性比例']['annotation'] = f'{current_ratio:.1f}%'
                        self._chart_data[2] = ratio_chart_data
                        
                        
                        # 更新主图显示时使用的ratio_data
                        ratio_data = self.trend_liquidity_ratio[common_dates]
                    else:
                        print(f"趋势流动性比例数据和共同日期没有交集")
                        ratio_data = None
                else:
                    print(f"趋势流动性比例数据索引类型不一致: {type(self.trend_liquidity_ratio.index)} vs {type(common_dates)}")
                    ratio_data = None
            else:
                print("趋势流动性比例数据为空")
                ratio_data = None
            
            # 处理趋势个股数量数据
            stock_count_data = None
            if self.trend_stock_count is not None and not self.trend_stock_count.empty:
                if hasattr(self.trend_stock_count.index, 'intersection'):
                    stock_count_common_dates = self.trend_stock_count.index.intersection(common_dates)
                    
                    if len(stock_count_common_dates) > 0:
                        stock_count_common_dates = stock_count_common_dates.sort_values()
                        stock_count_data = self.trend_stock_count[stock_count_common_dates]
                        
                        stock_count_chart_data = {
                            '趋势个股数量': {
                                'x': np.arange(len(stock_count_data)),
                                'y': stock_count_data.values,
                                'color': 'orange',
                                'linewidth': 1.5,
                                'ylabel': '数量(只)',
                                'format_date': lambda x, p: stock_count_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(stock_count_data) else ''
                            }
                        }
                        if current_dt in stock_count_data.index:
                            current_stock_count_idx = stock_count_data.index.get_loc(current_dt)
                            current_stock_count = stock_count_data.iloc[current_stock_count_idx]
                            stock_count_chart_data['趋势个股数量']['current_point'] = (current_stock_count_idx, current_stock_count)
                            stock_count_chart_data['趋势个股数量']['annotation'] = f'{current_stock_count}只'
                        self._chart_data[3] = stock_count_chart_data
                        
                        # 更新主图显示时使用的stock_count_data - 只选择存在的日期
                        stock_count_data = self.trend_stock_count[stock_count_common_dates]
                    else:
                        print(f"趋势个股数量数据和共同日期没有交集")
                        stock_count_data = None
                else:
                    print(f"趋势个股数量数据索引类型不一致")
                    stock_count_data = None
            else:
                print("趋势个股数量数据为空")
                stock_count_data = None
            
            # 处理涨跌停数据
            limit_up_data = None
            limit_down_data = None
            if hasattr(self, 'limit_up_count') and self.limit_up_count is not None and not self.limit_up_count.empty:
                if hasattr(self.limit_up_count.index, 'intersection'):
                    limit_up_common_dates = self.limit_up_count.index.intersection(common_dates)
                    if len(limit_up_common_dates) > 0:
                        limit_up_common_dates = limit_up_common_dates.sort_values()
                        limit_up_data = self.limit_up_count[limit_up_common_dates]
                        
                        # 添加涨跌停数据到图表数据
                        limit_chart_data = {
                            '涨跌停数量': {
                                'x': np.arange(len(limit_up_data)),
                                'y_up': limit_up_data.values,
                                'color_up': 'red',
                                'linewidth': 1.5,
                                'ylabel': '数量(只)',
                                'format_date': lambda x, p: limit_up_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(limit_up_data) else ''
                            }
                        }
                        
                        # 如果有跌停数据，也添加进去
                        if hasattr(self, 'limit_down_count') and self.limit_down_count is not None and not self.limit_down_count.empty:
                            limit_down_common_dates = self.limit_down_count.index.intersection(common_dates)
                            if len(limit_down_common_dates) > 0:
                                limit_down_common_dates = limit_down_common_dates.sort_values()
                                limit_down_data = self.limit_down_count[limit_down_common_dates]
                                limit_chart_data['涨跌停数量']['y_down'] = limit_down_data.values
                                limit_chart_data['涨跌停数量']['color_down'] = 'green'
                        
                        if current_dt in limit_up_data.index:
                            current_limit_up_idx = limit_up_data.index.get_loc(current_dt)
                            current_limit_up = limit_up_data.iloc[current_limit_up_idx]
                            limit_chart_data['涨跌停数量']['current_point'] = (current_limit_up_idx, current_limit_up)
                            limit_chart_data['涨跌停数量']['annotation'] = f'涨停{current_limit_up}只'
                            
                        self._chart_data[4] = limit_chart_data
                    else:
                        print(f"涨停数据和共同日期没有交集")
                        limit_up_data = None
                else:
                    print(f"涨停数据索引类型不一致")
                    limit_up_data = None
            else:
                print("涨停数据为空或不存在")
                limit_up_data = None
            
            # 如果之前没有处理跌停数据，单独处理
            if limit_down_data is None and hasattr(self, 'limit_down_count') and self.limit_down_count is not None and not self.limit_down_count.empty:
                if hasattr(self.limit_down_count.index, 'intersection'):
                    limit_down_common_dates = self.limit_down_count.index.intersection(common_dates)
                    if len(limit_down_common_dates) > 0:
                        limit_down_common_dates = limit_down_common_dates.sort_values()
                        limit_down_data = self.limit_down_count[limit_down_common_dates]
                    else:
                        print(f"跌停数据和共同日期没有交集")
                        limit_down_data = None
                else:
                    print(f"跌停数据索引类型不一致")
                    limit_down_data = None
            else:
                print("跌停数据为空或不存在")
                limit_down_data = None
            
            # 处理250日新高数据
            new_high_250_data = None
            if hasattr(self, 'new_high_250_count') and self.new_high_250_count is not None and not self.new_high_250_count.empty:
                if hasattr(self.new_high_250_count.index, 'intersection'):
                    new_high_common_dates = self.new_high_250_count.index.intersection(common_dates)
                    if len(new_high_common_dates) > 0:
                        new_high_common_dates = new_high_common_dates.sort_values()
                        new_high_250_data = self.new_high_250_count[new_high_common_dates]
                        
                        # 添加250日新高数据到图表数据
                        new_high_chart_data = {
                            '250日新高数量': {
                                'x': np.arange(len(new_high_250_data)),
                                'y': new_high_250_data.values,
                                'color': 'purple',
                                'linewidth': 1.5,
                                'ylabel': '数量(只)',
                                'format_date': lambda x, p: new_high_250_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(new_high_250_data) else ''
                            }
                        }
                        if current_dt in new_high_250_data.index:
                            current_new_high_idx = new_high_250_data.index.get_loc(current_dt)
                            current_new_high = new_high_250_data.iloc[current_new_high_idx]
                            new_high_chart_data['250日新高数量']['current_point'] = (current_new_high_idx, current_new_high)
                            new_high_chart_data['250日新高数量']['annotation'] = f'{current_new_high}只'
                        self._chart_data[5] = new_high_chart_data
                    else:
                        print(f"250日新高数据和共同日期没有交集")
                        new_high_250_data = None
                else:
                    print(f"250日新高数据索引类型不一致")
                    new_high_250_data = None
            else:
                print("250日新高数据为空或不存在")
                new_high_250_data = None
            
            # 处理启动突破个股数量数据
            startup_breakthrough_data = None
            if hasattr(self, 'startup_breakthrough_count') and self.startup_breakthrough_count is not None and not self.startup_breakthrough_count.empty:
                if hasattr(self.startup_breakthrough_count.index, 'intersection'):
                    startup_common_dates = self.startup_breakthrough_count.index.intersection(common_dates)
                    if len(startup_common_dates) > 0:
                        startup_common_dates = startup_common_dates.sort_values()
                        startup_breakthrough_data = self.startup_breakthrough_count[startup_common_dates]
                        
                        # 添加启动突破个股数量数据到图表数据
                        startup_chart_data = {
                            '启动突破个股数量': {
                                'x': np.arange(len(startup_breakthrough_data)),
                                'y': startup_breakthrough_data.values,
                                'color': 'orange',
                                'linewidth': 1.5,
                                'ylabel': '数量(只)',
                                'format_date': lambda x, p: startup_breakthrough_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(startup_breakthrough_data) else ''
                            }
                        }
                        if current_dt in startup_breakthrough_data.index:
                            current_startup_idx = startup_breakthrough_data.index.get_loc(current_dt)
                            current_startup = startup_breakthrough_data.iloc[current_startup_idx]
                            startup_chart_data['启动突破个股数量']['current_point'] = (current_startup_idx, current_startup)
                            startup_chart_data['启动突破个股数量']['annotation'] = f'{current_startup}只'
                        self._chart_data[6] = startup_chart_data
                    else:
                        print(f"启动突破个股数量数据和共同日期没有交集")
                        startup_breakthrough_data = None
                else:
                    print(f"启动突破个股数量数据索引类型不一致")
                    startup_breakthrough_data = None
            else:
                print("启动突破个股数量数据为空或不存在")
                startup_breakthrough_data = None
            
            # 处理动量赚钱效应数据
            momentum_profit_data = None
            if hasattr(self, 'momentum_profit_effect') and self.momentum_profit_effect is not None and not self.momentum_profit_effect.empty:
                if hasattr(self.momentum_profit_effect.index, 'intersection'):
                    momentum_common_dates = self.momentum_profit_effect.index.intersection(common_dates)
                    if len(momentum_common_dates) > 0:
                        momentum_common_dates = momentum_common_dates.sort_values()
                        momentum_profit_data = self.momentum_profit_effect[momentum_common_dates]
                        
                        # 添加动量赚钱效应数据到图表数据
                        momentum_chart_data = {
                            '动量赚钱效应': {
                                'x': np.arange(len(momentum_profit_data)),
                                'y': momentum_profit_data.values,
                                'color': 'brown',
                                'linewidth': 1.5,
                                'ylabel': '效应(%)',
                                'format_date': lambda x, p: momentum_profit_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(momentum_profit_data) else ''
                            }
                        }
                        if current_dt in momentum_profit_data.index:
                            current_momentum_idx = momentum_profit_data.index.get_loc(current_dt)
                            current_momentum = momentum_profit_data.iloc[current_momentum_idx]
                            momentum_chart_data['动量赚钱效应']['current_point'] = (current_momentum_idx, current_momentum)
                            momentum_chart_data['动量赚钱效应']['annotation'] = f'{current_momentum:.2f}%'
                        self._chart_data[7] = momentum_chart_data
                    else:
                        print(f"动量赚钱效应数据和共同日期没有交集")
                        momentum_profit_data = None
                else:
                    print(f"动量赚钱效应数据索引类型不一致")
                    momentum_profit_data = None
            else:
                print("动量赚钱效应数据为空或不存在")
                momentum_profit_data = None

            # 添加KAMA-MACD图表（索引8）
            if (hasattr(self, 'trend_liquidity_ratio_kama_macd') and 
                self.trend_liquidity_ratio_kama_macd is not None and not self.trend_liquidity_ratio_kama_macd.empty and
                hasattr(self, 'trend_liquidity_ratio_kama_signal') and 
                self.trend_liquidity_ratio_kama_signal is not None and not self.trend_liquidity_ratio_kama_signal.empty and
                hasattr(self, 'trend_liquidity_ratio_kama_histogram') and 
                self.trend_liquidity_ratio_kama_histogram is not None and not self.trend_liquidity_ratio_kama_histogram.empty):
                
                # 获取MACD数据的共同日期
                macd_common_dates = (self.trend_liquidity_ratio_kama_macd.index
                                   .intersection(self.trend_liquidity_ratio_kama_signal.index)
                                   .intersection(self.trend_liquidity_ratio_kama_histogram.index)
                                   .intersection(common_dates))
                
                if len(macd_common_dates) > 0:
                    macd_common_dates = macd_common_dates.sort_values()
                    macd_data = self.trend_liquidity_ratio_kama_macd[macd_common_dates]
                    signal_data = self.trend_liquidity_ratio_kama_signal[macd_common_dates]
                    histogram_data = self.trend_liquidity_ratio_kama_histogram[macd_common_dates]
                    
                    # 创建MACD图表数据
                    macd_chart_data = {
                        'DIF(MACD线)': {
                            'x': np.arange(len(macd_data)),
                            'y': macd_data.values,
                            'color': 'red',
                            'linewidth': 1.5,
                            'ylabel': 'MACD',
                            'format_date': lambda x, p: macd_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(macd_data) else ''
                        },
                        'DEA(信号线)': {
                            'x': np.arange(len(signal_data)),
                            'y': signal_data.values,
                            'color': 'green',
                            'linewidth': 1.5,
                            'ylabel': 'MACD',
                            'format_date': lambda x, p: signal_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(signal_data) else ''
                        },
                        '柱状图': {
                            'x': np.arange(len(histogram_data)),
                            'y': histogram_data.values,
                            'color': 'green',
                            'bar': True,  # 标记为柱状图
                            'ylabel': 'MACD',
                            'format_date': lambda x, p: histogram_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(histogram_data) else ''
                        }
                    }
                    
                    # 添加当前点
                    if current_dt in macd_data.index:
                        current_macd_idx = macd_data.index.get_loc(current_dt)
                        current_macd = macd_data.iloc[current_macd_idx]
                        current_signal = signal_data.iloc[current_macd_idx]
                        current_histogram = histogram_data.iloc[current_macd_idx]
                        
                        macd_chart_data['DIF(MACD线)']['current_point'] = (current_macd_idx, current_macd)
                        macd_chart_data['DIF(MACD线)']['annotation'] = f'{current_macd:.4f}'
                        
                        macd_chart_data['DEA(信号线)']['current_point'] = (current_macd_idx, current_signal)
                        macd_chart_data['DEA(信号线)']['annotation'] = f'{current_signal:.4f}'
                        
                        macd_chart_data['柱状图']['current_point'] = (current_macd_idx, current_histogram)
                        macd_chart_data['柱状图']['annotation'] = f'{current_histogram:.4f}'
                    
                    self._chart_data[8] = macd_chart_data
                else:
                    print("KAMA-MACD数据和共同日期没有交集")
            else:
                print("KAMA-MACD数据为空或不存在")
            
            
            # 处理TOP_50_GAINERS_AVG_RETURN数据
            top_50_gainers_data = None
            if self.top_50_gainers_avg_return is not None and not self.top_50_gainers_avg_return.empty:
                if hasattr(self.top_50_gainers_avg_return.index, 'intersection'):
                    top_50_common_dates = self.top_50_gainers_avg_return.index.intersection(common_dates)
                    
                    if len(top_50_common_dates) > 0:
                        top_50_common_dates = top_50_common_dates.sort_values()
                        top_50_gainers_data = self.top_50_gainers_avg_return[top_50_common_dates]
                        
                        print(f"前50涨幅最大股票平均涨幅数据: 共 {len(top_50_gainers_data)} 条记录，最后日期: {top_50_gainers_data.index[-1]}")
                        if current_dt in top_50_gainers_data.index:
                            print(f"当前日期 {current_dt} 在前50涨幅数据中，值为: {top_50_gainers_data[current_dt]:.2f}%")
                        else:
                            print(f"当前日期 {current_dt} 不在前50涨幅数据中，最靠近的日期: {top_50_gainers_data.index[-1] if not top_50_gainers_data.empty else 'N/A'}")
                            
                        top_50_chart_data = {
                            '前50涨幅最大股票平均涨幅': {
                                'x': np.arange(len(top_50_gainers_data)),
                                'y': top_50_gainers_data.values,
                                'color': 'red',
                                'linewidth': 1.5,
                                'ylabel': '平均涨幅(%)',
                                'format_date': lambda x, p: top_50_gainers_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(top_50_gainers_data) else ''
                            }
                        }
                        if current_dt in top_50_gainers_data.index:
                            current_top_50_idx = top_50_gainers_data.index.get_loc(current_dt)
                            current_top_50_value = top_50_gainers_data.iloc[current_top_50_idx]
                            top_50_chart_data['前50涨幅最大股票平均涨幅']['current_point'] = (current_top_50_idx, current_top_50_value)
                            top_50_chart_data['前50涨幅最大股票平均涨幅']['annotation'] = f'{current_top_50_value:.2f}%'
                        self._chart_data[9] = top_50_chart_data
                    else:
                        print(f"前50涨幅最大股票平均涨幅数据和共同日期没有交集")
                        top_50_gainers_data = None
                else:
                    print(f"前50涨幅最大股票平均涨幅数据索引类型不一致")
                    top_50_gainers_data = None
            else:
                print("前50涨幅最大股票平均涨幅数据为空或不存在")
                top_50_gainers_data = None
            
            # 处理TOP_10TH_GAINER_RETURN数据
            top_10th_gainer_data = None
            if self.top_10th_gainer_return is not None and not self.top_10th_gainer_return.empty:
                if hasattr(self.top_10th_gainer_return.index, 'intersection'):
                    top_10th_common_dates = self.top_10th_gainer_return.index.intersection(common_dates)
                    
                    if len(top_10th_common_dates) > 0:
                        top_10th_common_dates = top_10th_common_dates.sort_values()
                        top_10th_gainer_data = self.top_10th_gainer_return[top_10th_common_dates]
                        
                        print(f"第10名涨幅股票涨幅数据: 共 {len(top_10th_gainer_data)} 条记录，最后日期: {top_10th_gainer_data.index[-1]}")
                        if current_dt in top_10th_gainer_data.index:
                            print(f"当前日期 {current_dt} 在第10名涨幅数据中，值为: {top_10th_gainer_data[current_dt]:.2f}%")
                        else:
                            print(f"当前日期 {current_dt} 不在第10名涨幅数据中，最靠近的日期: {top_10th_gainer_data.index[-1] if not top_10th_gainer_data.empty else 'N/A'}")
                            
                        top_10th_chart_data = {
                            '第10名涨幅股票涨幅': {
                                'x': np.arange(len(top_10th_gainer_data)),
                                'y': top_10th_gainer_data.values,
                                'color': 'darkgreen',
                                'linewidth': 1.5,
                                'ylabel': '涨幅(%)',
                                'format_date': lambda x, p: top_10th_gainer_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(top_10th_gainer_data) else ''
                            }
                        }
                        if current_dt in top_10th_gainer_data.index:
                            current_top_10th_idx = top_10th_gainer_data.index.get_loc(current_dt)
                            current_top_10th_value = top_10th_gainer_data.iloc[current_top_10th_idx]
                            top_10th_chart_data['第10名涨幅股票涨幅']['current_point'] = (current_top_10th_idx, current_top_10th_value)
                            top_10th_chart_data['第10名涨幅股票涨幅']['annotation'] = f'{current_top_10th_value:.2f}%'
                        self._chart_data[10] = top_10th_chart_data
                    else:
                        print(f"第10名涨幅股票涨幅数据和共同日期没有交集")
                        top_10th_gainer_data = None
                else:
                    print(f"第10名涨幅股票涨幅数据索引类型不一致")
                    top_10th_gainer_data = None
            else:
                print("第10名涨幅股票涨幅数据为空或不存在")
                top_10th_gainer_data = None

            # 处理全市场周线ADX/50比值（已对齐到日频）
            try:
                adx_ratio_series = self.market_weekly_adx_ratio
                if (
                    adx_ratio_series is not None
                    and not adx_ratio_series.empty
                    and hasattr(adx_ratio_series.index, 'intersection')
                    and len(self._chart_data) > 11
                ):
                    adx_common_dates = adx_ratio_series.index.intersection(common_dates)
                    if len(adx_common_dates) > 0:
                        adx_common_dates = adx_common_dates.sort_values()
                        adx_ratio_data = adx_ratio_series[adx_common_dates]

                        adx_ratio_chart_data = {
                            '全市场周线ADX/50比值': {
                                'x': np.arange(len(adx_ratio_data)),
                                'y': adx_ratio_data.values,
                                'color': '#5D4037',
                                'linewidth': 1.5,
                                'ylabel': '比值(均值ADX/50)',
                                'format_date': lambda x, p: adx_ratio_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(adx_ratio_data) else ''
                            }
                        }

                        if current_dt in adx_ratio_data.index:
                            current_adx_idx = adx_ratio_data.index.get_loc(current_dt)
                            current_adx_value = adx_ratio_data.iloc[current_adx_idx]
                            adx_ratio_chart_data['全市场周线ADX/50比值']['current_point'] = (current_adx_idx, current_adx_value)
                            adx_ratio_chart_data['全市场周线ADX/50比值']['annotation'] = f'{current_adx_value:.3f}'

                        self._chart_data[11] = adx_ratio_chart_data
            except Exception as adx_exc:
                print(f"处理全市场周线ADX/50比值数据时出错: {adx_exc}")

            # 处理全市场日线ADX/50比值（日频）
            try:
                daily_adx_series = self.market_daily_adx_ratio
                if (
                    daily_adx_series is not None
                    and not daily_adx_series.empty
                    and hasattr(daily_adx_series.index, 'intersection')
                    and len(self._chart_data) > 12
                ):
                    daily_common_dates = daily_adx_series.index.intersection(common_dates)
                    if len(daily_common_dates) > 0:
                        daily_common_dates = daily_common_dates.sort_values()
                        daily_adx_data = daily_adx_series[daily_common_dates]

                        daily_adx_chart_data = {
                            '全市场日线ADX/50比值': {
                                'x': np.arange(len(daily_adx_data)),
                                'y': daily_adx_data.values,
                                'color': '#455A64',
                                'linewidth': 1.5,
                                'ylabel': '比值(均值ADX/50)',
                                'format_date': lambda x, p: daily_adx_data.index[int(x)].strftime('%Y-%m-%d') if 0 <= x < len(daily_adx_data) else ''
                            }
                        }

                        if current_dt in daily_adx_data.index:
                            current_daily_idx = daily_adx_data.index.get_loc(current_dt)
                            current_daily_val = daily_adx_data.iloc[current_daily_idx]
                            daily_adx_chart_data['全市场日线ADX/50比值']['current_point'] = (current_daily_idx, current_daily_val)
                            daily_adx_chart_data['全市场日线ADX/50比值']['annotation'] = f'{current_daily_val:.3f}'

                        self._chart_data[12] = daily_adx_chart_data
            except Exception as adx_exc:
                print(f"处理全市场日线ADX/50比值数据时出错: {adx_exc}")
            
            self.render_all_trend_charts()
            self.schedule_trend_chart_resize()
            
        except Exception as e:
            import traceback
            print(f"更新趋势图表时出错: {e}")
            print(traceback.format_exc())

    def on_home_clicked(self):
        """处理主页按钮点击事件"""
        self._reset_view = True
        if self.date_list.currentItem():
            current_date = self.date_list.currentItem().text().split('[')[0].strip()
            self.update_trend_liquidity_chart(current_date)

    def resizeEvent(self, event):
        """处理窗口大小变化事件"""
        super().resizeEvent(event)
        self.schedule_trend_chart_resize()
    
    def _on_main_splitter_moved(self, pos, index):
        """主分割器拖动后更新趋势图尺寸"""
        self.schedule_trend_chart_resize()
    

    def show_chart_window(self, chart_index):
        """显示单独的图表窗口"""
        # 优先使用保存的图表数据，如果没有，则使用当前的图表数据
        chart_data = self.saved_chart_data or getattr(self, '_chart_data', None)
        
        if chart_data is None:
            return
        
        try:
            titles = getattr(self, 'chart_titles', [])
            if 0 <= chart_index < len(titles):
                if chart_index >= len(chart_data):
                    print(f"[INFO] 图表索引 {chart_index} 无对应数据")
                    return
                target_payload = chart_data[chart_index]
                if not target_payload:
                    print(f"[INFO] {titles[chart_index]} 暂无可用数据")
                    return

                if chart_index == 8:
                    ratio_kama_data = chart_data[2] if len(chart_data) > 2 else {}
                    macd_data = chart_data[8] if len(chart_data) > 8 else {}
                    if ratio_kama_data and macd_data:
                        window = CombinedChartWindow(titles[chart_index], ratio_kama_data, macd_data, self)
                        window.show()
                    else:
                        window = ChartWindow(titles[chart_index], target_payload, self)
                        window.show()
                else:
                    window = ChartWindow(titles[chart_index], target_payload, self)
                    window.show()
        except Exception as e:
            import traceback
            print(f"显示图表窗口时出错: {e}")
            print(traceback.format_exc())

    def export_industry_ranking(self):
        """导出当前行业排名数据为CSV文件"""
        try:
            if not self.industry_table or self.industry_table.rowCount() == 0:
                return
                
            # 获取当前日期
            current_item = self.date_list.currentItem()
            if not current_item:
                return
                
            current_date = current_item.text().split('[')[0].strip()
            
            # 准备CSV数据
            data = []
            header = ['行业名称', '成交额(亿)', '突破数', '持续天数', '拥挤度', '起始日期']
            
            # 收集表格数据
            for row in range(self.industry_table.rowCount()):
                row_data = []
                for col in range(self.industry_table.columnCount()):
                    item = self.industry_table.item(row, col)
                    text = item.text() if item else ""
                    row_data.append(text)
                data.append(row_data)
            
            # 获取保存路径
            # 获取用户桌面路径
            desktop_path = os.path.join(os.path.expanduser('~'), 'Desktop')
            default_filename = f"行业排名_{current_date.replace('-', '')}.csv"
            default_path = os.path.join(desktop_path, default_filename)
            
            from PyQt6.QtWidgets import QFileDialog
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "保存CSV文件",
                default_path,
                "CSV文件 (*.csv)"
            )
            
            if not file_path:
                return
                
            # 写入CSV文件
            import csv
            with open(file_path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(data)
            
        except Exception as e:
            import traceback
            print(f"导出数据时出错: {e}")
            print(traceback.format_exc())

    def export_trend_liquidity_ratio(self):
        """导出趋势流动性比例数据为CSV文件"""
        try:
            if self.trend_liquidity_ratio is None:
                return
                
            # 获取当前日期作为文件名的一部分
            current_item = self.date_list.currentItem()
            if not current_item:
                current_date = datetime.now().strftime('%Y%m%d')
            else:
                current_date = current_item.text().split('[')[0].strip().replace('-', '')
            
            # 准备数据
            # 创建一个包含所有三种趋势数据的DataFrame
            export_df = pd.DataFrame()
            
            # 添加日期索引
            export_df.index = self.trend_liquidity_ratio.index
            
            # 添加三种趋势数据
            export_df['趋势流动性比例'] = self.trend_liquidity_ratio
            
            # 如果有趋势流动性数据，也添加到导出数据中
            if self.trend_liquidity_data is not None:
                # 将数据转换为亿元单位
                export_df['趋势流动性(亿元)'] = self.trend_liquidity_data / 100000000
            
            # 如果有趋势行业数量数据，也添加到导出数据中
            if self.trend_industry_count is not None:
                export_df['趋势行业数量'] = self.trend_industry_count
            
            # 如果有启动突破个股数量数据，也添加到导出数据中
            if hasattr(self, 'startup_breakthrough_count') and self.startup_breakthrough_count is not None:
                export_df['启动突破个股数量'] = self.startup_breakthrough_count
            
            # 确保索引是日期格式
            export_df.index.name = '日期'
            
            # 获取保存路径
            # 获取用户桌面路径
            desktop_path = os.path.join(os.path.expanduser('~'), 'Desktop')
            default_filename = f"趋势流动性数据_{current_date}.csv"
            default_path = os.path.join(desktop_path, default_filename)
            
            from PyQt6.QtWidgets import QFileDialog
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "保存CSV文件",
                default_path,
                "CSV文件 (*.csv)"
            )
            
            if not file_path:
                return
                
            # 写入CSV文件
            export_df.to_csv(file_path, encoding='utf-8-sig')
            
        except Exception as e:
            import traceback
            print(f"导出趋势流动性比例数据时出错: {e}")
            print(traceback.format_exc())

    def export_data_comprehensive(self):
        """综合数据导出功能"""
        try:
            # 检查可用数据
            available_data = {
                'industry_ranking': self.industry_table and self.industry_table.rowCount() > 0,
                'trend_liquidity_ratio': self.trend_liquidity_ratio is not None,
                'trend_liquidity_data': self.trend_liquidity_data is not None,
                'trend_industry_count': self.trend_industry_count is not None,
                'startup_breakthrough_count': hasattr(self, 'startup_breakthrough_count') and self.startup_breakthrough_count is not None,
                'stock_list': hasattr(self, 'stock_table') and self.stock_table and self.stock_table.rowCount() > 0
            }
            
            # 如果没有可用数据，提示用户
            if not any(available_data.values()):
                from PyQt6.QtWidgets import QMessageBox
                QMessageBox.information(self, "提示", "当前没有可导出的数据")
                return
                
            # 显示导出对话框
            dialog = DataExportDialog(self, available_data)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
                
            # 获取用户选择
            selected_data_types = dialog.get_selected_data_types()
            export_format = dialog.get_export_format()
            separate_files = dialog.should_separate_files()
            include_charts = dialog.should_include_charts()
            
            if not selected_data_types:
                from PyQt6.QtWidgets import QMessageBox
                QMessageBox.information(self, "提示", "请至少选择一种数据类型")
                return
                
            # 获取当前日期作为文件名的一部分
            current_item = self.date_list.currentItem()
            if current_item:
                current_date = current_item.text().split('[')[0].strip().replace('-', '')
            else:
                current_date = datetime.now().strftime('%Y%m%d')
                
            # 获取保存路径
            desktop_path = os.path.join(os.path.expanduser('~'), 'Desktop')
            
            if separate_files:
                # 分别保存为独立文件
                self._export_separate_files(selected_data_types, export_format, current_date, desktop_path, include_charts)
            else:
                # 保存为单个文件
                self._export_single_file(selected_data_types, export_format, current_date, desktop_path, include_charts)
                
        except Exception as e:
            import traceback
            print(f"综合导出数据时出错: {e}")
            print(traceback.format_exc())
            
    def _export_separate_files(self, selected_data_types, export_format, current_date, desktop_path, include_charts):
        """导出为分离的文件"""
        from PyQt6.QtWidgets import QMessageBox
        
        exported_files = []
        
        for data_type in selected_data_types:
            try:
                if data_type == 'industry_ranking':
                    file_name = f"行业排名_{current_date}.{export_format}"
                    file_path = os.path.join(desktop_path, file_name)
                    self._export_industry_ranking_data(file_path, export_format)
                    exported_files.append(file_name)
                    
                elif data_type == 'trend_liquidity_ratio':
                    file_name = f"趋势流动性比例_{current_date}.{export_format}"
                    file_path = os.path.join(desktop_path, file_name)
                    self._export_trend_data(file_path, export_format, ['trend_liquidity_ratio'])
                    exported_files.append(file_name)
                    
                elif data_type == 'trend_liquidity_data':
                    file_name = f"趋势流动性金额_{current_date}.{export_format}"
                    file_path = os.path.join(desktop_path, file_name)
                    self._export_trend_data(file_path, export_format, ['trend_liquidity_data'])
                    exported_files.append(file_name)
                    
                elif data_type == 'trend_industry_count':
                    file_name = f"趋势行业数量_{current_date}.{export_format}"
                    file_path = os.path.join(desktop_path, file_name)
                    self._export_trend_data(file_path, export_format, ['trend_industry_count'])
                    exported_files.append(file_name)
                    
                elif data_type == 'startup_breakthrough_count':
                    file_name = f"启动突破个股数量_{current_date}.{export_format}"
                    file_path = os.path.join(desktop_path, file_name)
                    self._export_trend_data(file_path, export_format, ['startup_breakthrough_count'])
                    exported_files.append(file_name)
                    
                elif data_type == 'stock_list':
                    file_name = f"个股列表_{current_date}.{export_format}"
                    file_path = os.path.join(desktop_path, file_name)
                    self._export_stock_list_data(file_path, export_format)
                    exported_files.append(file_name)
                    
            except Exception as e:
                print(f"导出 {data_type} 时出错: {e}")
                
        if exported_files:
            QMessageBox.information(self, "导出完成", f"成功导出 {len(exported_files)} 个文件到桌面:\n" + "\n".join(exported_files))
        else:
            QMessageBox.warning(self, "导出失败", "没有成功导出任何文件")
            
    def _export_single_file(self, selected_data_types, export_format, current_date, desktop_path, include_charts):
        """导出为单个文件"""
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        
        # 文件名
        default_filename = f"市场结构数据_{current_date}.{export_format}"
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            f"保存{export_format.upper()}文件",
            os.path.join(desktop_path, default_filename),
            f"{export_format.upper()}文件 (*.{export_format})"
        )
        
        if not file_path:
            return
            
        if export_format == 'excel':
            self._export_to_excel(file_path, selected_data_types, include_charts)
        else:
            self._export_to_csv_combined(file_path, selected_data_types)
            
        QMessageBox.information(self, "导出完成", f"数据已成功导出到:\n{file_path}")
        
    def _export_industry_ranking_data(self, file_path, export_format):
        """导出行业排名数据"""
        # 获取当前日期
        current_item = self.date_list.currentItem()
        if not current_item:
            return
            
        current_date = current_item.text().split('[')[0].strip()
        
        # 准备CSV数据
        data = []
        header = ['行业名称', '成交额(亿)', '突破数', '持续天数', '拥挤度', '起始日期']
        
        # 收集表格数据
        for row in range(self.industry_table.rowCount()):
            row_data = []
            for col in range(self.industry_table.columnCount()):
                item = self.industry_table.item(row, col)
                text = item.text() if item else ""
                row_data.append(text)
            data.append(row_data)
            
        if export_format == 'csv':
            import csv
            with open(file_path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(data)
        else:
            df = pd.DataFrame(data, columns=header)
            df.to_excel(file_path, index=False, sheet_name=f'行业排名_{current_date}')
            
    def _export_stock_list_data(self, file_path, export_format):
        """导出个股列表数据"""
        if not hasattr(self, 'stock_table') or not self.stock_table:
            return
            
        # 获取当前日期
        current_item = self.date_list.currentItem()
        if not current_item:
            return
            
        current_date = current_item.text().split('[')[0].strip()
        
        # 准备数据
        data = []
        headers = []
        
        # 获取表头
        for col in range(self.stock_table.columnCount()):
            header_item = self.stock_table.horizontalHeaderItem(col)
            headers.append(header_item.text() if header_item else f"列{col+1}")
            
        # 收集表格数据
        for row in range(self.stock_table.rowCount()):
            row_data = []
            for col in range(self.stock_table.columnCount()):
                item = self.stock_table.item(row, col)
                text = item.text() if item else ""
                row_data.append(text)
            data.append(row_data)
            
        if export_format == 'csv':
            import csv
            with open(file_path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                writer.writerows(data)
        else:
            df = pd.DataFrame(data, columns=headers)
            df.to_excel(file_path, index=False, sheet_name=f'个股列表_{current_date}')
            
    def _export_trend_data(self, file_path, export_format, data_types):
        """导出趋势数据"""
        export_df = pd.DataFrame()
        
        for data_type in data_types:
            if data_type == 'trend_liquidity_ratio' and self.trend_liquidity_ratio is not None:
                export_df.index = self.trend_liquidity_ratio.index
                export_df['趋势流动性比例'] = self.trend_liquidity_ratio
                
            elif data_type == 'trend_liquidity_data' and self.trend_liquidity_data is not None:
                if export_df.empty:
                    export_df.index = self.trend_liquidity_data.index
                export_df['趋势流动性(亿元)'] = self.trend_liquidity_data / 100000000
                
            elif data_type == 'trend_industry_count' and self.trend_industry_count is not None:
                if export_df.empty:
                    export_df.index = self.trend_industry_count.index
                export_df['趋势行业数量'] = self.trend_industry_count
                
            elif data_type == 'startup_breakthrough_count' and hasattr(self, 'startup_breakthrough_count') and self.startup_breakthrough_count is not None:
                if export_df.empty:
                    export_df.index = self.startup_breakthrough_count.index
                export_df['启动突破个股数量'] = self.startup_breakthrough_count
                
        export_df.index.name = '日期'
        
        if export_format == 'csv':
            export_df.to_csv(file_path, encoding='utf-8-sig')
        else:
            export_df.to_excel(file_path, sheet_name='趋势数据')
            
    def _export_to_excel(self, file_path, selected_data_types, include_charts):
        """导出到Excel文件（多工作表）"""
        with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
            # 导出各种数据到不同的工作表
            if 'industry_ranking' in selected_data_types:
                self._write_industry_ranking_to_excel(writer)
                
            if any(dt in selected_data_types for dt in ['trend_liquidity_ratio', 'trend_liquidity_data', 'trend_industry_count', 'startup_breakthrough_count']):
                self._write_trend_data_to_excel(writer, selected_data_types)
                
            if 'stock_list' in selected_data_types:
                self._write_stock_list_to_excel(writer)
                
    def _write_industry_ranking_to_excel(self, writer):
        """将行业排名数据写入Excel"""
        current_item = self.date_list.currentItem()
        if not current_item:
            return
            
        current_date = current_item.text().split('[')[0].strip()
        
        data = []
        header = ['行业名称', '成交额(亿)', '突破数', '持续天数', '拥挤度', '起始日期']
        
        for row in range(self.industry_table.rowCount()):
            row_data = []
            for col in range(self.industry_table.columnCount()):
                item = self.industry_table.item(row, col)
                text = item.text() if item else ""
                row_data.append(text)
            data.append(row_data)
            
        df = pd.DataFrame(data, columns=header)
        df.to_excel(writer, index=False, sheet_name=f'行业排名_{current_date}')
        
    def _write_stock_list_to_excel(self, writer):
        """将个股列表数据写入Excel"""
        if not hasattr(self, 'stock_table') or not self.stock_table:
            return
            
        current_item = self.date_list.currentItem()
        if not current_item:
            return
            
        current_date = current_item.text().split('[')[0].strip()
        
        data = []
        headers = []
        
        for col in range(self.stock_table.columnCount()):
            header_item = self.stock_table.horizontalHeaderItem(col)
            headers.append(header_item.text() if header_item else f"列{col+1}")
            
        for row in range(self.stock_table.rowCount()):
            row_data = []
            for col in range(self.stock_table.columnCount()):
                item = self.stock_table.item(row, col)
                text = item.text() if item else ""
                row_data.append(text)
            data.append(row_data)
            
        df = pd.DataFrame(data, columns=headers)
        df.to_excel(writer, index=False, sheet_name=f'个股列表_{current_date}')
        
    def _write_trend_data_to_excel(self, writer, selected_data_types):
        """将趋势数据写入Excel"""
        export_df = pd.DataFrame()
        
        if 'trend_liquidity_ratio' in selected_data_types and self.trend_liquidity_ratio is not None:
            export_df.index = self.trend_liquidity_ratio.index
            export_df['趋势流动性比例'] = self.trend_liquidity_ratio
            
        if 'trend_liquidity_data' in selected_data_types and self.trend_liquidity_data is not None:
            if export_df.empty:
                export_df.index = self.trend_liquidity_data.index
            export_df['趋势流动性(亿元)'] = self.trend_liquidity_data / 100000000
            
        if 'trend_industry_count' in selected_data_types and self.trend_industry_count is not None:
            if export_df.empty:
                export_df.index = self.trend_industry_count.index
            export_df['趋势行业数量'] = self.trend_industry_count
            
        if 'startup_breakthrough_count' in selected_data_types and hasattr(self, 'startup_breakthrough_count') and self.startup_breakthrough_count is not None:
            if export_df.empty:
                export_df.index = self.startup_breakthrough_count.index
            export_df['启动突破个股数量'] = self.startup_breakthrough_count
            
        if not export_df.empty:
            export_df.index.name = '日期'
            export_df.to_excel(writer, sheet_name='趋势数据')
            
    def _export_to_csv_combined(self, file_path, selected_data_types):
        """导出到CSV文件（合并数据）"""
        # 对于CSV，我们创建一个综合的数据文件
        all_data = {}
        
        # 获取当前日期
        current_item = self.date_list.currentItem()
        current_date = current_item.text().split('[')[0].strip() if current_item else datetime.now().strftime('%Y-%m-%d')
        
        # 添加行业排名数据
        if 'industry_ranking' in selected_data_types and self.industry_table:
            industry_data = []
            for row in range(self.industry_table.rowCount()):
                row_data = []
                for col in range(self.industry_table.columnCount()):
                    item = self.industry_table.item(row, col)
                    text = item.text() if item else ""
                    row_data.append(text)
                industry_data.append(row_data)
            all_data['行业排名'] = {
                'headers': ['行业名称', '成交额(亿)', '突破数', '持续天数', '拥挤度', '起始日期'],
                'data': industry_data,
                'date': current_date
            }
            
        # 添加个股列表数据
        if 'stock_list' in selected_data_types and hasattr(self, 'stock_table') and self.stock_table:
            stock_data = []
            stock_headers = []
            for col in range(self.stock_table.columnCount()):
                header_item = self.stock_table.horizontalHeaderItem(col)
                stock_headers.append(header_item.text() if header_item else f"列{col+1}")
                
            for row in range(self.stock_table.rowCount()):
                row_data = []
                for col in range(self.stock_table.columnCount()):
                    item = self.stock_table.item(row, col)
                    text = item.text() if item else ""
                    row_data.append(text)
                stock_data.append(row_data)
            all_data['个股列表'] = {
                'headers': stock_headers,
                'data': stock_data,
                'date': current_date
            }
            
        # 添加趋势数据
        trend_data_export = pd.DataFrame()
        if 'trend_liquidity_ratio' in selected_data_types and self.trend_liquidity_ratio is not None:
            trend_data_export.index = self.trend_liquidity_ratio.index
            trend_data_export['趋势流动性比例'] = self.trend_liquidity_ratio
            
        if 'trend_liquidity_data' in selected_data_types and self.trend_liquidity_data is not None:
            if trend_data_export.empty:
                trend_data_export.index = self.trend_liquidity_data.index
            trend_data_export['趋势流动性(亿元)'] = self.trend_liquidity_data / 100000000
            
        if 'trend_industry_count' in selected_data_types and self.trend_industry_count is not None:
            if trend_data_export.empty:
                trend_data_export.index = self.trend_industry_count.index
            trend_data_export['趋势行业数量'] = self.trend_industry_count
            
        if 'startup_breakthrough_count' in selected_data_types and hasattr(self, 'startup_breakthrough_count') and self.startup_breakthrough_count is not None:
            if trend_data_export.empty:
                trend_data_export.index = self.startup_breakthrough_count.index
            trend_data_export['启动突破个股数量'] = self.startup_breakthrough_count
            
        # 写入CSV文件
        import csv
        with open(file_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            
            # 写入各类数据
            for data_type, data_info in all_data.items():
                writer.writerow([f"=== {data_type} ({data_info['date']}) ==="])
                writer.writerow(data_info['headers'])
                writer.writerows(data_info['data'])
                writer.writerow([])  # 空行分隔
                
            # 写入趋势数据
            if not trend_data_export.empty:
                writer.writerow(["=== 趋势历史数据 ==="])
                trend_data_export.index.name = '日期'
                # 将DataFrame转换为CSV格式
                trend_csv_data = trend_data_export.to_csv(index=True, header=True).strip().split('\n')
                for line in trend_csv_data:
                    writer.writerow(line.split(','))

    def show_zoom_dialog(self):
        """显示所有图表，无需选择对话框"""
        try:
            titles = getattr(self, 'chart_titles', [])
            for chart_index in range(len(titles)):
                self.show_chart_window(chart_index)
        except Exception as e:
            import traceback
            print(f"显示放大图表时出错: {e}")
            print(traceback.format_exc())
            
    def send_dates_to_backtest(self, start_date, end_date):
        """
        将日期范围发送到指数回测系统
        
        参数:
        start_date: 开始日期字符串，格式为YYYY-MM-DD
        end_date: 结束日期字符串，格式为YYYY-MM-DD
        
        返回:
        bool: 是否成功发送
        """
        try:
            # 查找父窗口或应用程序中的TradeSystemMain实例
            main_window = None
            from PyQt6.QtWidgets import QApplication
            for widget in QApplication.topLevelWidgets():
                if widget.__class__.__name__ == 'TradeSystemMain':
                    main_window = widget
                    break
            
            if main_window and hasattr(main_window, 'send_dates_to_backtest'):
                # 调用主窗口的方法发送日期
                return main_window.send_dates_to_backtest(start_date, end_date)
            else:
                print("无法找到主窗口或主窗口没有实现send_dates_to_backtest方法")
                return False
                
        except Exception as e:
            import traceback
            print(f"发送日期到回测系统时出错: {e}")
            print(traceback.format_exc())
            return False

    def restore_window_state(self):
        """恢复窗口状态"""
        try:
            # 恢复窗口几何状态
            geometry = self.settings.value('geometry')
            if geometry:
                self.restoreGeometry(geometry)
            
            # 检查是否应该最大化
            is_maximized = self.settings.value('isMaximized', True, type=bool)  # 默认最大化
            if is_maximized:
                self.showMaximized()
            else:
                self.showNormal()
                
        except Exception as e:
            print(f"恢复窗口状态时出错: {e}")
            # 出错时默认最大化
            self.showMaximized()
    
    def save_window_state(self):
        """保存窗口状态"""
        try:
            # 保存窗口几何状态
            self.settings.setValue('geometry', self.saveGeometry())
            # 保存是否最大化的状态
            is_max = self.isMaximized()
            self.settings.setValue('isMaximized', is_max)
        except Exception as e:
            print(f"保存窗口状态时出错: {e}")
    
    def closeEvent(self, event):
        """窗口关闭事件"""
        self.save_window_state()
        super().closeEvent(event)

    def refresh_data(self):
        """刷新数据的公共方法，供外部调用"""
        try:
            print("刷新市场结构查看器数据...")
            # 重新加载数据
            self.load_data()
            print("市场结构查看器数据刷新完成")
        except Exception as e:
            import traceback
            print(f"刷新市场结构查看器数据时出错: {e}")
            print(traceback.format_exc())

class ChartSelectionDialog(QDialog):
    """图表选择对话框"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("选择要放大的图表")
        self.setMinimumWidth(300)
        self.setStyleSheet("""
            QDialog, QGroupBox {
                background-color: #FFFBE6;
            }
            QCheckBox {
                color: black;
            }
            QPushButton {
                background-color: #E0E0E0;
                border: 1px solid #A0A0A0;
                padding: 5px;
                min-width: 80px;
            }
            QPushButton:hover {
                background-color: #D0D0D0;
            }
        """)
        
        # 创建布局
        layout = QVBoxLayout(self)
        
        # 创建选择组
        group_box = QGroupBox("可用图表（可多选）")
        group_layout = QVBoxLayout()
        
        # 添加图表选项
        self.checkboxes = []
        titles = ['总量趋势流动性变化', '趋势行业数量变化', '趋势流动性比例变化', '趋势个股数量变化', '涨跌停数量变化', '250日新高数量变化', '启动突破个股数量变化', '动量赚钱效应变化', '趋势流动性比例KAMA-MACD', '前50涨幅最大股票平均涨幅变化', '第10名涨幅股票涨幅变化']
        for i, title in enumerate(titles):
            checkbox = QCheckBox(title)
            checkbox.setChecked(True)  # 默认全选
            self.checkboxes.append(checkbox)
            group_layout.addWidget(checkbox)
        
        group_box.setLayout(group_layout)
        layout.addWidget(group_box)
        
        # 添加全选/取消全选按钮
        select_buttons = QHBoxLayout()
        select_all = QPushButton("全选")
        deselect_all = QPushButton("取消全选")
        select_all.clicked.connect(self.select_all_charts)
        deselect_all.clicked.connect(self.deselect_all_charts)
        select_buttons.addWidget(select_all)
        select_buttons.addWidget(deselect_all)
        layout.addLayout(select_buttons)
        
        # 添加确定和取消按钮
        button_layout = QHBoxLayout()
        ok_button = QPushButton("确定")
        cancel_button = QPushButton("取消")
        
        ok_button.clicked.connect(self.accept)
        cancel_button.clicked.connect(self.reject)
        
        button_layout.addWidget(ok_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)
    
    def select_all_charts(self):
        """全选所有图表"""
        for checkbox in self.checkboxes:
            checkbox.setChecked(True)
    
    def deselect_all_charts(self):
        """取消全选"""
        for checkbox in self.checkboxes:
            checkbox.setChecked(False)
    
    def get_selected_charts(self):
        """返回选中的图表索引列表"""
        return [i for i, checkbox in enumerate(self.checkboxes) if checkbox.isChecked()]

def main():
    app = QApplication(sys.argv)
    viewer = MarketStructureViewer()
    viewer.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main() 
