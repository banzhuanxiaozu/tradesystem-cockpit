import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from datetime import datetime
from PyQt6 import QtWidgets, QtCore, QtGui
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
                             QComboBox, QDateEdit, QCheckBox, QGroupBox, QFrame, 
                             QApplication, QMessageBox, QLineEdit, QFileDialog, QTableWidget, QTableWidgetItem, QHeaderView, QDialog,
                             QListWidget, QListWidgetItem, QDialogButtonBox)
from PyQt6.QtCore import Qt, QDate
from PyQt6.QtGui import QColor, QFont, QFontDatabase

# 添加项目根目录到sys.path以便导入font_config
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from font_config import ensure_chinese_font, CHINESE_FONT_FALLBACKS
    # 确保中文显示正常
    ensure_chinese_font()
except ImportError:
    print("Warning: font_config module not found. Chinese characters might not display correctly.")
    CHINESE_FONT_FALLBACKS = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]

# 添加高DPI支持
if hasattr(QtCore.Qt.ApplicationAttribute, 'AA_EnableHighDpiScaling'):
    QApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_EnableHighDpiScaling, True)
if hasattr(QtCore.Qt.ApplicationAttribute, 'AA_UseHighDpiPixmaps'):
    QApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_UseHighDpiPixmaps, True)

# 尝试导入mplfinance
try:
    import mplfinance as mpf
    HAS_MPLFINANCE = True
except ImportError:
    HAS_MPLFINANCE = False
    print("未找到mplfinance库，将使用基础绘图功能")

class IndicatorListDialog(QDialog):
    """指标列表对话框"""
    
    def __init__(self, parent, stock_code, data):
        super().__init__(parent)
        self.stock_code = stock_code
        self.data = data
        self.setWindowTitle(f"指数 {stock_code} 的所有指标")
        self.setMinimumSize(1000, 600)
        
        self.setup_ui()
        self.populate_data()
        
    def setup_ui(self):
        """设置用户界面"""
        layout = QVBoxLayout(self)
        
        # 顶部搜索框
        search_layout = QHBoxLayout()
        search_label = QLabel("搜索指标:")
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("输入指标名称进行搜索...")
        self.search_edit.textChanged.connect(self.filter_table)
        
        search_layout.addWidget(search_label)
        search_layout.addWidget(self.search_edit)
        search_layout.addStretch()
        
        layout.addLayout(search_layout)
        
        # 创建表格
        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(['指标类别', '指标名称', '最新值', '前一日值', '变化'])
        
        # 设置表格属性
        self.table.setSortingEnabled(True)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        
        # 设置列宽
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)  # 指标类别
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)  # 指标名称
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)  # 最新值
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)  # 前一日值
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)  # 变化
        self.table.setColumnWidth(0, 120)
        
        layout.addWidget(self.table)
        
        # 底部按钮
        button_layout = QHBoxLayout()
        
        # 导出按钮
        self.export_btn = QPushButton("导出CSV")
        self.export_btn.clicked.connect(self.export_to_csv)
        button_layout.addWidget(self.export_btn)
        
        button_layout.addStretch()
        
        # 关闭按钮
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.close)
        button_layout.addWidget(close_btn)
        
        layout.addLayout(button_layout)
    
    def populate_data(self):
        """填充数据到表格"""
        indicators = self.collect_all_indicators()
        
        self.table.setRowCount(len(indicators))
        
        for row, (category, name, current_val, prev_val, change_val) in enumerate(indicators):
            # 指标类别
            category_item = QTableWidgetItem(category)
            self.table.setItem(row, 0, category_item)
            
            # 指标名称
            name_item = QTableWidgetItem(name)
            self.table.setItem(row, 1, name_item)
            
            # 最新值
            current_item = QTableWidgetItem(str(current_val))
            # 设置颜色
            if isinstance(change_val, (int, float)) and change_val != 0:
                if change_val > 0:
                    current_item.setBackground(QColor(255, 240, 240))  # 淡红色
                else:
                    current_item.setBackground(QColor(240, 255, 240))  # 淡绿色
            self.table.setItem(row, 2, current_item)
            
            # 前一日值
            prev_item = QTableWidgetItem(str(prev_val))
            self.table.setItem(row, 3, prev_item)
            
            # 变化
            change_item = QTableWidgetItem(str(change_val))
            if isinstance(change_val, (int, float)) and change_val != 0:
                if change_val > 0:
                    change_item.setForeground(QColor(255, 0, 0))  # 红色
                else:
                    change_item.setForeground(QColor(0, 128, 0))  # 绿色
            self.table.setItem(row, 4, change_item)
    
    def collect_all_indicators(self):
        """收集所有指标数据"""
        indicators = []
        latest_data = self.data.iloc[-1]  # 最新数据
        prev_data = self.data.iloc[-2] if len(self.data) > 1 else latest_data  # 前一日数据
        
        # 定义指标分类
        categories = {
            '基础数据': ['open', 'high', 'low', 'close', 'volume', 'amount', 'PCT_CHANGE'],
            
            '均线指标': ['MA5', 'MA10', 'MA20', 'MA30', 'MA60', 'MA120', 'MA200', 'SMA5', 'SMA10', 'SMA20', 'SMA60'],
            
            '技术指标': ['ADX', 'DMP', 'DMN', 'STDBIAS', 'TREND', 'STATE', 'MAADX', 'MAADXSTATE', 'LIQUIDITY_SCORE'],
            
            '仓位指标': ['POSITION', 'POSITIONTEST', 'POSITION_A1', 'POSITION_A2', 'POSITION_A3', 
                      'POSITION_A4', 'POSITION_A51', 'POSITION_A52', 'POSITION_A53', 
                      'POSITION_A_TOTAL', 'POSITION_AA', 'POSITION_AA1', 'POSITION_AA2', 
                      'POSITION_AA3', 'POSITION_AA4'],
            
            '信号指标': ['BUY1', 'BUY2', 'BUY3', 'SELL1', 'SELL2'],
            
            '其他指标': ['CROWDING']
        }
        
        # 遍历所有列
        for column in self.data.columns:
            if column == 'date':
                continue
                
            category = '其他指标'  # 默认分类
            
            # 确定指标分类
            for cat_name, cat_indicators in categories.items():
                if column in cat_indicators:
                    category = cat_name
                    break
            
            # 如果没有找到分类，根据关键词进行分类
            if category == '其他指标':
                if 'VOLUME_SIGNALS' in column:
                    category = '成交量信号'
            
            # 获取当前值和前一日值
            current_val = latest_data[column]
            prev_val = prev_data[column]
            
            # 格式化值
            current_formatted = self.format_indicator_value(column, current_val)
            prev_formatted = self.format_indicator_value(column, prev_val)
            
            # 计算变化
            change_val = self.calculate_change(column, current_val, prev_val)
            
            indicators.append((category, column, current_formatted, prev_formatted, change_val))
        
        # 按类别和指标名称排序
        indicators.sort(key=lambda x: (x[0], x[1]))
        
        return indicators
    
    def format_indicator_value(self, column_name, value):
        """格式化指标值"""
        if pd.isna(value):
            return "N/A"
        
        # 价格类指标（保留2位小数）
        price_indicators = ['open', 'high', 'low', 'close'] + [f'MA{i}' for i in [5, 10, 20, 30, 60, 120, 200]] + [f'SMA{i}' for i in [5, 10, 20, 60]]
        
        # 百分比类指标
        percentage_indicators = ['PCT_CHANGE', 'STDBIAS']
        
        # 成交量类指标（转换为万手）
        volume_indicators = ['volume']
        
        # 成交额类指标（转换为亿元）
        amount_indicators = ['amount']
        
        if column_name in price_indicators:
            return f"{value:.2f}"
        elif column_name in percentage_indicators:
            return f"{value:.2f}%"
        elif column_name in volume_indicators:
            return f"{value/10000:.2f}万"
        elif column_name in amount_indicators:
            return f"{value/100000000:.2f}亿"
        else:
            # 默认格式化
            if isinstance(value, float):
                if abs(value) < 0.001:
                    return f"{value:.6f}"
                else:
                    return f"{value:.4f}"
            else:
                return str(value)
    
    def calculate_change(self, column_name, current_val, prev_val):
        """计算变化值"""
        try:
            if pd.isna(current_val) or pd.isna(prev_val):
                return "N/A"
            
            # 对于数值类指标，计算数值变化
            if isinstance(current_val, (int, float)) and isinstance(prev_val, (int, float)):
                change = current_val - prev_val
                if abs(change) < 0.0001:  # 变化很小时显示为0
                    return "0.00"
                else:
                    return f"{change:+.2f}"
            else:
                return "N/A"
        except:
            return "N/A"
    
    def filter_table(self):
        """根据搜索框内容过滤表格"""
        search_text = self.search_edit.text().lower()
        
        for row in range(self.table.rowCount()):
            # 检查指标名称列
            name_item = self.table.item(row, 1)
            if name_item:
                should_show = search_text in name_item.text().lower()
                self.table.setRowHidden(row, not should_show)
    
    def export_to_csv(self):
        """导出数据到CSV文件"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出指标数据", 
            f"{self.stock_code}_indicators_{datetime.now().strftime('%Y%m%d')}.csv",
            "CSV文件 (*.csv)"
        )
        
        if file_path:
            try:
                # 收集表格数据
                data_rows = []
                headers = ['指标类别', '指标名称', '最新值', '前一日值', '变化']
                data_rows.append(headers)
                
                for row in range(self.table.rowCount()):
                    if not self.table.isRowHidden(row):  # 只导出可见行
                        row_data = []
                        for col in range(self.table.columnCount()):
                            item = self.table.item(row, col)
                            row_data.append(item.text() if item else "")
                        data_rows.append(row_data)
                
                # 写入CSV文件
                import csv
                with open(file_path, 'w', newline='', encoding='utf-8-sig') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerows(data_rows)
                
                QMessageBox.information(self, "导出成功", f"数据已成功导出到:\n{file_path}")
                
            except Exception as e:
                QMessageBox.critical(self, "导出失败", f"导出过程中出现错误:\n{str(e)}")

class MultiSelectDialog(QDialog):
    """多选对话框"""
    def __init__(self, parent, items, selected_items, title="选择指标"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(300, 400)
        self.items = items
        self.selected_items = set(selected_items)
        
        layout = QVBoxLayout(self)
        
        # 搜索框
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索...")
        self.search_edit.textChanged.connect(self.filter_items)
        layout.addWidget(self.search_edit)
        
        # 列表
        self.list_widget = QListWidget()
        layout.addWidget(self.list_widget)
        
        # 填充列表
        self.populate_list()
        
        # 按钮
        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)
        
    def populate_list(self):
        self.list_widget.clear()
        for item in self.items:
            list_item = QListWidgetItem(item)
            list_item.setFlags(list_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            list_item.setCheckState(Qt.CheckState.Checked if item in self.selected_items else Qt.CheckState.Unchecked)
            self.list_widget.addItem(list_item)
            
    def filter_items(self, text):
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            item.setHidden(text.lower() not in item.text().lower())
            
    def get_selected_items(self):
        selected = []
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                selected.append(item.text())
        return selected

class IndexViewer(QMainWindow):
    def __init__(self, data_type: str = "index"):
        """
        初始化 IndexViewer

        Args:
            data_type: 数据类型，"index" 表示指数，"futures" 表示期货
        """
        super().__init__()

        self.data_type = data_type

        # 根据数据类型设置路径
        if data_type == "futures":
            # 期货数据路径
            futures_base = os.path.join(project_root, "futures_main_continuous")
            self.data_path = os.path.join(futures_base, "processed_daily")
            self.weekly_path = os.path.join(futures_base, "weekly")
            self.monthly_path = os.path.join(futures_base, "monthly")
            self.futures_name_map = self._load_futures_name_map(futures_base)
        else:
            # 指数数据路径（默认）
            self.data_path = os.path.join(current_dir, "processed_data")
            self.weekly_path = os.path.join(current_dir, "weekly")
            self.monthly_path = os.path.join(current_dir, "monthly")
            self.futures_name_map = {}

        self.index_map = self._load_index_map()

        if data_type == "futures":
            self.setWindowTitle("期货K线图查看器")
        else:
            self.setWindowTitle("指数K线图查看器")
        self.resize(1200, 800)
        
        # 设置应用字体
        try:
            font_families = set(QFontDatabase.families())
        except Exception:
            font_families = set()

        font_family = next(
            (name for name in CHINESE_FONT_FALLBACKS if name in font_families),
            None,
        )
        app_font = QFont(font_family if font_family else QFont().defaultFamily(), 12)
        QApplication.setFont(app_font)
        
        # 设置matplotlib的字体大小
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['xtick.labelsize'] = 11
        plt.rcParams['ytick.labelsize'] = 11
        # 解决负号显示问题
        plt.rcParams['axes.unicode_minus'] = False
        # 设置中文字体
        if font_family:
            plt.rcParams['font.sans-serif'] = [font_family] + plt.rcParams['font.sans-serif']
        
        # 创建指标选择变量
        self.show_ma = True
        self.ma_periods = [30]  # 默认均线
        self.show_volume = True
        self.show_indicator = True
        # 默认副图指标：ADX、AO、STDBIAS（若数据不存在会在查询时自动过滤）
        self.selected_indicators = ["ADX", "AO", "STDBIAS"]  # 改为列表存储多个指标
        self.available_indicators = [] # 存储当前可用的所有指标
        
        # 设置默认日期范围（最近1年）
        self.default_end_date = QDate.currentDate()
        self.default_start_date = QDate.currentDate().addYears(-1)
        
        # 创建自定义K线图样式
        if HAS_MPLFINANCE:
            marketcolors = mpf.make_marketcolors(
                up='red',
                down='green',
                edge='inherit',
                wick='inherit',
                volume='inherit'
            )
            self.custom_style = mpf.make_mpf_style(
                marketcolors=marketcolors,
                gridcolor='#e5e7eb',
                facecolor='#ffffff',
                figcolor='#ffffff',
                rc={
                    'axes.labelcolor': '#111827',
                    'xtick.color': '#111827',
                    'ytick.color': '#111827',
                    'axes.edgecolor': '#9ca3af',
                },
            )
            self.custom_style_dark = mpf.make_mpf_style(
                marketcolors=marketcolors,
                gridcolor='#334155',
                facecolor='#0b1020',
                figcolor='#0b1020',
                rc={
                    'axes.labelcolor': '#e2e8f0',
                    'xtick.color': '#cbd5e1',
                    'ytick.color': '#cbd5e1',
                    'axes.edgecolor': '#334155',
                },
            )
        
        # 交互功能变量
        self.zoom_active = False
        self.zoom_rect = None
        self.zoom_start = None
        self.pan_active = False
        self.pan_start = None
        
        # 创建中央部件
        self.central_widget = QWidget()
        self.central_widget.setObjectName("central_widget")
        self.setCentralWidget(self.central_widget)
        
        # 根布局 + 左右分栏（左：菜单+多周期看板；右：K线图+指标）
        self.root_layout = QHBoxLayout(self.central_widget)
        self.root_layout.setContentsMargins(10, 10, 10, 10)
        self.root_layout.setSpacing(0)

        self.splitter = QtWidgets.QSplitter(Qt.Orientation.Horizontal, self.central_widget)
        self.splitter.setHandleWidth(6)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setCollapsible(0, True)

        # 左侧可滚动内容，避免控件被压缩/覆盖
        self.left_scroll = QtWidgets.QScrollArea()
        self.left_scroll.setWidgetResizable(True)
        self.left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # 左侧在 macOS 下字体较大，略加宽避免文字被截断
        self.left_scroll.setMinimumWidth(320)

        self.left_panel = QWidget()
        self.left_panel.setObjectName("left_content")
        self.left_panel.setMinimumWidth(320)
        self.left_layout = QVBoxLayout(self.left_panel)
        self.left_layout.setContentsMargins(0, 0, 0, 0)
        self.left_layout.setSpacing(6)

        self.left_scroll.setWidget(self.left_panel)

        self.right_panel = QWidget()
        self.right_layout = QVBoxLayout(self.right_panel)
        self.right_layout.setContentsMargins(0, 0, 0, 0)
        self.right_layout.setSpacing(6)

        self.splitter.addWidget(self.left_scroll)
        self.splitter.addWidget(self.right_panel)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 4)
        self.root_layout.addWidget(self.splitter)

        # 设置持久化与主题
        self.settings = QtCore.QSettings("TradeSystem", "IndexViewer")
        self.dark_mode = self.settings.value("dark_mode", False, type=bool)

        self._apply_ui_styles()

        # 创建各部分界面
        self.create_input_frame()
        self.create_indicator_frame()
        self.create_dashboard_frame()
        self.left_layout.addStretch(1)
        self.create_chart_frame()

        # 先恢复状态，再初始化 splitter 宽度
        self._restore_state()
        QtCore.QTimer.singleShot(0, self._init_splitter_sizes)

        # 尝试加载第一个指数
        if not self.index_code_entry.text().strip() and self.index_map:
            first_code = list(self.index_map.keys())[0]
            self.index_code_entry.setText(first_code)
        self.query_index()

    def _apply_ui_styles(self):
        """应用统一的界面样式（尽量避免影响Matplotlib画布）"""
        light_qss = """
#central_widget { background: #f3f4f7; }
QScrollArea { background: transparent; border: none; }
#left_content { background: transparent; }
QToolBox::tab { background: #eef0f4; border: 1px solid #e5e7eb; border-radius: 6px; padding: 6px 10px; font-weight: 600; color: #374151; margin-bottom: 4px; }
QToolBox::tab:selected { background: #ffffff; border-color: #c7d2fe; color: #111827; }
QFrame { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px; }
QGroupBox { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px; margin-top: 14px; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 10px; padding: 0 6px; background: #ffffff; color: #111827; font-weight: 600; }
QLabel { color: #111827; }
QLabel#hint_label { color: #6b7280; }
QPushButton, QToolButton { background: #ffffff; border: 1px solid #d1d5db; border-radius: 6px; padding: 4px 8px; min-height: 26px; }
QPushButton:hover, QToolButton:hover { background: #f3f4f6; }
QPushButton:checked, QToolButton:checked { background: #2563eb; color: white; border-color: #2563eb; }
QPushButton[segment="true"], QToolButton[segment="true"] { border-radius: 4px; padding: 3px 6px; min-height: 24px; }
QLineEdit, QComboBox, QDateEdit { background: #ffffff; border: 1px solid #d1d5db; border-radius: 6px; padding: 3px 6px; min-height: 24px; }
QCheckBox { padding: 2px 0; }
QTableWidget { background: #ffffff; gridline-color: #e5e7eb; alternate-background-color: #f9fafb; }
QHeaderView::section { background: #f3f4f6; border: none; padding: 5px; font-weight: 600; color: #374151; }
QTableWidget::item:selected { background: #dbeafe; color: #111827; }
QToolBar { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 4px; spacing: 4px; }
QSplitter::handle { background: #e5e7eb; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 0px; }
QScrollBar::handle:vertical { background: #cbd5e1; border-radius: 4px; min-height: 20px; }
QScrollBar::handle:vertical:hover { background: #94a3b8; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
        """

        dark_qss = """
#central_widget { background: #0f172a; }
QScrollArea { background: transparent; border: none; }
#left_content { background: transparent; }
QToolBox::tab { background: #111827; border: 1px solid #334155; border-radius: 6px; padding: 6px 10px; font-weight: 600; color: #cbd5e1; margin-bottom: 4px; }
QToolBox::tab:selected { background: #0b1020; border-color: #3b82f6; color: #e2e8f0; }
QFrame { background: #0b1020; border: 1px solid #334155; border-radius: 8px; }
QGroupBox { background: #0b1020; border: 1px solid #334155; border-radius: 8px; margin-top: 14px; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 10px; padding: 0 6px; background: #0b1020; color: #e2e8f0; font-weight: 600; }
QLabel { color: #e2e8f0; }
QLabel#hint_label { color: #94a3b8; }
QPushButton, QToolButton { background: #111827; border: 1px solid #334155; border-radius: 6px; padding: 4px 8px; min-height: 26px; color: #e2e8f0; }
QPushButton:hover, QToolButton:hover { background: #1f2937; }
QPushButton:checked, QToolButton:checked { background: #3b82f6; color: white; border-color: #3b82f6; }
QPushButton[segment="true"], QToolButton[segment="true"] { border-radius: 4px; padding: 3px 6px; min-height: 24px; }
QLineEdit, QComboBox, QDateEdit { background: #111827; border: 1px solid #334155; border-radius: 6px; padding: 3px 6px; min-height: 24px; color: #e2e8f0; }
QCheckBox { padding: 2px 0; color: #e2e8f0; }
QTableWidget { background: #0b1020; gridline-color: #334155; alternate-background-color: #111827; color: #e2e8f0; }
QHeaderView::section { background: #111827; border: none; padding: 5px; font-weight: 600; color: #cbd5e1; }
QTableWidget::item:selected { background: #1d4ed8; color: #ffffff; }
QToolBar { background: #0b1020; border: 1px solid #334155; border-radius: 8px; padding: 4px; spacing: 4px; }
QSplitter::handle { background: #334155; }
QMenu { background: #0b1020; border: 1px solid #334155; color: #e2e8f0; }
QMenu::item:selected { background: #1d4ed8; }
QCalendarWidget QWidget { background: #0b1020; color: #e2e8f0; }
QCalendarWidget QAbstractItemView { selection-background-color: #1d4ed8; selection-color: #ffffff; }
QToolTip { background: #111827; color: #e2e8f0; border: 1px solid #334155; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 0px; }
QScrollBar::handle:vertical { background: #475569; border-radius: 4px; min-height: 20px; }
QScrollBar::handle:vertical:hover { background: #64748b; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
        """

        self.central_widget.setStyleSheet(dark_qss if self.dark_mode else light_qss)

        # Matplotlib 全局字体颜色等尽量不要全局污染，这里只调整少量 rcParams
        try:
            if self.dark_mode:
                plt.rcParams['text.color'] = '#e2e8f0'
                plt.rcParams['axes.labelcolor'] = '#e2e8f0'
                plt.rcParams['xtick.color'] = '#cbd5e1'
                plt.rcParams['ytick.color'] = '#cbd5e1'
            else:
                plt.rcParams['text.color'] = '#111827'
                plt.rcParams['axes.labelcolor'] = '#111827'
                plt.rcParams['xtick.color'] = '#111827'
                plt.rcParams['ytick.color'] = '#111827'
        except Exception:
            pass

    def _init_splitter_sizes(self):
        """设置初始左右宽度比例（左侧约20%）"""
        sizes = self.settings.value("splitter_sizes", "")
        if isinstance(sizes, str) and sizes:
            try:
                parsed = [int(x) for x in sizes.split(",") if x.strip().isdigit()]
                if len(parsed) == 2:
                    min_left = self.left_scroll.minimumWidth() or 320
                    parsed[0] = max(parsed[0], min_left)
                    parsed[1] = max(parsed[1], 1)
                    self.splitter.setSizes(parsed)
                    self._last_left_size = parsed[0]
                    return
            except Exception:
                pass

        total = self.splitter.size().width() or self.width()
        left = max(int(total * 0.22), 320)
        self.splitter.setSizes([left, max(total - left, 1)])
        self._last_left_size = left

    def toggle_sidebar(self, checked: bool):
        """显示/隐藏左侧侧栏"""
        if checked:
            self.left_scroll.show()
            total = self.splitter.size().width() or self.width()
            left = getattr(self, "_last_left_size", int(total * 0.2))
            left = max(left, self.left_scroll.minimumWidth() or 320)
            self.splitter.setSizes([left, max(total - left, 1)])
        else:
            try:
                self._last_left_size = self.splitter.sizes()[0]
            except Exception:
                self._last_left_size = self.left_scroll.minimumWidth() or 320
            self.left_scroll.hide()
            total = self.splitter.size().width() or self.width()
            self.splitter.setSizes([0, max(total, 1)])

    def toggle_dark_mode(self, checked: bool):
        self.dark_mode = bool(checked)
        self._apply_ui_styles()
        # 立即重绘当前图表（不重新读文件）
        try:
            if hasattr(self, "current_data") and self.current_data is not None and len(self.current_data) > 0:
                title = getattr(self, "last_plot_title", None)
                if not title:
                    title = "指数图表"
                self.plot_data(self.current_data, title)
        except Exception:
            pass

    def _mpl_theme(self):
        if self.dark_mode:
            return {
                "fig_face": "#0b1020",
                "ax_face": "#0b1020",
                "grid": "#334155",
                "spine": "#334155",
                "tick": "#cbd5e1",
                "label": "#e2e8f0",
                "title": "#e2e8f0",
                "legend_face": "#111827",
                "legend_edge": "#334155",
            }
        return {
            "fig_face": "#ffffff",
            "ax_face": "#ffffff",
            "grid": "#e5e7eb",
            "spine": "#9ca3af",
            "tick": "#111827",
            "label": "#111827",
            "title": "#111827",
            "legend_face": "#ffffff",
            "legend_edge": "#e5e7eb",
        }

    def _style_axes(self, ax):
        theme = self._mpl_theme()
        try:
            ax.set_facecolor(theme["ax_face"])
            for spine in ax.spines.values():
                spine.set_color(theme["spine"])
            ax.tick_params(colors=theme["tick"])
            ax.yaxis.label.set_color(theme["label"])
            ax.xaxis.label.set_color(theme["label"])
            ax.title.set_color(theme["title"])
            ax.grid(True, linestyle='--', alpha=0.22 if self.dark_mode else 0.25, grid_color=theme["grid"])
        except Exception:
            pass

    def _style_legend(self, leg):
        if not leg:
            return
        theme = self._mpl_theme()
        try:
            frame = leg.get_frame()
            frame.set_facecolor(theme["legend_face"])
            frame.set_edgecolor(theme["legend_edge"])
            frame.set_alpha(0.35 if self.dark_mode else 0.4)
            for text in leg.get_texts():
                text.set_color(theme["label"])
        except Exception:
            pass

    def _get_selected_freq(self):
        if hasattr(self, "freq_buttons"):
            for label, btn in self.freq_buttons.items():
                if btn.isChecked():
                    return label
        return "日线"

    def _set_selected_freq(self, label: str):
        if hasattr(self, "freq_buttons") and label in self.freq_buttons:
            self.freq_buttons[label].setChecked(True)

    def _update_selected_indicators_label(self):
        if not hasattr(self, "selected_indicators_label"):
            return
        if self.selected_indicators:
            text = ",".join(self.selected_indicators)
            display = text if len(text) <= 22 else text[:22] + "..."
            self.selected_indicators_label.setText(f"已选: {display}")
        else:
            self.selected_indicators_label.setText("")

    def _restore_state(self):
        """从 QSettings 恢复上次状态"""
        try:
            code = self.settings.value("last_code", "")
            if code:
                self.index_code_entry.setText(str(code))

            start_str = self.settings.value("start_date", "")
            end_str = self.settings.value("end_date", "")
            if start_str:
                self.start_date.setDate(QDate.fromString(start_str, "yyyy-MM-dd"))
            else:
                self.start_date.setDate(self.default_start_date)
            if end_str:
                self.end_date.setDate(QDate.fromString(end_str, "yyyy-MM-dd"))
            else:
                self.end_date.setDate(self.default_end_date)

            freq = self.settings.value("freq", "日线")
            self._set_selected_freq(str(freq))

            ma_text = self.settings.value("ma_text", "30")
            self.ma_input.setText(str(ma_text))

            show_ma = self.settings.value("show_ma", True, type=bool)
            show_volume = self.settings.value("show_volume", True, type=bool)
            show_indicator = self.settings.value("show_indicator", True, type=bool)
            self.ma_check.setChecked(show_ma)
            self.volume_check.setChecked(show_volume)
            self.indicator_check.setChecked(show_indicator)

            sel_inds_str = self.settings.value("selected_indicators", "")
            if isinstance(sel_inds_str, str) and sel_inds_str:
                self.selected_indicators = [s for s in sel_inds_str.split(",") if s]
            self._update_selected_indicators_label()

            quick_key = self.settings.value("quick_key", "")
            if hasattr(self, "quick_buttons") and quick_key in self.quick_buttons:
                self.quick_buttons[quick_key].setChecked(True)

            sidebar_hidden = self.settings.value("sidebar_hidden", False, type=bool)
            self.left_scroll.setVisible(not sidebar_hidden)
            if hasattr(self, "toggle_sidebar_btn"):
                self.toggle_sidebar_btn.setChecked(not sidebar_hidden)
        except Exception:
            self.start_date.setDate(self.default_start_date)
            self.end_date.setDate(self.default_end_date)

    def _save_state(self):
        """保存当前状态"""
        try:
            self.settings.setValue("last_code", self.index_code_entry.text().strip())
            self.settings.setValue("start_date", self.start_date.date().toString("yyyy-MM-dd"))
            self.settings.setValue("end_date", self.end_date.date().toString("yyyy-MM-dd"))
            self.settings.setValue("freq", self._get_selected_freq())
            self.settings.setValue("ma_text", self.ma_input.text().strip())
            self.settings.setValue("show_ma", self.ma_check.isChecked())
            self.settings.setValue("show_volume", self.volume_check.isChecked())
            self.settings.setValue("show_indicator", self.indicator_check.isChecked())
            self.settings.setValue("selected_indicators", ",".join(self.selected_indicators))
            self.settings.setValue("splitter_sizes", ",".join(map(str, self.splitter.sizes())))
            self.settings.setValue("sidebar_hidden", not self.left_scroll.isVisible())
            self.settings.setValue("dark_mode", self.dark_mode)
            quick_key = ""
            if hasattr(self, "quick_buttons"):
                for k, b in self.quick_buttons.items():
                    if b.isChecked():
                        quick_key = k
                        break
            self.settings.setValue("quick_key", quick_key)
        except Exception:
            pass

    def closeEvent(self, event):
        self._save_state()
        super().closeEvent(event)

    def _load_futures_name_map(self, base_path: str) -> dict:
        """加载期货名称映射"""
        EXCHANGE_CODE_MAP = {
            "CFFEX": "CFX",
            "CZCE": "CZC",
            "SHFE": "SHF",
        }

        name_map = {}
        txt_path = os.path.join(base_path, "futures_product_list.txt")

        if not os.path.exists(txt_path):
            return name_map

        try:
            import re
            with open(txt_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = [part.strip() for part in line.split(",", 2)]
                    if len(parts) != 3:
                        continue
                    exchange, code, name = parts
                    exchange_code = EXCHANGE_CODE_MAP.get(exchange.upper(), exchange.upper())
                    full_code = f"{code}.{exchange_code}"
                    # 清洗名称，只保留中文
                    cleaned_name = "".join(re.findall(r"[\u4e00-\u9fff]+", name))
                    name_map[full_code] = cleaned_name
        except Exception as e:
            print(f"加载期货名称映射失败: {e}")

        return name_map

    def _load_index_map(self):
        """加载代码和名称的映射"""
        mapping = {}

        if self.data_type == "futures":
            # 期货模式：扫描 PKL 文件
            if not os.path.exists(self.data_path):
                return mapping

            for filename in os.listdir(self.data_path):
                if filename.endswith('.pkl'):
                    code = filename.replace('.pkl', '')
                    name = self.futures_name_map.get(code, "")
                    mapping[code] = name
                    if name:
                        mapping[name] = code  # 支持反向查找
            return mapping

        # 指数模式（原有逻辑）
        if not os.path.exists(self.data_path):
            os.makedirs(self.data_path, exist_ok=True)
            return mapping

        # 扫描processed_data目录下的文件
        for filename in os.listdir(self.data_path):
            if filename.endswith('_indicators.csv'):
                # 文件名格式: code-name_indicators.csv
                try:
                    base_name = filename.replace('_indicators.csv', '')
                    if '-' in base_name:
                        code, name = base_name.split('-', 1)
                        mapping[code] = name
                        mapping[name] = code  # 支持反向查找
                    else:
                        # 尝试旧格式 code_name
                        parts = base_name.split('_')
                        if len(parts) >= 2:
                            code = parts[0]
                            name = parts[1]
                            mapping[code] = name
                            mapping[name] = code
                except:
                    pass
        return mapping

    def create_input_frame(self):
        """创建输入框架"""
        input_group = QGroupBox("查询")
        input_layout = QtWidgets.QGridLayout(input_group)
        input_layout.setContentsMargins(10, 8, 10, 8)
        input_layout.setHorizontalSpacing(6)
        input_layout.setVerticalSpacing(6)
        
        # 指数代码输入
        code_label = QLabel("指数代码/名称:")
        code_label.setMinimumWidth(100)
        self.index_code_entry = QLineEdit()
        self.index_code_entry.setPlaceholderText("如 000300 或 沪深300")
        self.index_code_entry.setClearButtonEnabled(True)
        self.index_code_entry.returnPressed.connect(self.query_index)
        
        self.index_name_hint = QLabel("")
        self.index_name_hint.setStyleSheet("color: #6b7280;")
        self.index_name_hint.setWordWrap(True)
        self.index_name_hint.setObjectName("hint_label")
        
        # 日期选择
        start_date_label = QLabel("开始日期:")
        self.start_date = QDateEdit()
        self.start_date.setDisplayFormat("yyyy-MM-dd")
        self.start_date.setCalendarPopup(True)
        
        end_date_label = QLabel("结束日期:")
        self.end_date = QDateEdit()
        self.end_date.setDisplayFormat("yyyy-MM-dd")
        self.end_date.setCalendarPopup(True)
        
        # 频率选择
        freq_label = QLabel("频率:")
        self.freq_group = QtWidgets.QButtonGroup(self)
        self.freq_group.setExclusive(True)
        self.freq_daily_btn = QPushButton("日线")
        self.freq_weekly_btn = QPushButton("周线")
        self.freq_monthly_btn = QPushButton("月线")
        for b in (self.freq_daily_btn, self.freq_weekly_btn, self.freq_monthly_btn):
            b.setCheckable(True)
            b.setProperty("segment", True)
            b.setSizePolicy(QtWidgets.QSizePolicy.Policy.MinimumExpanding, QtWidgets.QSizePolicy.Policy.Fixed)
            self.freq_group.addButton(b)
        self.freq_daily_btn.setChecked(True)
        self.freq_buttons = {
            "日线": self.freq_daily_btn,
            "周线": self.freq_weekly_btn,
            "月线": self.freq_monthly_btn,
        }
        
        # 查询按钮
        self.query_button = QPushButton("查询")
        self.query_button.clicked.connect(self.query_index)
        self.query_button.setDefault(True)
        
        # 频率 + 查询同一行
        freq_row = QHBoxLayout()
        freq_row.setContentsMargins(0, 0, 0, 0)
        freq_row.setSpacing(4)
        freq_row.addWidget(self.freq_daily_btn)
        freq_row.addWidget(self.freq_weekly_btn)
        freq_row.addWidget(self.freq_monthly_btn)
        freq_row.addStretch(1)
        freq_row.addWidget(self.query_button)

        # 时间周期快捷选择
        quick_label = QLabel("快捷周期:")
        quick_row = QHBoxLayout()
        quick_row.setContentsMargins(0, 0, 0, 0)
        quick_row.setSpacing(4)
        self.quick_6m_btn = QPushButton("6个月")
        self.quick_1y_btn = QPushButton("1年")
        self.quick_3y_btn = QPushButton("3年")
        self.quick_all_btn = QPushButton("全部")
        self.quick_group = QtWidgets.QButtonGroup(self)
        self.quick_group.setExclusive(True)
        self.quick_6m_btn.clicked.connect(lambda: self.set_quick_range("6m"))
        self.quick_1y_btn.clicked.connect(lambda: self.set_quick_range("1y"))
        self.quick_3y_btn.clicked.connect(lambda: self.set_quick_range("3y"))
        self.quick_all_btn.clicked.connect(lambda: self.set_quick_range("all"))
        for b in (self.quick_6m_btn, self.quick_1y_btn, self.quick_3y_btn, self.quick_all_btn):
            b.setCheckable(True)
            b.setProperty("segment", True)
            b.setSizePolicy(QtWidgets.QSizePolicy.Policy.MinimumExpanding, QtWidgets.QSizePolicy.Policy.Fixed)
            quick_row.addWidget(b)
            self.quick_group.addButton(b)
        quick_row.addStretch(1)
        self.quick_1y_btn.setChecked(True)
        self.quick_buttons = {
            "6m": self.quick_6m_btn,
            "1y": self.quick_1y_btn,
            "3y": self.quick_3y_btn,
            "all": self.quick_all_btn,
        }

        # 添加到布局（适配左侧窄栏）
        input_layout.addWidget(code_label, 0, 0)
        input_layout.addWidget(self.index_code_entry, 0, 1)
        input_layout.addWidget(self.index_name_hint, 1, 0, 1, 2)
        input_layout.addWidget(start_date_label, 2, 0)
        input_layout.addWidget(self.start_date, 2, 1)
        input_layout.addWidget(end_date_label, 3, 0)
        input_layout.addWidget(self.end_date, 3, 1)
        input_layout.addWidget(freq_label, 4, 0)
        input_layout.addLayout(freq_row, 4, 1)
        input_layout.addWidget(quick_label, 5, 0)
        input_layout.addLayout(quick_row, 5, 1)
        input_layout.setColumnStretch(1, 1)
        
        input_group.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)
        self.left_layout.addWidget(input_group)

    def set_quick_range(self, key):
        """快捷设置日期范围并刷新"""
        if hasattr(self, "quick_buttons") and key in self.quick_buttons:
            self.quick_buttons[key].setChecked(True)
        end_qdate = self.end_date.date() if hasattr(self, "end_date") else QDate.currentDate()

        if key == "6m":
            start_qdate = end_qdate.addMonths(-6)
        elif key == "1y":
            start_qdate = end_qdate.addYears(-1)
        elif key == "3y":
            start_qdate = end_qdate.addYears(-3)
        elif key == "all":
            if hasattr(self, "full_data") and self.full_data is not None and len(self.full_data) > 0:
                try:
                    start_dt = self.full_data.index.min().date()
                    end_dt = self.full_data.index.max().date()
                    start_qdate = QDate(start_dt.year, start_dt.month, start_dt.day)
                    end_qdate = QDate(end_dt.year, end_dt.month, end_dt.day)
                except Exception:
                    start_qdate = QDate(1990, 1, 1)
                    end_qdate = QDate.currentDate()
            else:
                start_qdate = QDate(1990, 1, 1)
                end_qdate = QDate.currentDate()
        else:
            start_qdate = self.default_start_date

        self.start_date.setDate(start_qdate)
        self.end_date.setDate(end_qdate)
        self.query_index()
    
    def create_indicator_frame(self):
        """创建指标选择框架"""
        indicator_group = QGroupBox("指标")
        indicator_layout = QVBoxLayout(indicator_group)
        indicator_layout.setContentsMargins(10, 8, 10, 8)
        indicator_layout.setSpacing(6)
        
        # 均线
        self.ma_check = QCheckBox("均线(MA)")
        self.ma_check.setChecked(self.show_ma)
        self.ma_check.stateChanged.connect(self.on_indicator_changed)
        
        # 均线设置输入框
        self.ma_input = QLineEdit()
        self.ma_input.setPlaceholderText("如 30,60")
        self.ma_input.setText("30")
        self.ma_input.setToolTip("输入均线周期，用逗号分隔")
        self.ma_input.returnPressed.connect(self.on_indicator_changed)
        
        ma_row = QHBoxLayout()
        ma_row.setSpacing(6)
        ma_row.addWidget(self.ma_check)
        ma_row.addWidget(self.ma_input)
        ma_row.addStretch(1)
        indicator_layout.addLayout(ma_row)
        
        # 成交量
        self.volume_check = QCheckBox("成交量")
        self.volume_check.setChecked(self.show_volume)
        self.volume_check.stateChanged.connect(self.on_indicator_changed)
        vol_row = QHBoxLayout()
        vol_row.setSpacing(6)
        vol_row.addWidget(self.volume_check)
        vol_row.addStretch(1)
        indicator_layout.addLayout(vol_row)
        
        # 副图指标选择
        self.indicator_check = QCheckBox("副图指标:")
        self.indicator_check.setChecked(self.show_indicator)
        self.indicator_check.stateChanged.connect(self.on_indicator_changed)
        
        self.select_indicator_btn = QPushButton("选择指标")
        self.select_indicator_btn.clicked.connect(self.on_select_indicators)
        ind_row = QHBoxLayout()
        ind_row.setSpacing(6)
        ind_row.addWidget(self.indicator_check)
        ind_row.addWidget(self.select_indicator_btn)
        ind_row.addStretch(1)
        indicator_layout.addLayout(ind_row)

        self.selected_indicators_label = QLabel("")
        self.selected_indicators_label.setStyleSheet("color: #2563eb;")
        self.selected_indicators_label.setWordWrap(True)
        if self.selected_indicators:
            text = ",".join(self.selected_indicators)
            if len(text) > 20:
                text = text[:20] + "..."
            self.selected_indicators_label.setText(f"已选: {text}")
        indicator_layout.addWidget(self.selected_indicators_label)
        
        indicator_group.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)
        self.left_layout.addWidget(indicator_group)

    def create_dashboard_frame(self):
        """创建指数看板（展示日/周/月的核心指标）"""
        dashboard_group = QGroupBox("多周期看板")
        layout = QVBoxLayout(dashboard_group)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # 顶部信息栏：显示代码/名称/最新日期
        self.info_label = QLabel("")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.info_label)

        self.dashboard_table = QTableWidget()
        self.dashboard_table.setColumnCount(4)
        self.dashboard_table.setHorizontalHeaderLabels(["周期", "状态起始日", "趋势结论", "STDBIAS"])
        self.dashboard_table.setRowCount(0)
        self.dashboard_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.dashboard_table.verticalHeader().setVisible(False)
        self.dashboard_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.dashboard_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.dashboard_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.dashboard_table.setAlternatingRowColors(True)
        self.dashboard_table.cellClicked.connect(self.on_dashboard_clicked)
        layout.addWidget(self.dashboard_table)

        dashboard_group.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Expanding)
        self.left_layout.addWidget(dashboard_group)
    
    def create_chart_frame(self):
        """创建图表框架"""
        self.chart_frame = QWidget()
        chart_layout = QVBoxLayout(self.chart_frame)
        chart_layout.setContentsMargins(8, 8, 8, 8)
        chart_layout.setSpacing(6)

        # 顶部工具栏（紧凑工具按钮）
        toolbar = QtWidgets.QToolBar()
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        chart_layout.addWidget(toolbar)

        self.toggle_sidebar_btn = QtWidgets.QToolButton()
        self.toggle_sidebar_btn.setText("侧栏")
        self.toggle_sidebar_btn.setCheckable(True)
        self.toggle_sidebar_btn.setChecked(True)
        self.toggle_sidebar_btn.toggled.connect(self.toggle_sidebar)
        toolbar.addWidget(self.toggle_sidebar_btn)

        toolbar.addSeparator()

        self.zoom_in_btn = QtWidgets.QToolButton()
        self.zoom_in_btn.setText("放大")
        self.zoom_in_btn.setCheckable(True)
        self.zoom_in_btn.clicked.connect(self.activate_zoom_mode)
        toolbar.addWidget(self.zoom_in_btn)

        self.pan_btn = QtWidgets.QToolButton()
        self.pan_btn.setText("平移")
        self.pan_btn.setCheckable(True)
        self.pan_btn.clicked.connect(self.activate_pan_mode)
        toolbar.addWidget(self.pan_btn)

        self.reset_btn = QtWidgets.QToolButton()
        self.reset_btn.setText("复位")
        self.reset_btn.clicked.connect(self.reset_chart)
        toolbar.addWidget(self.reset_btn)

        toolbar.addSeparator()

        spacer = QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)

        self.save_btn = QtWidgets.QToolButton()
        self.save_btn.setText("保存")
        self.save_btn.clicked.connect(self.save_chart)
        toolbar.addWidget(self.save_btn)

        self.indicators_btn = QtWidgets.QToolButton()
        self.indicators_btn.setText("全部指标")
        self.indicators_btn.clicked.connect(self.show_indicator_list)
        toolbar.addWidget(self.indicators_btn)

        self.dark_mode_btn = QtWidgets.QToolButton()
        self.dark_mode_btn.setText("暗色")
        self.dark_mode_btn.setCheckable(True)
        self.dark_mode_btn.setChecked(self.dark_mode)
        self.dark_mode_btn.toggled.connect(self.toggle_dark_mode)
        toolbar.addWidget(self.dark_mode_btn)

        # 图表区域（自适应填充，避免顶部空白）
        self.figure = Figure(dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        chart_layout.addWidget(self.canvas, 1)
        
        # 绑定事件
        self.canvas.mpl_connect('button_press_event', self.on_press)
        self.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.canvas.mpl_connect('button_release_event', self.on_release)
        self.canvas.mpl_connect('button_press_event', lambda event: self.on_double_click(event) if event.dblclick else None)
        self.canvas.mpl_connect('resize_event', self.on_canvas_resize)
        
        self.chart_frame.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.right_layout.addWidget(self.chart_frame)

    def _find_daily_file(self, index_code, index_name):
        """定位日线文件"""
        candidate = os.path.join(self.data_path, f"{index_code}-{index_name}_indicators.csv")
        if os.path.exists(candidate):
            return candidate
        for f in os.listdir(self.data_path):
            if f.startswith(index_code) and f.endswith('_indicators.csv'):
                return os.path.join(self.data_path, f)
        return None

    def _load_freq_metrics(self, index_code, index_name, freq_key):
        """加载指定频率的指标（返回最新一行）"""
        try:
            if self.data_type == "futures":
                # 期货数据 (PKL格式)
                if freq_key == "daily":
                    file_path = os.path.join(self.data_path, f"{index_code}.pkl")
                elif freq_key == "weekly":
                    file_path = os.path.join(self.weekly_path, f"{index_code}.pkl")
                elif freq_key == "monthly":
                    file_path = os.path.join(self.monthly_path, f"{index_code}.pkl")
                else:
                    return None

                if not file_path or not os.path.exists(file_path):
                    return None

                df = pd.read_pickle(file_path)
            else:
                # 指数数据 (CSV格式)
                if freq_key == "daily":
                    file_path = self._find_daily_file(index_code, index_name)
                elif freq_key == "weekly":
                    file_path = os.path.join(self.weekly_path, f"{index_code}_weekly.csv")
                elif freq_key == "monthly":
                    file_path = os.path.join(self.monthly_path, f"{index_code}_monthly.csv")
                else:
                    return None

                if not file_path or not os.path.exists(file_path):
                    return None

                df = pd.read_csv(file_path)
            # 兼容旧格式
            if 'date' not in df.columns:
                if 'index' in df.columns:
                    df.rename(columns={'index': 'date'}, inplace=True)
                if 'level_0' in df.columns:
                    df.drop(columns=['level_0'], inplace=True)

            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
                df = df.sort_values('date')
            if 'TREND_CONCLUSION_DATE' in df.columns:
                try:
                    df['TREND_CONCLUSION_DATE'] = pd.to_datetime(df['TREND_CONCLUSION_DATE'])
                except Exception:
                    pass

            if df.empty:
                return None

            last_row = df.iloc[-1]
            metrics = {
                "date": last_row['date'] if 'date' in last_row else None,
                "BASICTREND": last_row.get('BASICTREND', None),
                "ADX": last_row.get('ADX', None),
                "ADX_CHANGE": last_row.get('ADX_CHANGE', None),
                "STDBIAS": last_row.get('STDBIAS', None),
                "TREND_CONCLUSION": last_row.get('TREND_CONCLUSION', None),
                "TREND_CONCLUSION_DATE": last_row.get('TREND_CONCLUSION_DATE', None),
            }

            # 看板顶部信息使用
            self.latest_loaded_info = {
                "code": index_code,
                "name": index_name,
                "date": metrics.get("date")
            }
            return metrics
        except Exception:
            return None

    def _format_metric_value(self, value, is_int=False):
        """格式化指标数值"""
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return "--"
        if is_int:
            try:
                return str(int(value))
            except Exception:
                return "--"
        try:
            return f"{float(value):.2f}"
        except Exception:
            return str(value)

    def _set_table_item_centered(self, row, col, text):
        """在dashboard表格里居中写入文本"""
        item = QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.dashboard_table.setItem(row, col, item)

    def _get_trend_conclusion(self, metrics):
        """根据趋势状态、ADX及其变化给出趋势结论"""
        if not metrics:
            return "--"
        try:
            trend_state = metrics.get("BASICTREND", None)
            adx_val = metrics.get("ADX", None)
            adx_change = metrics.get("ADX_CHANGE", None)

            # 缺少趋势状态直接返回
            if trend_state is None or (isinstance(trend_state, float) and pd.isna(trend_state)):
                return "--"

            # 转换为数值，无法转换的视为None
            try:
                trend_state = float(trend_state)
            except Exception:
                return "--"
            try:
                adx_val = float(adx_val)
            except Exception:
                adx_val = None
            try:
                adx_change = float(adx_change)
            except Exception:
                adx_change = None

            # 逻辑判断
            if trend_state <= 0:
                return "无上行趋势"
            if adx_val is None:
                return "趋势状态=1"
            if adx_val <= 25:
                return "弱趋势"
            if adx_val >= 40:
                if adx_change == 1:
                    return "强趋势演绎中"
                if adx_change == 0:
                    return "强趋势震荡"
                return "强趋势"
            # 25 < ADX < 40
            if adx_change == 1:
                return "趋势演绎中"
            if adx_change == 0:
                return "趋势震荡"
            return "趋势"
        except Exception:
            return "--"

    def update_dashboard(self, index_code, index_name):
        """刷新日/周/月核心指标表"""
        freq_list = [
            ("日线", "daily"),
            ("周线", "weekly"),
            ("月线", "monthly")
        ]

        self.dashboard_table.setRowCount(len(freq_list))

        for row, (label, key) in enumerate(freq_list):
            metrics = self._load_freq_metrics(index_code, index_name, key)
            # 周期
            self._set_table_item_centered(row, 0, label)
            change_date_str = "--"
            if metrics and metrics.get("TREND_CONCLUSION_DATE") is not None:
                try:
                    change_val = metrics["TREND_CONCLUSION_DATE"]
                    if isinstance(change_val, pd.Timestamp):
                        change_date_str = change_val.strftime("%Y-%m-%d")
                    else:
                        change_date_str = str(change_val)[:10]
                except Exception:
                    change_date_str = "--"
            self._set_table_item_centered(row, 1, change_date_str)

            # 指标列（只显示趋势结论与STDBIAS）
            trend_conclusion = metrics.get("TREND_CONCLUSION") if metrics else None
            if trend_conclusion is None or (isinstance(trend_conclusion, float) and pd.isna(trend_conclusion)):
                trend_conclusion = self._get_trend_conclusion(metrics)
            trend_text = str(trend_conclusion)
            trend_item = QTableWidgetItem(trend_text)
            trend_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if any(k in trend_text for k in ["强趋势", "演绎中", "趋势演绎"]):
                trend_item.setForeground(QColor("#dc2626"))
            elif any(k in trend_text for k in ["弱", "无"]):
                trend_item.setForeground(QColor("#6b7280"))
            self.dashboard_table.setItem(row, 2, trend_item)

            stdbias_val = metrics.get("STDBIAS") if metrics else None
            stdbias_text = self._format_metric_value(stdbias_val)
            std_item = QTableWidgetItem(stdbias_text)
            std_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            try:
                val_f = float(stdbias_val)
            except Exception:
                val_f = None
            if val_f is not None:
                if val_f >= 2:
                    std_item.setForeground(QColor("#dc2626"))
                    std_item.setBackground(QColor("#fee2e2"))
                elif val_f <= -2:
                    std_item.setForeground(QColor("#16a34a"))
                    std_item.setBackground(QColor("#dcfce7"))
            self.dashboard_table.setItem(row, 3, std_item)

        # 更新顶部信息栏
        latest_date_str = "--"
        if getattr(self, "latest_loaded_info", None) and self.latest_loaded_info.get("date") is not None:
            try:
                d = self.latest_loaded_info["date"]
                if isinstance(d, pd.Timestamp):
                    latest_date_str = d.strftime("%Y-%m-%d")
                else:
                    latest_date_str = str(d)[:10]
            except Exception:
                latest_date_str = "--"
        info_text = f"{index_code} / {index_name}  最新日期: {latest_date_str}"
        self.info_label.setText(info_text)

    def on_dashboard_clicked(self, row, col):
        """点击看板周期后切换右侧频率"""
        row_to_freq = {0: "日线", 1: "周线", 2: "月线"}
        label = row_to_freq.get(row)
        if label:
            self._set_selected_freq(label)
            self.query_index()

    def save_chart(self):
        """保存当前图表为高分辨率图片"""
        if not hasattr(self, 'figure') or not self.figure.axes:
            QMessageBox.warning(self, "提示", "请先加载并绘制图表")
            return

        default_name = "chart.png"
        if hasattr(self, "current_code") and self.current_code:
            default_name = f"{self.current_code}.png"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存图片",
            default_name,
            "PNG 图片 (*.png);;JPEG 图片 (*.jpg *.jpeg);;所有文件 (*)"
        )

        if not file_path:
            return

        try:
            self.figure.savefig(file_path, dpi=300, bbox_inches='tight')
            QMessageBox.information(self, "成功", f"图片已保存到:\n{file_path}")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存图片失败: {e}")

    def on_indicator_changed(self):
        self.show_ma = self.ma_check.isChecked()
        self.show_volume = self.volume_check.isChecked()
        self.show_indicator = self.indicator_check.isChecked()
        
        # 解析均线设置
        try:
            ma_text = self.ma_input.text().strip()
            if ma_text:
                self.ma_periods = [int(x.strip()) for x in ma_text.split(',') if x.strip().isdigit()]
            else:
                self.ma_periods = []
        except:
            self.ma_periods = [30]
            
        self.query_index()

    def on_select_indicators(self):
        if not self.available_indicators:
            QMessageBox.warning(self, "提示", "请先加载数据")
            return
            
        dialog = MultiSelectDialog(self, self.available_indicators, self.selected_indicators)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.selected_indicators = dialog.get_selected_items()
            if self.selected_indicators:
                self.indicator_check.setChecked(True)
            self._update_selected_indicators_label()
                
            self.on_indicator_changed()

    def query_index(self):
        user_input = self.index_code_entry.text().strip()
        if not user_input:
            return

        # 查找对应的文件
        target_file = None
        index_name = ""
        index_code = user_input

        # 重新加载映射以防有新文件
        self.index_map = self._load_index_map()

        if user_input in self.index_map:
            # 如果输入的是代码
            index_name = self.index_map[user_input]
            index_code = user_input
        elif user_input in self.index_map.values():
            # 如果输入的是名称
            for code, name in self.index_map.items():
                if name == user_input:
                    index_code = code
                    index_name = name
                    break
        else:
            # 尝试模糊匹配
            for code, name in self.index_map.items():
                if user_input in str(name) or user_input in str(code):
                    index_code = code
                    index_name = name
                    break

        # 获取选择的频率
        freq = self._get_selected_freq()
        file_path = None
        type_label = "期货" if self.data_type == "futures" else "指数"

        # 根据数据类型和频率确定文件路径
        if self.data_type == "futures":
            # 期货数据 (PKL格式)
            if freq == "日线":
                file_path = os.path.join(self.data_path, f"{index_code}.pkl")
            elif freq == "周线":
                file_path = os.path.join(self.weekly_path, f"{index_code}.pkl")
            elif freq == "月线":
                file_path = os.path.join(self.monthly_path, f"{index_code}.pkl")

            if not file_path or not os.path.exists(file_path):
                QMessageBox.warning(self, "警告", f"未找到期货 {index_code} 的{freq}数据")
                return
        else:
            # 指数数据 (CSV格式，保持原有逻辑)
            if freq == "日线":
                target_file = f"{index_code}-{index_name}_indicators.csv"
                file_path = os.path.join(self.data_path, target_file)

                # 如果标准命名文件不存在，尝试搜索
                if not os.path.exists(file_path):
                    found = False
                    for f in os.listdir(self.data_path):
                        if f.startswith(index_code) and f.endswith('_indicators.csv'):
                            file_path = os.path.join(self.data_path, f)
                            found = True
                            break
                    if not found:
                        QMessageBox.warning(self, "警告", f"未找到指数 {index_code} 的日线数据")
                        return
            elif freq == "周线":
                file_path = os.path.join(self.weekly_path, f"{index_code}_weekly.csv")
                if not os.path.exists(file_path):
                    QMessageBox.warning(self, "警告", f"未找到指数 {index_code} 的周线数据")
                    return
            elif freq == "月线":
                file_path = os.path.join(self.monthly_path, f"{index_code}_monthly.csv")
                if not os.path.exists(file_path):
                    QMessageBox.warning(self, "警告", f"未找到指数 {index_code} 的月线数据")
                    return

        self.index_name_hint.setText(f"{index_code} {index_name}")

        # 加载数据
        try:
            # 根据数据类型选择读取方式
            if self.data_type == "futures":
                data = pd.read_pickle(file_path)
            else:
                data = pd.read_csv(file_path)

            # 兼容旧格式：部分月线文件没有date列，而是index/level_0
            if 'date' not in data.columns:
                if 'index' in data.columns:
                    data.rename(columns={'index': 'date'}, inplace=True)
                if 'level_0' in data.columns:
                    data.drop(columns=['level_0'], inplace=True)

            if 'date' not in data.columns:
                raise ValueError("数据文件缺少date列，请重新生成或修复数据")

            data['date'] = pd.to_datetime(data['date'])
            data.set_index('date', inplace=True)
            data = data.sort_index()

            # 确保期货数据有必要的列名（统一使用小写）
            if self.data_type == "futures":
                if 'open' not in data.columns and '开盘' in data.columns:
                    data['open'] = data['开盘']
                if 'high' not in data.columns and '最高' in data.columns:
                    data['high'] = data['最高']
                if 'low' not in data.columns and '最低' in data.columns:
                    data['low'] = data['最低']
                if 'close' not in data.columns and '收盘' in data.columns:
                    data['close'] = data['收盘']
                if 'volume' not in data.columns and '成交量' in data.columns:
                    data['volume'] = data['成交量']
                if 'amount' not in data.columns and '成交额' in data.columns:
                    data['amount'] = data['成交额']

            # 保存未过滤的全量数据，用于"全部"快捷周期
            self.full_data = data.copy()

            # 过滤日期
            start = self.start_date.date().toString("yyyy-MM-dd")
            end = self.end_date.date().toString("yyyy-MM-dd")
            data = data.loc[start:end]

            if len(data) == 0:
                QMessageBox.warning(self, "警告", "所选日期范围内无数据")
                return

            # 更新可用指标列表
            # 排除基础列
            exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'amount', 'date', 'PCT_CHANGE',
                           '开盘', '最高', '最低', '收盘', '成交量', '成交额', 'ts_code', 'trade_date',
                           'pre_close', 'pre_settle', 'settle', 'change1', 'change2', 'vol', 'oi', 'oi_chg']
            # 排除均线列
            exclude_cols.extend([c for c in data.columns if c.startswith('MA') or c.startswith('SMA')])

            self.available_indicators = [c for c in data.columns if c not in exclude_cols]
            self.available_indicators.sort()

            # 验证已选指标是否仍然有效
            self.selected_indicators = [i for i in self.selected_indicators if i in self.available_indicators]
            self._update_selected_indicators_label()

            # 构建标题
            self.plot_data(data, f"{index_code} {index_name} ({freq}) [{type_label}]")
            self.current_data = data  # 保存当前数据用于查看详情
            self.current_code = index_code
            self.update_dashboard(index_code, index_name)

        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载数据失败: {str(e)}")

    def _calculate_height_ratios(self, num_subplots):
        if num_subplots <= 1:
            return [1]
        # 主图占3份，其他各占1份
        return [3] + [1] * (num_subplots - 1)

    def plot_data(self, data, title):
        self.last_plot_title = title
        self.figure.clear()
        theme = self._mpl_theme()
        try:
            self.figure.set_facecolor(theme["fig_face"])
        except Exception:
            pass
        
        # 确定子图数量
        subplots = 1
        if self.show_volume: subplots += 1
        
        indicators_to_plot = []
        if self.show_indicator and self.selected_indicators:
            indicators_to_plot = self.selected_indicators
            subplots += len(indicators_to_plot)
        
        gs = self.figure.add_gridspec(subplots, 1, height_ratios=self._calculate_height_ratios(subplots))
        ax_main = self.figure.add_subplot(gs[0])
        self._style_axes(ax_main)
        
        # 绘制K线
        ohlc_data = data[['open', 'high', 'low', 'close', 'volume']].copy()
        if HAS_MPLFINANCE:
            style = self.custom_style
            try:
                if self.dark_mode and hasattr(self, "custom_style_dark"):
                    style = self.custom_style_dark
            except Exception:
                pass
            mpf.plot(ohlc_data, type='candle', style=style, ax=ax_main, warn_too_much_data=10000)
        else:
            # 简易K线绘制
            x = range(len(data))
            for i in x:
                color = 'red' if data['close'].iloc[i] >= data['open'].iloc[i] else 'green'
                ax_main.plot([i, i], [data['low'].iloc[i], data['high'].iloc[i]], color=color)
                ax_main.plot([i, i], [data['open'].iloc[i], data['close'].iloc[i]], color=color, linewidth=3)
        
        # 绘制均线
        if self.show_ma and self.ma_periods:
            for ma in self.ma_periods:
                col = f'MA{ma}'
                # 如果数据中没有该均线，实时计算
                ma_data = None
                if col in data.columns:
                    ma_data = data[col]
                else:
                    ma_data = data['close'].rolling(window=ma).mean()
                
                if ma_data is not None:
                    ax_main.plot(range(len(data)), ma_data, label=f'MA{ma}')
            leg = ax_main.legend(loc='upper left', fontsize=9, framealpha=0.4)
            self._style_legend(leg)
            
        ax_main.set_title(title, pad=6)
        self._style_axes(ax_main)
        
        # 设置X轴标签
        tick_step = max(1, len(data) // 10)
        ticks = range(0, len(data), tick_step)
        labels = [data.index[i].strftime('%Y-%m-%d') for i in ticks]
        ax_main.set_xticks(ticks)
        if subplots == 1:
            ax_main.set_xticklabels(labels, rotation=45)
        else:
            ax_main.set_xticklabels([])
            
        current_ax_idx = 1
        
        # 绘制成交量
        if self.show_volume:
            ax_vol = self.figure.add_subplot(gs[current_ax_idx], sharex=ax_main)
            self._style_axes(ax_vol)
            colors = ['red' if c >= o else 'green' for c, o in zip(data['close'], data['open'])]
            ax_vol.bar(range(len(data)), data['volume'], color=colors)
            ax_vol.set_ylabel('成交量', fontsize=9)
            self._style_axes(ax_vol)
            if current_ax_idx < subplots - 1:
                ax_vol.set_xticklabels([])
            else:
                ax_vol.set_xticks(ticks)
                ax_vol.set_xticklabels(labels, rotation=45)
            current_ax_idx += 1
            
        # 绘制选定的副图指标
        for i, ind_name in enumerate(indicators_to_plot):
            if ind_name in data.columns:
                ax_ind = self.figure.add_subplot(gs[current_ax_idx], sharex=ax_main)
                self._style_axes(ax_ind)
                
                # 绘制主指标
                if ind_name == "AO":
                    ao_vals = data[ind_name].to_numpy()
                    diffs = np.diff(ao_vals, prepend=ao_vals[0])
                    colors = ["red" if d >= 0 else "green" for d in diffs]
                    ax_ind.bar(range(len(data)), ao_vals, color=colors, label=ind_name, width=0.8)
                    ax_ind.axhline(0, color=theme["spine"], linewidth=0.9, alpha=0.7)
                else:
                    line_color = {
                        "ADX": "#f59e0b",  # 橙色
                        "STDBIAS": "#0ea5e9",
                    }.get(ind_name, "#2563eb")
                    line_width = 1.8 if ind_name == "ADX" else 1.2
                    ax_ind.plot(range(len(data)), data[ind_name], label=ind_name, color=line_color, linewidth=line_width)
                
                # 尝试绘制相关指标（例如ADX的DMP/DMN）
                if ind_name == 'ADX':
                    if 'DMP' in data.columns: ax_ind.plot(range(len(data)), data['DMP'], label='DMP', color='#ef4444', alpha=0.75, linewidth=1.5)
                    if 'DMN' in data.columns: ax_ind.plot(range(len(data)), data['DMN'], label='DMN', color='#22c55e', alpha=0.75, linewidth=1.5)
                elif ind_name == 'STDBIAS':
                    # STDBIAS 参考线（±2）
                    ax_ind.axhline(2, color=theme["spine"], linestyle='--', linewidth=1, label='+2', alpha=0.9)
                    ax_ind.axhline(-2, color=theme["spine"], linestyle='--', linewidth=1, label='-2', alpha=0.9)
                    ymin, ymax = ax_ind.get_ylim()
                    ax_ind.set_ylim(min(ymin, -2.2), max(ymax, 2.2))
                
                ax_ind.set_ylabel(ind_name)
                leg = ax_ind.legend(loc='upper left', fontsize=8, framealpha=0.35, ncol=3 if ind_name == "ADX" else 1)
                self._style_legend(leg)
                self._style_axes(ax_ind)
                
                # 只有最后一个子图显示X轴标签
                if current_ax_idx < subplots - 1:
                    ax_ind.set_xticklabels([])
                else:
                    ax_ind.set_xticks(ticks)
                    ax_ind.set_xticklabels(labels, rotation=45)
                
                current_ax_idx += 1
            
        # 自适应调整布局，减少空白
        self.canvas.draw()
        self.adjust_figure_layout()

    def activate_zoom_mode(self):
        self.zoom_active = True
        self.pan_active = False
        self.zoom_in_btn.setChecked(True)
        self.pan_btn.setChecked(False)
        self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.CrossCursor))

    def activate_pan_mode(self):
        self.pan_active = True
        self.zoom_active = False
        self.pan_btn.setChecked(True)
        self.zoom_in_btn.setChecked(False)
        self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.OpenHandCursor))

    def reset_chart(self):
        self.zoom_active = False
        self.pan_active = False
        self.zoom_in_btn.setChecked(False)
        self.pan_btn.setChecked(False)
        self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))
        # 重新绘制以复位
        self.query_index()

    def on_canvas_resize(self, event):
        """画布尺寸改变时自适应调整布局"""
        self.adjust_figure_layout()

    def adjust_figure_layout(self):
        """根据当前画布尺寸动态调整图表布局，减少空白"""
        if not hasattr(self, 'figure') or not self.figure.axes:
            return

        try:
            # 获取画布尺寸
            width = self.canvas.width()
            height = self.canvas.height()

            # 根据画布尺寸动态计算边距
            # 较大窗口使用较小的比例边距，较小窗口使用较大比例
            if width > 1200:
                left_margin = 0.05
                right_margin = 0.99
            elif width > 800:
                left_margin = 0.06
                right_margin = 0.98
            else:
                left_margin = 0.08
                right_margin = 0.96

            if height > 800:
                top_margin = 0.95
                bottom_margin = 0.06
                hspace = 0.12
            elif height > 600:
                top_margin = 0.93
                bottom_margin = 0.08
                hspace = 0.15
            else:
                top_margin = 0.90
                bottom_margin = 0.10
                hspace = 0.18

            self.figure.subplots_adjust(
                left=left_margin,
                right=right_margin,
                top=top_margin,
                bottom=bottom_margin,
                hspace=hspace
            )
            self.canvas.draw_idle()
        except Exception:
            pass

    def on_press(self, event):
        if not event.inaxes: return
        if self.zoom_active:
            self.zoom_start = (event.xdata, event.ydata)
        elif self.pan_active:
            self.pan_start = (event.xdata, event.ydata)

    def on_motion(self, event):
        if not event.inaxes: return
        if self.zoom_active and self.zoom_start:
            if self.zoom_rect: self.zoom_rect.remove()
            x0, y0 = self.zoom_start
            x1, y1 = event.xdata, event.ydata
            self.zoom_rect = event.inaxes.add_patch(plt.Rectangle(
                (min(x0, x1), min(y0, y1)), abs(x1-x0), abs(y1-y0),
                fill=False, edgecolor='gray', linestyle='--'
            ))
            self.canvas.draw_idle()
        elif self.pan_active and self.pan_start:
            x0, y0 = self.pan_start
            dx = x0 - event.xdata
            dy = y0 - event.ydata
            for ax in self.figure.get_axes():
                xlim = ax.get_xlim()
                ylim = ax.get_ylim()
                ax.set_xlim(xlim[0] + dx, xlim[1] + dx)
                if ax == event.inaxes:
                    ax.set_ylim(ylim[0] + dy, ylim[1] + dy)
            self.pan_start = (event.xdata, event.ydata)
            self.canvas.draw_idle()

    def on_release(self, event):
        if self.zoom_active and self.zoom_start and event.inaxes:
            x0, y0 = self.zoom_start
            x1, y1 = event.xdata, event.ydata
            if self.zoom_rect:
                self.zoom_rect.remove()
                self.zoom_rect = None

            # 应用缩放
            for ax in self.figure.get_axes():
                ax.set_xlim(min(x0, x1), max(x0, x1))
                if ax == event.inaxes:
                    ax.set_ylim(min(y0, y1), max(y0, y1))
            self.canvas.draw_idle()
            self.adjust_figure_layout()
            self.zoom_start = None
        elif self.pan_active:
            self.pan_start = None

    def on_double_click(self, event):
        if event.inaxes:
            event.inaxes.autoscale()
            self.canvas.draw_idle()
            self.adjust_figure_layout()

    def show_indicator_list(self):
        """显示所有指标列表"""
        if hasattr(self, 'current_data') and hasattr(self, 'current_code'):
            dialog = IndicatorListDialog(self, self.current_code, self.current_data)
            dialog.exec()
        else:
            QMessageBox.warning(self, "提示", "请先查询并加载指数数据")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = IndexViewer()
    window.show()
    sys.exit(app.exec())
