import os
import sys
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import traceback
import copy
import multiprocessing
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QLabel, 
    QLineEdit, QComboBox, QPushButton, QTextEdit, QGroupBox, QWidget, 
    QTableWidget, QTableWidgetItem, QMessageBox, QSplitter, QCheckBox,
    QListWidget, QListWidgetItem, QProgressDialog, QFileDialog, QGridLayout, QDialog, QHeaderView,
    QSizePolicy, QScrollArea, QFrame, QTabWidget, QToolButton
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject, QMutex, QSize, QSettings
from PyQt6.QtGui import QColor
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import logging.handlers
from matplotlib.ticker import FuncFormatter, MultipleLocator
# Add parent directory to sys.path to allow importing modules from parent dir
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from ui_scaling import apply_screen_scaling

# 导入单指数回测UI类
from backtest_ui import BacktestUI
from index_path_utils import resolve_data_dir

# 导入周线数据管理器
from weekly_data_manager import get_weekly_data_manager

# 导入动量轮动策略
from momentum_rotation_strategy import MomentumRotationStrategy

"""
多指数回测系统 - 增强版

新增功能：
1. 交易明细表格：显示每个指数的具体交易记录，包括买入日期、卖出日期、持仓天数、收益率、最大浮盈、交易回撤、最大亏损幅度等信息
2. 交易明细与收益曲线联动：点击交易明细表格中的任一交易记录，会在收益曲线图上高亮显示对应的交易区间，并标记买入点和卖出点
3. 交易明细导出：可将交易明细表格导出为CSV文件进行进一步分析
4. 三栏布局：左侧参数设置、中间汇总结果和交易明细、右侧收益曲线图表，各区域比例可调整

使用方法：
1. 运行回测后，汇总结果表格显示各指数的总体表现
2. 交易明细表格显示每个指数的具体交易记录，支持按各列排序
3. 点击交易明细表格中的任一行，收益曲线图会高亮显示对应交易区间
4. 点击"导出交易明细"按钮可保存详细交易数据为CSV文件
"""

# 自定义表格项，确保正确排序数值（包括正负数）
class NumericTableItem(QTableWidgetItem):
    """自定义表格项，正确处理数值排序"""
    def __init__(self, value, text=None):
        super().__init__()
        self.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if text is not None:
            # 如果提供了文本表示，直接使用它
            self.setText(text)
        else:
            # 否则根据值类型生成文本表示
            if isinstance(value, (int, float, np.number)):
                # 检查是否为整数
                if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
                    self.setText(str(int(value)))
                else:
                    # 非整数值保留两位小数
                    self.setText(f"{value:.2f}")
            else:
                self.setText(str(value))
        
        # 存储原始值用于排序
        if isinstance(value, (int, float, np.number)):
            self.setData(Qt.ItemDataRole.EditRole, float(value))
        else:
            self.setData(Qt.ItemDataRole.EditRole, value)
    
    def __lt__(self, other):
        """重写小于操作符，确保按照实际值比较"""
        if isinstance(other, QTableWidgetItem):
            my_value = self.data(Qt.ItemDataRole.EditRole)
            other_value = other.data(Qt.ItemDataRole.EditRole)
            
            # 如果两者都是数值类型，按照数值大小比较
            if isinstance(my_value, (int, float)) and isinstance(other_value, (int, float)):
                return float(my_value) < float(other_value)
            
            # 如果是字符串但可能包含数字，尝试转换为数值比较
            if isinstance(my_value, str) and isinstance(other_value, str):
                # 尝试提取数字部分
                try:
                    # 清理字符串，只保留数字、小数点和负号
                    my_numeric_str = ''.join(c for c in my_value if c.isdigit() or c in '.-')
                    other_numeric_str = ''.join(c for c in other_value if c.isdigit() or c in '.-')
                    
                    if my_numeric_str and other_numeric_str:
                        return float(my_numeric_str) < float(other_numeric_str)
                except (ValueError, TypeError):
                    # 如果无法转换，则使用字符串比较
                    pass
            
            # 对于其他类型，使用字符串比较
            if my_value is None:
                my_value = ""
            if other_value is None:
                other_value = ""
                
            return str(my_value) < str(other_value)
        return super().__lt__(other)

# 导入查询UI
try:
    from indices_query.indices_indicator_query import IndexIndicatorsQueryUI
except ImportError:
    # 尝试从indices_query目录导入
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(current_dir, "indices_query"))
    try:
        from indices_query.indices_indicator_query import IndexIndicatorsQueryUI
    except ImportError:
        # 最后尝试直接导入
        try:
            from indices_indicator_query import IndexIndicatorsQueryUI
        except ImportError:
            print("无法导入IndexIndicatorsQueryUI类，请确保indices_indicator_query.py文件存在")

# 配置日志
logger = logging.getLogger("multi_backtest")
# 避免重复添加处理器，导致日志重复
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)

    file_handler = logging.handlers.RotatingFileHandler(
        "backtest_log.txt", maxBytes=10485760, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
logger.propagate = False

class MultiIndexBacktestUI(QMainWindow):
    def __init__(self, data_dir="csi_data"):
        # 设置异常钩子
        sys.excepthook = self._handle_exception
        
        super().__init__()
        self.settings = QSettings("MultiIndexSuite", "MultiIndexBacktestUI")
        
        # 初始化成员变量
        self.data_dir = resolve_data_dir(data_dir)
        self.single_backtest_ui = BacktestUI(self.data_dir)  # 创建单指数回测UI实例用于重用功能
        
        # 初始化周线数据管理器
        self.weekly_data_manager = get_weekly_data_manager(os.path.dirname(self.data_dir))

        # 初始化动量轮动策略
        self.momentum_rotation_strategy = None
        
        # 获取可用指数列表 - 直接使用single_backtest_ui的方法，该方法已修改为从ETF代码.xlsx读取
        self.available_indices = self.single_backtest_ui._get_available_indices()
        logger.info(f"从ETF代码.xlsx加载了 {len(self.available_indices)} 个指数")
        
        # 添加数据缓存和优化相关变量
        self.data_cache = {}  # 缓存已加载的指数数据
        self.indicators_cache = {}  # 缓存已计算的指标
        self.last_date_range = None  # 缓存上次使用的日期范围
        self.cache_lock = Lock()  # 线程安全锁

        # 指数数据文件映射（加速文件定位 & 预筛选无数据指数）
        self._data_file_maps_ready = False
        self._daily_data_files = {}       # {code: csv_path}
        self._processed_data_files = {}   # {code: indicators_csv_path}
        self._available_daily_codes = set()
        
        # 动态设置线程数量，基于CPU核心数
        self.max_workers = self._get_optimal_thread_count()
        self.parallel_enabled = True  # 可通过UI控制是否启用并行处理
        
        # 储存选中的指数
        self.selected_indices = []
        
        # 存储多指数回测结果
        self.multi_results = {}
        self.aggregated_results = None
        
        # 存储组合净值相关数据
        self.portfolio_curve = None
        self.portfolio_metrics = None
        self.current_timeframe = "daily"  # 记录最近一次回测的交易周期

        # 存储轮动统计相关数据
        self.selected_default_indices = []  # 选中的默认指数
        self.selected_temp_indices = []     # 选中的临时指数
        self.rotation_statistics = []       # 轮动统计结果

        # 内存优化：分批处理相关参数
        self.batch_size = 20  # 每批处理的指数数量
        self.temp_results_dir = None  # 临时结果目录
        self.batch_files = []  # 存储批次文件路径
        self.results_summary = {}  # 存储统计摘要（不含完整曲线）

        # 初始化UI
        self.initUI()
        apply_screen_scaling(self, width_ratio=0.9, height_ratio=0.9, min_width=1200, min_height=800)
        logger.info("多指数回测界面初始化完成")
    
    def _handle_exception(self, exc_type, exc_value, exc_traceback):
        """处理未捕获的异常"""
        logger.error("未捕获的异常", exc_info=(exc_type, exc_value, exc_traceback))
        QMessageBox.critical(
            self, 
            "错误", 
            f"发生错误: {exc_type.__name__}: {exc_value}\n\n请检查日志获取详细信息。"
        )
        # 调用默认的异常处理程序
        sys.__excepthook__(exc_type, exc_value, exc_traceback)

    def _create_action_button(self, text: str, slot, *, role: str = "default") -> QPushButton:
        """Create consistently styled action buttons."""
        btn = QPushButton(text)
        btn.clicked.connect(slot)
        btn.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        btn.setFixedHeight(32)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)

        # 基础样式已在全局样式表中定义，这里只定义颜色变体
        palette = {
            "primary": """
                QPushButton { background-color: #2563eb; color: white; }
                QPushButton:hover { background-color: #1d4ed8; }
                QPushButton:pressed { background-color: #1e40af; }
            """,
            "accent": """
                QPushButton { background-color: #10b981; color: white; }
                QPushButton:hover { background-color: #059669; }
                QPushButton:pressed { background-color: #047857; }
            """,
            "info": """
                QPushButton { background-color: #0ea5e9; color: white; }
                QPushButton:hover { background-color: #0284c7; }
                QPushButton:pressed { background-color: #0369a1; }
            """,
            "default": """
                QPushButton { background-color: #ffffff; color: #334155; border: 1px solid #cbd5e1; }
                QPushButton:hover { background-color: #f8fafc; border-color: #94a3b8; }
                QPushButton:pressed { background-color: #f1f5f9; }
            """
        }

        btn.setStyleSheet(palette.get(role, palette["default"]))
        return btn

    def _build_section_title(self, text: str) -> QLabel:
        """Lightweight section header used to separate form blocks."""
        label = QLabel(text)
        label.setObjectName("sectionTitle")
        return label

    def _build_collapsible(self, title: str, content: QWidget, *, expanded: bool = True, dense: bool = False) -> QWidget:
        """Wrap a widget inside a simple collapsible container."""
        container = QFrame()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        toggle = QToolButton()
        toggle.setText(title)
        toggle.setCheckable(True)
        toggle.setChecked(expanded)
        toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        toggle.setMinimumHeight(24 if dense else 28)
        toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        padding = "4px 2px" if dense else "6px 4px"
        toggle.setStyleSheet(f"font-weight:700; color:#0f172a; padding:{padding};")

        def _on_toggled(checked: bool):
            content.setVisible(checked)
            toggle.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)

        toggle.toggled.connect(_on_toggled)
        layout.addWidget(toggle)
        layout.addWidget(content)
        content.setVisible(expanded)
        return container

    def _build_metric_cards(self) -> QWidget:
        """Create the summary metric cards shown above the result tables."""
        container = QWidget()
        layout = QGridLayout(container)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(0)

        card_specs = [
            ("best_return", "最佳收益", "表现最好的指数"),
            ("avg_return", "平均收益", "所有指数的平均总收益"),
            ("avg_winrate", "平均胜率", "整体胜率"),
            ("total_trades", "总交易数", "所有指数交易次数"),
            ("avg_drawdown", "平均回撤", "平均最大回撤"),
            ("indices", "回测指数", "当前已回测的指数数量"),
        ]

        self.metric_cards: dict[str, QLabel] = {}
        for idx, (key, title, subtitle) in enumerate(card_specs):
            card = QFrame()
            card.setObjectName("card") # 使用全局样式表中的 #card 样式
            card.setMinimumWidth(140)
            card.setMinimumHeight(90)
            
            # 添加阴影效果
            # card.setGraphicsEffect(self._create_shadow_effect()) 
            
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(14, 12, 14, 12)
            card_layout.setSpacing(4)

            title_label = QLabel(title)
            title_label.setStyleSheet("font-size:11px; font-weight:700; color:#64748b; text-transform: uppercase;")

            value_label = QLabel("--")
            value_label.setStyleSheet("font-size:20px; font-weight:700; color:#1e293b;")

            subtitle_label = QLabel(subtitle)
            subtitle_label.setStyleSheet("font-size:10px; color:#94a3b8;")

            card_layout.addWidget(title_label)
            card_layout.addWidget(value_label)
            card_layout.addWidget(subtitle_label)
            card_layout.addStretch()

            row = 0
            col = idx
            layout.addWidget(card, row, col)
            self.metric_cards[key] = value_label

        for col in range(len(card_specs)):
            layout.setColumnStretch(col, 1)

        return container

    def _refresh_metric_cards(self, results: list[dict]) -> None:
        """Update metric cards according to aggregated results."""
        if not hasattr(self, "metric_cards"):
            return

        if not results:
            for label in self.metric_cards.values():
                label.setText("--")
                label.setStyleSheet("font-size:20px; font-weight:700; color:#1e293b;")
            return

        count = len(results)
        total_return = [res.get("total_return", 0) or 0 for res in results]
        drawdowns = [abs(res.get("max_drawdown", 0) or 0) for res in results]
        winrates = [res.get("win_rate", 0) or 0 for res in results]
        trades = [res.get("total_trades", 0) or 0 for res in results]

        best = max(results, key=lambda r: r.get("total_return", float("-inf")))
        best_return = best.get("total_return", 0) or 0
        
        avg_ret_val = sum(total_return)/count
        avg_dd_val = sum(drawdowns)/count
        avg_win_val = sum(winrates)/count

        # 辅助函数：根据数值设置颜色 (A股风格：红涨绿跌)
        def set_colored_text(label, value, is_percent=True, reverse=False):
            color = "#1e293b" # 默认深灰
            if value > 0:
                color = "#dc2626" if not reverse else "#16a34a" # 红
            elif value < 0:
                color = "#16a34a" if not reverse else "#dc2626" # 绿
            
            text = f"{value:.2f}%" if is_percent else str(int(value))
            if is_percent and value > 0:
                text = f"+{text}"
                
            label.setText(text)
            label.setStyleSheet(f"font-size:20px; font-weight:700; color:{color};")

        self.metric_cards["indices"].setText(str(count))
        set_colored_text(self.metric_cards["avg_return"], avg_ret_val)
        set_colored_text(self.metric_cards["best_return"], best_return)
        
        # 回撤通常显示为正数，但意义是负面的，所以可以用绿色表示"安全"或者红色表示"危险"
        # 这里我们统一用黑色或特定颜色，或者保持红涨绿跌逻辑（回撤越小越好）
        # 简单起见，回撤用普通颜色或警示色
        self.metric_cards["avg_drawdown"].setText(f"{avg_dd_val:.2f}%")
        self.metric_cards["avg_drawdown"].setStyleSheet("font-size:20px; font-weight:700; color:#1e293b;")
        
        self.metric_cards["avg_winrate"].setText(f"{avg_win_val:.2f}%")
        self.metric_cards["avg_winrate"].setStyleSheet("font-size:20px; font-weight:700; color:#d97706;") # 橙色表示中性/关注
        
        self.metric_cards["total_trades"].setText(str(int(sum(trades))))
    
    def initUI(self):
        """初始化多指数回测UI"""
        self.setWindowTitle('多指数回测系统')
        screen = QApplication.primaryScreen()
        if screen:
            geo = screen.availableGeometry()
            self.resize(int(geo.width() * 0.9), int(geo.height() * 0.9))
        else:
            self.resize(1440, 900)
        saved_geometry = self.settings.value("main_window_geometry")
        if saved_geometry:
            self.restoreGeometry(saved_geometry)
        
        # 现代扁平化 UI 样式表
        self.setStyleSheet(
            """
            /* 全局背景 */
            QMainWindow, QWidget {
                background-color: #ffffff;
                font-family: "PingFang SC", "Segoe UI", "Microsoft YaHei", sans-serif;
                color: #333333;
                font-size: 13px;
            }
            
            /* 卡片样式 (替代 GroupBox) */
            QGroupBox, QFrame#card {
                background-color: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                margin-top: 0px;
            }
            
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 16px;
                top: 8px;
                padding: 0 4px;
                font-weight: 700;
                font-size: 14px;
                color: #1e293b;
            }
            
            /* 输入框样式 */
            QLineEdit, QComboBox, QDateEdit {
                background-color: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 4px 8px;
                min-height: 24px;
                selection-background-color: #3b82f6;
            }
            QLineEdit:focus, QComboBox:focus {
                border: 1px solid #3b82f6;
            }
            
            /* 按钮通用样式 */
            QPushButton {
                border-radius: 6px;
                font-weight: 600;
                padding: 6px 16px;
                border: none;
                min-height: 24px;
            }
            
            /* 表格样式 */
            QTableWidget {
                background-color: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                gridline-color: #e2e8f0;
                selection-background-color: #e0f2fe;
                selection-color: #0f172a;
            }
            QTableWidget::item {
                padding: 8px; /* 增加行高 */
            }
            QHeaderView::section {
                background-color: #f8fafc;
                padding: 10px 8px;
                border: none;
                border-bottom: 2px solid #e2e8f0;
                font-weight: 600;
                color: #475569;
            }
            
            /* 分割器样式 */
            QSplitter::handle {
                background-color: #cbd5e1;
            }
            
            /* 滚动条样式 */
            QScrollBar:vertical {
                border: none;
                background: #f1f5f9;
                width: 8px;
                margin: 0px;
            }
            QScrollBar::handle:vertical {
                background: #cbd5e1;
                min-height: 20px;
                border-radius: 4px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }

            /* 轻量卡片与标题 */
            QFrame#cardSlim {
                background-color: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
            }
            QLabel#cardTitle {
                font-size: 13px;
                font-weight: 800;
                color: #0f172a;
                letter-spacing: 0.2px;
            }
            QLabel#mutedLabel {
                color: #64748b;
                font-size: 12px;
            }

            /* 分组标题 */
            QLabel#sectionTitle {
                font-size: 14px;
                font-weight: 700;
                color: #1e293b;
                padding: 6px 2px 2px;
                letter-spacing: 0.2px;
            }
            
            /* Tab样式 */
            QTabWidget::pane {
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                background: #ffffff;
                top: -1px; 
            }
            QTabBar::tab {
                background: #f1f5f9;
                border: 1px solid #e2e8f0;
                padding: 8px 16px;
                margin-right: 4px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                color: #64748b;
            }
            QTabBar::tab:selected {
                background: #ffffff;
                border-bottom-color: #ffffff;
                color: #3b82f6;
                font-weight: 600;
            }

            /* 图表操作按钮 */
            QToolButton#primaryToolButton {
                background-color: #2563eb;
                color: #ffffff;
                border-radius: 6px;
                padding: 6px 12px;
                font-weight: 600;
            }
            QToolButton#primaryToolButton:hover {
                background-color: #1d4ed8;
            }
            QToolButton#primaryToolButton:pressed {
                background-color: #1e40af;
            }
            QToolButton#ghostToolButton {
                background-color: rgba(37, 99, 235, 0.08);
                color: #1e3a8a;
                border-radius: 6px;
                padding: 6px 10px;
                font-weight: 600;
            }
            QToolButton#ghostToolButton:hover {
                background-color: rgba(37, 99, 235, 0.14);
            }
            QToolButton#ghostToolButton:pressed {
                background-color: rgba(37, 99, 235, 0.20);
            }
            """
        )
        # 创建左侧面板（设置和控制）
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)
        left_panel.setLayout(left_layout)
        
        # 创建左侧垂直分割器，用于控制各区域高度
        self.left_splitter = QSplitter(Qt.Orientation.Vertical)
        self.left_splitter.setHandleWidth(4)
        self.left_splitter.setChildrenCollapsible(False)

        # 组装左侧顶部区域（指数选择 + 交易条件）
        left_top_widget = QWidget()
        left_top_layout = QVBoxLayout()
        left_top_layout.setContentsMargins(0, 0, 0, 0)
        left_top_layout.setSpacing(6)
        left_top_widget.setLayout(left_top_layout)
        
        left_top_layout.addWidget(self._build_section_title("指数选择与筛选"))
        index_card = QFrame()
        index_card.setObjectName("cardSlim")
        index_layout = QVBoxLayout(index_card)
        index_layout.setContentsMargins(10, 10, 10, 10)
        index_layout.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(8)
        index_title = QLabel("指数池管理")
        index_title.setObjectName("cardTitle")
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索指数代码或名称")
        self.search_edit.textChanged.connect(self._filter_indices)
        header.addWidget(index_title)
        header.addWidget(self.search_edit, 1)
        index_layout.addLayout(header)

        lists_layout = QHBoxLayout()
        lists_layout.setSpacing(8)

        # === 左侧默认指数表格 ===
        default_panel = QFrame()
        default_panel.setObjectName("cardSlim")
        default_layout = QVBoxLayout(default_panel)
        default_layout.setContentsMargins(8, 6, 8, 8)
        default_layout.setSpacing(6)

        default_label = QLabel("默认指数 (建议保持全选)")
        default_label.setObjectName("mutedLabel")
        default_layout.addWidget(default_label)

        self.default_indices_table = QTableWidget()
        self.default_indices_table.setColumnCount(2)
        self.default_indices_table.setHorizontalHeaderLabels(["选择", "指数名称"])

        # 默认指数列表：4个宽基 + 4个行业指数
        self.default_indices_codes = ["399673", "000300", "000905", "000852", "980017", "000941", "930986", "930713"]

        # 筛选出默认指数
        available_indices_map = dict(self.available_indices)
        self.default_indices_data = [
            (code, available_indices_map[code])
            for code in self.default_indices_codes
            if code in available_indices_map
        ]

        self.default_indices_table.setRowCount(len(self.default_indices_data))

        for i, (code, name) in enumerate(self.default_indices_data):
            checkbox = QCheckBox()
            checkbox.setChecked(True)  # 默认全选
            item_text = f"{code} - {name}"

            self.default_indices_table.setCellWidget(i, 0, checkbox)
            self.default_indices_table.setItem(i, 1, QTableWidgetItem(item_text))

        header_default = self.default_indices_table.horizontalHeader()
        header_default.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header_default.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.default_indices_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.default_indices_table.verticalHeader().setVisible(False)
        default_layout.addWidget(self.default_indices_table)

        # === 右侧临时指数表格 ===
        temp_panel = QFrame()
        temp_panel.setObjectName("cardSlim")
        temp_layout = QVBoxLayout(temp_panel)
        temp_layout.setContentsMargins(8, 6, 8, 8)
        temp_layout.setSpacing(6)

        temp_label = QLabel("其他指数 (按需选择)")
        temp_label.setObjectName("mutedLabel")
        temp_layout.addWidget(temp_label)

        self.temp_indices_table = QTableWidget()
        self.temp_indices_table.setColumnCount(2)
        self.temp_indices_table.setHorizontalHeaderLabels(["选择", "指数名称"])

        self.temp_indices_data = [(code, name) for code, name in self.available_indices
                                  if code not in self.default_indices_codes]

        self.temp_indices_table.setRowCount(len(self.temp_indices_data))

        for i, (code, name) in enumerate(self.temp_indices_data):
            checkbox = QCheckBox()
            checkbox.setChecked(False)
            item_text = f"{code} - {name}"

            self.temp_indices_table.setCellWidget(i, 0, checkbox)
            self.temp_indices_table.setItem(i, 1, QTableWidgetItem(item_text))

        header_temp = self.temp_indices_table.horizontalHeader()
        header_temp.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header_temp.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.temp_indices_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.temp_indices_table.verticalHeader().setVisible(False)
        temp_layout.addWidget(self.temp_indices_table)

        lists_layout.addWidget(default_panel, 1)
        lists_layout.addWidget(temp_panel, 1)
        index_layout.addLayout(lists_layout)

        # 操作按钮工具条
        select_toolbar = QHBoxLayout()
        select_toolbar.setSpacing(6)

        def _mk_tool_btn(text, slot):
            btn = QToolButton()
            btn.setText(text)
            btn.setObjectName("ghostToolButton")
            btn.setFixedHeight(28)
            btn.clicked.connect(slot)
            return btn

        select_toolbar.addWidget(_mk_tool_btn("全选默认", self._select_all_default_indices))
        select_toolbar.addWidget(_mk_tool_btn("取消默认", self._deselect_all_default_indices))
        select_toolbar.addSpacing(6)
        select_toolbar.addWidget(_mk_tool_btn("全选临时", self._select_all_temp_indices))
        select_toolbar.addWidget(_mk_tool_btn("取消临时", self._deselect_all_temp_indices))
        select_toolbar.addStretch()
        index_layout.addLayout(select_toolbar)

        left_top_layout.addWidget(index_card, 1)
        
        # 交易条件区域（重设为卡片 + 工具条）
        trading_card = QFrame()
        trading_card.setObjectName("cardSlim")
        trading_layout = QVBoxLayout(trading_card)
        trading_layout.setContentsMargins(10, 10, 10, 10)
        trading_layout.setSpacing(10)

        # 策略模式选择
        strategy_row = QHBoxLayout()
        strategy_row.setSpacing(8)
        strategy_label = QLabel("策略模式")
        strategy_label.setObjectName("cardTitle")
        self.strategy_combo = QComboBox()
        self.strategy_combo.setObjectName('strategy_combo')
        self.strategy_combo.addItem("普通策略", "normal")
        self.strategy_combo.addItem("优化POSITION策略", "position_opt")
        self.strategy_combo.addItem("STDBIAS策略", "stdbias")
        self.strategy_combo.addItem("趋势段策略", "trend_segment")
        self.strategy_combo.addItem("动量轮动策略", "momentum_rotation")
        self.strategy_combo.currentTextChanged.connect(self._on_strategy_changed)
        strategy_row.addWidget(strategy_label)
        strategy_row.addWidget(self.strategy_combo, 1)
        trading_layout.addLayout(strategy_row)

        # 周线条件卡片
        weekly_card = QFrame()
        weekly_card.setObjectName("cardSlim")
        weekly_layout = QVBoxLayout(weekly_card)
        weekly_layout.setContentsMargins(8, 6, 8, 8)
        weekly_layout.setSpacing(6)

        weekly_header = QHBoxLayout()
        weekly_header.setSpacing(6)
        weekly_title = QLabel("周线过滤")
        weekly_title.setObjectName("cardTitle")
        self.enable_weekly_conditions = QCheckBox("启用")
        self.enable_weekly_conditions.setChecked(False)
        self.enable_weekly_conditions.toggled.connect(self._on_weekly_conditions_toggled)

        add_weekly_cond_btn = QToolButton()
        add_weekly_cond_btn.setText("添加")
        add_weekly_cond_btn.setObjectName("ghostToolButton")
        add_weekly_cond_btn.setFixedHeight(28)
        add_weekly_cond_btn.clicked.connect(lambda: self._add_condition_dialog("weekly"))
        add_weekly_cond_btn.setEnabled(False)

        clear_weekly_cond_btn = QToolButton()
        clear_weekly_cond_btn.setText("清空")
        clear_weekly_cond_btn.setObjectName("ghostToolButton")
        clear_weekly_cond_btn.setFixedHeight(28)
        clear_weekly_cond_btn.clicked.connect(lambda: self.weekly_conditions.clear())
        clear_weekly_cond_btn.setEnabled(False)

        self.add_weekly_cond_btn = add_weekly_cond_btn
        self.clear_weekly_cond_btn = clear_weekly_cond_btn

        weekly_header.addWidget(weekly_title)
        weekly_header.addStretch()
        weekly_header.addWidget(self.enable_weekly_conditions)
        weekly_header.addWidget(add_weekly_cond_btn)
        weekly_header.addWidget(clear_weekly_cond_btn)
        weekly_layout.addLayout(weekly_header)

        weekly_hint = QLabel("先满足周线条件，再检查日线条件")
        weekly_hint.setObjectName("mutedLabel")
        weekly_layout.addWidget(weekly_hint)

        self.weekly_conditions = QTextEdit()
        self.weekly_conditions.setText("WEEKLY_MA5 大于 WEEKLY_MA20\nWEEKLY_TREND 大于 0")
        self.weekly_conditions.setEnabled(False)
        self.weekly_conditions.setMinimumHeight(72)
        weekly_layout.addWidget(self.weekly_conditions)
        trading_layout.addWidget(weekly_card)

        # 日线买入条件卡片
        daily_card = QFrame()
        daily_card.setObjectName("cardSlim")
        daily_layout = QVBoxLayout(daily_card)
        daily_layout.setContentsMargins(8, 6, 8, 8)
        daily_layout.setSpacing(6)

        daily_header = QHBoxLayout()
        daily_header.setSpacing(6)
        daily_title = QLabel("日线买入条件")
        daily_title.setObjectName("cardTitle")
        add_buy_cond_btn = QToolButton()
        add_buy_cond_btn.setText("添加")
        add_buy_cond_btn.setObjectName("ghostToolButton")
        add_buy_cond_btn.setFixedHeight(28)
        add_buy_cond_btn.clicked.connect(lambda: self._add_condition_dialog("buy"))
        clear_buy_cond_btn = QToolButton()
        clear_buy_cond_btn.setText("清空")
        clear_buy_cond_btn.setObjectName("ghostToolButton")
        clear_buy_cond_btn.setFixedHeight(28)
        clear_buy_cond_btn.clicked.connect(lambda: self.buy_conditions.clear())
        daily_header.addWidget(daily_title)
        daily_header.addStretch()
        daily_header.addWidget(add_buy_cond_btn)
        daily_header.addWidget(clear_buy_cond_btn)
        daily_layout.addLayout(daily_header)

        self.buy_conditions = QTextEdit()
        self.buy_conditions.setText("POSITION 大于 20")
        self.buy_conditions.setMinimumHeight(72)
        daily_layout.addWidget(self.buy_conditions)
        trading_layout.addWidget(daily_card)

        # 卖出条件卡片
        sell_card = QFrame()
        sell_card.setObjectName("cardSlim")
        sell_layout = QVBoxLayout(sell_card)
        sell_layout.setContentsMargins(8, 6, 8, 8)
        sell_layout.setSpacing(6)

        sell_header = QHBoxLayout()
        sell_header.setSpacing(6)
        sell_title = QLabel("卖出条件")
        sell_title.setObjectName("cardTitle")
        add_sell_cond_btn = QToolButton()
        add_sell_cond_btn.setText("添加")
        add_sell_cond_btn.setObjectName("ghostToolButton")
        add_sell_cond_btn.setFixedHeight(28)
        add_sell_cond_btn.clicked.connect(lambda: self._add_condition_dialog("sell"))
        clear_sell_cond_btn = QToolButton()
        clear_sell_cond_btn.setText("清空")
        clear_sell_cond_btn.setObjectName("ghostToolButton")
        clear_sell_cond_btn.setFixedHeight(28)
        clear_sell_cond_btn.clicked.connect(lambda: self.sell_conditions.clear())
        sell_header.addWidget(sell_title)
        sell_header.addStretch()
        sell_header.addWidget(add_sell_cond_btn)
        sell_header.addWidget(clear_sell_cond_btn)
        sell_layout.addLayout(sell_header)

        self.sell_conditions = QTextEdit()
        self.sell_conditions.setText("POSITION 小于 50")
        self.sell_conditions.setMinimumHeight(72)
        sell_layout.addWidget(self.sell_conditions)
        trading_layout.addWidget(sell_card)

        trading_collapsible = self._build_collapsible("交易条件", trading_card, expanded=False, dense=True)
        left_top_layout.addWidget(trading_collapsible)
        left_top_layout.addStretch()
        self.left_splitter.addWidget(left_top_widget)
        
        
        # 回测参数区域
        params_card = QFrame()
        params_card.setObjectName("cardSlim")
        params_layout = QVBoxLayout(params_card)
        params_layout.setContentsMargins(10, 10, 10, 10)
        params_layout.setSpacing(12)

        base_grid = QGridLayout()
        base_grid.setHorizontalSpacing(10)
        base_grid.setVerticalSpacing(8)
        base_grid.setColumnStretch(1, 1)
        
        # 日期范围
        start_label = QLabel("起始日期")
        start_label.setObjectName("cardTitle")
        base_grid.addWidget(start_label, 0, 0)
        self.start_date_edit = QLineEdit()
        self.start_date_edit.setText("2018-12-31")  # 默认起始日期
        self.start_date_edit.setPlaceholderText("YYYY-MM-DD")
        self.start_date_edit.setClearButtonEnabled(True)
        base_grid.addWidget(self.start_date_edit, 0, 1)
        
        end_label = QLabel("结束日期")
        end_label.setObjectName("cardTitle")
        base_grid.addWidget(end_label, 1, 0)
        self.end_date_edit = QLineEdit()
        self.end_date_edit.setText(datetime.now().strftime("%Y-%m-%d"))  # 默认为当前日期
        self.end_date_edit.setPlaceholderText("YYYY-MM-DD")
        self.end_date_edit.setClearButtonEnabled(True)
        base_grid.addWidget(self.end_date_edit, 1, 1)

        quick_range_btn = QToolButton()
        quick_range_btn.setText("2010-至今")
        quick_range_btn.setObjectName("ghostToolButton")
        quick_range_btn.setToolTip("快捷设置起始日期=2010-01-01，结束日期=今天")
        quick_range_btn.setFixedHeight(28)
        quick_range_btn.clicked.connect(self._set_date_range_2010_to_today)
        base_grid.addWidget(quick_range_btn, 0, 2, 2, 1)

        timeframe_label = QLabel("交易周期")
        timeframe_label.setObjectName("cardTitle")
        base_grid.addWidget(timeframe_label, 2, 0)
        self.timeframe_combo = QComboBox()
        self.timeframe_combo.addItem("日线", "daily")
        self.timeframe_combo.addItem("周线", "weekly")
        self.timeframe_combo.setToolTip("选择回测撮合频率：日线或周线数据")
        base_grid.addWidget(self.timeframe_combo, 2, 1)
        
        capital_label = QLabel("每个指数初始资金")
        capital_label.setObjectName("cardTitle")
        base_grid.addWidget(capital_label, 3, 0)
        self.initial_capital_edit = QLineEdit()
        self.initial_capital_edit.setText("10000000")  # 默认1000万
        self.initial_capital_edit.setPlaceholderText("单位: 元，示例 10000000")
        self.initial_capital_edit.setClearButtonEnabled(True)
        base_grid.addWidget(self.initial_capital_edit, 3, 1)
        params_layout.addLayout(base_grid)

        advanced_frame = QWidget()
        advanced_grid = QGridLayout(advanced_frame)
        advanced_grid.setContentsMargins(0, 0, 0, 0)
        advanced_grid.setHorizontalSpacing(10)
        advanced_grid.setVerticalSpacing(8)
        advanced_grid.setColumnStretch(1, 1)

        commission_label = QLabel("手续费率(%)")
        commission_label.setObjectName("cardTitle")
        advanced_grid.addWidget(commission_label, 0, 0)
        self.commission_edit = QLineEdit()
        self.commission_edit.setText("0.02")  # 默认0.02%
        self.commission_edit.setPlaceholderText("例如 0.02")
        self.commission_edit.setClearButtonEnabled(True)
        advanced_grid.addWidget(self.commission_edit, 0, 1)
        
        parallel_label = QLabel("并行处理")
        parallel_label.setObjectName("cardTitle")
        advanced_grid.addWidget(parallel_label, 1, 0)
        self.parallel_checkbox = QCheckBox("启用并行处理")
        self.parallel_checkbox.setChecked(True)  # 默认启用
        self.parallel_checkbox.setToolTip(f"使用 {self.max_workers} 个线程并行处理回测任务，提升大批量回测速度")
        advanced_grid.addWidget(self.parallel_checkbox, 1, 1)

        execution_label = QLabel("成交方式")
        execution_label.setObjectName("cardTitle")
        advanced_grid.addWidget(execution_label, 2, 0)
        self.use_next_open_checkbox = QCheckBox("信号次日开盘成交")
        self.use_next_open_checkbox.setToolTip("勾选后：买卖信号在次一交易日集合竞价/开盘价成交；未勾选时按当日收盘价成交")
        advanced_grid.addWidget(self.use_next_open_checkbox, 2, 1)

        advanced_collapsible = self._build_collapsible("高级选项", advanced_frame, expanded=False)
        params_layout.addWidget(advanced_collapsible)
        
        # 创建底部按钮区域容器
        bottom_widget = QWidget()
        bottom_layout = QVBoxLayout(bottom_widget)
        bottom_layout.setSpacing(10)
        
        # 添加回测参数
        bottom_layout.addWidget(self._build_section_title("回测参数"))
        bottom_layout.addWidget(params_card)

        buttons_grid = QGridLayout()
        buttons_grid.setHorizontalSpacing(8)
        buttons_grid.setVerticalSpacing(6)
        action_specs = [
            ("运行多指数回测", self._run_multi_backtest, "primary"),
            ("显示组合净值", self._show_portfolio_curve, "info"),
            ("指数轮动回测", self._open_rotation_ui, "accent"),
            ("导出回测结果", self._export_results, "default"),
            ("保存指标数据", self._save_metrics_data, "default"),
            ("指标查询", self._open_query_ui, "default"),
        ]
        for idx, (label, handler, role) in enumerate(action_specs):
            button = self._create_action_button(label, handler, role=role)
            row = idx // 3
            col = idx % 3
            buttons_grid.addWidget(button, row, col)
        bottom_layout.addWidget(self._build_section_title("操作与选项"))
        bottom_layout.addLayout(buttons_grid)

        # 轮动统计复选框
        self.enable_rotation_stats = QCheckBox("启用轮动统计")
        self.enable_rotation_stats.setToolTip("启用后将显示默认指数组合与每个临时指数的单独组合统计")
        self.enable_rotation_stats.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        bottom_layout.addWidget(self.enable_rotation_stats)

        # 回测后直接导出交易明细复选框
        self.auto_export_checkbox = QCheckBox("回测后直接导出交易明细")
        self.auto_export_checkbox.setToolTip("勾选后回测完成时自动导出交易明细到根目录（Excel格式），不更新右侧信息")
        self.auto_export_checkbox.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        bottom_layout.addWidget(self.auto_export_checkbox)

        # 将底部区域添加到分割器
        self.left_splitter.addWidget(bottom_widget)
        
        # 设置左侧分割器的高度比例：上半区域（指数+交易）与下半区域（参数+按钮）
        total_left_height = max(self.height(), 900)
        default_left_sizes = [
            int(total_left_height * 0.62),
            int(total_left_height * 0.38)
        ]
        self.left_splitter.setSizes(default_left_sizes)
        saved_left_state = self.settings.value("left_splitter_state")
        if saved_left_state:
            self.left_splitter.restoreState(saved_left_state)
        
        
        # 将分割器添加到左侧布局
        left_layout.addWidget(self.left_splitter)
        
        # 创建右侧面板（结果显示）
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)
        right_panel.setLayout(right_layout)

        self.metrics_widget = self._build_metric_cards()
        right_layout.addWidget(self.metrics_widget)
        
        # 回测结果表格
        results_group = QGroupBox("汇总回测结果")
        results_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        results_layout = QVBoxLayout()
        results_layout.setContentsMargins(12, 22, 12, 12)
        results_layout.setSpacing(8)
        
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(19)  # 增加战胜概率列
        self.results_table.setHorizontalHeaderLabels([
            "指数代码", "指数名称", "最终资产(万)", "收益率(%)", "年化收益(%)",
            "指数绝对收益(%)", "最大回撤(%)", "胜率(%)", "交易次数", "盈利次数", "平均盈利(%)",
            "平均亏损(%)", "盈亏比", "预期盈利(%)", "索提诺比率", "最长新高修复时间(天)",
            "日度战胜概率(%)", "周度战胜概率(%)", "月度战胜概率(%)"
        ])
        
        # 启用表格排序功能
        self.results_table.setSortingEnabled(True)
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.results_table.horizontalHeader().setStretchLastSection(True)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.results_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        
        results_layout.addWidget(self.results_table)
        
        # 导出汇总结果按钮
        export_summary_btn = QPushButton("导出汇总结果")
        export_summary_btn.clicked.connect(self._export_summary_table)
        results_layout.addWidget(export_summary_btn)
        
        results_group.setLayout(results_layout)

        # 组合净值统计区域
        portfolio_group = QGroupBox("组合净值统计")
        portfolio_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        portfolio_layout = QVBoxLayout()
        portfolio_layout.setContentsMargins(12, 20, 12, 12)
        portfolio_layout.setSpacing(8)

        # 创建支持多行的表格显示组合数据（支持轮动统计）
        self.portfolio_summary_table = QTableWidget()
        self.portfolio_summary_table.setRowCount(1)  # 初始1行，后续动态调整
        self.portfolio_summary_table.setColumnCount(11)  # 新增最大回撤日期列
        self.portfolio_summary_table.setHorizontalHeaderLabels([
            "组合类型", "最终净值", "总收益率(%)", "年化收益率(%)", "最大回撤(%)", "最大回撤区间",
            "索提诺比率", "最长新高修复时间(天)", "日度战胜概率(%)", "周度战胜概率(%)", "月度战胜概率(%)"
        ])
        # 设置垂直表头为隐藏，使用组合类型列来标识
        self.portfolio_summary_table.verticalHeader().setVisible(False)

        # 设置表格属性
        self.portfolio_summary_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.portfolio_summary_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)  # 允许选择以便排序
        self.portfolio_summary_table.horizontalHeader().setStretchLastSection(True)
        self.portfolio_summary_table.setAlternatingRowColors(True)

        # 启用排序功能
        self.portfolio_summary_table.setSortingEnabled(True)
        self.portfolio_summary_table.horizontalHeader().setSortIndicatorShown(True)
        self.portfolio_summary_table.horizontalHeader().sectionClicked.connect(self._on_portfolio_header_clicked)

        # 设置列宽
        # 设置列宽 - 使用自动调整
        header = self.portfolio_summary_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        # 组合类型列可以稍微宽一点，或者让其自适应
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)

        self.portfolio_summary_table.setMinimumHeight(140)
        self.portfolio_summary_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        portfolio_layout.addWidget(self.portfolio_summary_table, 1)
        portfolio_group.setLayout(portfolio_layout)

        # 月度收益统计表格
        monthly_returns_group = QGroupBox("月度收益统计(%)")
        monthly_returns_layout = QVBoxLayout()
        monthly_returns_layout.setContentsMargins(12, 22, 12, 12)
        monthly_returns_layout.setSpacing(8)
        
        self.monthly_returns_table = QTableWidget()
        self.monthly_returns_table.setSortingEnabled(True)
        self.monthly_returns_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.monthly_returns_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.monthly_returns_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.monthly_returns_table.verticalHeader().setVisible(False)
        
        monthly_header = self.monthly_returns_table.horizontalHeader()
        monthly_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        
        self.monthly_returns_table.horizontalHeader().sectionClicked.connect(
            lambda index: self._handle_table_sort(self.monthly_returns_table, index)
        )
        
        monthly_returns_layout.addWidget(self.monthly_returns_table)
        
        export_monthly_btn = QPushButton("导出月度收益")
        export_monthly_btn.clicked.connect(self._export_monthly_returns)
        monthly_returns_layout.addWidget(export_monthly_btn)
        
        monthly_returns_group.setLayout(monthly_returns_layout)

        # 年度收益统计表格
        annual_returns_group = QGroupBox("年度收益统计(%)")
        annual_returns_layout = QVBoxLayout()
        annual_returns_layout.setContentsMargins(12, 22, 12, 12)
        annual_returns_layout.setSpacing(8)

        self.annual_returns_table = QTableWidget()
        self.annual_returns_table.setSortingEnabled(True)
        self.annual_returns_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.annual_returns_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.annual_returns_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.annual_returns_table.verticalHeader().setVisible(False)

        annual_header = self.annual_returns_table.horizontalHeader()
        annual_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)

        self.annual_returns_table.horizontalHeader().sectionClicked.connect(
            lambda index: self._handle_table_sort(self.annual_returns_table, index)
        )

        annual_returns_layout.addWidget(self.annual_returns_table)

        export_annual_btn = QPushButton("导出年度收益")
        export_annual_btn.clicked.connect(self._export_annual_returns)
        annual_returns_layout.addWidget(export_annual_btn)

        annual_returns_group.setLayout(annual_returns_layout)

        returns_container = QWidget()
        returns_layout = QHBoxLayout()
        returns_layout.setContentsMargins(0, 0, 0, 0)
        returns_layout.setSpacing(10)
        returns_layout.addWidget(monthly_returns_group)
        returns_layout.addWidget(annual_returns_group)
        returns_layout.setStretch(0, 1)
        returns_layout.setStretch(1, 1)
        returns_container.setLayout(returns_layout)
        
        # 交易明细表格
        trade_details_group = QGroupBox("交易明细")
        trade_details_layout = QHBoxLayout()  # 改为水平布局
        trade_details_layout.setContentsMargins(12, 22, 12, 12)
        trade_details_layout.setSpacing(8)

        # 左侧：交易明细表格区域
        left_trade_widget = QWidget()
        left_trade_layout = QVBoxLayout()
        left_trade_widget.setLayout(left_trade_layout)

        self.trade_details_table = QTableWidget()
        self.trade_details_table.setColumnCount(10)  # 指数代码、买入日期、卖出日期、持仓天数、仓位比例、收益率、最大收益率、预估浮盈、交易回撤、最大亏损幅度
        self.trade_details_table.setHorizontalHeaderLabels([
            "指数代码", "买入日期", "卖出日期", "持仓天数", "仓位比例(%)", "收益率(%)",
            "最大收益率(%)", "预估浮盈(%)", "预估回撤(%)", "最大亏损(%)"
        ])
        self.trade_details_table.setSortingEnabled(True)
        self.trade_details_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.trade_details_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.trade_details_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.trade_details_table.verticalHeader().setVisible(False)

        # 设置列宽模式为根据内容调整
        trade_header = self.trade_details_table.horizontalHeader()
        trade_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)

        # 连接表头点击信号以自定义排序行为
        self.trade_details_table.horizontalHeader().sectionClicked.connect(
            lambda index: self._handle_table_sort(self.trade_details_table, index)
        )

        # 连接交易明细表格选择变更信号
        self.trade_details_table.itemSelectionChanged.connect(self._on_trade_details_selected)

        left_trade_layout.addWidget(self.trade_details_table)

        # 导出按钮
        export_buttons_layout = QHBoxLayout()
        export_buttons_layout.setSpacing(8)

        export_trade_btn = QPushButton("导出交易明细")
        export_trade_btn.clicked.connect(self._export_trade_details)
        export_buttons_layout.addWidget(export_trade_btn)

        export_trade_with_indicators_btn = QPushButton("导出交易明细(含买入日指标)")
        export_trade_with_indicators_btn.setToolTip("导出每笔交易 + 买入当日所有技术指标列（列较多，建议使用Excel）")
        export_trade_with_indicators_btn.clicked.connect(self._export_trade_details_with_entry_indicators)
        export_buttons_layout.addWidget(export_trade_with_indicators_btn)

        export_high_trades_btn = QPushButton("导出最大收益>20%交易(Excel)")
        export_high_trades_btn.clicked.connect(self._export_high_max_return_trades)
        export_buttons_layout.addWidget(export_high_trades_btn)

        left_trade_layout.addLayout(export_buttons_layout)

        # 右侧：组合净值vs沪深300日度收益对比区域
        right_comparison_widget = QWidget()
        right_comparison_layout = QVBoxLayout()
        right_comparison_widget.setLayout(right_comparison_layout)

        # 创建日度收益对比组件
        daily_comparison_group = QGroupBox("组合净值 vs 沪深300 日度收益")
        daily_comparison_layout = QVBoxLayout()

        # 日度收益对比表格
        self.daily_comparison_table = QTableWidget()
        self.daily_comparison_table.setColumnCount(5)
        self.daily_comparison_table.setHorizontalHeaderLabels([
            "日期", "组合日收益(%)", "沪深300日收益(%)", "超额收益(%)", "累计超额收益(%)"
        ])
        self.daily_comparison_table.setSortingEnabled(True)
        self.daily_comparison_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.daily_comparison_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.daily_comparison_table.verticalHeader().setVisible(False)

        # 设置表格列宽
        daily_header = self.daily_comparison_table.horizontalHeader()
        daily_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)

        daily_comparison_layout.addWidget(self.daily_comparison_table)

        # 统计信息标签
        self.comparison_stats_label = QLabel("战胜概率: -- | 平均超额收益: -- | 最大超额收益: --")
        self.comparison_stats_label.setStyleSheet("font-weight: bold; color: #333; padding: 5px;")
        daily_comparison_layout.addWidget(self.comparison_stats_label)

        # 导出日度收益对比按钮
        export_comparison_btn = QPushButton("导出日度收益对比")
        export_comparison_btn.clicked.connect(self._export_daily_comparison)
        daily_comparison_layout.addWidget(export_comparison_btn)

        daily_comparison_group.setLayout(daily_comparison_layout)
        right_comparison_layout.addWidget(daily_comparison_group)

        # 将左右两个区域添加到主水平布局
        trade_details_layout.addWidget(left_trade_widget)
        trade_details_layout.addWidget(right_comparison_widget)

        # 设置左右两侧的宽度比例 (50:50)
        trade_details_layout.setStretchFactor(left_trade_widget, 1)
        trade_details_layout.setStretchFactor(right_comparison_widget, 1)

        trade_details_group.setLayout(trade_details_layout)
        
        # 图表区域
        chart_group = QGroupBox()
        chart_layout = QVBoxLayout()
        chart_layout.setContentsMargins(10, 10, 10, 10)
        chart_layout.setSpacing(6)

        chart_header = QHBoxLayout()
        chart_title = QLabel("收益曲线对比")
        chart_title.setStyleSheet("font-weight:700; font-size:14px;")
        self.chart_meta_label = QLabel("回测区间：--")
        self.chart_meta_label.setStyleSheet("color:#5f6368;")
        chart_header.addWidget(chart_title)
        chart_header.addSpacing(8)
        chart_header.addWidget(self.chart_meta_label)
        chart_header.addStretch()
        chart_layout.addLayout(chart_header)

        self.fig = Figure(figsize=(11, 5.5), dpi=110, constrained_layout=True)
        self.fig.patch.set_facecolor("#ffffff")
        self.canvas = FigureCanvas(self.fig)

        control_bar = QHBoxLayout()
        control_bar.setSpacing(6)
        control_bar.setContentsMargins(0, 0, 0, 0)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setIconSize(QSize(16, 16))
        self.toolbar.setStyleSheet("QToolBar {border: 0; background: transparent;}")
        control_bar.addWidget(self.toolbar)
        control_bar.addStretch()

        apply_range_btn = QToolButton()
        apply_range_btn.setText("应用日期")
        apply_range_btn.setObjectName("primaryToolButton")
        apply_range_btn.clicked.connect(self._apply_date_range)
        control_bar.addWidget(apply_range_btn)

        auto_y_btn = QToolButton()
        auto_y_btn.setText("自动调Y轴")
        auto_y_btn.setObjectName("ghostToolButton")
        auto_y_btn.clicked.connect(lambda: self._auto_adjust_y_axis(None))
        control_bar.addWidget(auto_y_btn)

        reset_btn = QToolButton()
        reset_btn.setText("重置图表")
        reset_btn.setObjectName("ghostToolButton")
        reset_btn.clicked.connect(lambda: self._on_reset(None))
        control_bar.addWidget(reset_btn)

        expand_btn = QToolButton()
        expand_btn.setText("放大查看")
        expand_btn.setObjectName("ghostToolButton")
        expand_btn.clicked.connect(self._open_chart_in_new_window)
        control_bar.addWidget(expand_btn)

        chart_layout.addLayout(control_bar)
        chart_layout.addWidget(self.canvas, 1)

        chart_group.setLayout(chart_layout)

        # 结果与明细使用Tab承载，避免过多空白
        overview_tab = QWidget()
        overview_layout = QVBoxLayout()
        overview_layout.setContentsMargins(4, 4, 4, 4)
        overview_layout.setSpacing(8)
        overview_splitter = QSplitter(Qt.Orientation.Vertical)
        overview_splitter.setHandleWidth(4)
        overview_splitter.setChildrenCollapsible(False)
        overview_splitter.addWidget(results_group)
        overview_splitter.addWidget(portfolio_group)
        overview_splitter.setStretchFactor(0, 3)
        overview_splitter.setStretchFactor(1, 2)
        overview_layout.addWidget(overview_splitter)
        overview_tab.setLayout(overview_layout)

        returns_tab = QWidget()
        returns_tab_layout = QVBoxLayout()
        returns_tab_layout.setContentsMargins(4, 4, 4, 4)
        returns_tab_layout.setSpacing(8)
        returns_tab_layout.addWidget(returns_container)
        returns_tab.setLayout(returns_tab_layout)

        trades_tab = QWidget()
        trades_tab_layout = QVBoxLayout()
        trades_tab_layout.setContentsMargins(4, 4, 4, 4)
        trades_tab_layout.setSpacing(8)
        trades_tab_layout.addWidget(trade_details_group)
        trades_tab.setLayout(trades_tab_layout)

        details_tabs = QTabWidget()
        details_tabs.addTab(overview_tab, "概览")
        details_tabs.addTab(returns_tab, "收益分解")
        details_tabs.addTab(trades_tab, "交易明细")

        self.main_splitter = QSplitter(Qt.Orientation.Vertical)
        self.main_splitter.setHandleWidth(4)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.addWidget(chart_group)
        self.main_splitter.addWidget(details_tabs)
        self.main_splitter.setStretchFactor(0, 4)
        self.main_splitter.setStretchFactor(1, 3)
        main_height = max(self.height(), 900)
        self.main_splitter.setSizes([int(main_height * 0.58), int(main_height * 0.42)])
        saved_main_state = self.settings.value("main_splitter_state")
        if saved_main_state:
            self.main_splitter.restoreState(saved_main_state)

        right_layout.addWidget(self.main_splitter, 1)
        
        # 设置拆分器并添加左右面板
        self.root_splitter = QSplitter(Qt.Orientation.Horizontal)
        left_container = QScrollArea()
        left_container.setFrameShape(QFrame.Shape.NoFrame)
        left_container.setWidgetResizable(True)
        left_container.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_inner = QWidget()
        left_inner.setLayout(left_layout)
        left_container.setWidget(left_inner)
        right_container = QWidget()
        right_container.setLayout(right_layout)
        
        self.root_splitter.addWidget(left_container)
        self.root_splitter.addWidget(right_container)
        left_container.setMinimumWidth(360)
        self.root_splitter.setStretchFactor(0, 3)
        self.root_splitter.setStretchFactor(1, 7)
        default_width = max(self.width(), 1200)
        self.root_splitter.setSizes([int(default_width * 0.34), int(default_width * 0.66)])
        saved_root_state = self.settings.value("root_splitter_state")
        if saved_root_state:
            self.root_splitter.restoreState(saved_root_state)
        
        # 设置主窗口控件
        central_widget = QWidget()
        central_layout = QHBoxLayout(central_widget)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.addWidget(self.root_splitter)
        self.setCentralWidget(central_widget)
        
        # 默认选择逻辑已在表格初始化时完成
        # 左侧默认指数表格全选，右侧临时指数表格不选
        default_count = len(self.default_indices_data)
        if default_count > 0:
            self.statusBar().showMessage(f"已默认选择 {default_count} 个指数: {', '.join(self.default_indices_codes)}", 3000)
    
    def __del__(self):
        """析构函数 - 确保所有线程在对象销毁前被终止"""
        try:
            if hasattr(self, 'thread_manager'):
                self.thread_manager.stop()
        except Exception as e:
            logger.error(f"清理线程时出错: {str(e)}")
    
    def closeEvent(self, event):
        """窗口关闭事件 - 确保正确终止所有线程"""
        try:
            if hasattr(self, 'thread_manager'):
                self.thread_manager.stop()
        except Exception as e:
            logger.error(f"关闭窗口时清理线程出错: {str(e)}")
        try:
            self._cleanup_temp_files()
        except Exception as e:
            logger.debug(f"清理临时文件失败: {e}")
        try:
            self.settings.setValue("main_window_geometry", self.saveGeometry())
            if hasattr(self, "root_splitter"):
                self.settings.setValue("root_splitter_state", self.root_splitter.saveState())
            if hasattr(self, "left_splitter"):
                self.settings.setValue("left_splitter_state", self.left_splitter.saveState())
            if hasattr(self, "main_splitter"):
                self.settings.setValue("main_splitter_state", self.main_splitter.saveState())
        except Exception as e:
            logger.debug(f"保存窗口状态失败: {e}")
        event.accept()
    
    def _select_all_default_indices(self):
        """全选默认指数"""
        for i in range(self.default_indices_table.rowCount()):
            checkbox = self.default_indices_table.cellWidget(i, 0)
            if isinstance(checkbox, QCheckBox):
                checkbox.setChecked(True)

    def _deselect_all_default_indices(self):
        """取消选择默认指数"""
        for i in range(self.default_indices_table.rowCount()):
            checkbox = self.default_indices_table.cellWidget(i, 0)
            if isinstance(checkbox, QCheckBox):
                checkbox.setChecked(False)

    def _select_all_temp_indices(self):
        """全选临时指数"""
        for i in range(self.temp_indices_table.rowCount()):
            checkbox = self.temp_indices_table.cellWidget(i, 0)
            if isinstance(checkbox, QCheckBox):
                checkbox.setChecked(True)

    def _deselect_all_temp_indices(self):
        """取消选择临时指数"""
        for i in range(self.temp_indices_table.rowCount()):
            checkbox = self.temp_indices_table.cellWidget(i, 0)
            if isinstance(checkbox, QCheckBox):
                checkbox.setChecked(False)

    def _set_date_range_2010_to_today(self):
        """快捷设置日期范围：2010-01-01 至 今日"""
        try:
            self.start_date_edit.setText("2010-01-01")
            self.end_date_edit.setText(datetime.now().strftime("%Y-%m-%d"))
        except Exception as e:
            logger.warning(f"设置日期范围失败: {e}")
    
    def _add_condition_dialog(self, condition_type):
        """打开添加条件对话框"""
        dialog = QDialog(self)
        
        # 根据条件类型设置窗口标题
        if condition_type == "buy":
            title = "添加日线买入条件"
        elif condition_type == "weekly":
            title = "添加周线条件"
        else:
            title = "添加卖出条件"
        
        dialog.setWindowTitle(title)
        dialog.setMinimumWidth(500)
        
        layout = QVBoxLayout()
        
        # 创建条件选择控件
        form_layout = QGridLayout()
        
        # 第一个指标
        form_layout.addWidget(QLabel("指标1:"), 0, 0)
        indicator1_combo = QComboBox()
        
        # 根据条件类型选择不同的指标列表
        if condition_type == "weekly":
            # 周线指标列表（添加WEEKLY_前缀）
            weekly_indicators = []
            for indicator in self.single_backtest_ui.available_indicators:
                if indicator not in ['持有天数']:  # 排除不适用于周线的指标
                    weekly_indicators.append(f"WEEKLY_{indicator}")
            indicator1_combo.addItems(weekly_indicators)
        else:
            # 日线指标列表
            indicator1_combo.addItems(self.single_backtest_ui.available_indicators)
        
        form_layout.addWidget(indicator1_combo, 0, 1)
        
        # 条件类型
        form_layout.addWidget(QLabel("条件:"), 1, 0)
        condition_combo = QComboBox()
        condition_combo.addItems(self.single_backtest_ui.condition_types)
        form_layout.addWidget(condition_combo, 1, 1)
        
        # 第二个指标或自定义值容器
        indicator2_container = QWidget()
        indicator2_container_layout = QVBoxLayout(indicator2_container)
        
        # 第二个指标或自定义值
        indicator2_layout = QHBoxLayout()
        indicator2_layout.addWidget(QLabel("指标2或数值:"))
        indicator2_combo = QComboBox()
        indicator2_combo.addItems(["[自定义数值]"] + self.single_backtest_ui.available_indicators)
        # 默认选择"[自定义数值]"
        indicator2_combo.setCurrentIndex(0)
        indicator2_layout.addWidget(indicator2_combo)
        indicator2_container_layout.addLayout(indicator2_layout)
        
        # 自定义值输入框
        custom_value_layout = QHBoxLayout()
        custom_value_label = QLabel("自定义数值:")
        custom_value_edit = QLineEdit()
        custom_value_edit.setPlaceholderText("输入数值")
        custom_value_layout.addWidget(custom_value_label)
        custom_value_layout.addWidget(custom_value_edit)
        
        # 创建自定义值输入框容器
        custom_value_widget = QWidget()
        custom_value_widget.setLayout(custom_value_layout)
        custom_value_widget.setVisible(True)
        indicator2_container_layout.addWidget(custom_value_widget)
        
        # 当选择自定义数值时显示输入框
        def on_indicator2_changed(index):
            custom_value_widget.setVisible(index == 0)
        
        indicator2_combo.currentIndexChanged.connect(on_indicator2_changed)
        
        # 根据条件类型更新第二个指标容器的可见性
        def update_indicator2_visibility(condition_text):
            # 对于"增加"和"减少"，隐藏第二个指标选择区域
            indicator2_container.setVisible(condition_text not in ["增加", "减少"])
        
        condition_combo.currentTextChanged.connect(update_indicator2_visibility)
        
        layout.addLayout(form_layout)
        layout.addWidget(indicator2_container)
        
        # 提示文本
        tips_label = QLabel("提示: 示例条件如 'ma5 大于 ma10' 或 'rsi14 小于 30'")
        layout.addWidget(tips_label)
        
        # 添加确认和取消按钮
        buttons_layout = QHBoxLayout()
        ok_button = QPushButton("确认")
        cancel_button = QPushButton("取消")
        
        buttons_layout.addWidget(ok_button)
        buttons_layout.addWidget(cancel_button)
        
        layout.addLayout(buttons_layout)
        
        dialog.setLayout(layout)
        
        # 连接按钮信号
        cancel_button.clicked.connect(dialog.reject)
        ok_button.clicked.connect(lambda: self._add_condition_confirmed(
            dialog,
            indicator1_combo.currentText(),
            condition_combo.currentText(),
            indicator2_combo.currentText(),
            custom_value_edit.text()
        ))
        
        dialog.exec()
    
    def _add_condition_confirmed(self, dialog, indicator1, condition_type, indicator2_or_custom, custom_value):
        """确认添加条件"""
        # 对于"增加"和"减少"条件，不需要第二个指标
        if condition_type in ["增加", "减少"]:
            condition_str = f"{indicator1} {condition_type}"
        else:
            # 如果选择了自定义数值但没有输入，则提示错误
            if indicator2_or_custom == "[自定义数值]" and not custom_value:
                QMessageBox.warning(dialog, "添加条件", "请输入自定义数值")
                return
            
            # 构建条件字符串
            if indicator2_or_custom == "[自定义数值]":
                condition_str = f"{indicator1} {condition_type} {custom_value}"
            else:
                condition_str = f"{indicator1} {condition_type} {indicator2_or_custom}"
        
        # 添加到相应的条件文本框
        if dialog.windowTitle().startswith("添加周线"):
            target_edit = self.weekly_conditions
        elif dialog.windowTitle().startswith("添加日线买入"):
            target_edit = self.buy_conditions
        else:
            target_edit = self.sell_conditions
        existing_text = target_edit.toPlainText()
        
        if existing_text and not existing_text.endswith('\n'):
            existing_text += '\n'
        
        target_edit.setText(existing_text + condition_str)
        dialog.accept()
    
    def _on_strategy_changed(self):
        """策略模式改变时的处理"""
        try:
            selected_strategy = self.strategy_combo.currentData()
            
            if selected_strategy == "stdbias":
                # STDBIAS策略模式
                # 设置固定的买入和卖出条件
                self.buy_conditions.clear()
                self.buy_conditions.setText("STDBIAS 小于 -1.5")

                self.sell_conditions.clear()
                self.sell_conditions.setText("STDBIAS 大于 0\n连续4天没有创新低")

                # 禁用条件编辑功能
                self.buy_conditions.setEnabled(False)
                self.sell_conditions.setEnabled(False)

                # 清空动量轮动策略
                self.momentum_rotation_strategy = None

                # 更新单指数回测UI的策略模式
                self.single_backtest_ui.strategy_mode = "stdbias"
                if hasattr(self.single_backtest_ui, 'strategy_combo'):
                    self.single_backtest_ui.strategy_combo.setCurrentText("STDBIAS策略")

                logger.info("多指数回测切换到STDBIAS策略模式")

            elif selected_strategy == "trend_segment":
                # 趋势段策略模式（BASICTREND_SHORT=1 且 ADX>20）
                self.buy_conditions.clear()
                self.buy_conditions.setText("BASICTREND_SHORT 等于 1\nADX 大于 20")

                self.sell_conditions.clear()
                self.sell_conditions.setText("BASICTREND_SHORT 不等于 1\nADX 小于 20\nADX 等于 20")

                # 禁用条件编辑功能
                self.buy_conditions.setEnabled(False)
                self.sell_conditions.setEnabled(False)

                # 清空动量轮动策略
                self.momentum_rotation_strategy = None

                # 更新单指数回测UI的策略模式
                self.single_backtest_ui.strategy_mode = "normal"
                if hasattr(self.single_backtest_ui, 'strategy_combo'):
                    self.single_backtest_ui.strategy_combo.setCurrentText("普通策略")

                logger.info("多指数回测切换到趋势段策略模式")

            elif selected_strategy == "position_opt":
                # 优化POSITION策略模式（使用 POSITION_OPT 指标）
                self.buy_conditions.setEnabled(True)
                self.sell_conditions.setEnabled(True)

                self.buy_conditions.clear()
                self.buy_conditions.setText("POSITION_OPT 大于 70")

                self.sell_conditions.clear()
                self.sell_conditions.setText("POSITION_OPT 小于 45")

                # 清空动量轮动策略
                self.momentum_rotation_strategy = None

                # 更新单指数回测UI的策略模式
                self.single_backtest_ui.strategy_mode = "position_opt"
                if hasattr(self.single_backtest_ui, 'strategy_combo'):
                    self.single_backtest_ui.strategy_combo.setCurrentText("优化POSITION策略")

                logger.info("多指数回测切换到优化POSITION策略模式")

            elif selected_strategy == "momentum_rotation":
                # 动量轮动策略模式
                # 初始化动量轮动策略
                self.momentum_rotation_strategy = MomentumRotationStrategy()

                # 设置提示信息
                self.buy_conditions.clear()
                self.buy_conditions.setText("动量轮动策略：每周五选择过去一个月收益率前8名且>10%的指数")

                self.sell_conditions.clear()
                self.sell_conditions.setText("触及卖出信号时正常卖出（如POSITION < 50）")

                # 禁用条件编辑功能
                self.buy_conditions.setEnabled(False)
                self.sell_conditions.setEnabled(False)

                # 更新单指数回测UI的策略模式
                self.single_backtest_ui.strategy_mode = "momentum_rotation"

                logger.info("多指数回测切换到动量轮动策略模式")

            else:
                # 普通策略模式
                # 启用条件编辑功能
                self.buy_conditions.setEnabled(True)
                self.sell_conditions.setEnabled(True)

                # 恢复默认条件
                self.buy_conditions.setText("POSITION 大于 20")
                self.sell_conditions.setText("POSITION 小于 50")

                # 清空动量轮动策略
                self.momentum_rotation_strategy = None

                # 更新单指数回测UI的策略模式
                self.single_backtest_ui.strategy_mode = "normal"
                if hasattr(self.single_backtest_ui, 'strategy_combo'):
                    self.single_backtest_ui.strategy_combo.setCurrentText("普通策略")

                logger.info("多指数回测切换到普通策略模式")
                
        except Exception as e:
            logger.error(f"多指数回测策略模式切换失败: {e}")
            QMessageBox.warning(self, "策略切换", f"策略模式切换失败: {e}")
    
    def _on_weekly_conditions_toggled(self, enabled: bool):
        """处理周线条件启用/禁用"""
        self.weekly_conditions.setEnabled(enabled)
        self.add_weekly_cond_btn.setEnabled(enabled)
        self.clear_weekly_cond_btn.setEnabled(enabled)
        
        if enabled:
            # 检查是否有可用的周线数据
            if not self.weekly_data_manager.is_weekly_data_available():
                QMessageBox.warning(
                    self, 
                    "周线数据不可用", 
                    "未找到周线数据文件。请先运行周线数据生成脚本：\n"
                    "1. convert_to_weekly.py - 生成周线数据\n"
                    "2. process_weekly_indices.py - 计算周线技术指标"
                )
                self.enable_weekly_conditions.setChecked(False)
                return
            
            logger.info("周线条件已启用")
        else:
            logger.info("周线条件已禁用")

    def _ensure_data_file_maps(self):
        """构建 data_dir / processed_data 的 code->filepath 映射（只构建一次，后续复用）。"""
        if getattr(self, "_data_file_maps_ready", False):
            return

        daily_map = {}
        processed_map = {}

        try:
            data_dir = self.data_dir
            if os.path.isdir(data_dir):
                for filename in sorted(os.listdir(data_dir)):
                    if not filename.endswith(".csv"):
                        continue
                    if filename.startswith("all_") or filename == "index_names_mapping.csv":
                        continue
                    if "-" not in filename:
                        continue
                    code = filename.split("-", 1)[0]
                    if code and code not in daily_map:
                        daily_map[code] = os.path.join(data_dir, filename)

            processed_dir = os.path.join(os.path.dirname(data_dir), "processed_data")
            if os.path.isdir(processed_dir):
                for filename in sorted(os.listdir(processed_dir)):
                    if not filename.endswith("_indicators.csv"):
                        continue
                    if "-" not in filename:
                        continue
                    code = filename.split("-", 1)[0]
                    if code and code not in processed_map:
                        processed_map[code] = os.path.join(processed_dir, filename)

        except Exception as e:
            logger.warning(f"构建数据文件映射失败: {e}", exc_info=True)

        self._daily_data_files = daily_map
        self._processed_data_files = processed_map
        self._available_daily_codes = set(daily_map.keys()) | set(processed_map.keys())
        self._data_file_maps_ready = True

    def _get_available_codes_for_timeframe(self, timeframe: str) -> set:
        """获取某个交易周期下可回测的指数代码集合。"""
        if timeframe == "weekly":
            try:
                return {code for code, _ in self.weekly_data_manager.get_available_weekly_indices()}
            except Exception:
                return set()

        self._ensure_data_file_maps()
        return set(self._available_daily_codes)
    
    def _load_and_cache_index_data(self, index_code, index_name, start_date, end_date, timeframe="daily"):
        """优化的指数数据加载和缓存方法"""
        try:
            cache_key = f"{timeframe}_{index_code}_{start_date}_{end_date}"
            
            # 线程安全地检查缓存
            with self.cache_lock:
                if cache_key in self.data_cache:
                    logger.debug(f"从缓存加载指数数据: {index_code}")
                    return self.data_cache[cache_key].copy()  # 返回副本以避免并发修改

            if timeframe == "weekly":
                start_str = start_date.strftime("%Y-%m-%d") if hasattr(start_date, "strftime") else str(start_date)
                end_str = end_date.strftime("%Y-%m-%d") if hasattr(end_date, "strftime") else str(end_date)

                weekly_data = self.weekly_data_manager.load_weekly_data(
                    index_code, index_name, start_str, end_str, use_indicators=True
                )

                if weekly_data is None or weekly_data.empty:
                    logger.error(f"指数 {index_code} 周线数据为空或缺失")
                    return None

                # 确保基础列存在
                if 'index_code' not in weekly_data.columns:
                    weekly_data['index_code'] = index_code
                if 'index_name' not in weekly_data.columns:
                    weekly_data['index_name'] = index_name

                weekly_data = weekly_data.sort_values('date').reset_index(drop=True)

                # 缓存
                with self.cache_lock:
                    self.data_cache[cache_key] = weekly_data
                logger.debug(f"已缓存周线数据: {index_code}, 数据行数: {len(weekly_data)}")
                return weekly_data.copy()
            
            # 优先使用processed_data文件夹中的预计算数据
            self._ensure_data_file_maps()
            processed_file = self._processed_data_files.get(index_code)
            original_file = self._daily_data_files.get(index_code)
            
            try:
                # 确定使用的数据文件（优先预计算数据）
                data_file = processed_file if processed_file else original_file
                
                if data_file is None or not os.path.exists(data_file):
                    logger.error(f"指数数据文件不存在: {index_code}")
                    return None
                
                # 记录使用的数据类型
                data_type = "预计算数据" if processed_file else "原始数据"
                logger.debug(f"正在加载指数{data_type}: {index_code}")
                
            except Exception as e:
                logger.error(f"查找指数文件时出错: {e}")
                return None
            
            # 加载数据
            data = pd.read_csv(data_file, encoding='utf-8-sig')
            
            if 'date' not in data.columns:
                logger.error(f"指数 {index_code} 数据文件缺少date列")
                return None
            
            # 转换日期并排序
            data['date'] = pd.to_datetime(data['date'])
            data = data.sort_values('date').reset_index(drop=True)
            
            # 按日期范围筛选
            filtered_data = data[(data['date'] >= start_date) & 
                               (data['date'] <= end_date)].copy()
            
            if len(filtered_data) == 0:
                logger.error(f"指数 {index_code} 在指定日期范围内没有数据")
                return None
            
            # 线程安全地缓存数据
            with self.cache_lock:
                self.data_cache[cache_key] = filtered_data
            logger.debug(f"已缓存指数数据: {index_code}, 数据行数: {len(filtered_data)}")
            
            return filtered_data
            
        except Exception as e:
            logger.error(f"加载指数 {index_code} 数据时出错: {str(e)}")
            return None
    
    def _calculate_and_cache_indicators(self, data, index_code, needed_indicators):
        """优化的指标计算和缓存方法"""
        try:
            cache_key = f"{index_code}_indicators"
            
            # 检查是否有缺少的指标
            missing_indicators = []
            for indicator in needed_indicators:
                if indicator not in data.columns and indicator.lower() not in data.columns:
                    missing_indicators.append(indicator)
            
            if not missing_indicators:
                return data
            
            # 线程安全地检查缓存
            with self.cache_lock:
                if cache_key in self.indicators_cache:
                    cached_indicators = self.indicators_cache[cache_key]
                    # 检查缓存中是否有所需的指标
                    cached_missing = [ind for ind in missing_indicators if ind not in cached_indicators.columns]
                    if not cached_missing:
                        # 合并缓存的指标到数据中
                        for indicator in missing_indicators:
                            if indicator in cached_indicators.columns:
                                data[indicator] = cached_indicators[indicator]
                        return data
            
            logger.debug(f"计算指数 {index_code} 的指标: {missing_indicators}")
            
            # 计算指标
            calculated_data = self.single_backtest_ui.calculator.calculate_indicators(
                data.copy(), missing_indicators
            )
            
            # 线程安全地缓存新计算的指标
            indicators_to_cache = calculated_data[missing_indicators] if missing_indicators else pd.DataFrame()
            with self.cache_lock:
                if cache_key in self.indicators_cache:
                    # 合并新指标到现有缓存
                    self.indicators_cache[cache_key] = pd.concat([
                        self.indicators_cache[cache_key], 
                        indicators_to_cache
                    ], axis=1)
                else:
                    self.indicators_cache[cache_key] = indicators_to_cache
            
            return calculated_data
            
        except Exception as e:
            logger.error(f"计算指数 {index_code} 指标时出错: {str(e)}")
            return data
    
    def _clear_cache(self):
        """清理缓存以释放内存"""
        self.data_cache.clear()
        self.indicators_cache.clear()
        logger.debug("已清理数据和指标缓存")
    
    def _optimize_memory_usage(self, aggressive=False):
        """
        优化内存使用，移除不需要的数据

        Args:
            aggressive: 是否进行激进清理（清空所有缓存）
        """
        import gc

        if aggressive:
            # 激进模式：清空所有缓存
            self.data_cache.clear()
            self.indicators_cache.clear()
            logger.debug("激进内存优化：已清空所有缓存")
        else:
            # 常规模式：限制缓存大小，保留最近使用的10个指数数据
            if len(self.data_cache) > 10:
                cache_items = list(self.data_cache.items())
                self.data_cache = dict(cache_items[-10:])

            if len(self.indicators_cache) > 10:
                cache_items = list(self.indicators_cache.items())
                self.indicators_cache = dict(cache_items[-10:])

        # 强制垃圾回收
        gc.collect()

    def _init_temp_results_dir(self):
        """初始化临时结果目录"""
        import tempfile
        if self.temp_results_dir is None:
            self.temp_results_dir = tempfile.mkdtemp(prefix="backtest_results_")
            logger.info(f"创建临时结果目录: {self.temp_results_dir}")
        self.batch_files = []
        return self.temp_results_dir

    def _save_batch_results(self, batch_results, batch_index):
        """
        保存批次结果到临时文件

        Args:
            batch_results: 批次回测结果字典
            batch_index: 批次索引
        """
        import pickle
        if not self.temp_results_dir:
            self._init_temp_results_dir()

        batch_file = os.path.join(self.temp_results_dir, f"batch_{batch_index}.pkl")
        try:
            with open(batch_file, 'wb') as f:
                pickle.dump(batch_results, f, protocol=pickle.HIGHEST_PROTOCOL)
            self.batch_files.append(batch_file)
            logger.debug(f"已保存批次 {batch_index} 结果到: {batch_file}")
            return True
        except Exception as e:
            logger.error(f"保存批次结果失败: {e}")
            return False

    def _load_batch_results(self, batch_index):
        """
        按需加载批次结果

        Args:
            batch_index: 批次索引

        Returns:
            批次回测结果字典，或 None（如果加载失败）
        """
        import pickle
        if batch_index >= len(self.batch_files):
            logger.warning(f"批次索引 {batch_index} 超出范围")
            return None

        batch_file = self.batch_files[batch_index]
        try:
            with open(batch_file, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            logger.error(f"加载批次结果失败: {e}")
            return None

    def _load_all_equity_curves(self):
        """
        加载所有批次的 equity_curve 数据
        用于组合净值计算等需要完整数据的场景

        Returns:
            {index_code: result_with_equity_curve} 字典
        """
        all_results = {}
        for batch_index in range(len(self.batch_files)):
            batch_results = self._load_batch_results(batch_index)
            if batch_results:
                all_results.update(batch_results)
        return all_results

    def _load_equity_curves_for_indices(self, index_codes):
        """
        从分批回测的临时文件中按需加载指定指数的完整结果（包含 equity_curve）。

        说明：
        - 分批回测结束后，self.multi_results 会被替换为不含 equity_curve 的 results_summary，用于表格展示。
        - 图表绘制需要 equity_curve，因此在需要时只加载少量（例如收益前30）的完整结果，避免一次性加载全部指数曲线导致内存暴涨。
        """
        if not index_codes:
            return {}

        if not getattr(self, "batch_files", None):
            return {}

        remaining = {code for code in index_codes if code}
        if not remaining:
            return {}

        loaded_results = {}
        try:
            for batch_index in range(len(self.batch_files)):
                if not remaining:
                    break

                batch_results = self._load_batch_results(batch_index)
                if not isinstance(batch_results, dict) or not batch_results:
                    continue

                for code in list(remaining):
                    result = batch_results.get(code)
                    if isinstance(result, dict) and result.get("equity_curve"):
                        loaded_results[code] = result
                        remaining.discard(code)

                # 释放本批次结果引用，降低峰值内存（已命中的结果由 loaded_results 持有）
                del batch_results

            if remaining:
                logger.debug(f"未能从批次文件中找到 {len(remaining)} 个指数的权益曲线: {list(sorted(remaining))[:10]}")
        except Exception as e:
            logger.error(f"按需加载权益曲线失败: {e}", exc_info=True)

        return loaded_results

    def _cleanup_temp_files(self):
        """清理临时文件"""
        import shutil
        if self.temp_results_dir and os.path.exists(self.temp_results_dir):
            try:
                shutil.rmtree(self.temp_results_dir)
                logger.info(f"已清理临时结果目录: {self.temp_results_dir}")
            except Exception as e:
                logger.warning(f"清理临时目录失败: {e}")
        self.temp_results_dir = None
        self.batch_files = []

    def _extract_summary(self, result):
        """
        从完整结果中提取统计摘要（不含 equity_curve）

        Args:
            result: 完整的回测结果

        Returns:
            精简后的统计摘要
        """
        summary = {}
        # 复制除 equity_curve 以外的所有键
        exclude_keys = {'equity_curve'}
        for key, value in result.items():
            if key not in exclude_keys:
                summary[key] = value
        return summary

    def _get_optimal_thread_count(self):
        """根据CPU核心数计算最优线程数"""
        try:
            cpu_count = multiprocessing.cpu_count()
            # 为了避免资源过度竞争，使用CPU核心数的75%，最少2个，最多16个
            optimal_count = max(2, min(16, int(cpu_count * 0.75)))
            logger.info(f"检测到 {cpu_count} 个CPU核心，设置 {optimal_count} 个并行线程")
            return optimal_count
        except Exception as e:
            logger.warning(f"无法检测CPU核心数: {e}，使用默认4个线程")
            return 4
    
    def _backtest_single_index(self, index_data):
        """单个指数回测的线程函数"""
        # 兼容旧任务元组，默认当日收盘成交
        if len(index_data) >= 13:
            (index_code, index_name, start_date, end_date, initial_capital, commission_rate,
             buy_conditions, sell_conditions, weekly_conditions, weekly_conditions_enabled,
             needed_indicators, use_next_open, timeframe) = index_data
        elif len(index_data) >= 12:
            (index_code, index_name, start_date, end_date, initial_capital, commission_rate,
             buy_conditions, sell_conditions, weekly_conditions, weekly_conditions_enabled,
             needed_indicators, use_next_open) = index_data
            timeframe = "daily"
        else:
            (index_code, index_name, start_date, end_date, initial_capital, commission_rate,
             buy_conditions, sell_conditions, weekly_conditions, weekly_conditions_enabled,
             needed_indicators) = index_data
            use_next_open = False
            timeframe = "daily"
        
        try:
            logger.debug(f"开始并行回测指数 {index_code} - {index_name}")
            
            # 使用优化的数据加载方法
            filtered_data = self._load_and_cache_index_data(
                index_code, index_name, start_date, end_date, timeframe
            )
            
            if filtered_data is None or len(filtered_data) == 0:
                logger.error(f"无法加载指数 {index_code} 的数据")
                return None
            
            # 确保数据包含 index_code 和 index_name（周线数据管理器需要）
            if 'index_code' not in filtered_data.columns:
                filtered_data['index_code'] = index_code
            if 'index_name' not in filtered_data.columns:
                filtered_data['index_name'] = index_name
            
            # 检查预计算数据是否包含所需指标
            data_type = "预计算数据" if any(col in filtered_data.columns for col in ['POSITION', 'POSITION_OPT', 'STDBIAS', 'TREND']) else "原始数据"
            
            if data_type == "原始数据":
                # 只有在使用原始数据时才需要计算指标
                filtered_data = self._calculate_and_cache_indicators(
                    filtered_data, index_code, needed_indicators
                )
            else:
                # 使用预计算数据，进行完整性检查
                missing_indicators = [ind for ind in needed_indicators if ind not in filtered_data.columns]
                if missing_indicators:
                    logger.warning(f"指数 {index_code} 预计算数据缺失指标: {missing_indicators}")
                    # 如果缺失关键指标，尝试计算
                    filtered_data = self._calculate_and_cache_indicators(
                        filtered_data, index_code, missing_indicators
                    )
                else:
                    logger.debug(f"指数 {index_code} 使用预计算数据，所有指标齐全")
            
            # 为"增加"和"减少"条件准备指标比较数据
            filtered_data = self.single_backtest_ui._prepare_indicators_for_comparison(
                filtered_data, needed_indicators
            )
            
            # 执行回测
            result = self.single_backtest_ui._perform_backtest(
                filtered_data,
                buy_conditions,
                sell_conditions,
                initial_capital,
                1.0,  # position_size设置为1.0，表示全仓
                commission_rate,
                weekly_conditions,
                weekly_conditions_enabled,
                use_next_open,
                timeframe
            )
            
            # 添加指数信息
            if result:
                result['index_code'] = index_code
                result['index_name'] = index_name
                result['success'] = True
                logger.info(f"指数 {index_code} 回测完成，收益率: {result.get('total_return', 0)*100:.2f}%")
                return result
            else:
                logger.warning(f"指数 {index_code} 回测未返回结果")
                return None
                
        except Exception as e:
            logger.error(f"并行回测指数 {index_code} 时出错: {str(e)}", exc_info=True)
            return None
    
    def _run_parallel_backtest(self, selected_indices_info, start_date, end_date, initial_capital,
                             commission_rate, buy_conditions, sell_conditions, 
                             weekly_conditions, weekly_conditions_enabled, needed_indicators, use_next_open, timeframe):
        """并行执行多指数回测"""
        try:
            # 准备并行任务数据
            tasks = []
            for index_code, index_name in selected_indices_info:
                task_data = (index_code, index_name, start_date, end_date, initial_capital,
                           commission_rate, buy_conditions, sell_conditions, 
                           weekly_conditions, weekly_conditions_enabled, needed_indicators, use_next_open, timeframe)
                tasks.append(task_data)
            
            # 使用ThreadPoolExecutor进行并行处理
            completed_count = 0
            total_count = len(tasks)
            
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                # 提交所有任务
                future_to_task = {executor.submit(self._backtest_single_index, task): task for task in tasks}
                
                # 处理完成的任务
                for future in as_completed(future_to_task):
                    # 检查用户是否取消
                    if self.progress_dialog.wasCanceled():
                        logger.info("用户取消了并行回测")
                        # 取消所有未完成的任务
                        for f in future_to_task:
                            f.cancel()
                        break
                    
                    task_data = future_to_task[future]
                    index_code = task_data[0]
                    index_name = task_data[1]
                    
                    try:
                        result = future.result()
                        completed_count += 1
                        
                        # 更新进度
                        self.progress_dialog.setLabelText(f"已完成 {completed_count}/{total_count} 个指数回测...")
                        self.progress_dialog.setValue(completed_count)
                        QApplication.processEvents()
                        
                        if result:
                            with self.cache_lock:
                                self.multi_results[index_code] = result
                            logger.info(f"并行回测完成: {index_code}")
                        else:
                            logger.warning(f"并行回测失败: {index_code}")
                            
                    except Exception as e:
                        logger.error(f"处理并行回测结果时出错 {index_code}: {str(e)}")
                        completed_count += 1
                        
                        # 更新进度
                        self.progress_dialog.setLabelText(f"已完成 {completed_count}/{total_count} 个指数回测...")
                        self.progress_dialog.setValue(completed_count)
                        QApplication.processEvents()
            
            logger.info(f"并行回测完成，处理了 {completed_count}/{total_count} 个指数")
            
        except Exception as e:
            logger.error(f"并行回测过程中出错: {str(e)}", exc_info=True)

    def _run_momentum_rotation_backtest(self, selected_indices_info, start_date, end_date,
                                      initial_capital, commission_rate):
        """执行动量轮动策略回测"""
        try:
            # 设置进度对话框
            self.progress_dialog = QProgressDialog("正在执行动量轮动策略回测...", "取消", 0, 100, self)
            self.progress_dialog.setWindowTitle("动量轮动策略回测进度")
            self.progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
            self.progress_dialog.setMinimumDuration(0)
            self.progress_dialog.setValue(0)
            self.progress_dialog.show()
            QApplication.processEvents()

            # 1. 加载所有指数数据
            logger.info("加载指数数据...")
            indices_data = {}
            failed_indices = []

            for i, (index_code, index_name) in enumerate(selected_indices_info):
                if self.progress_dialog.wasCanceled():
                    return

                # 统一使用更健壮的数据加载和缓存方法
                data = self._load_and_cache_index_data(index_code, index_name, start_date, end_date)

                if data is not None and not data.empty:
                    indices_data[index_code] = data
                else:
                    # 如果加载失败，_load_and_cache_index_data 内部已经记录了详细错误
                    failed_indices.append(index_code)

                # 更新进度
                progress = int((i + 1) / len(selected_indices_info) * 30)
                self.progress_dialog.setValue(progress)
                QApplication.processEvents()

            # 改进的数据加载状态报告
            total_selected = len(selected_indices_info)
            success_count = len(indices_data)
            failed_count = len(failed_indices)

            if failed_indices:
                logger.warning(f"数据加载结果: {success_count}/{total_selected} 成功, {failed_count} 个失败")
                logger.info(f"加载失败的指数: {failed_indices[:10]}{'...' if len(failed_indices) > 10 else ''}")

            if not indices_data:
                error_msg = f"所有 {total_selected} 个指数的数据都加载失败，无法执行动量轮动策略。\n\n请检查：\n1. 数据文件是否存在\n2. 文件路径是否正确\n3. 是否已运行数据处理程序生成指标文件"
                QMessageBox.warning(self, "动量轮动策略 - 数据加载失败", error_msg)
                self.progress_dialog.close()
                return

            # 显示成功加载的数据统计
            success_rate = (success_count / total_selected) * 100
            logger.info(f"数据加载完成: 成功 {success_count}/{total_selected} 个指数 (成功率: {success_rate:.1f}%)")

            # 2. 执行动量轮动策略回测
            logger.info("开始执行动量轮动策略...")
            self.progress_dialog.setLabelText("执行动量轮动策略...")

            # 重置策略状态
            self.momentum_rotation_strategy.reset_state()

            # 创建时间序列
            all_dates = set()
            for data in indices_data.values():
                all_dates.update(data['date'])

            trading_dates = sorted(list(all_dates))
            if not trading_dates:
                QMessageBox.warning(self, "动量轮动策略", "没有找到有效的交易日期")
                self.progress_dialog.close()
                return

            # 组合净值序列
            portfolio_value = [initial_capital]
            portfolio_dates = [trading_dates[0]]
            current_positions = {}  # 当前持仓 {index_code: shares}
            current_cash = initial_capital

            # 交易记录
            trade_records = []
            rebalance_records = []

            # 逐日执行策略
            for i, current_date in enumerate(trading_dates[1:], 1):
                if self.progress_dialog.wasCanceled():
                    return

                try:
                    # 检查是否需要调仓
                    new_positions_weights = self.momentum_rotation_strategy.generate_rebalance_signal(
                        indices_data, current_date
                    )

                    if new_positions_weights is not None:
                        # ==================== 新的调仓逻辑开始 ====================
                        logger.info(f"调仓日期: {current_date.strftime('%Y-%m-%d')}")

                        # 1. 计算当前组合价值
                        current_portfolio_value = current_cash
                        for index_code, shares in current_positions.items():
                            if index_code in indices_data:
                                data_slice = indices_data[index_code]
                                price_data = data_slice[data_slice['date'] <= current_date]
                                if not price_data.empty:
                                    current_price = price_data.iloc[-1]['close']
                                    current_portfolio_value += shares * current_price

                        # 2. 识别持仓变化：计算需卖出、需持有、需买入的指数
                        current_holdings_set = set(current_positions.keys())
                        new_target_set = set(new_positions_weights.keys())

                        positions_to_sell = current_holdings_set - new_target_set
                        positions_to_hold = current_holdings_set.intersection(new_target_set)
                        positions_to_buy = new_target_set - current_holdings_set

                        logger.info(f"持有不变: {len(positions_to_hold)}个, 卖出: {len(positions_to_sell)}个, 买入: {len(positions_to_buy)}个")

                        # 3. 执行卖出：只卖出那些不再需要的持仓
                        for index_code in positions_to_sell:
                            shares = current_positions.get(index_code, 0)
                            if shares > 0 and index_code in indices_data:
                                data_slice = indices_data[index_code]
                                price_data = data_slice[data_slice['date'] <= current_date]
                                if not price_data.empty:
                                    sell_price = price_data.iloc[-1]['close']
                                    sell_amount = shares * sell_price
                                    commission = sell_amount * commission_rate
                                    current_cash += sell_amount - commission

                                    trade_records.append({
                                        'date': current_date, 'index_code': index_code, 'action': 'sell',
                                        'shares': shares, 'price': sell_price, 'amount': sell_amount,
                                        'commission': commission
                                    })
                                    # 从持仓字典中移除已卖出的股票
                                    del current_positions[index_code]

                        # 4. 执行买入：根据新的仓位计算逻辑，只买入新标的
                        num_held = len(positions_to_hold)
                        num_to_buy = len(positions_to_buy)

                        if num_to_buy > 0:
                            # 仓位计算的分母 (8 - 不动的指数数量)
                            denominator = 8 - num_held

                            if denominator > 0:
                                # 每个新增仓位的买入金额
                                amount_per_new_position = current_cash / denominator

                                for index_code in positions_to_buy:
                                    if index_code in indices_data:
                                        data_slice = indices_data[index_code]
                                        price_data = data_slice[data_slice['date'] <= current_date]
                                        if not price_data.empty:
                                            buy_price = price_data.iloc[-1]['close']

                                            # 使用新的金额计算股数，替换旧的 weight*portfolio_value 逻辑
                                            shares = int(amount_per_new_position / buy_price) if buy_price > 0 else 0

                                            if shares > 0:
                                                actual_amount = shares * buy_price
                                                commission = actual_amount * commission_rate
                                                total_cost = actual_amount + commission

                                                if current_cash >= total_cost:
                                                    current_cash -= total_cost
                                                    current_positions[index_code] = shares

                                                    trade_records.append({
                                                        'date': current_date, 'index_code': index_code, 'action': 'buy',
                                                        'shares': shares, 'price': buy_price, 'amount': actual_amount,
                                                        'commission': commission
                                                    })
                                                else:
                                                    logger.warning(f"现金不足，无法买入 {index_code}")
                            else:
                                logger.warning(f"调仓日 {current_date.strftime('%Y-%m-%d')}: 无法计算新仓位大小，因为 (8 - 持有数量) <= 0。跳过买入。")

                        # ==================== 新的调仓逻辑结束 ====================

                        # 记录调仓信息
                        rebalance_records.append({
                            'date': current_date,
                            'positions': new_positions_weights.copy(),
                            'portfolio_value': current_portfolio_value
                        })

                        # 更新策略状态
                        self.momentum_rotation_strategy.update_positions(new_positions_weights)

                    # 计算当日组合净值
                    daily_portfolio_value = current_cash
                    for index_code, shares in current_positions.items():
                        if index_code in indices_data:
                            data_slice = indices_data[index_code]
                            price_data = data_slice[data_slice['date'] <= current_date]
                            if not price_data.empty:
                                current_price = price_data.iloc[-1]['close']
                                daily_portfolio_value += shares * current_price

                    portfolio_value.append(daily_portfolio_value)
                    portfolio_dates.append(current_date)

                    # 更新进度
                    progress = 30 + int((i / len(trading_dates)) * 60)  # 策略执行占60%
                    self.progress_dialog.setValue(progress)

                    if i % 50 == 0:  # 每50天更新一次进度文本
                        QApplication.processEvents()

                except Exception as e:
                    logger.error(f"处理日期 {current_date} 时出错: {e}")
                    continue

            # 3. 整理结果
            self.progress_dialog.setLabelText("整理回测结果...")
            self.progress_dialog.setValue(90)

            # 创建组合净值曲线
            portfolio_df = pd.DataFrame({
                'date': portfolio_dates,
                'portfolio_value': portfolio_value
            })
            portfolio_df['returns'] = portfolio_df['portfolio_value'].pct_change()

            # 计算策略指标
            total_return = (portfolio_value[-1] - initial_capital) / initial_capital
            annual_return = total_return * 365 / (trading_dates[-1] - trading_dates[0]).days

            # 保存结果
            self.momentum_rotation_results = {
                'portfolio_curve': portfolio_df,
                'trade_records': trade_records,
                'rebalance_records': rebalance_records,
                'total_return': total_return,
                'annual_return': annual_return,
                'final_value': portfolio_value[-1],
                'strategy_info': self.momentum_rotation_strategy.get_strategy_info()
            }

            # 动量轮动策略不执行单指数回测，因为其结果对于组合策略是无意义的
            # 清空 multi_results 以避免在UI上显示陈旧或无关的数据
            self.multi_results = {}
            logger.info("动量轮动策略：已跳过不相关的单指数回测。")

            # 保存动量轮动组合净值
            self.portfolio_curve = portfolio_df

            # 检查是否勾选了自动导出
            if self.auto_export_checkbox.isChecked():
                self._auto_export_trade_details_to_excel()
                self.progress_dialog.setValue(100)
                self.progress_dialog.close()
                logger.info("动量轮动策略回测完成（已自动导出交易明细）")
            else:
                # 更新结果显示 - 不再调用_update_momentum_rotation_results，而是直接更新组合净值统计
                self._update_results_table()  # 显示各指数的单独回测结果
                self._update_trade_details_table()  # 显示动量轮动策略的交易明细
                self._update_portfolio_summary()  # 在组合净值统计中显示动量轮动结果
                self._draw_comparison_chart()

                self.progress_dialog.setValue(100)
                self.progress_dialog.close()

                logger.info("动量轮动策略回测完成")
                QMessageBox.information(self, "动量轮动策略", "回测完成！")

        except Exception as e:
            logger.error(f"动量轮动策略回测失败: {e}")
            QMessageBox.critical(self, "动量轮动策略", f"回测失败: {e}")
            if hasattr(self, 'progress_dialog'):
                self.progress_dialog.close()

    def _run_individual_backtests_for_momentum(self, selected_indices_info, start_date, end_date,
                                             initial_capital, commission_rate):
        """为动量轮动策略执行各指数的单独回测，用于汇总结果表格"""
        try:
            # 清空之前的结果
            self.multi_results = {}

            # 获取默认的买入卖出条件（用于单独回测）
            default_buy_conditions = [{"indicator1": "POSITION", "condition_type": "大于", "indicator2_or_value": "20", "is_value": True}]
            default_sell_conditions = [{"indicator1": "POSITION", "condition_type": "小于", "indicator2_or_value": "50", "is_value": True}]

            logger.info(f"开始执行 {len(selected_indices_info)} 个指数的单独回测...")

            for i, (index_code, index_name) in enumerate(selected_indices_info):
                try:
                    logger.info(f"回测指数 {index_code}-{index_name} ({i+1}/{len(selected_indices_info)})")

                    # 构造参数元组用于_backtest_single_index方法
                    index_data = (
                        index_code,
                        index_name,
                        start_date,
                        end_date,
                        initial_capital,
                        commission_rate,
                        default_buy_conditions,
                        default_sell_conditions,
                        [],  # weekly_conditions
                        False,  # weekly_conditions_enabled
                        ['POSITION'],  # needed_indicators
                        False  # use_next_open
                    )

                    # 使用现有的健壮单指数回测方法
                    result = self._backtest_single_index(index_data)

                    if result and result.get('success', False):
                        # 提取关键指标
                        trades = result.get('trades', [])
                        portfolio_values = result.get('portfolio_values', [])

                        if trades and portfolio_values:
                            # 计算基本指标
                            final_value = portfolio_values[-1] if portfolio_values else initial_capital
                            total_return = (final_value - initial_capital) / initial_capital
                            win_rate = len([t for t in trades if t.get('profit', 0) > 0]) / len(trades) if trades else 0

                            # 保存结果
                            self.multi_results[index_code] = {
                                'index_name': index_name,
                                'final_value': final_value,
                                'total_return': total_return,
                                'win_rate': win_rate,
                                'trade_count': len(trades),
                                'max_drawdown': result.get('max_drawdown', 0),
                                'success': True
                            }

                            logger.info(f"指数 {index_code} 回测完成: 收益率 {total_return:.2%}")
                        else:
                            logger.warning(f"指数 {index_code} 回测结果无效")
                    else:
                        logger.warning(f"指数 {index_code} 回测失败")

                except Exception as e:
                    logger.error(f"指数 {index_code} 回测出错: {e}")
                    continue

            logger.info(f"单独回测完成，成功 {len(self.multi_results)} 个指数")

        except Exception as e:
            logger.error(f"执行单独回测失败: {e}")

    def _run_serial_backtest(self, selected_indices_info, start_date, end_date, initial_capital,
                           commission_rate, buy_conditions, sell_conditions, 
                           weekly_conditions, weekly_conditions_enabled, needed_indicators, use_next_open, timeframe):
        """串行执行多指数回测（原有逻辑）"""
        try:
            num_indices = len(selected_indices_info)
            
            for index, (index_code, index_name) in enumerate(selected_indices_info):
                # 检查用户是否取消
                if self.progress_dialog.wasCanceled():
                    logger.info("用户取消了串行回测")
                    break
                    
                # 更新进度
                self.progress_dialog.setLabelText(f"正在回测 {index_code} - {index_name}... ({index+1}/{num_indices})")
                self.progress_dialog.setValue(index)
                QApplication.processEvents()
                
                # 使用相同的回测逻辑
                task_data = (index_code, index_name, start_date, end_date, initial_capital,
                           commission_rate, buy_conditions, sell_conditions, 
                           weekly_conditions, weekly_conditions_enabled, needed_indicators, use_next_open, timeframe)
                
                result = self._backtest_single_index(task_data)
                
                if result:
                    self.multi_results[index_code] = result
                    logger.info(f"串行回测完成: {index_code}")
                
                # 每处理5个指数后进行一次内存优化
                if (index + 1) % 5 == 0:
                    self._optimize_memory_usage()

        except Exception as e:
            logger.error(f"串行回测过程中出错: {str(e)}", exc_info=True)

    def _run_batched_backtest(self, selected_indices_info, start_date, end_date, initial_capital,
                              commission_rate, buy_conditions, sell_conditions,
                              weekly_conditions, weekly_conditions_enabled, needed_indicators, use_next_open, timeframe):
        """
        分批执行多指数回测，优化内存使用

        当指数数量超过 batch_size 时，自动分批处理：
        1. 每批回测 batch_size 个指数
        2. 完成后将完整结果保存到临时文件
        3. 内存中只保留统计摘要
        4. 继续下一批
        """
        import gc
        num_indices = len(selected_indices_info)
        # 新一轮回测：重置批次/摘要状态，避免复用旧数据导致混乱或额外占用内存
        self.results_summary = {}

        # 如果指数数量少于等于 batch_size，直接使用原有逻辑
        if num_indices <= self.batch_size:
            logger.info(f"指数数量 {num_indices} <= {self.batch_size}，使用常规模式")
            self._cleanup_temp_files()
            self.parallel_enabled = self.parallel_checkbox.isChecked()
            if self.parallel_enabled and num_indices > 1:
                self._run_parallel_backtest(selected_indices_info, start_date, end_date, initial_capital,
                                            commission_rate, buy_conditions, sell_conditions,
                                            weekly_conditions, weekly_conditions_enabled, needed_indicators, use_next_open, timeframe)
            else:
                self._run_serial_backtest(selected_indices_info, start_date, end_date, initial_capital,
                                          commission_rate, buy_conditions, sell_conditions,
                                          weekly_conditions, weekly_conditions_enabled, needed_indicators, use_next_open, timeframe)
            return

        # 分批处理模式
        logger.info(f"指数数量 {num_indices} > {self.batch_size}，启用分批处理模式")

        # 初始化临时结果目录
        self._cleanup_temp_files()  # 清理之前的临时文件
        self._init_temp_results_dir()
        self.results_summary = {}  # 重置统计摘要，避免跨次回测累积

        # 将指数分成批次
        batches = []
        for i in range(0, num_indices, self.batch_size):
            batch = selected_indices_info[i:i + self.batch_size]
            batches.append(batch)

        logger.info(f"共分成 {len(batches)} 个批次")
        completed_total = 0

        try:
            for batch_index, batch_indices in enumerate(batches):
                # 检查用户是否取消
                if self.progress_dialog.wasCanceled():
                    logger.info("用户取消了分批回测")
                    break

                batch_size_actual = len(batch_indices)
                logger.info(f"开始处理第 {batch_index + 1}/{len(batches)} 批，包含 {batch_size_actual} 个指数")

                # 更新进度对话框
                self.progress_dialog.setLabelText(
                    f"正在处理第 {batch_index + 1}/{len(batches)} 批 ({completed_total}/{num_indices})..."
                )
                QApplication.processEvents()

                # 临时存储本批次结果
                batch_results = {}
                self.multi_results = {}  # 清空之前的结果

                # 执行本批次回测
                self.parallel_enabled = self.parallel_checkbox.isChecked()
                if self.parallel_enabled and batch_size_actual > 1:
                    self._run_parallel_backtest(batch_indices, start_date, end_date, initial_capital,
                                                commission_rate, buy_conditions, sell_conditions,
                                                weekly_conditions, weekly_conditions_enabled, needed_indicators, use_next_open, timeframe)
                else:
                    self._run_serial_backtest(batch_indices, start_date, end_date, initial_capital,
                                              commission_rate, buy_conditions, sell_conditions,
                                              weekly_conditions, weekly_conditions_enabled, needed_indicators, use_next_open, timeframe)

                # 保存本批次的完整结果到临时文件
                batch_results = dict(self.multi_results)
                self._save_batch_results(batch_results, batch_index)

                # 将统计摘要保存到 results_summary（不含 equity_curve）
                for index_code, result in batch_results.items():
                    self.results_summary[index_code] = self._extract_summary(result)

                completed_total += len(batch_results)

                # 更新进度
                self.progress_dialog.setValue(completed_total)
                QApplication.processEvents()

                # 清理本批次的内存
                batch_results.clear()
                self.multi_results.clear()
                self.data_cache.clear()
                self.indicators_cache.clear()
                gc.collect()

                logger.info(f"第 {batch_index + 1} 批处理完成，已保存到临时文件，内存已清理")

            # 回测完成后，将统计摘要复制到 multi_results 供表格显示
            self.multi_results = self.results_summary
            logger.info(f"分批回测完成，共成功处理 {len(self.multi_results)} 个指数")

        except Exception as e:
            logger.error(f"分批回测过程中出错: {str(e)}", exc_info=True)
            raise

    def _run_multi_backtest(self):
        """执行多指数回测（支持并行处理）"""
        try:
            # 新一轮回测：清理组合净值缓存，避免复用旧结果
            self.portfolio_curve = None
            self.portfolio_metrics = None

            # 获取选中的指数（从左右两个表格获取）
            self.selected_indices = []
            selected_indices_info = []  # 存储选中的指数代码和名称

            # 分别收集默认指数和临时指数
            self.selected_default_indices = []
            self.selected_temp_indices = []
            selected_default_info = []
            selected_temp_info = []

            # 从左侧默认指数表格获取选中的指数
            for i in range(self.default_indices_table.rowCount()):
                checkbox = self.default_indices_table.cellWidget(i, 0)
                if isinstance(checkbox, QCheckBox) and checkbox.isChecked():
                    item_text = self.default_indices_table.item(i, 1).text()
                    parts = item_text.split(" - ", 1)
                    index_code = parts[0]
                    index_name = parts[1] if len(parts) > 1 else index_code
                    self.selected_indices.append(index_code)
                    selected_indices_info.append((index_code, index_name))
                    # 分别保存到默认指数列表
                    self.selected_default_indices.append(index_code)
                    selected_default_info.append((index_code, index_name))

            # 从右侧临时指数表格获取选中的指数
            for i in range(self.temp_indices_table.rowCount()):
                checkbox = self.temp_indices_table.cellWidget(i, 0)
                if isinstance(checkbox, QCheckBox) and checkbox.isChecked():
                    item_text = self.temp_indices_table.item(i, 1).text()
                    parts = item_text.split(" - ", 1)
                    index_code = parts[0]
                    index_name = parts[1] if len(parts) > 1 else index_code
                    self.selected_indices.append(index_code)
                    selected_indices_info.append((index_code, index_name))
                    # 分别保存到临时指数列表
                    self.selected_temp_indices.append(index_code)
                    selected_temp_info.append((index_code, index_name))
            
            if not self.selected_indices:
                QMessageBox.warning(self, "多指数回测", "请至少选择一个指数进行回测")
                return

            # 记录指数分类情况
            logger.info(f"选中的指数总计: {len(self.selected_indices)} 个")
            logger.info(f"默认指数: {len(self.selected_default_indices)} 个 - {self.selected_default_indices}")
            logger.info(f"临时指数: {len(self.selected_temp_indices)} 个 - {self.selected_temp_indices}")

            logger.debug(f"选中的指数: {self.selected_indices}")
            
            # 获取回测参数
            try:
                start_date_str = self.start_date_edit.text().strip()
                end_date_str = self.end_date_edit.text().strip()
                
                # 转换为日期对象进行验证
                start_date = pd.to_datetime(start_date_str)
                end_date = pd.to_datetime(end_date_str)
                
                if start_date >= end_date:
                    QMessageBox.warning(self, "多指数回测", "起始日期必须早于结束日期")
                    return
            except ValueError:
                QMessageBox.warning(self, "多指数回测", "请输入有效的日期格式 (YYYY-MM-DD)")
                return
            
            # 获取初始资金
            try:
                initial_capital = float(self.initial_capital_edit.text().strip())
                if initial_capital <= 0:
                    QMessageBox.warning(self, "多指数回测", "初始资金必须大于0")
                    return
            except ValueError:
                QMessageBox.warning(self, "多指数回测", "请输入有效的初始资金数值")
                return
            
            # 获取手续费率
            try:
                commission_rate = float(self.commission_edit.text().strip()) / 100  # 将百分比转换为小数
                if commission_rate < 0:
                    QMessageBox.warning(self, "多指数回测", "手续费率不能为负数")
                    return
            except ValueError:
                QMessageBox.warning(self, "多指数回测", "请输入有效的手续费率")
                return

            # 交易周期
            timeframe = self.timeframe_combo.currentData() or "daily"
            self.current_timeframe = timeframe

            # 预筛选：剔除没有对应数据文件的指数，避免大量报错/空回测
            available_codes = self._get_available_codes_for_timeframe(timeframe)
            if available_codes:
                original_selected = list(selected_indices_info)
                skipped_codes = [code for code, _ in original_selected if code not in available_codes]
                selected_indices_info = [(code, name) for code, name in original_selected if code in available_codes]

                # 同步更新已选列表（用于后续统计/组合/轮动）
                selected_codes_set = {code for code, _ in selected_indices_info}
                self.selected_indices = [code for code, _ in selected_indices_info]
                self.selected_default_indices = [code for code in self.selected_default_indices if code in selected_codes_set]
                self.selected_temp_indices = [code for code in self.selected_temp_indices if code in selected_codes_set]

                if skipped_codes:
                    kind = "周线" if timeframe == "weekly" else "日线"
                    sample = ", ".join(skipped_codes[:10])
                    suffix = " ..." if len(skipped_codes) > 10 else ""
                    msg = (
                        f"已跳过 {len(skipped_codes)} 个无{kind}数据的指数，将回测 {len(selected_indices_info)} 个。\n"
                        f"示例：{sample}{suffix}\n\n"
                        f"提示：请确认数据文件已下载/生成后再回测。"
                    )
                    logger.warning(msg)
                    QMessageBox.information(self, "回测提示", msg)

                if not selected_indices_info:
                    QMessageBox.warning(self, "多指数回测", "所选指数均无可用数据文件，请先更新数据后再回测")
                    return
            
            # 检查策略模式
            selected_strategy = self.strategy_combo.currentData()

            if selected_strategy == "momentum_rotation":
                if timeframe == "weekly":
                    QMessageBox.warning(self, "多指数回测", "动量轮动策略暂不支持周线交易，请选择日线周期")
                    return
                # 动量轮动策略模式
                if not self.momentum_rotation_strategy:
                    QMessageBox.warning(self, "多指数回测", "动量轮动策略未正确初始化")
                    return

                # 动量轮动策略使用特殊的回测逻辑
                logger.info("执行动量轮动策略回测")
                self._run_momentum_rotation_backtest(selected_indices_info, start_date, end_date,
                                                   initial_capital, commission_rate)
                return

            # 普通策略模式
            # 解析买入和卖出条件
            buy_conditions_text = self.buy_conditions.toPlainText()
            sell_conditions_text = self.sell_conditions.toPlainText()

            # 解析周线条件（如果启用）
            weekly_conditions_enabled = self.enable_weekly_conditions.isChecked()
            weekly_conditions_text = ""

            if weekly_conditions_enabled:
                weekly_conditions_text = self.weekly_conditions.toPlainText()
                if not weekly_conditions_text:
                    QMessageBox.warning(self, "多指数回测", "已启用周线条件但未输入周线条件")
                    return

            if not buy_conditions_text or not sell_conditions_text:
                QMessageBox.warning(self, "多指数回测", "请输入有效的买入和卖出条件")
                return
            
            # 设置进度对话框
            num_indices = len(selected_indices_info)
            self.progress_dialog = QProgressDialog(f"正在执行多指数回测...", "取消", 0, num_indices, self)
            self.progress_dialog.setWindowTitle("多指数回测进度")
            self.progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
            self.progress_dialog.setMinimumDuration(0)
            self.progress_dialog.setValue(0)
            self.progress_dialog.show()
            QApplication.processEvents()
            
            # 清空之前的结果
            self.multi_results = {}
            
            # 预解析交易条件（只解析一次，提高效率）
            try:
                buy_conditions = self.single_backtest_ui._parse_trading_conditions(buy_conditions_text)
                sell_conditions = self.single_backtest_ui._parse_trading_conditions(sell_conditions_text)
                
                # 解析周线条件
                weekly_conditions = []
                if weekly_conditions_enabled:
                    weekly_conditions = self.single_backtest_ui._parse_trading_conditions(weekly_conditions_text)
                
                # 提取所需指标（只提取日线指标，周线指标通过weekly_data_manager加载）
                daily_conditions_text = buy_conditions_text + "\n" + sell_conditions_text
                
                all_needed_indicators = self.single_backtest_ui._extract_indicators_from_conditions(
                    daily_conditions_text, ""
                )

                def _normalize_weekly_prefix(conditions):
                    normalized = []
                    for cond in conditions:
                        cond_copy = cond.copy()
                        ind1 = cond_copy.get('indicator1')
                        ind2 = cond_copy.get('indicator2_or_value')
                        if isinstance(ind1, str) and ind1.startswith('WEEKLY_'):
                            cond_copy['indicator1'] = ind1[7:]
                        if not cond_copy.get('is_value') and isinstance(ind2, str) and ind2.startswith('WEEKLY_'):
                            cond_copy['indicator2_or_value'] = ind2[7:]
                        normalized.append(cond_copy)
                    return normalized

                if timeframe == "weekly":
                    # 周线交易：不使用周线过滤，直接按周线指标交易
                    weekly_conditions_enabled = False
                    weekly_conditions = []
                    if self.enable_weekly_conditions.isChecked():
                        self.enable_weekly_conditions.setChecked(False)
                    buy_conditions = _normalize_weekly_prefix(buy_conditions)
                    sell_conditions = _normalize_weekly_prefix(sell_conditions)
                    needed_indicators = [
                        ind[7:] if ind.startswith('WEEKLY_') else ind for ind in all_needed_indicators
                    ]
                    weekly_indicators_needed = []
                    logger.info("周线交易模式：已移除WEEKLY_前缀并禁用周线过滤")
                else:
                    # 分离周线和日线指标 - 只保留日线指标用于计算
                    needed_indicators = [ind for ind in all_needed_indicators if not ind.startswith('WEEKLY_')]
                    weekly_indicators_needed = []
                    
                    if weekly_conditions_enabled and weekly_conditions_text:
                        # 从周线条件中提取周线指标（仅用于验证，实际加载由weekly_data_manager处理）
                        weekly_indicators_needed = self.single_backtest_ui._extract_indicators_from_conditions(
                            weekly_conditions_text, ""
                        )
                        logger.info(f"检测到周线指标需求: {weekly_indicators_needed}")
                
            except Exception as e:
                QMessageBox.warning(self, "多指数回测", f"解析交易条件失败: {str(e)}")
                return
            
            if not buy_conditions or not sell_conditions:
                QMessageBox.warning(self, "多指数回测", "交易条件无效")
                return
            
            if weekly_conditions_enabled and not weekly_conditions:
                QMessageBox.warning(self, "多指数回测", "周线条件无效")
                return
            
            # 成交方式：当日收盘 or 次日开盘
            use_next_open = self.use_next_open_checkbox.isChecked()

            # 取消分批回测：直接一次性回测全部选中指数
            try:
                self._cleanup_temp_files()
            except Exception:
                pass

            self.parallel_enabled = self.parallel_checkbox.isChecked()
            if self.parallel_enabled and num_indices > 1:
                self._run_parallel_backtest(selected_indices_info, start_date, end_date, initial_capital,
                                            commission_rate, buy_conditions, sell_conditions,
                                            weekly_conditions, weekly_conditions_enabled, needed_indicators, use_next_open, timeframe)
            else:
                self._run_serial_backtest(selected_indices_info, start_date, end_date, initial_capital,
                                          commission_rate, buy_conditions, sell_conditions,
                                          weekly_conditions, weekly_conditions_enabled, needed_indicators, use_next_open, timeframe)
            
            # 回测完成，处理结果
            self.progress_dialog.setValue(num_indices)
            self.progress_dialog.close()

            # 检查是否勾选了自动导出
            if self.auto_export_checkbox.isChecked():
                self._auto_export_trade_details_to_excel()
                successful_count = len(self.multi_results)
                total_count = len(self.selected_indices)
                logger.info(f"多指数回测执行完成（已自动导出交易明细），共回测 {successful_count}/{total_count} 个指数")
            else:
                # 更新结果表格和图表
                self._update_results_table()

                # 自动计算并保存组合净值数据（需要 equity_curve）
                has_equity_curve = any(
                    isinstance(result, dict) and result.get("equity_curve")
                    for result in self.multi_results.values()
                )
                if has_equity_curve and len(self.multi_results) >= 2:
                    self.portfolio_curve = self._calculate_portfolio_curve()
                    if self.portfolio_curve:
                        self.portfolio_metrics = self._calculate_portfolio_metrics(self.portfolio_curve)

                        # 计算轮动统计（如果启用）
                        if self.enable_rotation_stats.isChecked():
                            logger.info("开始计算轮动统计...")
                            self._calculate_rotation_statistics()

                        # 更新组合净值统计区域（包含轮动统计）
                        self._update_portfolio_summary()
                        # 更新日度收益对比表格
                        self._update_daily_comparison_table()
                        # 更新月度收益表格以包含组合数据
                        self._update_monthly_returns_table()
                        self._update_annual_returns_table()
                        logger.info("组合净值数据已自动计算并更新到统计区域中")
                else:
                    # batched 模式下通常不保留 equity_curve，避免后续计算触发大量内存占用
                    self.portfolio_curve = None
                    self.portfolio_metrics = None

                self._draw_comparison_chart()

                # 显示完成消息
                successful_count = len(self.multi_results)
                total_count = len(self.selected_indices)
                self.statusBar().showMessage(f"多指数回测完成，成功回测 {successful_count}/{total_count} 个指数", 3000)
                logger.info(f"多指数回测执行完成，共回测 {successful_count}/{total_count} 个指数")
            
        except Exception as e:
            error_msg = f"执行多指数回测时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            traceback.print_exc()
            QMessageBox.critical(self, "多指数回测错误", error_msg)
    
    def _on_backtest_finished(self):
        """所有回测任务完成后的处理"""
        # 此方法不再需要，已在_run_multi_backtest中直接处理结果
        pass


    def _update_results_table(self):
        """更新结果表格"""
        try:
            if not self.multi_results:
                # 在动量轮动模式下，multi_results为空是正常的，不应显示警告
                selected_strategy = self.strategy_combo.currentData()
                if selected_strategy != "momentum_rotation":
                    QMessageBox.warning(self, "结果更新", "没有有效的回测结果")
                self.results_table.setRowCount(0)  # 清空表格
                self._refresh_metric_cards([])
                return

            # 计算战胜概率数据
            logger.info("开始计算战胜概率数据...")
            is_weekly_mode = getattr(self, "current_timeframe", "daily") == "weekly"
            if is_weekly_mode:
                self.daily_win_probabilities = {}
                self.weekly_win_probabilities = {}
                self.monthly_win_probabilities = {}
                logger.info("周线模式：跳过日/周/月战胜概率计算")
            else:
                self.daily_win_probabilities = self._calculate_win_probability_daily()
                self.weekly_win_probabilities = self._calculate_win_probability_weekly()
                self.monthly_win_probabilities = self._calculate_win_probability_monthly()
            logger.info("战胜概率数据计算完成")

            # 记录表格和曲线的对应关系
            self.table_index_map = {}
            
            # 修改表格列标题，明确百分比和万元单位
            self.results_table.setHorizontalHeaderLabels([
                "指数代码", "指数名称", "最终资产(万)", "收益率(%)", "年化收益(%)",
                "指数绝对收益(%)", "最大回撤(%)", "胜率(%)", "交易次数", "盈利次数", "平均盈利(%)",
                "平均亏损(%)", "盈亏比", "预期盈利(%)", "索提诺比率", "最长新高修复时间(天)",
                "日度战胜概率(%)", "周度战胜概率(%)", "月度战胜概率(%)"
            ])
            
            # 暂时禁用排序，避免在填充数据时触发排序
            self.results_table.setSortingEnabled(False)
            
            # 直接使用所有结果，不再区分优质和普通结果
            all_results = []
            
            for index_code, result in self.multi_results.items():
                # 确保使用result中的index_name，而不是再次查询
                index_name = result.get('index_name', f"指数{index_code}")
                
                # 获取收益率作为默认排序标准
                total_return = result.get('total_return', 0)
                
                # 将所有结果添加到同一个列表
                all_results.append((index_code, result, total_return))
            
            # 默认按收益率排序，从高到低
            all_results.sort(key=lambda x: x[2], reverse=True)
            
            # 保存初始排序结果，用于重置
            self.initial_results = list(all_results)
            
            # 设置表格行数
            self.results_table.setRowCount(len(all_results))
            
            # 填充表格
            for row, (index_code, result, _) in enumerate(all_results):
                # 直接使用结果中的index_name，确保名称一致性
                index_name = result.get('index_name', f"指数{index_code}")
                final_portfolio = result.get('final_portfolio', 0)
                total_return = result.get('total_return', 0)
                annual_return = result.get('annual_return', 0)
                max_drawdown = result.get('max_drawdown', 0)
                win_rate = result.get('win_rate', 0)
                total_trades = result.get('total_trades', 0)
                winning_trades = result.get('winning_trades', 0)
                sortino_ratio = result.get('sortino_ratio', 0)
                
                # 提取交易统计信息
                trade_stats = result.get('trade_stats', {})
                avg_profit = trade_stats.get('avg_profit', 0)
                avg_loss = trade_stats.get('avg_loss', 0)
                profit_loss_ratio = trade_stats.get('profit_loss_ratio', 0)
                
                # 设置单元格内容，确保数值可以正确排序
                # 使用标准的字符串显示，而不是QTableWidgetItem的自动转换
                
                # 指数代码和名称
                code_item = QTableWidgetItem()
                code_item.setText(index_code)
                self.results_table.setItem(row, 0, code_item)
                
                name_item = QTableWidgetItem()
                name_item.setText(index_name)
                self.results_table.setItem(row, 1, name_item)
                
                # 最终资产 - 数值排序 (显示为万元)
                final_in_wan = final_portfolio / 10000
                final_item = NumericTableItem(final_in_wan, f"{final_in_wan:.2f}")
                self.results_table.setItem(row, 2, final_item)
                
                # 收益率 - 数值排序 (显示为百分比，不带%符号)
                return_percent = round(total_return * 100, 2)
                return_item = NumericTableItem(return_percent, f"{return_percent:.2f}")
                self.results_table.setItem(row, 3, return_item)
                
                # 年化收益 - 数值排序 (显示为百分比，不带%符号)
                annual_percent = round(annual_return * 100, 2)
                annual_item = NumericTableItem(annual_percent, f"{annual_percent:.2f}")
                self.results_table.setItem(row, 4, annual_item)
                
                # 指数绝对收益 - 数值排序 (显示为百分比，不带%符号)
                index_absolute_return = self._calculate_index_absolute_return(index_code, result)
                index_abs_percent = round(index_absolute_return * 100, 2)
                index_abs_item = NumericTableItem(index_abs_percent, f"{index_abs_percent:.2f}")
                self.results_table.setItem(row, 5, index_abs_item)
                
                # 最大回撤 - 数值排序 (显示为百分比，不带%符号)
                drawdown_percent = round(max_drawdown * 100, 2)
                drawdown_item = NumericTableItem(drawdown_percent, f"{drawdown_percent:.2f}")
                self.results_table.setItem(row, 6, drawdown_item)
                
                # 胜率 - 数值排序 (显示为百分比，不带%符号)
                winrate_percent = round(win_rate * 100, 2)
                winrate_item = NumericTableItem(winrate_percent, f"{winrate_percent:.2f}")
                self.results_table.setItem(row, 7, winrate_item)
                
                # 交易次数 - 数值排序 (显示为整数)
                trades_item = NumericTableItem(total_trades, f"{int(total_trades)}")
                self.results_table.setItem(row, 8, trades_item)
                
                # 盈利次数 - 数值排序 (显示为整数)
                wins_item = NumericTableItem(winning_trades, f"{int(winning_trades)}")
                self.results_table.setItem(row, 9, wins_item)
                
                # 平均盈利 - 数值排序 (显示为百分比，不带%符号)
                avg_profit = round(avg_profit, 2)
                avg_profit_item = NumericTableItem(avg_profit, f"{avg_profit:.2f}")
                self.results_table.setItem(row, 10, avg_profit_item)
                
                # 平均亏损 - 数值排序 (显示为百分比，不带%符号)
                avg_loss = round(avg_loss, 2)
                avg_loss_item = NumericTableItem(avg_loss, f"{avg_loss:.2f}")
                self.results_table.setItem(row, 11, avg_loss_item)
                
                # 盈亏比 - 数值排序 (保留两位小数)
                profit_loss_ratio = round(profit_loss_ratio, 2)
                pl_ratio_item = NumericTableItem(profit_loss_ratio, f"{profit_loss_ratio:.2f}")
                self.results_table.setItem(row, 12, pl_ratio_item)

                # 新增：计算并显示预期盈利
                expected_profit = (win_rate * avg_profit) - ((1 - win_rate) * abs(avg_loss))
                expected_profit_item = NumericTableItem(expected_profit, f"{expected_profit:.2f}")
                self.results_table.setItem(row, 13, expected_profit_item)

                # 索提诺比率 - 数值排序 (保留两位小数)
                sortino_ratio = round(sortino_ratio, 2)
                sortino_item = NumericTableItem(sortino_ratio, f"{sortino_ratio:.2f}")
                self.results_table.setItem(row, 14, sortino_item)

                # 最长新高修复时间 - 从equity_curve计算
                max_recovery_days = self._calculate_single_index_max_recovery_time(result)
                recovery_item = NumericTableItem(max_recovery_days, str(max_recovery_days))
                self.results_table.setItem(row, 15, recovery_item)

                # 战胜概率数据 - 需要在函数开始时计算
                # 日度战胜概率 (列16)
                daily_win_prob = self.daily_win_probabilities.get(index_code, {}).get('win_probability', 0)
                daily_item = NumericTableItem(daily_win_prob, f"{daily_win_prob:.2f}")
                self.results_table.setItem(row, 16, daily_item)

                # 周度战胜概率 (列17)
                weekly_win_prob = self.weekly_win_probabilities.get(index_code, {}).get('win_probability', 0)
                weekly_item = NumericTableItem(weekly_win_prob, f"{weekly_win_prob:.2f}")
                self.results_table.setItem(row, 17, weekly_item)

                # 月度战胜概率 (列18)
                monthly_win_prob = self.monthly_win_probabilities.get(index_code, {}).get('win_probability', 0)
                monthly_item = NumericTableItem(monthly_win_prob, f"{monthly_win_prob:.2f}")
                self.results_table.setItem(row, 18, monthly_item)

                # 为正收益和负收益添加颜色
                if total_return > 0:
                    return_item.setForeground(QColor('red'))
                elif total_return < 0:
                    return_item.setForeground(QColor('green'))
                
                if annual_return > 0:
                    annual_item.setForeground(QColor('red'))
                elif annual_return < 0:
                    annual_item.setForeground(QColor('green'))
                
                # 指数绝对收益颜色：正为红，负为绿
                if index_abs_percent > 0:
                    index_abs_item.setForeground(QColor('red'))
                elif index_abs_percent < 0:
                    index_abs_item.setForeground(QColor('green'))
                
                # 最大回撤为负值表现更好，所以颜色相反
                drawdown_item.setForeground(QColor('green'))
                
                # 胜率高于45%为好
                if win_rate > 0.45:
                    winrate_item.setForeground(QColor('red'))
                else:
                    winrate_item.setForeground(QColor('green'))
                
                # 平均盈利为红色
                avg_profit_item.setForeground(QColor('red'))
                
                # 平均亏损为绿色
                avg_loss_item.setForeground(QColor('green'))
                
                # 盈亏比大于1为好
                if profit_loss_ratio > 1:
                    pl_ratio_item.setForeground(QColor('red'))
                else:
                    pl_ratio_item.setForeground(QColor('green'))

                # 新增：预期盈利为正为好
                if expected_profit > 0:
                    expected_profit_item.setForeground(QColor('red'))
                else:
                    expected_profit_item.setForeground(QColor('green'))

                # 索提诺比率大于1为好
                if sortino_ratio > 1:
                    sortino_item.setForeground(QColor('red'))
                else:
                    sortino_item.setForeground(QColor('green'))
                
                # 保存指数代码和行的对应关系
                self.table_index_map[row] = index_code
            
            # 自动调整列宽
            self.results_table.resizeColumnsToContents()
            
            # 设置自定义排序委托
            header = self.results_table.horizontalHeader()
            try:
                # 尝试断开之前的连接
                header.sectionClicked.disconnect(self._on_header_clicked)
            except TypeError:
                # 如果之前没有连接，会出现TypeError，可以忽略
                pass
            header.sectionClicked.connect(self._on_header_clicked)
            
            # 重新启用排序功能
            self.results_table.setSortingEnabled(True)
            
            # 连接表格的选择变更信号
            self.results_table.itemSelectionChanged.connect(self._on_table_selection_changed)

            self._refresh_metric_cards([result for _, result, _ in all_results])

            # 更新交易明细表格
            self._update_trade_details_table()

            # 更新日度收益对比表格
            self._update_daily_comparison_table()

            # 更新月度收益表格
            self._update_monthly_returns_table()
            self._update_annual_returns_table()
            
        except Exception as e:
            logger.error(f"更新结果表格时出错: {str(e)}", exc_info=True)

    def _calculate_index_absolute_return(self, index_code, result):
        """计算指数在回测期间的绝对收益"""
        try:
            # 使用 equity_curve 中的 close_price 计算绝对收益（避免重复加载CSV、避免命名不一致导致找不到文件）
            equity_curve = (result or {}).get("equity_curve") or []
            if not equity_curve:
                return 0.0

            first_price = None
            last_price = None

            for entry in equity_curve:
                if not isinstance(entry, dict):
                    continue
                price = entry.get("close_price")
                if price is None:
                    price = entry.get("close")
                if price is None:
                    continue
                try:
                    price = float(price)
                except Exception:
                    continue
                if price <= 0:
                    continue
                if first_price is None:
                    first_price = price
                last_price = price

            if first_price is None or last_price is None or first_price == 0:
                return 0.0

            return (last_price - first_price) / first_price
            
        except Exception as e:
            logger.debug(f"计算指数 {index_code} 绝对收益时出错: {str(e)}", exc_info=True)
            return 0.0

    def _calculate_csi300_absolute_return(self, result):
        """专门计算沪深300指数的绝对收益"""
        try:
            # 从回测结果中获取回测期间
            if 'equity_curve' not in result or not result['equity_curve']:
                logger.debug("沪深300: 回测结果中没有equity_curve")
                return 0.0

            equity_curve = result['equity_curve']
            start_date = pd.to_datetime(equity_curve[0]['date'])
            end_date = pd.to_datetime(equity_curve[-1]['date'])
            logger.debug(f"沪深300: 回测期间 {start_date.date()} 到 {end_date.date()}")

            # 使用现有的_load_benchmark_data方法加载沪深300数据
            benchmark_data = self._load_benchmark_data()
            if benchmark_data is None:
                logger.debug("沪深300: 无法加载基准数据")
                return 0.0

            # 确保数据有收盘价列
            close_col = None
            for col in ['收盘', '收盘价', 'close', 'Close']:
                if col in benchmark_data.columns:
                    close_col = col
                    break

            if close_col is None:
                logger.debug("沪深300: 未找到收盘价列")
                return 0.0

            # 获取回测期间的起始和结束价格
            start_data = benchmark_data[benchmark_data.index <= start_date]
            end_data = benchmark_data[benchmark_data.index <= end_date]

            if start_data.empty or end_data.empty:
                logger.debug("沪深300: 回测期间没有对应的价格数据")
                return 0.0

            start_price = start_data.iloc[-1][close_col]
            end_price = end_data.iloc[-1][close_col]

            logger.debug(f"沪深300: 起始价格 {start_price}, 结束价格 {end_price}")

            # 计算绝对收益
            if start_price and end_price and start_price > 0:
                absolute_return = (end_price - start_price) / start_price
                logger.debug(f"沪深300: 绝对收益 {absolute_return:.4f} ({absolute_return*100:.2f}%)")
                return absolute_return
            else:
                logger.debug(f"沪深300: 价格数据无效 - start: {start_price}, end: {end_price}")
                return 0.0

        except Exception as e:
            logger.error(f"计算沪深300绝对收益时出错: {str(e)}", exc_info=True)
            return 0.0

    def _on_header_clicked(self, logical_index):
        """处理表头点击事件，确保排序考虑正负号"""
        try:
            # 获取当前排序顺序
            if self.results_table.horizontalHeader().sortIndicatorSection() == logical_index:
                # 如果点击的是当前排序列，则切换排序顺序
                order = self.results_table.horizontalHeader().sortIndicatorOrder()
                new_order = Qt.SortOrder.DescendingOrder if order == Qt.SortOrder.AscendingOrder else Qt.SortOrder.AscendingOrder
            else:
                # 默认使用升序
                new_order = Qt.SortOrder.AscendingOrder
            
            # 临时禁用排序
            self.results_table.setSortingEnabled(False)
            
            # 获取当前选中的指数代码（如果有）
            selected_index_code = None
            if self.results_table.selectedItems():
                row = self.results_table.selectedItems()[0].row()
                code_item = self.results_table.item(row, 0)
                if code_item:
                    selected_index_code = code_item.text()
            
            # 重置到初始状态
            all_results = list(self.initial_results)
            logger.debug(f"重置表格到初始状态，共 {len(all_results)} 行")
            
            # 提取排序列数据
            for i, (index_code, result, _) in enumerate(all_results):
                # 获取实际指标值
                if logical_index == 0:  # 指数代码
                    value = index_code
                elif logical_index == 1:  # 指数名称
                    value = result.get('index_name', f"指数{index_code}")
                elif logical_index == 2:  # 最终资产
                    value = result.get('final_portfolio', 0) / 10000
                elif logical_index == 3:  # 收益率
                    value = result.get('total_return', 0) * 100
                elif logical_index == 4:  # 年化收益
                    value = result.get('annual_return', 0) * 100
                elif logical_index == 5:  # 指数绝对收益
                    abs_return = self._calculate_index_absolute_return(index_code, result)
                    value = abs_return * 100
                elif logical_index == 6:  # 最大回撤
                    value = result.get('max_drawdown', 0) * 100
                elif logical_index == 7:  # 胜率
                    value = result.get('win_rate', 0) * 100
                elif logical_index == 8:  # 交易次数
                    value = result.get('total_trades', 0)
                elif logical_index == 9:  # 盈利次数
                    value = result.get('winning_trades', 0)
                elif logical_index == 10:  # 平均盈利
                    trade_stats = result.get('trade_stats', {})
                    value = trade_stats.get('avg_profit', 0)
                elif logical_index == 11:  # 平均亏损
                    trade_stats = result.get('trade_stats', {})
                    value = trade_stats.get('avg_loss', 0)
                elif logical_index == 12:  # 盈亏比
                    trade_stats = result.get('trade_stats', {})
                    value = trade_stats.get('profit_loss_ratio', 0)
                elif logical_index == 13:  # 预期盈利
                    trade_stats = result.get('trade_stats', {})
                    win_rate = result.get('win_rate', 0)
                    avg_profit = trade_stats.get('avg_profit', 0)
                    avg_loss = trade_stats.get('avg_loss', 0)
                    value = (win_rate * avg_profit) - ((1 - win_rate) * abs(avg_loss))
                elif logical_index == 14:  # 索提诺比率
                    value = result.get('sortino_ratio', 0)
                else:
                    value = 0
                
                all_results[i] = (index_code, result, value)
            
            # 按照指定列排序
            def sort_key(item):
                _, _, val = item
                # 处理None值
                if val is None:
                    return (True, 0)  # None值放在最后
                
                # 确保数值类型正确排序，包括负数
                if isinstance(val, (int, float)):
                    return (False, float(val))
                
                # 尝试将字符串转换为数值
                if isinstance(val, str):
                    try:
                        # 提取数字部分，保留数字、小数点和负号
                        numeric_str = ''.join(c for c in val if c.isdigit() or c in '.-')
                        if numeric_str:
                            return (False, float(numeric_str))
                    except (ValueError, TypeError):
                        # 如果转换失败，使用字符串排序
                        pass
                
                # 字符串类型
                return (False, str(val))
            
            # 根据排序顺序排序
            if new_order == Qt.SortOrder.AscendingOrder:
                all_results.sort(key=sort_key)
            else:
                all_results.sort(key=sort_key, reverse=True)
            
            # 清空表格，重新填充数据
            self.results_table.setRowCount(len(all_results))
            self.table_index_map.clear()
            
            for row, (index_code, result, _) in enumerate(all_results):
                # 使用和_update_results_table同样的逻辑填充表格
                index_name = result.get('index_name', f"指数{index_code}")
                final_portfolio = result.get('final_portfolio', 0)
                total_return = result.get('total_return', 0)
                annual_return = result.get('annual_return', 0)
                max_drawdown = result.get('max_drawdown', 0)
                win_rate = result.get('win_rate', 0)
                total_trades = result.get('total_trades', 0)
                winning_trades = result.get('winning_trades', 0)
                sortino_ratio = result.get('sortino_ratio', 0)
                
                # 提取交易统计信息
                trade_stats = result.get('trade_stats', {})
                avg_profit = trade_stats.get('avg_profit', 0)
                avg_loss = trade_stats.get('avg_loss', 0)
                profit_loss_ratio = trade_stats.get('profit_loss_ratio', 0)
                
                # 设置单元格内容
                # 指数代码和名称
                code_item = QTableWidgetItem()
                code_item.setText(index_code)
                self.results_table.setItem(row, 0, code_item)
                
                name_item = QTableWidgetItem()
                name_item.setText(index_name)
                self.results_table.setItem(row, 1, name_item)
                
                # 最终资产 - 数值排序 (显示为万元)
                final_in_wan = final_portfolio / 10000
                final_item = NumericTableItem(final_in_wan, f"{final_in_wan:.2f}")
                self.results_table.setItem(row, 2, final_item)
                
                # 收益率 - 数值排序 (显示为百分比，不带%符号)
                return_percent = round(total_return * 100, 2)
                return_item = NumericTableItem(return_percent, f"{return_percent:.2f}")
                self.results_table.setItem(row, 3, return_item)
                
                # 年化收益 - 数值排序 (显示为百分比，不带%符号)
                annual_percent = round(annual_return * 100, 2)
                annual_item = NumericTableItem(annual_percent, f"{annual_percent:.2f}")
                self.results_table.setItem(row, 4, annual_item)
                
                # 指数绝对收益 - 数值排序 (显示为百分比，不带%符号)
                index_absolute_return = self._calculate_index_absolute_return(index_code, result)
                index_abs_percent = round(index_absolute_return * 100, 2)
                index_abs_item = NumericTableItem(index_abs_percent, f"{index_abs_percent:.2f}")
                self.results_table.setItem(row, 5, index_abs_item)
                
                # 最大回撤 - 数值排序 (显示为百分比，不带%符号)
                drawdown_percent = round(max_drawdown * 100, 2)
                drawdown_item = NumericTableItem(drawdown_percent, f"{drawdown_percent:.2f}")
                self.results_table.setItem(row, 6, drawdown_item)
                
                # 胜率 - 数值排序 (显示为百分比，不带%符号)
                winrate_percent = round(win_rate * 100, 2)
                winrate_item = NumericTableItem(winrate_percent, f"{winrate_percent:.2f}")
                self.results_table.setItem(row, 7, winrate_item)
                
                # 交易次数 - 数值排序 (显示为整数)
                trades_item = NumericTableItem(total_trades, f"{int(total_trades)}")
                self.results_table.setItem(row, 8, trades_item)
                
                # 盈利次数 - 数值排序 (显示为整数)
                wins_item = NumericTableItem(winning_trades, f"{int(winning_trades)}")
                self.results_table.setItem(row, 9, wins_item)
                
                # 平均盈利 - 数值排序 (显示为百分比，不带%符号)
                avg_profit = round(avg_profit, 2)
                avg_profit_item = NumericTableItem(avg_profit, f"{avg_profit:.2f}")
                self.results_table.setItem(row, 10, avg_profit_item)
                
                # 平均亏损 - 数值排序 (显示为百分比，不带%符号)
                avg_loss = round(avg_loss, 2)
                avg_loss_item = NumericTableItem(avg_loss, f"{avg_loss:.2f}")
                self.results_table.setItem(row, 11, avg_loss_item)
                
                # 盈亏比 - 数值排序 (保留两位小数)
                profit_loss_ratio = round(profit_loss_ratio, 2)
                pl_ratio_item = NumericTableItem(profit_loss_ratio, f"{profit_loss_ratio:.2f}")
                self.results_table.setItem(row, 12, pl_ratio_item)

                # 新增：计算并显示预期盈利
                expected_profit = (win_rate * avg_profit) - ((1 - win_rate) * abs(avg_loss))
                expected_profit_item = NumericTableItem(expected_profit, f"{expected_profit:.2f}")
                self.results_table.setItem(row, 13, expected_profit_item)

                # 索提诺比率 - 数值排序 (保留两位小数)
                sortino_ratio = round(sortino_ratio, 2)
                sortino_item = NumericTableItem(sortino_ratio, f"{sortino_ratio:.2f}")
                self.results_table.setItem(row, 14, sortino_item)

                # 最长新高修复时间 - 从equity_curve计算
                max_recovery_days = self._calculate_single_index_max_recovery_time(result)
                recovery_item = NumericTableItem(max_recovery_days, str(max_recovery_days))
                self.results_table.setItem(row, 15, recovery_item)

                # 战胜概率数据 - 需要在函数开始时计算
                # 日度战胜概率 (列16)
                daily_win_prob = self.daily_win_probabilities.get(index_code, {}).get('win_probability', 0)
                daily_item = NumericTableItem(daily_win_prob, f"{daily_win_prob:.2f}")
                self.results_table.setItem(row, 16, daily_item)

                # 周度战胜概率 (列17)
                weekly_win_prob = self.weekly_win_probabilities.get(index_code, {}).get('win_probability', 0)
                weekly_item = NumericTableItem(weekly_win_prob, f"{weekly_win_prob:.2f}")
                self.results_table.setItem(row, 17, weekly_item)

                # 月度战胜概率 (列18)
                monthly_win_prob = self.monthly_win_probabilities.get(index_code, {}).get('win_probability', 0)
                monthly_item = NumericTableItem(monthly_win_prob, f"{monthly_win_prob:.2f}")
                self.results_table.setItem(row, 18, monthly_item)

                # 为正收益和负收益添加颜色
                if total_return > 0:
                    return_item.setForeground(QColor('red'))
                elif total_return < 0:
                    return_item.setForeground(QColor('green'))
                
                if annual_return > 0:
                    annual_item.setForeground(QColor('red'))
                elif annual_return < 0:
                    annual_item.setForeground(QColor('green'))
                
                # 指数绝对收益颜色：正为红，负为绿
                if index_abs_percent > 0:
                    index_abs_item.setForeground(QColor('red'))
                elif index_abs_percent < 0:
                    index_abs_item.setForeground(QColor('green'))
                
                # 最大回撤为负值表现更好，所以颜色相反
                drawdown_item.setForeground(QColor('green'))
                
                # 胜率高于45%为好
                if win_rate > 0.45:
                    winrate_item.setForeground(QColor('red'))
                else:
                    winrate_item.setForeground(QColor('green'))
                
                # 平均盈利为红色
                avg_profit_item.setForeground(QColor('red'))
                
                # 平均亏损为绿色
                avg_loss_item.setForeground(QColor('green'))
                
                # 盈亏比大于1为好
                if profit_loss_ratio > 1:
                    pl_ratio_item.setForeground(QColor('red'))
                else:
                    pl_ratio_item.setForeground(QColor('green'))

                # 新增：预期盈利为正为好
                if expected_profit > 0:
                    expected_profit_item.setForeground(QColor('red'))
                else:
                    expected_profit_item.setForeground(QColor('green'))

                # 索提诺比率大于1为好
                if sortino_ratio > 1:
                    sortino_item.setForeground(QColor('red'))
                else:
                    sortino_item.setForeground(QColor('green'))
                
                # 保存指数代码和行的对应关系
                self.table_index_map[row] = index_code
            
            # 记录排序后的映射关系，用于调试
            logger.debug("排序后的行与指数代码映射:")
            for row, code in self.table_index_map.items():
                logger.debug(f"行 {row} -> 指数代码 {code}")
            
            # 设置排序指示器
            self.results_table.horizontalHeader().setSortIndicator(logical_index, new_order)
            
            # 重新启用排序
            self.results_table.setSortingEnabled(True)
            self._refresh_metric_cards([result for _, result, _ in all_results])
            
            # 如果之前有选中的指数，尝试重新选中
            if selected_index_code:
                found_row = -1
                for row, code in self.table_index_map.items():
                    if code == selected_index_code:
                        found_row = row
                        break
                
                if found_row >= 0:
                    # 重新连接表格选择变更信号
                    try:
                        self.results_table.itemSelectionChanged.disconnect(self._on_table_selection_changed)
                    except TypeError:
                        pass  # 如果未连接，忽略错误
                    
                    # 选择找到的行
                    self.results_table.selectRow(found_row)
                    self.results_table.itemSelectionChanged.connect(self._on_table_selection_changed)
                    
                    # 高亮对应的曲线
                    self._highlight_curve_by_index_code(selected_index_code)
            
        except Exception as e:
            logger.error(f"处理表头点击事件时出错: {str(e)}", exc_info=True)
            import traceback
            traceback.print_exc()
    
    def _move_table_row(self, source_row, target_row, apply_mapping=True):
        """移动表格行从源行到目标行
        
        参数:
            source_row: 源行号
            target_row: 目标行号
            apply_mapping: 是否应用映射更新（在批量移动中应设为False）
        """
        if source_row == target_row:
            return
            
        # 存储源行数据
        row_data = []
        if apply_mapping:
            source_index_code = self.table_index_map.get(source_row)
        else:
            # 直接从表格获取指数代码
            code_item = self.results_table.item(source_row, 0)
            source_index_code = code_item.text() if code_item else None
        
        for col in range(self.results_table.columnCount()):
            if col == 0:  # 复选框列
                checkbox = self.results_table.cellWidget(source_row, col)
                checked = None
                if isinstance(checkbox, QCheckBox):
                    checked = checkbox.isChecked()
                row_data.append((col, None, checked))
            else:
                item = self.results_table.item(source_row, col)
                if item:
                    row_data.append((col, item.clone(), None))
                else:
                    row_data.append((col, None, None))
        
        # 从下到上移动
        if source_row > target_row:
            # 简化逻辑：直接移动中间的行
            for row in range(source_row, target_row, -1):
                # 更新表格内容
                for col in range(self.results_table.columnCount()):
                    if col == 0:  # 复选框列
                        checkbox_above = self.results_table.cellWidget(row-1, col)
                        checkbox = self.results_table.cellWidget(row, col)
                        if isinstance(checkbox_above, QCheckBox) and isinstance(checkbox, QCheckBox):
                            checkbox.setChecked(checkbox_above.isChecked())
                    else:
                        item_above = self.results_table.item(row-1, col)
                        if item_above:
                            self.results_table.setItem(row, col, item_above.clone())
                        else:
                            self.results_table.setItem(row, col, None)
        
        # 从上到下移动
        else:
            # 简化逻辑：直接移动中间的行
            for row in range(source_row, target_row):
                # 更新表格内容
                for col in range(self.results_table.columnCount()):
                    if col == 0:  # 复选框列
                        checkbox_below = self.results_table.cellWidget(row+1, col)
                        checkbox = self.results_table.cellWidget(row, col)
                        if isinstance(checkbox_below, QCheckBox) and isinstance(checkbox, QCheckBox):
                            checkbox.setChecked(checkbox_below.isChecked())
                    else:
                        item_below = self.results_table.item(row+1, col)
                        if item_below:
                            self.results_table.setItem(row, col, item_below.clone())
                        else:
                            self.results_table.setItem(row, col, None)
        
        # 恢复源行数据到目标行
        for col, item, checked in row_data:
            if col == 0:  # 复选框列
                checkbox = self.results_table.cellWidget(target_row, col)
                if isinstance(checkbox, QCheckBox):
                    checkbox.setChecked(checked)
            else:
                if item:
                    self.results_table.setItem(target_row, col, item)
                else:
                    self.results_table.setItem(target_row, col, None)
        
        # 设置目标行对应的指数代码
        if apply_mapping and source_index_code:
            self.table_index_map[target_row] = source_index_code
    
    def _on_table_selection_changed(self):
        """处理表格选择变更事件，联动图表高亮显示对应曲线"""
        try:
            # 获取当前选中的行
            selected_items = self.results_table.selectedItems()
            if not selected_items:
                return
                
            # 获取选中行的行号
            row = selected_items[0].row()
            
            # 直接从表格中获取指数代码（第一列）
            index_code_item = self.results_table.item(row, 0)
            if not index_code_item:
                logger.warning(f"行 {row} 的指数代码项为空")
                return
                
            index_code = index_code_item.text()
            
            # 备用方法：从映射中获取指数代码
            if not index_code and row in self.table_index_map:
                index_code = self.table_index_map[row]
                
            if not index_code:
                logger.warning(f"无法获取行 {row} 的指数代码")
                return
                
            logger.info(f"表格选择变更: 行={row}, 指数代码={index_code}")
                
            # 找到对应的曲线并高亮显示
            self._highlight_curve_by_index_code(index_code)
            
        except Exception as e:
            logger.error(f"处理表格选择变更时出错: {str(e)}", exc_info=True)
    
    def _highlight_curve_by_index_code(self, index_code):
        """根据指数代码高亮显示对应的曲线"""
        try:
            # 确保有效的指数代码
            if not index_code:
                logger.warning("高亮曲线时收到空的指数代码")
                return
                
            logger.info(f"尝试高亮指数代码: {index_code}")
                
            # 查找对应的曲线
            target_line = None
            for line, info in self.line_index_map.items():
                if info['code'] == index_code:
                    target_line = line
                    logger.info(f"找到对应曲线，指数名称: {info['name']}")
                    break
            
            if not target_line:
                logger.warning(f"未找到指数代码 {index_code} 对应的曲线")
                return
                
            # 更新信息文本
            info = self.line_index_map[target_line]
            self.info_text.set_text(f"指数: {info['code']} - {info['name']}\n收益率: {info['return']:.2f}%")
            self.info_text.set_visible(True)
            
            # 高亮显示选中的曲线
            for line in self.line_index_map:
                if line == target_line:
                    line.set_linewidth(3.0)  # 加粗选中的曲线
                    line.set_alpha(1.0)      # 选中的曲线完全不透明
                else:
                    line.set_linewidth(1.0)  # 其他曲线正常宽度
                    line.set_alpha(0.5)      # 其他曲线半透明
            
            # 更新表格选择（先查询，后更新）
            found_row = -1
            
            # 首先尝试通过表格中第一列的指数代码查找
            for row in range(self.results_table.rowCount()):
                code_item = self.results_table.item(row, 0)
                if code_item and code_item.text() == index_code:
                    found_row = row
                    logger.debug(f"通过指数代码 {index_code} 找到行 {row}")
                    break
            
            # 如果没找到，尝试使用映射关系
            if found_row < 0:
                for row, code in self.table_index_map.items():
                    if code == index_code:
                        found_row = row
                        logger.debug(f"通过映射关系找到指数 {index_code} 在行 {row}")
                        break
            
            if found_row >= 0:
                # 获取当前选中行
                current_row = -1
                if self.results_table.selectedItems():
                    current_row = self.results_table.selectedItems()[0].row()
                    
                # 如果找到了对应行并且与当前选中行不同
                if found_row != current_row:
                    # 取消现有选择
                    self.results_table.clearSelection()
                    # 确保行可见
                    self.results_table.scrollToItem(self.results_table.item(found_row, 0))
                    # 选择新行 - 不触发信号以避免循环
                    self.results_table.itemSelectionChanged.disconnect(self._on_table_selection_changed)
                    self.results_table.selectRow(found_row)
                    self.results_table.itemSelectionChanged.connect(self._on_table_selection_changed)
            else:
                logger.warning(f"无法在表格中找到指数代码 {index_code} 对应的行")
            
            # 更新图表
            self.canvas.draw()
        except Exception as e:
            logger.error(f"高亮显示曲线时出错: {str(e)}", exc_info=True)


    def _draw_comparison_chart(self):
        """绘制多指数收益曲线，简化控制区，凸显主图。"""
        try:
            self.fig.patch.set_facecolor("#ffffff")
            combined_results: dict[str, dict] = {}

            # 内存优化：限制绘制的曲线数量
            MAX_CHART_LINES = 30  # 最多绘制30条曲线
            total_indices = len(self.multi_results) if self.multi_results else 0
            chart_limited = False

            if self.multi_results:
                # 如果指数数量超过限制，只选择收益最好的前N个进行绘制
                if total_indices > MAX_CHART_LINES:
                    chart_limited = True
                    logger.info(f"指数数量 {total_indices} 超过绘图限制 {MAX_CHART_LINES}，只绘制收益最好的前 {MAX_CHART_LINES} 个")

                    # 按收益率排序，选择前N个
                    sorted_indices = sorted(
                        self.multi_results.items(),
                        key=lambda x: x[1].get('total_return', 0) if x[1] else 0,
                        reverse=True
                    )[:MAX_CHART_LINES]

                    for code, result in sorted_indices:
                        combined_results[code] = result
                else:
                    # 指数数量在限制内，使用全部
                    combined_results.update(self.multi_results)

            if hasattr(self, 'momentum_rotation_results'):
                momentum_data = self.momentum_rotation_results
                portfolio_df = momentum_data['portfolio_curve']
                equity_curve = [
                    {'date': row['date'], 'portfolio_value': row['portfolio_value']}
                    for _, row in portfolio_df.iterrows()
                ]
                combined_results['动量轮动策略'] = {
                    'equity_curve': equity_curve,
                    'index_name': '动量轮动策略',
                    'total_return': momentum_data.get('total_return', 0)
                }

            # 分批回测模式下，self.multi_results 可能只有 results_summary（不含 equity_curve）
            # 图表需要 equity_curve，因此只对本次要绘制的指数按需加载完整曲线，避免一次性加载全部结果。
            missing_equity_codes = [
                code for code, result in combined_results.items()
                if code in (self.multi_results or {})
                and isinstance(result, dict)
                and not result.get("equity_curve")
            ]
            if missing_equity_codes:
                loaded = self._load_equity_curves_for_indices(missing_equity_codes)
                for code, result in loaded.items():
                    combined_results[code] = result

            has_portfolio_curve = (
                hasattr(self, 'portfolio_curve')
                and self.portfolio_curve is not None
                and len(self.portfolio_curve) > 0
                and (len(self.multi_results) >= 2 or 'PORTFOLIO' in combined_results)
            )

            if not combined_results and not has_portfolio_curve:
                self.fig.clear()
                self.chart_ax = self.fig.add_subplot(111)
                self.chart_ax.set_facecolor("#f9fafb")
                self.chart_ax.text(
                    0.5, 0.5, "暂无数据，运行回测后查看",
                    ha='center', va='center', color="#94a3b8", fontsize=14
                )
                self.chart_ax.set_axis_off()
                self.canvas.draw()
                if hasattr(self, "chart_meta_label"):
                    self.chart_meta_label.setText("回测区间：--")
                self.line_index_map = {}
                self.original_chart_data = {}
                return

            self.fig.clear()
            # 使用更宽松的布局
            self.fig.set_constrained_layout(False)
            
            # 设置专业配色 (Seaborn 'deep' 风格或者是自定义的冷色调)
            # 蓝色, 橙色, 绿色, 红色, 紫色, 棕色, 粉色, 灰色, 黄绿色, 青色
            colors = ['#4c72b0', '#dd8452', '#55a868', '#c44e52', '#8172b3', 
                      '#937860', '#da8bc3', '#8c8c8c', '#ccb974', '#64b5cd']
            
            chart_ax = self.fig.add_subplot(111)
            chart_ax.set_facecolor("#f9fafb")
            chart_ax.set_prop_cycle(color=colors)
            
            # 优化网格线
            chart_ax.grid(True, linestyle=':', alpha=0.6, color='#e2e8f0')
            chart_ax.set_axisbelow(True) # 网格线在图层下方
            
            # 移除顶部和右侧边框
            chart_ax.spines['top'].set_visible(False)
            chart_ax.spines['right'].set_visible(False)
            chart_ax.spines['left'].set_color('#cbd5e1')
            chart_ax.spines['bottom'].set_color('#cbd5e1')
            
            chart_ax.axhline(y=1.0, color='#64748b', linestyle='--', alpha=0.5, linewidth=1)

            self.chart_ax = chart_ax
            self.line_index_map = {}
            self.original_chart_data = {}
            self.selected_index_code = None
            self.annotation = None

            all_trading_dates_set = set()
            combined_draw_data = {}
            for index_code, result in combined_results.items():
                equity_curve = result.get('equity_curve', [])
                if not equity_curve:
                    continue
                dates_raw = [entry['date'] for entry in equity_curve]
                values_raw = [entry['portfolio_value'] for entry in equity_curve]
                if not dates_raw or len(dates_raw) != len(values_raw):
                    continue
                dates = pd.to_datetime(dates_raw)
                all_trading_dates_set.update(dates)
                combined_draw_data[index_code] = {
                    "dates": dates,
                    "values": values_raw,
                    "name": result.get('index_name', f"指数{index_code}"),
                    "return": result.get('total_return', 0) * 100,
                }

            if has_portfolio_curve:
                portfolio_dates = [pd.to_datetime(entry['date']) for entry in self.portfolio_curve]
                portfolio_values = [entry['portfolio_value'] for entry in self.portfolio_curve]
                if portfolio_dates and portfolio_values and len(portfolio_dates) == len(portfolio_values):
                    all_trading_dates_set.update(portfolio_dates)
                    combined_draw_data['PORTFOLIO'] = {
                        "dates": pd.to_datetime(portfolio_dates),
                        "values": portfolio_values,
                        "name": "投资组合(等权重)",
                        "return": None,
                    }

            all_trading_dates = sorted(list(all_trading_dates_set))
            date_to_index_map = {date: i for i, date in enumerate(all_trading_dates)}

            for index_code, data in combined_draw_data.items():
                dates = pd.to_datetime(data["dates"])
                raw_values = data["values"]
                if len(dates) == 0 or len(dates) != len(raw_values):
                    continue

                initial_value = raw_values[0] if raw_values[0] != 0 else 1.0
                normalized_values = [value / initial_value for value in raw_values]

                df = pd.DataFrame({"date": dates, "value": normalized_values}).sort_values("date")
                df.set_index("date", inplace=True)

                x_values = [date_to_index_map[date] for date in df.index]

                is_portfolio = index_code == 'PORTFOLIO'
                
                # 投资组合使用醒目的红色，其他使用配色盘
                line_color = '#dc2626' if is_portfolio else None
                line_width = 2.5 if is_portfolio else 1.5
                line_alpha = 1.0 if is_portfolio else 0.7
                z_order = 10 if is_portfolio else 2
                
                line, = chart_ax.plot(
                    x_values,
                    df['value'].values,
                    picker=5,
                    color=line_color,
                    linewidth=line_width,
                    alpha=line_alpha,
                    zorder=z_order
                )

                self.line_index_map[line] = {
                    'code': index_code,
                    'name': data["name"],
                    'return': data["return"] if data["return"] is not None else (df['value'].values[-1] - 1) * 100,
                    'dates': df.index.tolist(),
                    'values': df['value'].tolist(),
                    'x_values': x_values
                }

                self.original_chart_data[index_code] = {
                    'code': index_code,
                    'name': data["name"],
                    'return': self.line_index_map[line]['return'],
                    'dates': df.index.tolist(),
                    'values': df['value'].tolist(),
                    'x_values': x_values,
                    'color': line.get_color()
                }

            self._format_chart_xaxis(all_trading_dates)
            
            # 标题左对齐，加粗
            chart_ax.set_title('多指数回测收益对比', loc='left', pad=20, fontsize=14, fontweight='bold', color='#1e293b')
            chart_ax.set_xlabel('') # 移除X轴标签，日期已经很明显了
            chart_ax.set_ylabel('归一化收益 (初始=1)', color='#64748b')
            chart_ax.tick_params(axis='both', colors='#64748b')

            self.info_text = chart_ax.text(
                0.02, 0.95, '', transform=chart_ax.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='#e2e8f0'),
                fontsize=10, color='#334155'
            )
            self.info_text.set_visible(False)

            self.fig.canvas.mpl_connect('pick_event', self._on_pick)
            self.zoom_id = self.fig.canvas.mpl_connect('draw_event', self._on_draw_event)
            self.toolbar.update()
            self.canvas.draw()

            meta_parts = []
            start_str = self.start_date_edit.text().strip()
            end_str = self.end_date_edit.text().strip()
            if start_str and end_str:
                meta_parts.append(f"回测区间：{start_str} – {end_str}")
            if total_indices:
                meta_parts.append(f"指数：{total_indices}")
                trades_total = int(sum((res or {}).get("total_trades", 0) or 0 for res in self.multi_results.values()))
                if trades_total:
                    meta_parts.append(f"总交易：{trades_total}")
            if chart_limited:
                meta_parts.append(f"显示：收益前{MAX_CHART_LINES}")
            meta_parts.append(f"曲线数：{len(self.line_index_map)}")
            if hasattr(self, "chart_meta_label"):
                self.chart_meta_label.setText(" · ".join(meta_parts))

            self.statusBar().showMessage("提示: 主图支持点选高亮，右上角按钮可重置/调整视图", 4000)

        except Exception as e:
            logger.error(f"绘制对比图表时出错: {str(e)}", exc_info=True)
            traceback.print_exc()

    def _format_chart_xaxis(self, all_dates: list):
        """统一处理X轴刻度与标签密度。"""
        if not all_dates or not hasattr(self, "chart_ax"):
            return

        index_date_map = {i: date for i, date in enumerate(all_dates)}

        def date_formatter(x, pos):
            idx = int(round(x))
            if idx in index_date_map:
                try:
                    return index_date_map[idx].strftime('%Y-%m-%d')
                except Exception:
                    return ""
            return ""

        total_days = len(all_dates)
        if total_days <= 20:
            tick_interval = 1
        elif total_days <= 60:
            tick_interval = 5
        elif total_days <= 120:
            tick_interval = 10
        elif total_days <= 250:
            tick_interval = 20
        elif total_days <= 500:
            tick_interval = 40
        else:
            tick_interval = 60

        self.chart_ax.xaxis.set_major_locator(MultipleLocator(tick_interval))
        self.chart_ax.xaxis.set_major_formatter(FuncFormatter(date_formatter))
        self.chart_ax.set_xlim(-0.5, len(all_dates) - 0.5)

        for label in self.chart_ax.get_xticklabels():
            label.set_rotation(30)
            label.set_ha("right")

        try:
            self.fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.2)
        except Exception as adjust_err:
            logger.debug(f"调整布局时出错: {adjust_err}")
    
    def _open_chart_in_new_window(self):
        """在新窗口中放大显示图表"""
        try:
            if not self.multi_results and not hasattr(self, 'momentum_rotation_results'):
                QMessageBox.information(self, "放大查看", "当前没有可显示的回测结果")
                return
            
            # 创建新窗口
            chart_window = QDialog(self)
            chart_window.setWindowTitle("收益曲线对比 - 交互式放大查看")
            chart_window.setModal(False)  # 允许同时操作主窗口
            chart_window.setStyleSheet("background-color: #ffffff;")
            
            # 设置窗口大小为屏幕的85%
            screen = QApplication.primaryScreen()
            screen_size = screen.size()
            window_width = int(screen_size.width() * 0.85)
            window_height = int(screen_size.height() * 0.85)
            chart_window.resize(window_width, window_height)
            
            # 居中显示
            chart_window.move(
                int((screen_size.width() - window_width) / 2),
                int((screen_size.height() - window_height) / 2)
            )
            
            # 创建主布局
            main_layout = QHBoxLayout(chart_window)
            
            # 创建水平分割器
            splitter = QSplitter(Qt.Orientation.Horizontal)
            
            # 创建左侧指数选择面板
            left_panel = self._create_index_selection_panel(chart_window)
            
            # 创建右侧图表面板
            right_panel = self._create_chart_panel(chart_window)
            
            # 添加到分割器
            splitter.addWidget(left_panel)
            splitter.addWidget(right_panel)
            
            # 设置分割器比例：左侧20%，右侧80%
            splitter.setSizes([int(window_width * 0.2), int(window_width * 0.8)])
            
            # 添加到主布局
            main_layout.addWidget(splitter)
            
            # 存储窗口引用和控件，用于后续交互
            chart_window.left_panel = left_panel
            chart_window.right_panel = right_panel
            chart_window.splitter = splitter
            
            # 初始化图表数据
            self._initialize_enhanced_chart(chart_window)
            
            # 显示窗口
            chart_window.show()
            
        except Exception as e:
            logger.error(f"打开放大图表窗口时出错: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "错误", f"无法打开放大窗口: {str(e)}")
    
    def _create_index_selection_panel(self, parent_window):
        """创建指数选择面板"""
        try:
            # 创建左侧面板
            left_widget = QWidget()
            left_widget.setStyleSheet("background-color: #ffffff;")
            left_layout = QVBoxLayout(left_widget)
            
            # 标题
            title_label = QLabel("选择显示的指数")
            title_label.setStyleSheet("font-weight: bold; font-size: 14px; color: #333;")
            left_layout.addWidget(title_label)
            
            # 全选/取消全选按钮
            buttons_layout = QHBoxLayout()
            select_all_btn = QPushButton("全选")
            select_all_btn.setStyleSheet("padding: 4px 8px; font-size: 12px;")
            deselect_all_btn = QPushButton("全不选")  
            deselect_all_btn.setStyleSheet("padding: 4px 8px; font-size: 12px;")
            
            buttons_layout.addWidget(select_all_btn)
            buttons_layout.addWidget(deselect_all_btn)
            left_layout.addLayout(buttons_layout)
            
            # 创建指数列表
            index_list = QListWidget()
            index_list.setStyleSheet("""
                QListWidget {
                    border: 1px solid #ddd;
                    border-radius: 4px;
                    background-color: white;
                    font-size: 12px;
                }
                QListWidget::item {
                    padding: 4px;
                    border-bottom: 1px solid #eee;
                }
                QListWidget::item:selected {
                    background-color: #e3f2fd;
                    color: #1976d2;
                }
            """)
            
            # 收集所有指数信息
            index_items = []
            
            # 添加普通指数
            for index_code in sorted(self.multi_results.keys()):
                result = self.multi_results[index_code]
                index_name = result.get('index_name', index_code)
                return_rate = result.get('total_return', 0) * 100
                max_drawdown = result.get('max_drawdown', 0) * 100
                
                # 创建复选框项
                item_widget = QWidget()
                item_layout = QHBoxLayout(item_widget)
                item_layout.setContentsMargins(5, 2, 5, 2)
                
                checkbox = QCheckBox()
                checkbox.setChecked(True)  # 默认全部选中
                checkbox.setProperty('index_code', index_code)
                checkbox.setProperty('item_type', 'index')
                
                label = QLabel(f"{index_code}\n{index_name}\n收益率: {return_rate:.2f}% | 最大回撤: {max_drawdown:.2f}%")
                label.setStyleSheet("font-size: 10px; color: #555;")
                label.setWordWrap(True)
                
                item_layout.addWidget(checkbox)
                item_layout.addWidget(label)
                item_layout.addStretch()
                
                # 添加到列表
                list_item = QListWidgetItem()
                # 设置足够的高度来显示3行信息，增加高度以容纳回撤信息
                list_item.setSizeHint(QSize(item_widget.sizeHint().width(), 70))
                index_list.addItem(list_item)
                index_list.setItemWidget(list_item, item_widget)
                
                index_items.append((checkbox, index_code, 'index'))
            
            # 添加投资组合
            if hasattr(self, 'portfolio_curve') and self.portfolio_curve is not None and len(self.portfolio_curve) > 0 and self.portfolio_metrics:
                portfolio_return = self.portfolio_metrics.get('total_return', 0) * 100
                portfolio_drawdown = self.portfolio_metrics.get('max_drawdown', 0) * 100
                
                # 创建组合复选框项
                portfolio_widget = QWidget()
                portfolio_layout = QHBoxLayout(portfolio_widget)
                portfolio_layout.setContentsMargins(5, 2, 5, 2)
                
                portfolio_checkbox = QCheckBox()
                portfolio_checkbox.setChecked(True)
                portfolio_checkbox.setProperty('index_code', 'PORTFOLIO')
                portfolio_checkbox.setProperty('item_type', 'portfolio')
                
                portfolio_label = QLabel(f"PORTFOLIO\n投资组合(等权重)\n收益率: {portfolio_return:.2f}% | 最大回撤: {portfolio_drawdown:.2f}%")
                portfolio_label.setStyleSheet("font-size: 10px; color: #d32f2f; font-weight: bold;")
                portfolio_label.setWordWrap(True)
                
                portfolio_layout.addWidget(portfolio_checkbox)
                portfolio_layout.addWidget(portfolio_label)
                portfolio_layout.addStretch()
                
                # 添加到列表顶部
                portfolio_item = QListWidgetItem()
                # 设置足够的高度来显示3行信息，增加高度以容纳回撤信息
                portfolio_item.setSizeHint(QSize(portfolio_widget.sizeHint().width(), 70))
                index_list.insertItem(0, portfolio_item)
                index_list.setItemWidget(portfolio_item, portfolio_widget)
                
                index_items.insert(0, (portfolio_checkbox, 'PORTFOLIO', 'portfolio'))
            
            left_layout.addWidget(index_list)
            
            # 信息标签
            info_label = QLabel("提示：取消勾选可隐藏对应曲线")
            info_label.setStyleSheet("font-size: 10px; color: #666; margin-top: 5px;")
            left_layout.addWidget(info_label)
            
            # 存储控件引用到parent_window
            parent_window.index_list = index_list
            parent_window.index_items = index_items
            parent_window.select_all_btn = select_all_btn
            parent_window.deselect_all_btn = deselect_all_btn
            
            return left_widget
            
        except Exception as e:
            logger.error(f"创建指数选择面板时出错: {str(e)}", exc_info=True)
            # 即使失败，也要设置默认属性以防止后续错误
            parent_window.index_list = None
            parent_window.index_items = []
            parent_window.select_all_btn = None
            parent_window.deselect_all_btn = None
            return QWidget()  # 返回空的widget以防止崩溃
    
    def _create_chart_panel(self, parent_window):
        """创建图表面板"""
        try:
            # 创建右侧面板
            right_widget = QWidget()
            right_layout = QVBoxLayout(right_widget)
            
            # 创建新的Figure和Canvas
            new_fig = Figure(figsize=(12, 8), facecolor="#ffffff")
            new_canvas = FigureCanvas(new_fig)
            
            # 添加导航工具栏
            new_toolbar = NavigationToolbar(new_canvas, parent_window)
            
            # 添加到布局
            right_layout.addWidget(new_toolbar)
            right_layout.addWidget(new_canvas)
            
            # 创建底部信息栏
            info_frame = QWidget()
            info_frame.setStyleSheet("background-color: #ffffff; border-top: 1px solid #e5e7eb; padding: 5px;")
            info_layout = QHBoxLayout(info_frame)
            
            # 选中曲线信息标签
            selected_info_label = QLabel("点击曲线查看详细信息")
            selected_info_label.setStyleSheet("font-size: 12px; color: #555;")
            
            # 重置按钮
            reset_view_btn = QPushButton("重置视图")
            reset_view_btn.setStyleSheet("""
                QPushButton {
                    background-color: #ff9800;
                    color: white;
                    border: none;
                    padding: 4px 12px;
                    border-radius: 3px;
                    font-size: 11px;
                }
                QPushButton:hover {
                    background-color: #f57f17;
                }
            """)
            
            info_layout.addWidget(selected_info_label)
            info_layout.addStretch()
            info_layout.addWidget(reset_view_btn)
            
            right_layout.addWidget(info_frame)
            
            # 存储控件引用到parent_window
            parent_window.new_fig = new_fig
            parent_window.new_canvas = new_canvas
            parent_window.new_toolbar = new_toolbar
            parent_window.selected_info_label = selected_info_label
            parent_window.reset_view_btn = reset_view_btn
            parent_window.info_frame = info_frame
            
            return right_widget
            
        except Exception as e:
            logger.error(f"创建图表面板时出错: {str(e)}", exc_info=True)
            # 即使失败，也要设置默认属性以防止后续错误
            parent_window.new_fig = Figure()
            parent_window.new_canvas = None
            parent_window.new_toolbar = None
            parent_window.selected_info_label = None
            parent_window.reset_view_btn = None
            parent_window.info_frame = None
            return QWidget()  # 返回空的widget以防止崩溃
    
    def _initialize_enhanced_chart(self, chart_window):
        """初始化增强图表的交互功能"""
        try:
            # 初始化图表数据
            self._update_enhanced_chart_display(chart_window)
            
            # 连接复选框变化事件
            if hasattr(chart_window, 'index_items') and chart_window.index_items:
                for checkbox, index_code, item_type in chart_window.index_items:
                    checkbox.stateChanged.connect(
                        lambda state, window=chart_window: self._on_checkbox_changed(window)
                    )
            
            # 连接全选/取消全选按钮
            if hasattr(chart_window, 'select_all_btn') and chart_window.select_all_btn:
                chart_window.select_all_btn.clicked.connect(
                    lambda: self._on_select_all_enhanced_chart(chart_window, True)
                )
            if hasattr(chart_window, 'deselect_all_btn') and chart_window.deselect_all_btn:
                chart_window.deselect_all_btn.clicked.connect(
                    lambda: self._on_select_all_enhanced_chart(chart_window, False)
                )
            
            # 连接重置按钮
            if hasattr(chart_window, 'reset_view_btn') and chart_window.reset_view_btn:
                chart_window.reset_view_btn.clicked.connect(
                    lambda: self._on_reset_enhanced_chart(chart_window)
                )
            
            # 连接图表点击事件
            if hasattr(chart_window, 'new_canvas') and chart_window.new_canvas:
                chart_window.new_canvas.mpl_connect('pick_event', 
                    lambda event: self._on_enhanced_chart_pick(event, chart_window))
                
                # 连接鼠标移动事件（悬停信息）
                chart_window.new_canvas.mpl_connect('motion_notify_event',
                    lambda event: self._on_enhanced_chart_hover(event, chart_window))
            
        except Exception as e:
            logger.error(f"初始化增强图表时出错: {str(e)}", exc_info=True)
    
    def _update_enhanced_chart_display(self, chart_window):
        """更新增强图表显示"""
        try:
            # 清空图表
            chart_window.new_fig.clear()
            chart_window.new_fig.set_tight_layout(False)

            # 创建上下两幅图：上方净值曲线，下方仓位曲线
            gs = chart_window.new_fig.add_gridspec(nrows=2, ncols=1, height_ratios=[3.2, 1.0], hspace=0.05)
            equity_ax = chart_window.new_fig.add_subplot(gs[0, 0])
            position_ax = chart_window.new_fig.add_subplot(gs[1, 0], sharex=equity_ax)

            chart_window.equity_ax = equity_ax
            chart_window.position_ax = position_ax

            equity_ax.set_facecolor("#ffffff")
            position_ax.set_facecolor("#ffffff")

            # 添加基准线和网格（净值）
            equity_ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
            equity_ax.grid(True, alpha=0.3)
            equity_ax.tick_params(axis='x', labelbottom=False)

            # 仓位副图基础样式
            position_ax.grid(True, axis='y', alpha=0.2)
            position_ax.set_ylim(-0.02, 1.02)
            position_ax.set_ylabel('仓位(%)', fontsize=11)
            position_ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0%}"))
            position_ax.set_xlabel('交易日期', fontsize=12)
            
            # 存储曲线映射关系
            chart_window.line_index_map = {}
            
            # 获取选中的指数
            selected_indices = []
            if hasattr(chart_window, 'index_items') and chart_window.index_items:
                for checkbox, index_code, item_type in chart_window.index_items:
                    if checkbox.isChecked():
                        selected_indices.append((index_code, item_type))
            
            if not selected_indices:
                equity_ax.text(
                    0.5, 0.5, '请至少选择一个指数进行显示',
                    ha='center', va='center', transform=equity_ax.transAxes,
                    fontsize=16, color='gray'
                )
                self._update_enhanced_position_subplot(chart_window, None)
                chart_window.new_canvas.draw()
                return
            
            # 绘制选中的曲线
            colors = ['blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
            color_idx = 0
            
            for index_code, item_type in selected_indices:
                if index_code == 'PORTFOLIO' and hasattr(self, 'original_chart_data') and 'PORTFOLIO' in self.original_chart_data:
                    # 绘制组合净值曲线
                    data = self.original_chart_data['PORTFOLIO']
                    line, = equity_ax.plot(
                        data['x_values'], 
                        data['values'], 
                        label=data['name'],
                        color='red',
                        linewidth=3,
                        alpha=0.9,
                        picker=5
                    )
                    
                    # 保存映射关系
                    chart_window.line_index_map[line] = {
                        'code': 'PORTFOLIO',
                        'name': data['name'],
                        'return': data['return'],
                        'dates': data['dates'],
                        'values': data['values'],
                        'x_values': data['x_values'],
                        'color': 'red'
                    }
                    
                elif index_code in self.original_chart_data:
                    # 绘制普通指数曲线
                    data = self.original_chart_data[index_code]
                    color = colors[color_idx % len(colors)]
                    color_idx += 1
                    
                    line, = equity_ax.plot(
                        data['x_values'], 
                        data['values'], 
                        label=f"{index_code} - {data['name']}",
                        color=color,
                        linewidth=1.5,
                        alpha=0.8,
                        picker=5
                    )
                    
                    # 保存映射关系
                    chart_window.line_index_map[line] = {
                        'code': index_code,
                        'name': data['name'],
                        'return': data['return'],
                        'dates': data['dates'],
                        'values': data['values'],
                        'x_values': data['x_values'],
                        'color': color
                    }
            
            # 设置图表标题和标签
            equity_ax.set_title('多指数回测收益对比 - 交互式查看', fontsize=16, pad=20)
            equity_ax.set_ylabel('归一化收益（初始值=1）', fontsize=12)
            
            # 设置X轴日期格式
            if chart_window.line_index_map:
                # 基于 x_values->dates 构建映射，保证与绘制数据一致
                index_to_date = {}
                for line_info in chart_window.line_index_map.values():
                    dates = line_info.get('dates') or []
                    x_values = line_info.get('x_values') or []
                    for x, date in zip(x_values, dates):
                        try:
                            index_to_date[int(round(x))] = pd.to_datetime(date)
                        except Exception:
                            continue

                if index_to_date:
                    def format_date(x, pos):
                        try:
                            idx = int(round(x))
                            date = index_to_date.get(idx)
                            return date.strftime('%Y-%m') if date is not None else ''
                        except Exception:
                            return ''

                    # 应用格式化器与刻度
                    position_ax.xaxis.set_major_formatter(FuncFormatter(format_date))
                    min_x = min(index_to_date.keys())
                    max_x = max(index_to_date.keys())
                    tick_positions = np.linspace(min_x, max_x, min(8, len(index_to_date)))
                    position_ax.set_xticks(tick_positions)
                    position_ax.tick_params(axis='x', rotation=45)
            
            # 添加图例
            if chart_window.line_index_map:
                equity_ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10)
                chart_window.new_fig.subplots_adjust(left=0.08, right=0.75, bottom=0.18, top=0.9, hspace=0.08)
            
            # 默认高亮投资组合曲线
            self._set_default_portfolio_highlight(chart_window)
            if not getattr(chart_window, 'selected_index_code', None):
                self._update_enhanced_position_subplot(chart_window, None)
            
            # 刷新画布
            if hasattr(chart_window, 'new_canvas') and chart_window.new_canvas:
                chart_window.new_canvas.draw()
            
        except Exception as e:
            logger.error(f"更新增强图表显示时出错: {str(e)}", exc_info=True)
    
    def _set_default_portfolio_highlight(self, chart_window):
        """默认高亮投资组合曲线"""
        try:
            if not hasattr(chart_window, 'line_index_map') or not chart_window.line_index_map:
                return
            
            # 查找投资组合曲线
            portfolio_line = None
            portfolio_info = None
            
            for line, info in chart_window.line_index_map.items():
                if info['code'] == 'PORTFOLIO':
                    portfolio_line = line
                    portfolio_info = info
                    break
            
            if portfolio_line and portfolio_info:
                # 高亮投资组合曲线，降低其他曲线显示度
                for line, info in chart_window.line_index_map.items():
                    if info['code'] == 'PORTFOLIO':
                        # 高亮投资组合曲线
                        line.set_linewidth(4)
                        line.set_alpha(1.0)
                    else:
                        # 降低其他曲线的显示度
                        line.set_linewidth(1)
                        line.set_alpha(0.4)
                
                # 更新信息显示
                return_value = portfolio_info['return']
                info_text = f"默认选中: {portfolio_info['name']} | 收益率: {return_value:.2f}% | 类型: 投资组合"
                
                if hasattr(chart_window, 'selected_info_label') and chart_window.selected_info_label:
                    chart_window.selected_info_label.setText(info_text)

                chart_window.selected_index_code = 'PORTFOLIO'
                self._update_enhanced_position_subplot(chart_window, 'PORTFOLIO')
                
                logger.debug("默认高亮投资组合曲线完成")
            
        except Exception as e:
            logger.error(f"设置默认投资组合高亮时出错: {str(e)}", exc_info=True)

    def _extract_position_series_from_equity_curve(self, equity_curve):
        """从单指数equity_curve中提取每日仓位(0~1)序列。"""
        if not equity_curve:
            return None

        dates = []
        ratios = []

        for entry in equity_curve:
            try:
                date = entry.get('date')
                portfolio_value = entry.get('portfolio_value')
                if portfolio_value is None:
                    continue

                position_value = entry.get('position_value')
                if position_value is None and entry.get('cash') is not None:
                    position_value = portfolio_value - entry.get('cash')
                if position_value is None and entry.get('position') is not None and entry.get('close_price') is not None:
                    position_value = entry.get('position') * entry.get('close_price')

                if position_value is None:
                    continue

                ratio = float(position_value) / float(portfolio_value) if float(portfolio_value) != 0 else 0.0
                dates.append(pd.to_datetime(date).normalize())
                ratios.append(ratio)
            except Exception:
                continue

        if not dates:
            return None

        series = pd.Series(ratios, index=dates)
        series = series[~series.index.duplicated(keep='last')].sort_index()
        return series.clip(lower=0.0, upper=1.0)

    def _ensure_enhanced_position_cache(self, chart_window):
        """为放大窗口准备仓位序列缓存（含PORTFOLIO平均仓位）。"""
        if hasattr(chart_window, 'position_series_cache') and isinstance(chart_window.position_series_cache, dict):
            return

        position_series_cache = {}
        for index_code, result in (self.multi_results or {}).items():
            equity_curve = (result or {}).get('equity_curve', [])
            series = self._extract_position_series_from_equity_curve(equity_curve)
            if series is not None and not series.empty:
                position_series_cache[index_code] = series

        if position_series_cache:
            try:
                df = pd.DataFrame(position_series_cache)
                position_series_cache['PORTFOLIO'] = df.mean(axis=1, skipna=True)
            except Exception:
                # PORTFOLIO仓位不是必须项，失败时忽略
                pass

        chart_window.position_series_cache = position_series_cache

    def _update_enhanced_position_subplot(self, chart_window, index_code):
        """更新放大窗口底部的仓位副图。"""
        position_ax = getattr(chart_window, 'position_ax', None)
        if position_ax is None:
            return

        # 仅清理绘图元素，避免破坏与主图共享的X轴设置（兼容不同matplotlib版本）
        for artist in list(getattr(position_ax, "lines", [])):
            try:
                artist.remove()
            except Exception:
                pass
        for artist in list(getattr(position_ax, "collections", [])):
            try:
                artist.remove()
            except Exception:
                pass
        for artist in list(getattr(position_ax, "texts", [])):
            try:
                artist.remove()
            except Exception:
                pass
        position_ax.set_facecolor("#ffffff")
        position_ax.grid(True, axis='y', alpha=0.2)
        position_ax.set_ylim(-0.02, 1.02)
        position_ax.set_ylabel('仓位(%)', fontsize=11)
        position_ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0%}"))
        position_ax.set_xlabel('交易日期', fontsize=12)

        if not index_code or not hasattr(chart_window, 'line_index_map') or not chart_window.line_index_map:
            position_ax.text(
                0.5, 0.5, '点击上方曲线查看每日仓位',
                ha='center', va='center', transform=position_ax.transAxes,
                fontsize=12, color='gray'
            )
            return

        # 找到对应曲线的信息，用于对齐x轴与颜色
        line_info = None
        for info in chart_window.line_index_map.values():
            if info.get('code') == index_code:
                line_info = info
                break

        if not line_info:
            position_ax.text(
                0.5, 0.5, '暂无仓位数据',
                ha='center', va='center', transform=position_ax.transAxes,
                fontsize=12, color='gray'
            )
            return

        self._ensure_enhanced_position_cache(chart_window)
        series = getattr(chart_window, 'position_series_cache', {}).get(index_code)

        if series is None or series.empty:
            position_ax.text(
                0.5, 0.5, '暂无仓位数据',
                ha='center', va='center', transform=position_ax.transAxes,
                fontsize=12, color='gray'
            )
            return

        dates = [pd.to_datetime(d).normalize() for d in (line_info.get('dates') or [])]
        x_values = line_info.get('x_values') or []
        if not dates or not x_values or len(dates) != len(x_values):
            position_ax.text(
                0.5, 0.5, '暂无仓位数据',
                ha='center', va='center', transform=position_ax.transAxes,
                fontsize=12, color='gray'
            )
            return

        aligned = series.reindex(dates).astype(float)
        aligned = aligned.ffill().fillna(0.0).clip(0.0, 1.0)

        color = line_info.get('color') or ('red' if index_code == 'PORTFOLIO' else 'tab:blue')
        try:
            position_ax.fill_between(x_values, 0, aligned.values, step='post', alpha=0.18, color=color)
        except Exception:
            # fill_between在极端情况下可能失败（例如数据类型异常），不影响主展示
            pass
        position_ax.step(x_values, aligned.values, where='post', linewidth=1.2, color=color)
    
    def _on_checkbox_changed(self, chart_window):
        """处理复选框状态变化"""
        self._update_enhanced_chart_display(chart_window)
    
    def _on_select_all_enhanced_chart(self, chart_window, select_all):
        """处理全选/取消全选"""
        if hasattr(chart_window, 'index_items') and chart_window.index_items:
            for checkbox, index_code, item_type in chart_window.index_items:
                checkbox.setChecked(select_all)
            self._update_enhanced_chart_display(chart_window)
    
    def _on_reset_enhanced_chart(self, chart_window):
        """重置增强图表视图"""
        try:
            # 重置所有曲线的显示状态
            if hasattr(chart_window, 'line_index_map'):
                for line in chart_window.line_index_map.keys():
                    if chart_window.line_index_map[line]['code'] == 'PORTFOLIO':
                        line.set_linewidth(3)
                        line.set_alpha(0.9)
                    else:
                        line.set_linewidth(1.5)
                        line.set_alpha(0.8)
                
                # 清除选中状态信息
                chart_window.selected_info_label.setText("点击曲线查看详细信息")
                chart_window.selected_index_code = None
                self._update_enhanced_position_subplot(chart_window, None)
                
                # 刷新画布
                chart_window.new_canvas.draw()
                
        except Exception as e:
            logger.error(f"重置增强图表时出错: {str(e)}", exc_info=True)
    
    def _on_enhanced_chart_pick(self, event, chart_window):
        """处理增强图表的曲线点击事件"""
        try:
            if not hasattr(chart_window, 'line_index_map'):
                return
                
            artist = event.artist
            if artist not in chart_window.line_index_map:
                return
            
            # 获取点击的曲线信息
            line_info = chart_window.line_index_map[artist]
            index_code = line_info['code']
            index_name = line_info['name']
            return_value = line_info['return']
            
            # 重置所有曲线的显示状态
            for line, info in chart_window.line_index_map.items():
                if info['code'] == index_code:
                    # 高亮选中的曲线
                    if info['code'] == 'PORTFOLIO':
                        line.set_linewidth(4)
                        line.set_alpha(1.0)
                    else:
                        line.set_linewidth(3)
                        line.set_alpha(1.0)
                else:
                    # 降低其他曲线的显示度
                    if info['code'] == 'PORTFOLIO':
                        line.set_linewidth(2)
                        line.set_alpha(0.4)
                    else:
                        line.set_linewidth(1)
                        line.set_alpha(0.4)
            
            # 更新信息显示
            if index_code == 'PORTFOLIO':
                info_text = f"选中: {index_name} | 收益率: {return_value:.2f}% | 类型: 投资组合"
            else:
                info_text = f"选中: {index_code} - {index_name} | 收益率: {return_value:.2f}%"
            
            chart_window.selected_info_label.setText(info_text)
            chart_window.selected_index_code = index_code
            self._update_enhanced_position_subplot(chart_window, index_code)
            
            # 刷新画布
            if hasattr(chart_window, 'new_canvas') and chart_window.new_canvas:
                chart_window.new_canvas.draw()
            
        except Exception as e:
            logger.error(f"处理增强图表点击事件时出错: {str(e)}", exc_info=True)
    
    def _on_enhanced_chart_hover(self, event, chart_window):
        """处理增强图表的鼠标悬停事件"""
        try:
            # 这里可以添加悬停时的详细信息显示
            # 暂时保留为简单实现，避免过于复杂
            pass
            
        except Exception as e:
            logger.error(f"处理增强图表悬停事件时出错: {str(e)}", exc_info=True)
    
    def _copy_chart_data_to_new_window(self, new_fig, new_canvas):
        """复制图表数据到新窗口"""
        try:
            # 清空新图表
            new_fig.clear()
            new_fig.set_tight_layout(False)
            
            # 创建新的图表轴
            new_ax = new_fig.add_subplot(111)
            new_fig.patch.set_facecolor("#ffffff")
            new_ax.set_facecolor("#ffffff")
            new_ax.set_position([0.1, 0.15, 0.8, 0.75])
            
            # 复制原始图表数据
            if hasattr(self, 'original_chart_data') and self.original_chart_data:
                # 添加基准线
                new_ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
                new_ax.grid(True, alpha=0.3)
                
                # 绘制每个指数的曲线
                colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
                color_idx = 0
                
                for index_code, data in self.original_chart_data.items():
                    if index_code == 'PORTFOLIO':
                        # 绘制组合净值曲线（红色粗线）
                        line, = new_ax.plot(
                            data['x_values'], 
                            data['values'], 
                            label=data['name'],
                            color='red',
                            linewidth=3,
                            alpha=0.9
                        )
                    elif index_code in self.multi_results:
                        result = self.multi_results[index_code]
                        index_name = result.get('index_name', index_code)

                        # 绘制指数曲线
                        color = colors[color_idx % len(colors)]
                        line, = new_ax.plot(
                            data['x_values'],
                            data['values'],
                            label=f"{index_code} - {index_name}",
                            color=color,
                            linewidth=1.5,
                            alpha=0.8
                        )

                        color_idx += 1
                    elif index_code == '动量轮动策略':
                        # 绘制动量轮动策略曲线
                        color = 'red'
                        line, = new_ax.plot(
                            data['x_values'],
                            data['values'],
                            label='动量轮动策略',
                            color=color,
                            linewidth=2.5,
                            alpha=0.9
                        )

                        # 动量轮动策略调仓点标记已移除
                
                # 设置图表标题和标签
                new_ax.set_title('多指数回测收益对比 - 放大查看', fontsize=16, pad=20)
                new_ax.set_xlabel('交易日期', fontsize=14)
                new_ax.set_ylabel('归一化收益（初始值=1）', fontsize=14)
                
                # 添加图例，放在图表外部
                new_ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
                
                # 调整布局以适应图例
                new_fig.subplots_adjust(left=0.1, right=0.75, bottom=0.15, top=0.9)
                
            # 刷新画布
            new_canvas.draw()
            
        except Exception as e:
            logger.error(f"复制图表数据到新窗口时出错: {str(e)}", exc_info=True)
    
    def _apply_date_range(self, event=None):
        """应用用户输入的日期范围"""
        try:
            if not hasattr(self, 'original_chart_data') or not self.original_chart_data:
                return

            self._clear_previous_highlight()

            start_date_str = self.start_date_edit.text().strip()
            end_date_str = self.end_date_edit.text().strip()
            try:
                start_date = pd.to_datetime(start_date_str)
                end_date = pd.to_datetime(end_date_str)
                if start_date >= end_date:
                    self.statusBar().showMessage("错误: 起始日期必须早于结束日期", 5000)
                    return
            except ValueError:
                self.statusBar().showMessage("错误: 日期格式无效，请使用YYYY-MM-DD格式", 5000)
                return

            filtered_curves = {}
            all_dates_set = set()
            for code, data in self.original_chart_data.items():
                dates = pd.to_datetime(data['dates'])
                values = data['values']
                mask = (dates >= start_date) & (dates <= end_date)
                if not mask.any():
                    continue

                filtered_dates = dates[mask]
                filtered_values = [val for val, keep in zip(values, mask) if keep]
                if not filtered_values:
                    continue

                base = filtered_values[0] if abs(filtered_values[0]) > 1e-12 else 1.0
                normalized_values = [val / base for val in filtered_values]

                filtered_curves[code] = {
                    "dates": list(filtered_dates),
                    "values": normalized_values,
                    "name": data['name'],
                    "color": data.get('color'),
                    "is_portfolio": code == 'PORTFOLIO'
                }
                all_dates_set.update(filtered_dates)

            if not filtered_curves:
                self.statusBar().showMessage("错误: 所选日期范围内没有数据", 5000)
                return

            self.chart_ax.clear()
            self.chart_ax.grid(True, alpha=0.3)
            self.chart_ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.25)
            self.line_index_map = {}
            self.annotation = None
            self.selected_index_code = None

            all_dates = sorted(list(all_dates_set))
            date_to_idx = {date: i for i, date in enumerate(all_dates)}

            for code, data in filtered_curves.items():
                x_values = [date_to_idx[d] for d in data["dates"]]
                line, = self.chart_ax.plot(
                    x_values,
                    data["values"],
                    picker=5,
                    color=data["color"],
                    linewidth=2.5 if data["is_portfolio"] else 1.4,
                    alpha=0.9 if data["is_portfolio"] else 0.85,
                )
                self.line_index_map[line] = {
                    'code': code,
                    'name': data["name"],
                    'return': (data["values"][-1] - 1) * 100,
                    'dates': data["dates"],
                    'values': data["values"],
                    'x_values': x_values
                }

            self._format_chart_xaxis(all_dates)
            self.chart_ax.set_title('多指数回测收益对比')
            self.chart_ax.set_xlabel('日期')
            self.chart_ax.set_ylabel('归一化收益（区间起点=1）')

            self.info_text = self.chart_ax.text(
                0.02, 0.98, '', transform=self.chart_ax.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8, edgecolor='orange', pad=0.5)
            )
            self.info_text.set_visible(False)

            self.canvas.draw()

            if hasattr(self, "chart_meta_label"):
                self.chart_meta_label.setText(f"回测区间：{start_date_str} – {end_date_str} · 曲线数：{len(self.line_index_map)}")

            self.statusBar().showMessage(f"已应用日期范围: {start_date_str} 至 {end_date_str}", 3000)

        except Exception as e:
            logger.error(f"应用日期范围时出错: {str(e)}", exc_info=True)
            traceback.print_exc()
            self.statusBar().showMessage(f"应用日期范围时出错: {str(e)}", 5000)
    
    def _on_draw_event(self, event):
        """处理图表重绘事件，可用于检测放大/缩小操作后进行处理"""
        # 当图表重绘时，恢复选中的曲线信息显示
        try:
            if hasattr(self, 'selected_index_code') and self.selected_index_code:
                # 找到选中的指数
                selected_found = False
                for line, info in self.line_index_map.items():
                    if info['code'] == self.selected_index_code:
                        # 更新信息文本
                        self.info_text.set_text(f"指数: {info['code']} - {info['name']}\n收益率: {info['return']:.2f}%")
                        self.info_text.set_visible(True)
                        
                        # 确保文本框样式
                        self.info_text.set_bbox(dict(
                            boxstyle='round',
                            facecolor='lightyellow',
                            alpha=0.8,
                            edgecolor='orange',
                            pad=0.5
                        ))
                        
                        # 保持高亮显示
                        line.set_linewidth(3.0)
                        line.set_alpha(1.0)
                        selected_found = True
                    else:
                        # 其他线条保持正常宽度和透明度
                        line.set_linewidth(1.0)
                        line.set_alpha(0.5)
                
                # 如果找到了选中的指数，更新状态栏
                if selected_found:
                    for line, info in self.line_index_map.items():
                        if info['code'] == self.selected_index_code:
                            self.statusBar().showMessage(f"当前选中指数: {info['code']} - {info['name']} (收益率: {info['return']:.2f}%)", 3000)
                            break
        except Exception as e:
            logger.error(f"处理绘图事件时出错: {str(e)}", exc_info=True)
    
    def _auto_adjust_y_axis(self, event=None):
        """自动调整Y轴适应当前可见的数据范围，并重新归一化当前视图中的曲线"""
        try:
            if not hasattr(self, 'chart_ax') or not self.line_index_map:
                return
            
            # 保存当前选中的指数代码
            selected_index_code = self.selected_index_code if hasattr(self, 'selected_index_code') else None
            
            # 保存原始曲线颜色和样式
            original_colors = {}
            original_styles = {}
            selected_line = None
            
            for line, info in self.line_index_map.items():
                original_colors[info['code']] = line.get_color()
                original_styles[info['code']] = {
                    'linewidth': line.get_linewidth(),
                    'alpha': line.get_alpha(),
                    'selected': line.get_linewidth() > 1.0
                }
                if line.get_linewidth() > 1.0:
                    selected_line = info['code']
            
            # 获取当前X轴范围
            x_min, x_max = self.chart_ax.get_xlim()
            x_min, x_max = int(max(0, round(x_min))), int(round(x_max))
            
            # 存储当前可见范围内的所有数据
            visible_data = {}
            visible_y_values = []
            
            # 存储原始的日期到索引的映射
            date_to_index_map = {}
            all_dates = []
            
            # 为状态栏显示跟踪最好和最差表现的指数
            best_performer = {"code": "", "name": "", "return": -float('inf')}
            worst_performer = {"code": "", "name": "", "return": float('inf')}
            
            # 遍历当前图表中的每条曲线
            for line, info in self.line_index_map.items():
                code = info['code']
                name = info['name']
                
                # 必须确保dates和x_values存在且数量一致
                if 'dates' not in info or 'x_values' not in info:
                    continue
                
                # 存储日期到索引的映射关系
                for i, date in enumerate(info['dates']):
                    date_to_index_map[date] = info['x_values'][i] if i < len(info['x_values']) else i
                    all_dates.append(date)
                
                # 获取原始x和y值
                x_values = line.get_xdata()
                y_values = line.get_ydata()
                
                # 获取在当前视图范围内的点
                visible_indices = []
                for i, x in enumerate(x_values):
                    if x_min <= x <= x_max:
                        visible_indices.append(i)
                
                # 如果视图范围内没有足够的点，跳过该曲线
                if len(visible_indices) < 2:
                    continue
                
                # 找到第一个可见点的索引并提取数据
                first_visible_idx = min(visible_indices)
                start_value = y_values[first_visible_idx]
                
                # 防止除以零错误
                if abs(start_value) < 1e-10:
                    start_value = 1.0
                
                # 创建新的归一化数据
                new_x = [x_values[i] for i in visible_indices]
                new_y = [y_values[i] / start_value for i in visible_indices]
                
                # 收集所有可见的Y值用于计算新的Y轴范围
                visible_y_values.extend(new_y)
                
                # 保存当前曲线的归一化数据
                visible_data[code] = {
                    'x': new_x,
                    'y': new_y,
                    'code': code,
                    'name': name,
                    'color': line.get_color(),
                    'dates': [info['dates'][i] if i < len(info['dates']) else None for i in visible_indices]
                }
                
                # 计算当前视图范围的收益率
                if len(visible_indices) >= 2:
                    last_visible_idx = max(visible_indices)
                    period_return = (y_values[last_visible_idx] / start_value - 1) * 100
                    
                    # 更新最佳和最差表现者
                    if period_return > best_performer["return"]:
                        best_performer = {"code": code, "name": name, "return": period_return}
                    if period_return < worst_performer["return"]:
                        worst_performer = {"code": code, "name": name, "return": period_return}
            
            # 整理所有日期并确保唯一性
            all_dates = sorted(list(set(all_dates)))
            
            # 如果找不到足够的可见数据点，提示用户
            if not visible_y_values or len(visible_data) == 0:
                self.statusBar().showMessage("在当前视图范围内未找到足够的数据点", 5000)
                return
            
            # 清空当前图形
            self.chart_ax.clear()
            self.chart_ax.grid(True, alpha=0.3)
            
            # 添加基准线
            self.chart_ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
            
            # 重置line_index_map，准备重新填充
            self.line_index_map = {}
            
            # 确保日期索引映射一致
            all_dates_indices = {date: i for i, date in enumerate(all_dates)}
            
            # 重新绘制所有曲线（归一化后）
            for code, data in visible_data.items():
                # 获取原始样式
                style = original_styles.get(code, {'linewidth': 1.0, 'alpha': 0.5, 'selected': False})
                
                # 使用固定的大小防止浮点比较问题
                linewidth = 3.0 if style['selected'] or code == selected_index_code else 1.0
                alpha = 1.0 if style['selected'] or code == selected_index_code else 0.5
                
                # 绘制新的曲线，默认使用细线样式
                if style['selected'] or code == selected_index_code:
                    new_line, = self.chart_ax.plot(data['x'], data['y'], picker=5, color=data['color'], 
                                          linewidth=3.0, alpha=1.0)
                else:
                    new_line, = self.chart_ax.plot(data['x'], data['y'], picker=5, color=data['color'], 
                                          linewidth=1.0, alpha=0.7)  # 使用较高的alpha值提高可见度
                
                # 更新line_index_map
                self.line_index_map[new_line] = {
                    'code': code,
                    'name': data['name'],
                    'return': (data['y'][-1] - 1.0) * 100,  # 计算当前视图的收益率
                    'dates': data['dates'],
                    'values': data['y'],
                    'x_values': data['x']
                }
            
            # 计算Y值范围并添加边距
            if visible_y_values:
                y_min = min(visible_y_values)
                y_max = max(visible_y_values)
                
                # 确保有足够的范围差
                if abs(y_max - y_min) < 0.01:
                    y_min = 0.95
                    y_max = 1.05
                
                # 添加边距
                padding = (y_max - y_min) * 0.1
                new_y_min = max(0, y_min - padding)  # 防止Y轴小于0
                new_y_max = y_max + padding
                
                # 确保基准线1.0在Y轴范围内
                if new_y_min > 1.0:
                    new_y_min = 0.95
                if new_y_max < 1.0:
                    new_y_max = 1.05
                
                # 设置新的Y轴范围
                self.chart_ax.set_ylim(new_y_min, new_y_max)
            
            # 设置图表标题和标签
            self.chart_ax.set_title('多指数回测收益对比（当前区间已重新归一化）')
            self.chart_ax.set_xlabel('日期')
            self.chart_ax.set_ylabel('归一化收益（区间起点=1）')
            
            # 设置X轴范围
            x_padding = (x_max - x_min) * 0.05  # 5%的边距
            self.chart_ax.set_xlim(max(0, x_min - x_padding), x_max + x_padding)
            
            # 为X轴设置适当的日期刻度和标签
            from matplotlib.ticker import FuncFormatter, MultipleLocator
            
            # 创建一个映射，将X值映射到对应的日期
            x_to_date_map = {}
            
            # 从每条曲线中收集日期映射信息
            for line, info in self.line_index_map.items():
                if 'dates' in info and 'x_values' in info and len(info['dates']) == len(info['x_values']):
                    for i, x_val in enumerate(info['x_values']):
                        date = info['dates'][i]
                        if date is not None:  # 确保日期值不是None
                            x_to_date_map[x_val] = date
            
            # 确保所有X坐标都有映射的日期
            all_x_values = sorted(list(x_to_date_map.keys()))
            
            # 自定义日期格式化函数
            def custom_date_formatter(x, pos):
                # 找到最接近的X值
                if not all_x_values:
                    return ""
                
                # 四舍五入到最接近的整数
                x_rounded = int(round(x))
                
                # 直接查找映射
                if x_rounded in x_to_date_map:
                    return x_to_date_map[x_rounded].strftime('%Y-%m-%d')
                
                # 如果找不到精确匹配，找最接近的值
                closest_x = min(all_x_values, key=lambda k: abs(k-x_rounded), default=None)
                if closest_x is not None:
                    return x_to_date_map[closest_x].strftime('%Y-%m-%d')
                
                return ""
            
            # 设置刻度格式化器
            self.chart_ax.xaxis.set_major_formatter(FuncFormatter(custom_date_formatter))
            
            # 计算合适的刻度间隔
            num_ticks = min(10, len(all_x_values))
            if num_ticks > 0:
                tick_interval = max(1, len(all_x_values) // num_ticks)
                # 使用MultipleLocator，完全基于索引间隔
                self.chart_ax.xaxis.set_major_locator(MultipleLocator(tick_interval))
            
            # 格式化X轴标签
            for label in self.chart_ax.get_xticklabels():
                label.set_rotation(45)
                label.set_ha('right')
            
            # 调整布局
            self.fig.tight_layout(rect=[0, 0.1, 1, 0.95])
            
            # 创建信息文本框
            self.info_text = self.chart_ax.text(0.02, 0.98, '', transform=self.chart_ax.transAxes,
                                   verticalalignment='top', bbox=dict(boxstyle='round',
                                   facecolor='lightyellow', alpha=0.8, edgecolor='orange', pad=0.5))
            self.info_text.set_visible(False)
            
            # 如果之前有选中的指数，恢复其高亮状态
            if selected_index_code:
                for line, info in self.line_index_map.items():
                    if info['code'] == selected_index_code:
                        self.info_text.set_text(f"指数: {info['code']} - {info['name']}\n收益率: {info['return']:.2f}%")
                        self.info_text.set_visible(True)
                        break
            
            # 更新画布
            self.canvas.draw_idle()
            
            # 显示性能信息
            if best_performer["code"]:
                status_msg = f"区间调整完成 - 表现最佳: {best_performer['code']} ({best_performer['return']:.2f}%), 最差: {worst_performer['code']} ({worst_performer['return']:.2f}%)"
                self.statusBar().showMessage(status_msg, 5000)
            
            # 调整布局
            try:
                self.fig.subplots_adjust(left=0.1, right=0.95, bottom=0.2, top=0.9)
            except Exception as e:
                logger.debug(f"调整布局时出错: {e}")
                # 备选方案
                self.fig.tight_layout(rect=[0, 0.1, 1, 1])
            
        except Exception as e:
            logger.error(f"自动调整Y轴时出错: {str(e)}", exc_info=True)
            import traceback
            traceback.print_exc()
            self.statusBar().showMessage(f"自动调整Y轴时出错: {str(e)}", 5000)
    
    def _on_pick(self, event):
        """处理曲线点击事件"""
        try:
            if not hasattr(self, 'chart_ax'):
                return
                
            # 清除之前的高亮（包括交易明细高亮）
            self._clear_previous_highlight()
                
            # 获取被点击的曲线
            artist = event.artist
            if artist not in self.line_index_map:
                logger.warning("找不到对应的指数数据")
                return
                
            # 获取曲线对应的指数信息
            index_info = self.line_index_map[artist]
            index_code = index_info['code']
            index_name = index_info['name']
            return_value = index_info['return']
            
            # 设置选中状态
            self.selected_index_code = index_code
            
            # 遍历所有曲线，调整其样式
            for line, info in self.line_index_map.items():
                if info['code'] == index_code:
                    # 加粗选中的曲线
                    line.set_linewidth(3.0)
                    line.set_alpha(1.0)
                    # 更新信息文本
                    self.info_text.set_text(f"指数: {info['code']} - {info['name']}\n收益率: {info['return']:.2f}%")
                    self.info_text.set_visible(True)
                    # 高亮表格中的对应行
                    self._highlight_curve_by_index_code(index_code)
                else:
                    # 降低其他曲线的显示度
                    line.set_linewidth(1.0)
                    line.set_alpha(0.5)
            
            # 添加额外的点击索引展示
            x_data = artist.get_xdata()
            y_data = artist.get_ydata()
            
            ind = event.ind
            
            # 确保索引有效
            if len(ind) == 0:
                return
                
            # 获取最接近点击位置的数据点索引
            data_idx = ind[0]
            
            # 防止索引越界
            if data_idx >= len(x_data) or data_idx >= len(y_data):
                logger.warning(f"索引越界: {data_idx} >= {len(x_data)} 或 {len(y_data)}")
                return
                
            # 获取实际的x坐标（日期索引号）和y值
            x_value = x_data[data_idx]
            y_value = y_data[data_idx]
            
            # 获取对应的日期
            dates = index_info['dates']
            if data_idx < len(dates):
                date_str = dates[data_idx].strftime('%Y-%m-%d')
                
                # 在状态栏显示详细信息
                self.statusBar().showMessage(
                    f"指数: {index_code} - {index_name}, 日期: {date_str}, 价值: {y_value:.4f}, 收益率: {return_value:.2f}%", 
                    5000
                )
                
                # 安全地移除旧的注释
                try:
                    if hasattr(self, 'annotation') and self.annotation is not None:
                        # 检查annotation是否仍在图表上
                        if self.annotation in self.chart_ax.texts:
                            self.chart_ax.texts.remove(self.annotation)
                except Exception as e:
                    logger.debug(f"移除旧注释时出错: {str(e)}")
                
                # 创建新注释
                self.annotation = self.chart_ax.annotate(
                    f"{date_str}\n{y_value:.4f}",
                    xy=(x_value, y_value),
                    xytext=(10, 10),
                    textcoords='offset points',
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=.2'),
                    bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7)
                )
            
            # 刷新画布
            self.canvas.draw()
        except Exception as e:
            logger.error(f"处理曲线点击事件时出错: {str(e)}", exc_info=True)
    
    def _on_reset(self, event):
        """处理matplotlib工具栏的reset（home）按钮点击事件，恢复图表的初始状态"""
        try:
            # 清除之前的高亮（包括交易明细高亮）
            self._clear_previous_highlight()
            
            if not hasattr(self, 'chart_ax') or not self.original_chart_data:
                return
                
            # 清空图表
            self.chart_ax.clear()
                
            # 安全地处理annotation
            if hasattr(self, 'annotation') and self.annotation is not None:
                try:
                    # 尝试从图表中移除annotation
                    if self.annotation in self.chart_ax.texts:
                        self.chart_ax.texts.remove(self.annotation)
                    # 解除对annotation的引用
                    self.annotation = None
                except Exception as e:
                    logger.debug(f"移除注释时出错: {e}")
                    # 不要让注释问题阻止重置过程继续
                    pass
                
            # 添加基准线
            self.chart_ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
            self.chart_ax.grid(True, alpha=0.3)
            
            # 重置line_index_map
            self.line_index_map = {}
            
            # 收集所有交易日并创建映射
            all_trading_dates = []
            for index_code, data in self.original_chart_data.items():
                all_trading_dates.extend(data['dates'])
            all_trading_dates = sorted(list(set(all_trading_dates)))  # 去重并排序
            
            # 重新绘制所有曲线，使用原始数据但转换为连续整数索引
            for index_code, data in self.original_chart_data.items():
                # 创建pandas DataFrame以处理交易日数据
                df = pd.DataFrame({
                    'date': data['dates'],
                    'value': data['values']
                })
                # 将日期设为索引并排序
                df.set_index('date', inplace=True)
                df.sort_index(inplace=True)
                
                # 使用连续整数作为X轴坐标
                x_values = list(range(len(df.index)))
                
                # 根据是否为组合净值选择不同的绘制样式
                if index_code == 'PORTFOLIO':
                    # 组合净值用红色粗线
                    line, = self.chart_ax.plot(
                        x_values, 
                        df['value'].values, 
                        picker=5, 
                        color='red',
                        linewidth=3,
                        alpha=0.9
                    )
                else:
                    # 普通指数用原有样式
                    line, = self.chart_ax.plot(
                        x_values, 
                        df['value'].values, 
                        picker=5, 
                        color=data['color']
                    )
                
                # 保存曲线和指数的对应关系
                self.line_index_map[line] = {
                    'code': data['code'],
                    'name': data['name'],
                    'return': data['return'],
                    'dates': df.index.tolist(),
                    'values': df['value'].tolist(),
                    'x_values': x_values
                }
            
            # 重新设置图表标题和标签
            self.chart_ax.set_title('多指数回测收益对比 (点击曲线查看详情，使用工具栏交互)')
            self.chart_ax.set_xlabel('日期')
            self.chart_ax.set_ylabel('归一化收益（初始值=1）')
            
            # 创建自定义刻度和日期格式
            from matplotlib.ticker import FuncFormatter, MultipleLocator
            
            # 确保所有的交易日期已排序
            all_dates = []
            for line, info in self.line_index_map.items():
                all_dates.extend(info['dates'])
            all_dates = sorted(list(set(all_dates)))
            
            # 创建索引到日期的映射
            index_date_map = {i: date for i, date in enumerate(all_dates)}
            
            # 自定义格式化函数，将连续索引转换为日期字符串
            def date_formatter(x, pos):
                try:
                    idx = int(round(x))
                    if idx in index_date_map:
                        return index_date_map[idx].strftime('%Y-%m-%d')
                    return ""
                except:
                    return ""
            
            # 根据总交易日数量确定合适的刻度间隔
            total_days = len(all_dates)
            if total_days <= 20:
                tick_interval = 1
            elif total_days <= 60:
                tick_interval = 5
            elif total_days <= 120:
                tick_interval = 10
            elif total_days <= 250:
                tick_interval = 20
            elif total_days <= 500:
                tick_interval = 40
            else:
                tick_interval = 60
            
            # 设置X轴刻度和格式
            self.chart_ax.xaxis.set_major_formatter(FuncFormatter(date_formatter))
            self.chart_ax.xaxis.set_major_locator(MultipleLocator(tick_interval))
            
            # 格式化X轴标签
            for label in self.chart_ax.get_xticklabels():
                label.set_rotation(45)
                label.set_ha('right')

            # 调整布局，确保标签不会被截断
            try:
                # 使用更安全的布局调整方式，避免tight_layout警告
                self.fig.subplots_adjust(left=0.1, right=0.95, bottom=0.2, top=0.9)
            except Exception as e:
                logger.debug(f"调整布局时出错: {e}")
                # 使用备选的布局调整方式
                self.fig.tight_layout(rect=[0, 0.1, 1, 0.95])
            
            # 隐藏信息文本
            if hasattr(self, 'info_text'):
                self.info_text.set_visible(False)
                
            # 如果有注释，删除它
            if hasattr(self, 'annotation') and self.annotation is not None:
                try:
                    # 使用texts集合安全移除
                    if self.annotation in self.chart_ax.texts:
                        self.chart_ax.texts.remove(self.annotation)
                    # 或者使用标准方式，但需确保包含在try-except中
                except Exception as e:
                    logger.debug(f"移除注释对象时出错: {str(e)}")
                # 无论是否成功移除，都将annotation设为None
                self.annotation = None
            
            # 更新画布
            self.canvas.draw_idle()
            
            # 显示状态消息
            self.statusBar().showMessage("图表已重置为初始状态", 3000)
            
        except Exception as e:
            logger.error(f"重置图表时出错: {str(e)}", exc_info=True)
            import traceback
            traceback.print_exc()
    
    def _export_results(self):
        """导出回测结果到CSV文件"""
        try:
            if not self.multi_results:
                QMessageBox.warning(self, "导出结果", "没有可导出的回测结果")
                return
            
            # 选择保存文件路径
            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出回测结果", "", "CSV文件 (*.csv);;所有文件 (*)"
            )
            
            if not file_path:
                return  # 用户取消
            
            # 创建结果数据框
            results_data = []
            for index_code, result in self.multi_results.items():
                results_data.append({
                    '指数代码': index_code,
                    '指数名称': result.get('index_name', ''),
                    '最终资产': result.get('final_portfolio', 0),
                    '收益率(%)': round(result.get('total_return', 0) * 100, 2),
                    '年化收益(%)': round(result.get('annual_return', 0) * 100, 2),
                    '最大回撤(%)': round(result.get('max_drawdown', 0) * 100, 2),
                    '胜率(%)': round(result.get('win_rate', 0) * 100, 2),
                    '交易次数': result.get('total_trades', 0),
                    '盈利次数': result.get('winning_trades', 0),
                    '平均盈利(%)': round(result.get('avg_profit', 0) * 100, 2),
                    '平均亏损(%)': round(result.get('avg_loss', 0) * 100, 2),
                    '盈亏比': round(result.get('profit_loss_ratio', 0), 2),
                    '索提诺比率': round(result.get('sortino_ratio', 0), 2),
                    '买入条件': self.buy_conditions.toPlainText(),
                    '卖出条件': self.sell_conditions.toPlainText(),
                    '回测起始日期': self.start_date_edit.text(),
                    '回测结束日期': self.end_date_edit.text(),
                    '初始资金': self.initial_capital_edit.text(),
                    '手续费率(%)': self.commission_edit.text()
                })
            
            # 转换为DataFrame并保存
            results_df = pd.DataFrame(results_data)
            results_df.to_csv(file_path, index=False, encoding='utf-8-sig')
            
            QMessageBox.information(self, "导出结果", f"回测结果已成功导出到:\n{file_path}")
            
        except Exception as e:
            logger.error(f"导出回测结果时出错: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "导出错误", f"导出结果时出错: {str(e)}")

    def _export_summary_table(self):
        """导出汇总结果表格为CSV文件"""
        try:
            # 检查是否有数据可导出
            if self.results_table.rowCount() == 0:
                QMessageBox.warning(self, "导出汇总结果", "没有汇总结果可导出")
                return
            
            # 选择保存文件路径
            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出汇总结果", "", "CSV文件 (*.csv);;所有文件 (*)"
            )
            
            if not file_path:
                return  # 用户取消
            
            # 从表格获取数据
            headers = []
            for col in range(self.results_table.columnCount()):
                header_item = self.results_table.horizontalHeaderItem(col)
                headers.append(header_item.text() if header_item else f"列{col+1}")
            
            # 收集表格数据
            table_data = []
            for row in range(self.results_table.rowCount()):
                row_data = []
                for col in range(self.results_table.columnCount()):
                    item = self.results_table.item(row, col)
                    if item:
                        # 处理数值，移除格式化字符
                        text = item.text()
                        # 移除千分位分隔符和百分号等格式化字符
                        if text.endswith('%'):
                            try:
                                value = float(text.replace('%', '').replace(',', ''))
                                row_data.append(value)
                            except:
                                row_data.append(text)
                        elif ',' in text and text.replace(',', '').replace('.', '').replace('-', '').isdigit():
                            try:
                                value = float(text.replace(',', ''))
                                row_data.append(value)
                            except:
                                row_data.append(text)
                        else:
                            row_data.append(text)
                    else:
                        row_data.append('')
                table_data.append(row_data)
            
            # 创建DataFrame
            df = pd.DataFrame(table_data, columns=headers)
            
            # 保存为CSV文件
            df.to_csv(file_path, index=False, encoding='utf-8-sig')
            
            QMessageBox.information(self, "导出成功", f"汇总结果已成功导出到:\n{file_path}")
            
        except Exception as e:
            logger.error(f"导出汇总结果时出错: {e}", exc_info=True)
            QMessageBox.critical(self, "导出错误", f"导出汇总结果时出错: {str(e)}")

    def _filter_indices(self):
        """根据搜索框内容过滤指数列表（支持双表格）"""
        search_text = self.search_edit.text().lower()

        # 如果搜索框为空，显示所有指数
        if not search_text:
            # 显示默认指数表格的所有行
            for row in range(self.default_indices_table.rowCount()):
                self.default_indices_table.setRowHidden(row, False)
            # 显示临时指数表格的所有行
            for row in range(self.temp_indices_table.rowCount()):
                self.temp_indices_table.setRowHidden(row, False)
            return

        # 过滤默认指数表格
        for row in range(self.default_indices_table.rowCount()):
            item = self.default_indices_table.item(row, 1)
            if item:
                text = item.text().lower()
                self.default_indices_table.setRowHidden(row, search_text not in text)

        # 过滤临时指数表格
        for row in range(self.temp_indices_table.rowCount()):
            item = self.temp_indices_table.item(row, 1)
            if item:
                text = item.text().lower()
                self.temp_indices_table.setRowHidden(row, search_text not in text)

    def _update_start_date(self, text):
        """更新起始日期"""
        try:
            # 验证日期格式
            import pandas as pd
            pd.to_datetime(text)
            self.start_date_edit.setText(text)
            self.statusBar().showMessage(f"已更新起始日期: {text}", 2000)
        except ValueError:
            self.statusBar().showMessage("错误: 日期格式无效，请使用YYYY-MM-DD格式", 3000)

    def _update_end_date(self, text):
        """更新结束日期"""
        try:
            # 验证日期格式
            import pandas as pd
            pd.to_datetime(text)
            self.end_date_edit.setText(text)
            self.statusBar().showMessage(f"已更新结束日期: {text}", 2000)
        except ValueError:
            self.statusBar().showMessage("错误: 日期格式无效，请使用YYYY-MM-DD格式", 3000)

    def _open_rotation_ui(self):
        """打开指数轮动回测界面"""
        try:
            # 导入轮动UI模块
            from index_rotation_ui import IndexRotationUI
            
            # 创建轮动回测窗口
            self.rotation_window = IndexRotationUI()
            self.rotation_window.show()
            
            logger.info("轮动回测界面已打开")
            
        except ImportError as e:
            QMessageBox.critical(self, "错误", f"无法导入轮动回测模块: {str(e)}")
            logger.error(f"导入轮动回测模块失败: {str(e)}")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"打开轮动回测界面失败: {str(e)}")
            logger.error(f"打开轮动回测界面失败: {str(e)}")

    def _open_query_ui(self):
        """打开指标查询界面"""
        try:
            # 查找数据目录
            data_dir = self.data_dir
            
            # 检查数据目录是否存在，如果不存在则尝试查找其他可能的位置
            if not os.path.exists(data_dir):
                # 尝试查找其他可能的位置
                possible_dirs = [
                    "csi_data",  # 相对于启动脚本的位置
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), "csi_data"),  # 相对于当前文件
                    os.path.join(os.getcwd(), "csi_data"),  # 相对于当前工作目录
                ]
                
                for dir_path in possible_dirs:
                    if os.path.exists(dir_path):
                        data_dir = dir_path
                        break
            
            # 创建并显示查询UI，传递默认参数和配置
            self.query_window = IndexIndicatorsQueryUI(
                data_dir=data_dir, 
                parent_backtest_ui=self,
                default_indicator="POSITION",  # 默认选择POSITION指标
                auto_execute=True,  # 自动执行查询
                default_sort_column="POSITION",  # 默认排序列
                default_sort_order="DESC"  # 默认降序排列
            )
            self.query_window.show()
            
            self.statusBar().showMessage("已打开指标查询界面，默认查询POSITION指标", 3000)
            logger.info("已打开指标查询界面，默认设置为POSITION指标查询")
        except Exception as e:
            # 如果查询UI不支持新参数，回退到原始方式
            try:
                self.query_window = IndexIndicatorsQueryUI(data_dir=data_dir, parent_backtest_ui=self)
                self.query_window.show()
                
                # 尝试通过方法调用设置默认值
                if hasattr(self.query_window, 'set_default_indicator'):
                    self.query_window.set_default_indicator("POSITION")
                if hasattr(self.query_window, 'execute_query'):
                    self.query_window.execute_query()
                if hasattr(self.query_window, 'sort_by_column'):
                    self.query_window.sort_by_column("POSITION", descending=True)
                
                self.statusBar().showMessage("已打开指标查询界面", 3000)
                logger.info("已打开指标查询界面（兼容模式）")
            except Exception as fallback_error:
                error_msg = f"打开指标查询界面时出错: {str(fallback_error)}"
                logger.error(error_msg, exc_info=True)
                QMessageBox.critical(self, "查询错误", error_msg)

    def select_indices_from_query(self, indices_to_select):
        """
        从查询界面接收指数列表并在表格中选中这些指数
        
        Args:
            indices_to_select: 要选中的指数代码列表
        """
        try:
            if not indices_to_select:
                return
                
            # 先取消所有选择
            self._deselect_all_indices()
            
            # 记录原始的指数代码列表，用于调试
            original_indices = indices_to_select.copy()
            logger.info(f"从查询系统接收到的原始指数代码: {original_indices}")
            
            # 对接收到的代码进行规范化处理（去除可能的前缀/后缀）
            cleaned_indices = []
            for index_code in indices_to_select:
                # 去除可能的前后缀，只保留数字和字母部分
                cleaned_code = ''.join(c for c in index_code if c.isalnum())
                cleaned_indices.append(cleaned_code)
                if cleaned_code != index_code:
                    logger.info(f"指数代码规范化: {index_code} -> {cleaned_code}")
            
            # 使用规范化后的代码进行匹配
            selected_count = 0
            table_indices = []
            
            # 首先收集表格中的所有指数代码以便调试
            for i in range(self.index_table.rowCount()):
                item_text = self.index_table.item(i, 1).text()
                parts = item_text.split(" - ", 1)
                table_code = parts[0]
                table_indices.append(table_code)
                
                # 尝试多种匹配方式
                is_match = False
                
                # 1. 直接完全匹配
                if table_code in indices_to_select:
                    is_match = True
                    logger.info(f"直接匹配成功: 表格代码 {table_code} 与传入代码匹配")
                
                # 2. 规范化匹配
                cleaned_table_code = ''.join(c for c in table_code if c.isalnum())
                if cleaned_table_code in cleaned_indices:
                    is_match = True
                    logger.info(f"规范化匹配成功: 表格代码 {table_code}({cleaned_table_code}) 与规范化后的传入代码匹配")
                
                # 如果匹配成功，选中该复选框
                if is_match:
                    checkbox = self.index_table.cellWidget(i, 0)
                    if isinstance(checkbox, QCheckBox):
                        checkbox.setChecked(True)
                        selected_count += 1
            
            # 如果没有匹配到任何指数，记录详细信息用于调试
            if selected_count == 0:
                logger.warning(f"未能匹配任何指数。传入的指数代码: {original_indices}")
                logger.warning(f"规范化后的指数代码: {cleaned_indices}")
                logger.warning(f"表格中的指数代码: {table_indices}")
            else:
                # 滚动到第一个选中的指数
                for i in range(self.index_table.rowCount()):
                    checkbox = self.index_table.cellWidget(i, 0)
                    if isinstance(checkbox, QCheckBox) and checkbox.isChecked():
                        self.index_table.scrollToItem(self.index_table.item(i, 1))
                        break
            
            # 显示选中状态
            self.statusBar().showMessage(f"已从查询界面选中 {selected_count} 个指数", 5000)
            logger.info(f"从查询界面选中了 {selected_count} 个指数: {indices_to_select}")
            
            # 如果有选中的指数，自动滚动到回测参数区域
            if selected_count > 0:
                # 提示用户可以开始回测
                QMessageBox.information(self, "指数已选中", 
                                       f"已选中 {selected_count} 个指数，您可以调整回测参数后点击'运行多指数回测'按钮开始回测。")
                
        except Exception as e:
            error_msg = f"从查询界面选择指数时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            QMessageBox.warning(self, "选择指数出错", error_msg)

    def _calculate_trading_days(self, buy_date, sell_date, equity_curve):
        """
        计算两个日期之间的交易日数量
        
        Args:
            buy_date: 买入日期
            sell_date: 卖出日期
            equity_curve: 权益曲线数据列表
            
        Returns:
            int: 交易日天数
        """
        try:
            if not equity_curve:
                # 如果没有权益曲线数据，使用备用计算方法
                total_days = (sell_date - buy_date).days
                # 粗略估算：总天数 * 5/7（每周5个交易日）
                return max(0, int(total_days * 5 / 7))
            
            trading_days = 0
            for daily_data in equity_curve:
                data_date = daily_data.get('date')
                if data_date:
                    # 确保日期类型一致
                    if isinstance(data_date, str):
                        data_date = pd.to_datetime(data_date)
                    elif not isinstance(data_date, pd.Timestamp):
                        data_date = pd.to_datetime(data_date)
                    
                    # 计算买入日期后到卖出日期（含）之间的交易日
                    if buy_date < data_date <= sell_date:
                        trading_days += 1
            
            return trading_days
            
        except Exception as e:
            logger.warning(f"计算交易日天数时出错: {e}")
            # 备用方案：使用自然天数的估算
            try:
                total_days = (sell_date - buy_date).days
                return max(0, int(total_days * 5 / 7))
            except:
                return 0

    def _update_trade_details_table(self):
        """更新交易明细表格，包含每个指数的交易记录和买入条件值"""
        try:
            # 检查是否是动量轮动策略
            if hasattr(self, 'momentum_rotation_results'):
                self._update_momentum_trade_details()
                return

            # 禁用默认排序
            self.trade_details_table.setSortingEnabled(False)
            self.trade_details_table.setRowCount(0)

            # 预设要显示的买入条件数量
            max_conditions_to_display = 5 
            
            # 更新表头以包含买入条件和仓位信息
            base_headers = [
                "指数代码", "买入日期", "卖出日期", "持仓天数", "仓位比例(%)", "收益率(%)",
                "最大收益率(%)", "预估浮盈(%)", "预估回撤(%)", "最大亏损(%)"
            ]
            condition_headers = [f"买入条件{i+1}值" for i in range(max_conditions_to_display)]
            self.trade_details_table.setColumnCount(len(base_headers) + max_conditions_to_display)
            self.trade_details_table.setHorizontalHeaderLabels(base_headers + condition_headers)

            row_index = 0
            for index_code, result in self.multi_results.items():
                trades_list = result.get('trades', [])
                if trades_list and len(trades_list) > 0:
                    index_name = result.get('index_name', f"指数{index_code}")
                    index_display = f"{index_code} - {index_name}"

                    for trade in trades_list:
                        self.trade_details_table.insertRow(row_index)

                        code_item = QTableWidgetItem(index_display)
                        buy_date_obj = trade.get('buy_date')
                        sell_date_obj = trade.get('sell_date')
                        
                        if buy_date_obj is None or sell_date_obj is None:
                            logger.warning(f"指数 {index_code} 的交易记录缺少日期信息，跳过")
                            continue
                            
                        code_item.setData(Qt.ItemDataRole.UserRole, index_code)
                        code_item.setData(Qt.ItemDataRole.UserRole + 1, buy_date_obj)
                        code_item.setData(Qt.ItemDataRole.UserRole + 2, sell_date_obj)
                        self.trade_details_table.setItem(row_index, 0, code_item)

                        buy_date_str = buy_date_obj.strftime('%Y-%m-%d') if pd.notna(buy_date_obj) else ''
                        self.trade_details_table.setItem(row_index, 1, QTableWidgetItem(buy_date_str))
                        
                        sell_date_str = sell_date_obj.strftime('%Y-%m-%d') if pd.notna(sell_date_obj) else ''
                        self.trade_details_table.setItem(row_index, 2, QTableWidgetItem(sell_date_str))
                        
                        # 计算交易日天数而非自然天数
                        try:
                            # 确保日期类型正确
                            if not isinstance(buy_date_obj, pd.Timestamp):
                                buy_date_obj = pd.to_datetime(buy_date_obj)
                            if not isinstance(sell_date_obj, pd.Timestamp):
                                sell_date_obj = pd.to_datetime(sell_date_obj)
                            
                            # 获取该指数的权益曲线数据用于计算交易日
                            equity_curve = []
                            if index_code in self.multi_results:
                                equity_curve = self.multi_results[index_code].get('equity_curve', [])
                            
                            # 使用新的交易日计算方法
                            holding_days = self._calculate_trading_days(buy_date_obj, sell_date_obj, equity_curve)
                            
                        except Exception as e:
                            logger.warning(f"计算持仓天数时出错: {e}")
                            holding_days = 0
                            
                        holding_item = NumericTableItem(holding_days, str(holding_days))
                        self.trade_details_table.setItem(row_index, 3, holding_item)
                        
                        # 添加买入仓位百分比信息
                        buy_value = trade.get('buy_value', 0)
                        initial_capital = result.get('initial_capital', 1)  # 避免除0
                        
                        # 计算仓位百分比：买入金额 / 初始资金
                        position_percent = (buy_value / initial_capital) * 100 if initial_capital > 0 else 0
                        
                        position_item = NumericTableItem(position_percent, f"{position_percent:.1f}%")
                        position_item.setForeground(QColor('blue'))
                        self.trade_details_table.setItem(row_index, 4, position_item)
                        
                        trade_return = trade.get('return', 0)
                        return_pct = trade_return * 100 if trade_return is not None else 0
                        return_item = NumericTableItem(return_pct, f"{return_pct:.2f}")
                        if return_pct > 0: 
                            return_item.setForeground(QColor('red'))
                        elif return_pct < 0: 
                            return_item.setForeground(QColor('green'))
                        self.trade_details_table.setItem(row_index, 5, return_item)
                        max_return_raw = trade.get('max_return')
                        if max_return_raw is None:
                            max_return_pct = return_pct
                        else:
                            try:
                                max_return_pct = float(max_return_raw) * 100
                            except (TypeError, ValueError):
                                max_return_pct = return_pct
                        max_return_item = NumericTableItem(max_return_pct, f"{max_return_pct:.2f}")
                        if max_return_pct > 0:
                            max_return_item.setForeground(QColor('orange'))
                        elif max_return_pct < 0:
                            max_return_item.setForeground(QColor('gray'))
                        self.trade_details_table.setItem(row_index, 6, max_return_item)

                        estimated_gain_pct = max(0, max_return_pct)
                        estimated_gain_item = NumericTableItem(estimated_gain_pct, f"{estimated_gain_pct:.2f}")
                        estimated_gain_item.setForeground(QColor('orange'))
                        self.trade_details_table.setItem(row_index, 7, estimated_gain_item)

                        intra_drawdown_pct = abs(min(0, return_pct))
                        intra_drawdown_item = NumericTableItem(intra_drawdown_pct, f"{intra_drawdown_pct:.2f}")
                        intra_drawdown_item.setForeground(QColor('purple'))
                        self.trade_details_table.setItem(row_index, 8, intra_drawdown_item)

                        max_loss_pct = min(0, return_pct)
                        max_loss_item = NumericTableItem(abs(max_loss_pct), f"{abs(max_loss_pct):.2f}")
                        max_loss_item.setForeground(QColor('darkGreen'))
                        self.trade_details_table.setItem(row_index, 9, max_loss_item)
                        
                        # 填充买入条件值
                        buy_conditions_values = trade.get('buy_conditions_values', {})
                        # 按键排序，以确保一致的显示顺序（例如 "条件1", "条件2"）
                        sorted_condition_keys = sorted(buy_conditions_values.keys())

                        for i in range(max_conditions_to_display):
                            if i < len(sorted_condition_keys):
                                cond_key = sorted_condition_keys[i]
                                cond_value_str = str(buy_conditions_values[cond_key])
                                # 创建 QTableWidgetItem 并设置文本
                                cond_item = QTableWidgetItem(cond_value_str)
                                self.trade_details_table.setItem(row_index, len(base_headers) + i, cond_item)
                            else:
                                # 如果条件少于预设数量，则填充空字符串
                                self.trade_details_table.setItem(row_index, len(base_headers) + i, QTableWidgetItem(""))
                        
                        row_index += 1

            self.trade_details_table.resizeColumnsToContents()
            self.trade_details_table.setSortingEnabled(True)
            
            total_trades = self.trade_details_table.rowCount()
            if total_trades > 0:
                logger.info(f"交易明细表格已更新，共显示 {total_trades} 笔交易")
                profitable_trades = 0
                for row in range(total_trades):
                    return_item = self.trade_details_table.item(row, 5)
                    if return_item:
                        try:
                            return_val = float(return_item.text())
                            if return_val > 0:
                                profitable_trades += 1
                        except ValueError:
                            pass
                win_rate = (profitable_trades / total_trades * 100) if total_trades > 0 else 0
                self.statusBar().showMessage(f"交易明细: 共{total_trades}笔交易，{profitable_trades}笔盈利，胜率{win_rate:.1f}%", 5000)
            else:
                logger.warning("没有找到任何交易记录")
                self.trade_details_table.insertRow(0)
                no_data_item = QTableWidgetItem("暂无交易记录 - 请检查回测条件是否触发了买卖信号")
                no_data_item.setForeground(QColor('gray'))
                self.trade_details_table.setItem(0, 0, no_data_item)
                # 根据新的列数合并单元格
                self.trade_details_table.setSpan(0, 0, 1, self.trade_details_table.columnCount())
                self.statusBar().showMessage("当前回测条件下没有产生交易记录，请调整买卖条件", 5000)

        except Exception as e:
            logger.error(f"更新交易明细表格时出错: {str(e)}", exc_info=True)

    def _update_momentum_trade_details(self):
        """更新动量轮动策略交易明细"""
        try:
            if not hasattr(self, 'momentum_rotation_results'):
                return

            trade_records = self.momentum_rotation_results['trade_records']
            rebalance_records = self.momentum_rotation_results['rebalance_records']

            # 清空交易明细表格
            self.trade_details_table.clearContents()
            self.trade_details_table.setSortingEnabled(False)

            # 合并交易记录和调仓记录
            combined_records = []

            # 添加调仓记录
            for rebalance in rebalance_records:
                positions_text = ", ".join([f"{code}({weight:.1%})" for code, weight in rebalance['positions'].items()])
                combined_records.append({
                    'date': rebalance['date'],
                    'type': '调仓',
                    'index_code': '组合',
                    'action': '调仓',
                    'details': positions_text,
                    'portfolio_value': rebalance['portfolio_value'],
                    'amount': 0,
                    'commission': 0,
                    'sort_priority': 1  # 调仓记录优先级较高
                })

            # 添加交易记录
            for trade in trade_records:
                combined_records.append({
                    'date': trade['date'],
                    'type': '交易',
                    'index_code': trade['index_code'],
                    'action': trade['action'],
                    'details': f"{trade['shares']}股 @ {trade['price']:.2f}",
                    'portfolio_value': 0,
                    'amount': trade['amount'],
                    'commission': trade['commission'],
                    'sort_priority': 2  # 交易记录优先级较低
                })

            # 按日期排序，同一天内调仓记录在前
            combined_records.sort(key=lambda x: (x['date'], x['sort_priority']))

            # 填充表格
            self.trade_details_table.setRowCount(len(combined_records))
            self.trade_details_table.setColumnCount(8)
            headers = ['日期', '类型', '指数代码', '操作', '详情', '组合净值', '交易金额', '手续费']
            self.trade_details_table.setHorizontalHeaderLabels(headers)

            for i, record in enumerate(combined_records):
                self.trade_details_table.setItem(i, 0, QTableWidgetItem(record['date'].strftime('%Y-%m-%d')))
                self.trade_details_table.setItem(i, 1, QTableWidgetItem(record['type']))
                self.trade_details_table.setItem(i, 2, QTableWidgetItem(record['index_code']))
                self.trade_details_table.setItem(i, 3, QTableWidgetItem(record['action']))
                self.trade_details_table.setItem(i, 4, QTableWidgetItem(record['details']))

                if record['portfolio_value'] > 0:
                    self.trade_details_table.setItem(i, 5, NumericTableItem(record['portfolio_value'], f"{record['portfolio_value']:.2f}"))
                else:
                    self.trade_details_table.setItem(i, 5, QTableWidgetItem("-"))

                self.trade_details_table.setItem(i, 6, NumericTableItem(record['amount'], f"{record['amount']:.2f}"))
                self.trade_details_table.setItem(i, 7, NumericTableItem(record['commission'], f"{record['commission']:.2f}"))

                # 设置调仓行的背景色
                if record['type'] == '调仓':
                    for col in range(self.trade_details_table.columnCount()):
                        item = self.trade_details_table.item(i, col)
                        if item:
                            item.setBackground(QColor(240, 248, 255))  # 浅蓝色

            self.trade_details_table.resizeColumnsToContents()

            # 重新启用排序
            self.trade_details_table.setSortingEnabled(True)

            logger.info(f"动量轮动策略交易明细已更新: {len(combined_records)} 条记录")

        except Exception as e:
            logger.error(f"更新动量轮动策略交易明细失败: {e}")

    def _on_trade_details_selected(self):
        """处理交易明细表格选择变化，高亮对应收益曲线段"""
        try:
            logger.info("交易明细表格选择变化事件触发")
            selected_items = self.trade_details_table.selectedItems()
            if not selected_items:
                logger.warning("无选中项")
                return

            # 获取选中行的第一列
            selected_row = selected_items[0].row()
            first_item = self.trade_details_table.item(selected_row, 0)
            if not first_item:
                logger.warning(f"无法获取行 {selected_row} 的第一列项目")
                return

            # 提取存储的数据
            index_code = first_item.data(Qt.ItemDataRole.UserRole)
            buy_date = first_item.data(Qt.ItemDataRole.UserRole + 1)
            sell_date = first_item.data(Qt.ItemDataRole.UserRole + 2)
            
            logger.debug(f"从单元格获取原始数据: code={index_code}, buy={buy_date} (type: {type(buy_date)}), sell={sell_date} (type: {type(sell_date)})")

            if not index_code or buy_date is None or sell_date is None:
                logger.warning("无法从表格单元格获取完整的交易信息 (代码或日期为空)")
                return

            # 确保日期是 pandas Timestamp 或 datetime 对象
            try:
                if not isinstance(buy_date, (datetime, pd.Timestamp)):
                    logger.debug(f"转换 buy_date 类型: {type(buy_date)}")
                    buy_date = pd.to_datetime(buy_date)
                if not isinstance(sell_date, (datetime, pd.Timestamp)):
                    logger.debug(f"转换 sell_date 类型: {type(sell_date)}")
                    sell_date = pd.to_datetime(sell_date)
                logger.debug(f"转换后日期: buy={buy_date}, sell={sell_date}")
            except Exception as e:
                logger.error(f"转换日期时出错: {e}", exc_info=True)
                return

            logger.info(f"交易明细选中: {index_code}, 买入: {buy_date}, 卖出: {sell_date}")

            # 调用高亮函数
            self._highlight_trade_segment_on_chart(index_code, buy_date, sell_date)
            
        except Exception as e:
            logger.error(f"_on_trade_details_selected 执行时发生意外错误: {e}", exc_info=True)

    def _highlight_trade_segment_on_chart(self, index_code, buy_date, sell_date):
        """在收益曲线图上高亮显示指定指数的交易区间"""
        if not hasattr(self, 'chart_ax') or not hasattr(self, 'line_index_map'):
            logger.warning("图表或曲线映射尚未初始化")
            return

        # 清除之前的高亮
        self._clear_previous_highlight()

        # 查找对应指数的曲线
        target_line = None
        index_data = None
        for line, info in self.line_index_map.items():
            if info['code'] == index_code:
                target_line = line
                index_data = info
                break

        if not target_line or not index_data:
            logger.warning(f"未找到指数 {index_code} 的曲线数据")
            return

        dates = index_data.get('dates')
        x_values = index_data.get('x_values')
        y_values = index_data.get('values')

        if not dates or not x_values or not y_values:
            logger.warning(f"指数 {index_code} 的数据不完整")
            return
        
        try:
            # 将日期转换为numpy数组进行搜索
            dates_np = np.array(pd.to_datetime(dates))
            buy_dt64 = np.datetime64(buy_date)
            sell_dt64 = np.datetime64(sell_date)
            
            start_index = np.searchsorted(dates_np, buy_dt64, side='left')
            end_index = np.searchsorted(dates_np, sell_dt64, side='left')
            
            # 调整索引边界
            start_index = np.clip(start_index, 0, len(dates_np) - 1)
            end_index = np.clip(end_index, 0, len(dates_np) - 1)
            
            if start_index > end_index:
                start_index, end_index = end_index, start_index
            end_index = min(end_index + 1, len(dates_np))

        except Exception as e:
            logger.error(f"查找日期索引时出错: {e}", exc_info=True)
            return
            
        logger.debug(f"指数: {index_code}, 买入日期: {buy_date}, 卖出日期: {sell_date}")
        logger.debug(f"计算出的索引: start={start_index}, end={end_index}")

        # 提取交易区间的 x 和 y 值
        if start_index >= end_index or start_index >= len(x_values) or end_index > len(x_values):
            logger.warning(f"计算出的索引无效或越界: start={start_index}, end={end_index}, x_len={len(x_values)}")
            return
            
        segment_x = x_values[start_index:end_index]
        segment_y = y_values[start_index:end_index]
            
        if len(segment_x) == 0 or len(segment_y) == 0:
            logger.warning("未能提取有效的交易区间数据点")
            return

        # 绘制高亮线段
        highlight_line, = self.chart_ax.plot(segment_x, segment_y,
                                             color='orange',
                                             linewidth=3.0,
                                             linestyle='-',
                                             zorder=10)

        # 添加起点和终点标记
        start_marker = None
        end_marker = None
        if len(segment_x) > 0:
            start_marker = self.chart_ax.plot(segment_x[0], segment_y[0],
                                              marker='^', color='red', markersize=8, 
                                              zorder=11, label='买入点')[0]
            end_marker = self.chart_ax.plot(segment_x[-1], segment_y[-1],
                                            marker='v', color='green', markersize=8, 
                                            zorder=11, label='卖出点')[0]

        # 存储高亮元素以便后续清除
        self._current_highlight_elements = [highlight_line]
        if start_marker: 
            self._current_highlight_elements.append(start_marker)
        if end_marker: 
            self._current_highlight_elements.append(end_marker)

        # 将其他曲线变暗淡
        for line in self.line_index_map:
            if line != target_line:
                line.set_alpha(0.3)
            else:
                line.set_alpha(0.6)

        # 更新画布
        self.canvas.draw()

    def _clear_previous_highlight(self):
        """清除上一次的高亮线段和标记"""
        logger.debug("开始清除之前的高亮...")
        if hasattr(self, '_current_highlight_elements') and self._current_highlight_elements:
            logger.debug(f"待清除元素: {self._current_highlight_elements}")
            elements_to_remove = list(self._current_highlight_elements)
            self._current_highlight_elements = []

            for i, element in enumerate(elements_to_remove):
                logger.debug(f"尝试移除元素 {i}: {element} (类型: {type(element)})")
                if element is None:
                    logger.warning(f"跳过 None 元素 {i}")
                    continue
                try:
                    if hasattr(element, 'remove') and callable(element.remove) and hasattr(element, 'axes') and element.axes:
                        element.remove()
                        logger.debug(f"成功移除元素 {i}")
                    else:
                        logger.warning(f"元素 {i} ({type(element)}) 没有有效的 remove 方法或已不在 axes 上")

                except NotImplementedError as nie:
                    logger.error(f"移除元素 {i} ({type(element)}) 时发生 NotImplementedError: {nie}", exc_info=False)
                except ValueError:
                    logger.warning(f"移除元素 {i} ({type(element)}) 时发生 ValueError (可能已移除)")
                    pass
                except AttributeError as ae:
                    logger.error(f"移除元素 {i} ({type(element)}) 时发生 AttributeError: {ae}")
                    pass
                except Exception as e:
                    logger.error(f"移除元素 {i} ({type(element)}) 时发生未知错误: {e}", exc_info=True)
        else:
            logger.debug("没有需要清除的高亮元素")

        # 恢复所有曲线的透明度
        if hasattr(self, 'line_index_map'):
            for line in self.line_index_map:
                try:
                    line.set_alpha(1.0)
                except AttributeError:
                    pass

    def _handle_table_sort(self, table: QTableWidget, logicalIndex: int):
        """处理表格排序请求，优先使用降序，并在排序后滚动到顶部"""
        try:
            header = table.horizontalHeader()
            current_order = header.sortIndicatorOrder()
            current_section = header.sortIndicatorSection()

            # 默认新排序为降序
            new_order = Qt.SortOrder.DescendingOrder

            # 如果点击的是当前已按降序排序的列，则切换为升序
            if current_section == logicalIndex and current_order == Qt.SortOrder.DescendingOrder:
                new_order = Qt.SortOrder.AscendingOrder

            # 执行排序
            table.sortByColumn(logicalIndex, new_order)

            # 滚动到顶部
            table.scrollToTop()
            logger.debug(f"表格 {table.objectName() if table.objectName() else 'UnnamedTable'} 按列 {logicalIndex} 排序，顺序: {new_order}, 已滚动到顶部")

        except Exception as e:
            logger.error(f"处理表格排序时出错: {e}", exc_info=True)

    def _export_trade_details(self):
        """导出交易明细表格为CSV文件"""
        try:
            row_count = self.trade_details_table.rowCount()
            col_count = self.trade_details_table.columnCount()
            if row_count == 0:
                QMessageBox.warning(self, "导出交易明细", "没有交易明细可导出")
                return

            # 弹出文件保存对话框
            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出交易明细", "", "CSV文件 (*.csv);;所有文件 (*)"
            )
            if not file_path:
                return  # 用户取消

            # 获取表头
            headers = []
            for col in range(col_count):
                header_item = self.trade_details_table.horizontalHeaderItem(col)
                headers.append(header_item.text() if header_item else f"列{col}")

            # 收集表格数据
            data_rows = []
            for row in range(row_count):
                row_data = []
                for col in range(col_count):
                    item = self.trade_details_table.item(row, col)
                    row_data.append(item.text() if item else "")
                data_rows.append(row_data)

            # 创建DataFrame并保存
            df = pd.DataFrame(data_rows, columns=headers)
            df.to_csv(file_path, index=False, encoding='utf-8-sig')

            QMessageBox.information(self, "导出成功", f"交易明细已成功导出到:\n{file_path}")

        except Exception as e:
            logger.error(f"导出交易明细时出错: {e}", exc_info=True)
            QMessageBox.critical(self, "导出错误", f"导出交易明细时出错: {str(e)}")

    def _export_trade_details_with_entry_indicators(self):
        """导出每笔交易 + 买入当日所有技术指标（来自指标文件）"""
        try:
            if not self.multi_results:
                QMessageBox.warning(self, "导出交易明细(含买入日指标)", "没有回测结果可导出，请先运行多指数回测")
                return

            timeframe = getattr(self, "current_timeframe", "daily") or "daily"

            # 默认文件名：包含策略/周期/时间范围
            safe_strategy = str(self.strategy_combo.currentData() or self.strategy_combo.currentText() or "strategy")
            safe_strategy = safe_strategy.replace(" ", "_")
            start_str = (self.start_date_edit.text() or "").strip() or "start"
            end_str = (self.end_date_edit.text() or "").strip() or "end"
            default_name = f"trades_with_entry_indicators_{safe_strategy}_{timeframe}_{start_str}_to_{end_str}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"

            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "导出交易明细(含买入日指标)",
                default_name,
                "Excel文件 (*.xlsx);;CSV文件 (*.csv);;所有文件 (*)",
            )
            if not file_path:
                return

            export_rows = []
            indicator_col_order = []
            indicator_col_seen = set()

            def _fmt_date(value):
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    return ""
                try:
                    return pd.to_datetime(value).strftime("%Y-%m-%d")
                except Exception:
                    return str(value)

            # 遍历每个指数的交易并拼接买入日指标
            for index_code, result in self.multi_results.items():
                if not isinstance(result, dict):
                    continue

                index_name = result.get("index_name", "")
                trades = result.get("trades") or []
                if not trades:
                    continue

                # 仅为该指数加载一次指标数据（按买入日期范围裁剪，减少后续查找开销）
                buy_dates = []
                for trade in trades:
                    if not isinstance(trade, dict):
                        continue
                    buy_date = trade.get("buy_date")
                    if buy_date is None:
                        continue
                    try:
                        buy_dates.append(pd.to_datetime(buy_date))
                    except Exception:
                        continue

                df = None
                df_indexed = None
                if buy_dates:
                    try:
                        start_dt = min(buy_dates)
                        end_dt = max(buy_dates)
                        df = self._load_and_cache_index_data(index_code, index_name or index_code, start_dt, end_dt, timeframe)
                        if df is not None and not df.empty and "date" in df.columns:
                            df = df.copy()
                            df["date"] = pd.to_datetime(df["date"], errors="coerce")
                            df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
                            df_indexed = df.set_index("date", drop=False)

                            for col in df.columns:
                                if col == "date":
                                    continue
                                prefixed = f"买入日_{col}"
                                if prefixed not in indicator_col_seen:
                                    indicator_col_seen.add(prefixed)
                                    indicator_col_order.append(prefixed)
                    except Exception as e:
                        logger.warning(f"加载指数 {index_code} 买入日指标数据失败: {e}")
                        df = None
                        df_indexed = None

                trade_no = 0
                for trade in trades:
                    if not isinstance(trade, dict):
                        continue
                    buy_date = trade.get("buy_date")
                    sell_date = trade.get("sell_date")
                    if buy_date is None or sell_date is None:
                        continue

                    trade_no += 1

                    trade_return = trade.get("return", 0) or 0
                    max_return = trade.get("max_return")
                    if max_return is None:
                        max_return = trade_return

                    try:
                        final_return_pct = float(trade_return) * 100
                    except Exception:
                        final_return_pct = np.nan
                    try:
                        max_return_pct = float(max_return) * 100
                    except Exception:
                        max_return_pct = np.nan

                    row = {
                        "指数代码": index_code,
                        "指数名称": index_name,
                        "交易序号": trade_no,
                        "买入日期": _fmt_date(buy_date),
                        "卖出日期": _fmt_date(sell_date),
                        "最大收益率(%)": max_return_pct,
                        "最终收益率(%)": final_return_pct,
                        "买入价": trade.get("buy_price", ""),
                        "卖出价": trade.get("sell_price", ""),
                    }

                    # 拼接买入日所有指标列（缺失则留空）
                    matched_date = ""
                    if df_indexed is not None and df is not None and not df.empty:
                        try:
                            buy_ts = pd.to_datetime(buy_date)
                        except Exception:
                            buy_ts = None

                        indicator_row = None
                        if buy_ts is not None:
                            try:
                                if buy_ts in df_indexed.index:
                                    indicator_row = df_indexed.loc[buy_ts]
                                    if isinstance(indicator_row, pd.DataFrame):
                                        indicator_row = indicator_row.iloc[0]
                                else:
                                    # 回退：取最近一个 <= 买入日期 的数据行
                                    prev_rows = df[df["date"] <= buy_ts]
                                    if not prev_rows.empty:
                                        indicator_row = prev_rows.iloc[-1]
                                if indicator_row is not None:
                                    matched_date = _fmt_date(indicator_row.get("date"))
                                    for col in df.columns:
                                        if col == "date":
                                            continue
                                        row[f"买入日_{col}"] = indicator_row.get(col)
                            except Exception:
                                indicator_row = None

                    row["买入日数据日期"] = matched_date
                    export_rows.append(row)

            if not export_rows:
                QMessageBox.information(self, "导出交易明细(含买入日指标)", "没有可导出的交易记录（或回测结果中无交易）")
                return

            df_out = pd.DataFrame(export_rows)

            base_cols = [
                "指数代码",
                "指数名称",
                "交易序号",
                "买入日期",
                "卖出日期",
                "最大收益率(%)",
                "最终收益率(%)",
                "买入价",
                "卖出价",
                "买入日数据日期",
            ]
            ordered_cols = [c for c in base_cols if c in df_out.columns]
            ordered_cols += [c for c in indicator_col_order if c in df_out.columns]
            ordered_cols += [c for c in df_out.columns if c not in set(ordered_cols)]
            df_out = df_out.reindex(columns=ordered_cols)

            if file_path.lower().endswith(".csv"):
                df_out.to_csv(file_path, index=False, encoding="utf-8-sig")
            else:
                if not file_path.lower().endswith(".xlsx"):
                    file_path = f"{file_path}.xlsx"
                try:
                    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
                        df_out.to_excel(writer, sheet_name="trades", index=False)
                except ImportError:
                    # openpyxl 不可用时回退为 CSV
                    fallback_csv = os.path.splitext(file_path)[0] + ".csv"
                    df_out.to_csv(fallback_csv, index=False, encoding="utf-8-sig")
                    file_path = fallback_csv

            QMessageBox.information(
                self,
                "导出成功",
                f"已导出 {len(df_out)} 笔交易（含买入日指标）到:\n{file_path}",
            )

        except Exception as e:
            logger.error(f"导出交易明细(含买入日指标)时出错: {e}", exc_info=True)
            QMessageBox.critical(self, "导出错误", f"导出交易明细(含买入日指标)时出错: {str(e)}")

    def _auto_export_trade_details_to_excel(self):
        """回测后自动导出交易明细（含买入日指标）到根目录"""
        try:
            if not self.multi_results:
                logger.warning("自动导出：没有回测结果可导出")
                self.statusBar().showMessage("自动导出失败：没有回测结果", 3000)
                return False

            timeframe = getattr(self, "current_timeframe", "daily") or "daily"

            # 自动生成文件名：交易明细_YYYYMMDD_HHMMSS.xlsx
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            file_name = f"交易明细_{timestamp}.xlsx"

            # 导出到根目录
            root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            file_path = os.path.join(root_dir, file_name)

            export_rows = []
            indicator_col_order = []
            indicator_col_seen = set()

            def _fmt_date(value):
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    return ""
                try:
                    return pd.to_datetime(value).strftime("%Y-%m-%d")
                except Exception:
                    return str(value)

            # 遍历每个指数的交易并拼接买入日指标
            for index_code, result in self.multi_results.items():
                if not isinstance(result, dict):
                    continue

                index_name = result.get("index_name", "")
                trades = result.get("trades") or []
                if not trades:
                    continue

                # 仅为该指数加载一次指标数据
                buy_dates = []
                for trade in trades:
                    if not isinstance(trade, dict):
                        continue
                    buy_date = trade.get("buy_date")
                    if buy_date is None:
                        continue
                    try:
                        buy_dates.append(pd.to_datetime(buy_date))
                    except Exception:
                        continue

                df = None
                df_indexed = None
                if buy_dates:
                    try:
                        start_dt = min(buy_dates)
                        end_dt = max(buy_dates)
                        df = self._load_and_cache_index_data(index_code, index_name or index_code, start_dt, end_dt, timeframe)
                        if df is not None and not df.empty and "date" in df.columns:
                            df = df.copy()
                            df["date"] = pd.to_datetime(df["date"], errors="coerce")
                            df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
                            df_indexed = df.set_index("date", drop=False)

                            for col in df.columns:
                                if col == "date":
                                    continue
                                prefixed = f"买入日_{col}"
                                if prefixed not in indicator_col_seen:
                                    indicator_col_seen.add(prefixed)
                                    indicator_col_order.append(prefixed)
                    except Exception as e:
                        logger.warning(f"自动导出：加载指数 {index_code} 买入日指标数据失败: {e}")
                        df = None
                        df_indexed = None

                trade_no = 0
                for trade in trades:
                    if not isinstance(trade, dict):
                        continue
                    buy_date = trade.get("buy_date")
                    sell_date = trade.get("sell_date")
                    if buy_date is None or sell_date is None:
                        continue

                    trade_no += 1

                    trade_return = trade.get("return", 0) or 0
                    max_return = trade.get("max_return")
                    if max_return is None:
                        max_return = trade_return

                    try:
                        final_return_pct = float(trade_return) * 100
                    except Exception:
                        final_return_pct = np.nan
                    try:
                        max_return_pct = float(max_return) * 100
                    except Exception:
                        max_return_pct = np.nan

                    row = {
                        "指数代码": index_code,
                        "指数名称": index_name,
                        "交易序号": trade_no,
                        "买入日期": _fmt_date(buy_date),
                        "卖出日期": _fmt_date(sell_date),
                        "最大收益率(%)": max_return_pct,
                        "最终收益率(%)": final_return_pct,
                        "买入价": trade.get("buy_price", ""),
                        "卖出价": trade.get("sell_price", ""),
                    }

                    # 拼接买入日所有指标列
                    matched_date = ""
                    if df_indexed is not None and df is not None and not df.empty:
                        try:
                            buy_ts = pd.to_datetime(buy_date)
                        except Exception:
                            buy_ts = None

                        indicator_row = None
                        if buy_ts is not None:
                            try:
                                if buy_ts in df_indexed.index:
                                    indicator_row = df_indexed.loc[buy_ts]
                                    if isinstance(indicator_row, pd.DataFrame):
                                        indicator_row = indicator_row.iloc[0]
                                else:
                                    prev_rows = df[df["date"] <= buy_ts]
                                    if not prev_rows.empty:
                                        indicator_row = prev_rows.iloc[-1]
                                if indicator_row is not None:
                                    matched_date = _fmt_date(indicator_row.get("date"))
                                    for col in df.columns:
                                        if col == "date":
                                            continue
                                        row[f"买入日_{col}"] = indicator_row.get(col)
                            except Exception:
                                indicator_row = None

                    row["买入日数据日期"] = matched_date
                    export_rows.append(row)

            if not export_rows:
                logger.info("自动导出：没有可导出的交易记录")
                self.statusBar().showMessage("自动导出：没有交易记录", 3000)
                return False

            df_out = pd.DataFrame(export_rows)

            base_cols = [
                "指数代码",
                "指数名称",
                "交易序号",
                "买入日期",
                "卖出日期",
                "最大收益率(%)",
                "最终收益率(%)",
                "买入价",
                "卖出价",
                "买入日数据日期",
            ]
            ordered_cols = [c for c in base_cols if c in df_out.columns]
            ordered_cols += [c for c in indicator_col_order if c in df_out.columns]
            ordered_cols += [c for c in df_out.columns if c not in set(ordered_cols)]
            df_out = df_out.reindex(columns=ordered_cols)

            try:
                with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
                    df_out.to_excel(writer, sheet_name="trades", index=False)
            except ImportError:
                # openpyxl 不可用时回退为 CSV
                fallback_csv = os.path.splitext(file_path)[0] + ".csv"
                df_out.to_csv(fallback_csv, index=False, encoding="utf-8-sig")
                file_path = fallback_csv

            logger.info(f"自动导出交易明细成功: {file_path}")
            self.statusBar().showMessage(f"已自动导出 {len(df_out)} 笔交易到: {file_path}", 5000)
            return True

        except Exception as e:
            logger.error(f"自动导出交易明细时出错: {e}", exc_info=True)
            self.statusBar().showMessage(f"自动导出失败: {str(e)}", 5000)
            return False

    def _export_high_max_return_trades(self):
        """导出最大收益率>20%的交易到Excel"""
        try:
            if not self.multi_results:
                QMessageBox.warning(self, "导出高收益交易", "没有回测结果可导出，请先运行多指数回测")
                return

            threshold = 0.20  # 20%
            export_rows = []

            for index_code, result in self.multi_results.items():
                if not isinstance(result, dict):
                    continue

                index_name = result.get("index_name", "")
                trades = result.get("trades") or []

                for trade in trades:
                    if not isinstance(trade, dict):
                        continue

                    max_return = trade.get("max_return")
                    trade_return = trade.get("return", 0) or 0

                    # 兼容缺失 max_return 的旧数据：回退到实际收益率
                    if max_return is None:
                        max_return = trade_return

                    try:
                        max_return_float = float(max_return)
                    except Exception:
                        continue

                    if max_return_float <= threshold:
                        continue

                    buy_date = trade.get("buy_date")
                    sell_date = trade.get("sell_date")

                    def _fmt_date(value):
                        if value is None:
                            return ""
                        try:
                            return pd.to_datetime(value).strftime("%Y-%m-%d")
                        except Exception:
                            return str(value)

                    export_rows.append(
                        {
                            "指数代码": index_code,
                            "指数名称": index_name,
                            "买入日期": _fmt_date(buy_date),
                            "卖出日期": _fmt_date(sell_date),
                            "买入价": trade.get("buy_price", ""),
                            "卖出价": trade.get("sell_price", ""),
                            "收益率(%)": float(trade_return) * 100,
                            "最大收益率(%)": max_return_float * 100,
                        }
                    )

            if not export_rows:
                QMessageBox.information(self, "导出高收益交易", "没有找到最大收益率>20%的交易")
                return

            default_name = f"high_max_return_trades_gt20pct_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "导出最大收益>20%交易",
                default_name,
                "Excel文件 (*.xlsx);;CSV文件 (*.csv);;所有文件 (*)",
            )
            if not file_path:
                return

            df = pd.DataFrame(export_rows)
            if "最大收益率(%)" in df.columns:
                df = df.sort_values(by="最大收益率(%)", ascending=False)

            if file_path.lower().endswith(".csv"):
                df.to_csv(file_path, index=False, encoding="utf-8-sig")
            else:
                if not file_path.lower().endswith(".xlsx"):
                    file_path = f"{file_path}.xlsx"
                with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
                    df.to_excel(writer, sheet_name="trades_gt20pct", index=False)

            QMessageBox.information(
                self,
                "导出成功",
                f"已导出 {len(df)} 笔最大收益率>20%的交易到:\n{file_path}",
            )

        except Exception as e:
            logger.error(f"导出高收益交易时出错: {e}", exc_info=True)
            QMessageBox.critical(self, "导出错误", f"导出高收益交易时出错: {str(e)}")

    def _update_daily_comparison_table(self):
        """更新日度收益对比表格显示"""
        try:
            if getattr(self, "current_timeframe", "daily") == "weekly":
                self.daily_comparison_table.setSortingEnabled(False)
                self.daily_comparison_table.setRowCount(0)
                self.daily_comparison_table.insertRow(0)
                no_data_item = QTableWidgetItem("周线模式未计算日度对比")
                no_data_item.setForeground(QColor('gray'))
                self.daily_comparison_table.setItem(0, 0, no_data_item)
                self.daily_comparison_table.setSpan(0, 0, 1, self.daily_comparison_table.columnCount())
                self.comparison_stats_label.setText("战胜概率: -- | 平均超额收益: -- | 最大超额收益: --")
                return

            # 计算对比数据
            comparison_data = self._calculate_daily_comparison_data()

            # 禁用排序以提高性能
            self.daily_comparison_table.setSortingEnabled(False)
            self.daily_comparison_table.setRowCount(0)

            if not comparison_data:
                # 没有数据时显示提示
                self.daily_comparison_table.insertRow(0)
                no_data_item = QTableWidgetItem("暂无组合净值数据 - 请先运行多指数回测")
                no_data_item.setForeground(QColor('gray'))
                self.daily_comparison_table.setItem(0, 0, no_data_item)
                self.daily_comparison_table.setSpan(0, 0, 1, self.daily_comparison_table.columnCount())

                # 更新统计标签
                self.comparison_stats_label.setText("战胜概率: -- | 平均超额收益: -- | 最大超额收益: --")
                return

            # 填充表格数据 (显示所有数据)
            display_rows = len(comparison_data)

            for i, data in enumerate(comparison_data):
                self.daily_comparison_table.insertRow(i)

                # 日期
                date_item = QTableWidgetItem(data['date'])
                self.daily_comparison_table.setItem(i, 0, date_item)

                # 组合日收益率
                portfolio_return = data['portfolio_return']
                portfolio_item = NumericTableItem(portfolio_return, f"{portfolio_return:.3f}")
                if portfolio_return > 0:
                    portfolio_item.setForeground(QColor('red'))
                elif portfolio_return < 0:
                    portfolio_item.setForeground(QColor('green'))
                self.daily_comparison_table.setItem(i, 1, portfolio_item)

                # 沪深300日收益率
                benchmark_return = data['benchmark_return']
                benchmark_item = NumericTableItem(benchmark_return, f"{benchmark_return:.3f}")
                if benchmark_return > 0:
                    benchmark_item.setForeground(QColor('red'))
                elif benchmark_return < 0:
                    benchmark_item.setForeground(QColor('green'))
                self.daily_comparison_table.setItem(i, 2, benchmark_item)

                # 超额收益率
                excess_return = data['excess_return']
                excess_item = NumericTableItem(excess_return, f"{excess_return:.3f}")
                if excess_return > 0:
                    excess_item.setForeground(QColor('blue'))
                    excess_item.setToolTip("跑赢沪深300")
                else:
                    excess_item.setForeground(QColor('orange'))
                    excess_item.setToolTip("跑输沪深300")
                self.daily_comparison_table.setItem(i, 3, excess_item)

                # 累计超额收益率
                cumulative_excess = data['cumulative_excess_return']
                cumulative_item = NumericTableItem(cumulative_excess, f"{cumulative_excess:.3f}")
                if cumulative_excess > 0:
                    cumulative_item.setForeground(QColor('darkBlue'))
                else:
                    cumulative_item.setForeground(QColor('darkRed'))
                self.daily_comparison_table.setItem(i, 4, cumulative_item)

            # 调整列宽
            self.daily_comparison_table.resizeColumnsToContents()

            # 重新启用排序
            self.daily_comparison_table.setSortingEnabled(True)

            # 滚动到最底部（显示最新数据）
            self.daily_comparison_table.scrollToBottom()

            # 更新统计信息标签
            if hasattr(self, 'comparison_stats'):
                stats = self.comparison_stats
                stats_text = (f"战胜概率: {stats['win_probability']:.1f}% "
                             f"({stats['win_days']}/{stats['total_days']}天) | "
                             f"平均超额收益: {stats['avg_excess_return']:.3f}% | "
                             f"最大超额收益: {stats['max_excess_return']:.3f}%")
                self.comparison_stats_label.setText(stats_text)

                # 根据战胜概率设置标签颜色
                if stats['win_probability'] >= 60:
                    color = "color: #2E7D32;"  # 深绿色
                elif stats['win_probability'] >= 50:
                    color = "color: #F57C00;"  # 橙色
                else:
                    color = "color: #C62828;"  # 深红色

                self.comparison_stats_label.setStyleSheet(f"font-weight: bold; {color} padding: 5px;")

            logger.info(f"日度收益对比表格已更新，显示 {display_rows} 行数据")

        except Exception as e:
            logger.error(f"更新日度收益对比表格时出错: {str(e)}", exc_info=True)

    def _export_daily_comparison(self):
        """导出日度收益对比数据为CSV文件"""
        try:
            row_count = self.daily_comparison_table.rowCount()
            col_count = self.daily_comparison_table.columnCount()

            if row_count == 0:
                QMessageBox.warning(self, "导出日度收益对比", "没有日度收益对比数据可导出")
                return

            # 弹出文件保存对话框
            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出日度收益对比数据", "", "CSV文件 (*.csv);;所有文件 (*)"
            )
            if not file_path:
                return  # 用户取消

            # 获取表头
            headers = []
            for col in range(col_count):
                header_item = self.daily_comparison_table.horizontalHeaderItem(col)
                headers.append(header_item.text() if header_item else f"列{col}")

            # 收集表格数据
            data_rows = []
            for row in range(row_count):
                row_data = []
                for col in range(col_count):
                    item = self.daily_comparison_table.item(row, col)
                    row_data.append(item.text() if item else "")
                data_rows.append(row_data)

            # 创建DataFrame并保存
            df = pd.DataFrame(data_rows, columns=headers)
            df.to_csv(file_path, index=False, encoding='utf-8-sig')

            # 添加统计信息到文件末尾
            if hasattr(self, 'comparison_stats'):
                stats = self.comparison_stats
                stats_text = f"\n\n统计信息:\n"
                stats_text += f"战胜概率: {stats['win_probability']:.2f}% ({stats['win_days']}/{stats['total_days']}天)\n"
                stats_text += f"平均超额收益: {stats['avg_excess_return']:.3f}%\n"
                stats_text += f"最大超额收益: {stats['max_excess_return']:.3f}%\n"
                stats_text += f"最小超额收益: {stats['min_excess_return']:.3f}%\n"

                # 追加统计信息到文件
                with open(file_path, 'a', encoding='utf-8-sig') as f:
                    f.write(stats_text)

            QMessageBox.information(self, "导出成功", f"日度收益对比数据已成功导出到:\n{file_path}")
            logger.info(f"日度收益对比数据已导出到: {file_path}, 共 {row_count} 行数据")

        except Exception as e:
            logger.error(f"导出日度收益对比数据时出错: {e}", exc_info=True)
            QMessageBox.critical(self, "导出错误", f"导出日度收益对比数据时出错: {str(e)}")

    def _save_metrics_data(self):
        """将所有回测指标（包括预期盈利）保存到固定的CSV文件中，并直接覆盖"""
        try:
            if not self.multi_results:
                QMessageBox.warning(self, "保存指标数据", "没有可保存的回测结果")
                return

            # 定义固定的保存路径和文件名
            # 使用os.path.join确保路径分隔符正确
            # __file__ 是当前脚本的路径
            base_dir = os.path.dirname(os.path.abspath(__file__))
            target_dir = os.path.join(base_dir, "processed_data")
            file_path = os.path.join(target_dir, "multi_index_backtest_metrics.csv")

            # 确保目标目录存在，如果不存在则创建
            os.makedirs(target_dir, exist_ok=True)

            # 收集所有指标数据
            metrics_data = []
            for index_code, result in self.multi_results.items():
                trade_stats = result.get('trade_stats', {})
                win_rate = result.get('win_rate', 0)
                avg_profit = trade_stats.get('avg_profit', 0)
                avg_loss = trade_stats.get('avg_loss', 0)
                
                # 计算预期盈利
                expected_profit = (win_rate * avg_profit) - ((1 - win_rate) * abs(avg_loss))

                metrics_data.append({
                    'index_code': index_code,
                    'index_name': result.get('index_name', ''),
                    'final_portfolio': result.get('final_portfolio', 0),
                    'total_return_pct': round(result.get('total_return', 0) * 100, 4),
                    'annual_return_pct': round(result.get('annual_return', 0) * 100, 4),
                    'max_drawdown_pct': round(result.get('max_drawdown', 0) * 100, 4),
                    'win_rate_pct': round(win_rate * 100, 4),
                    'total_trades': result.get('total_trades', 0),
                    'winning_trades': result.get('winning_trades', 0),
                    'avg_profit_pct': round(avg_profit, 4),
                    'avg_loss_pct': round(avg_loss, 4),
                    'profit_loss_ratio': round(trade_stats.get('profit_loss_ratio', 0), 4),
                    'expected_profit_pct': round(expected_profit, 4),
                    'sortino_ratio': round(result.get('sortino_ratio', 0), 4)
                })

            # 转换为DataFrame并保存，直接覆盖
            results_df = pd.DataFrame(metrics_data)
            results_df.to_csv(file_path, index=False, encoding='utf-8-sig')

            # 在状态栏显示成功消息
            self.statusBar().showMessage(f"指标数据已成功保存到: {os.path.join('processed_data', 'multi_index_backtest_metrics.csv')}", 5000)
            logger.info(f"指标数据已成功保存到: {file_path}")

        except Exception as e:
            logger.error(f"保存指标数据时出错: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "保存错误", f"保存指标数据时出错: {str(e)}")

    def _calculate_portfolio_curve(self, selected_indices=None, *, allow_batch_loading: bool = True, show_warning: bool = True):
        """计算组合净值曲线

        Args:
            selected_indices (list, optional): 指定要包含在组合中的指数列表。
                                             如果为None，则使用所有回测结果中的指数。
            allow_batch_loading (bool): 是否允许从分批回测临时文件中按需加载完整 equity_curve。
                                        适用于用户明确需要组合净值/组合收益展示的场景；在批量指标计算中建议关闭以避免耗时。
            show_warning (bool): 当无法计算组合净值时是否弹窗提示。用于避免后台/批量计算时频繁弹窗。
        """
        try:
            # 缓存：全量组合的净值曲线可复用（例如日/周/月战胜概率、月度/年度收益等会多次调用）
            if selected_indices is None and getattr(self, "portfolio_curve", None):
                return self.portfolio_curve

            if not self.multi_results:
                if show_warning:
                    QMessageBox.warning(self, "计算组合净值", "请先运行多指数回测！")
                return None

            # 统一整理需要纳入组合的指数列表（去重，保序）
            if selected_indices is None:
                requested_indices = list((self.multi_results or {}).keys())
            else:
                requested_indices = [code for code in selected_indices if code]

            seen_codes = set()
            requested_indices = [code for code in requested_indices if not (code in seen_codes or seen_codes.add(code))]

            # 动态等权组合：对每个指数按自身起点归一化，随后对同一日期的可用指数做均值
            sum_by_date = {}
            count_by_date = {}
            processed_indices = 0

            def accumulate_equity_curve(equity_curve):
                if not equity_curve:
                    return False

                base = None
                for entry in equity_curve:
                    if not isinstance(entry, dict):
                        continue
                    value = entry.get("portfolio_value")
                    if value is None:
                        continue
                    try:
                        base = float(value)
                        break
                    except Exception:
                        continue

                if base is None or abs(base) <= 1e-12:
                    base = 1.0

                processed_any = False
                for entry in equity_curve:
                    if not isinstance(entry, dict):
                        continue
                    date_str = entry.get("date")
                    value = entry.get("portfolio_value")
                    if date_str is None or value is None:
                        continue
                    try:
                        date = pd.to_datetime(date_str)
                        normalized_value = float(value) / base
                    except Exception:
                        continue

                    sum_by_date[date] = sum_by_date.get(date, 0.0) + normalized_value
                    count_by_date[date] = count_by_date.get(date, 0) + 1
                    processed_any = True

                return processed_any

            # 1) 优先使用内存中的 equity_curve
            missing_codes = []
            for index_code in requested_indices:
                result = self.multi_results.get(index_code) if self.multi_results else None
                equity_curve = result.get("equity_curve") if isinstance(result, dict) else None
                if equity_curve:
                    if accumulate_equity_curve(equity_curve):
                        processed_indices += 1
                else:
                    missing_codes.append(index_code)

            # 2) 分批回测模式：按需从临时文件补齐缺失的 equity_curve
            if allow_batch_loading and missing_codes and getattr(self, "batch_files", None):
                import gc

                remaining = set(missing_codes)
                for batch_index in range(len(self.batch_files)):
                    if not remaining:
                        break

                    batch_results = self._load_batch_results(batch_index)
                    if not isinstance(batch_results, dict) or not batch_results:
                        continue

                    for index_code, result in batch_results.items():
                        if index_code not in remaining:
                            continue

                        equity_curve = result.get("equity_curve") if isinstance(result, dict) else None
                        if equity_curve:
                            if accumulate_equity_curve(equity_curve):
                                processed_indices += 1
                        remaining.discard(index_code)

                    del batch_results
                    gc.collect()
            
            # 检查最小指数要求（轮动统计时允许单个指数）
            min_required = 1 if selected_indices is not None else 2
            if processed_indices < min_required:
                if selected_indices is not None:
                    logger.warning(f"指定指数组合包含可用权益曲线数量不足: {processed_indices}")
                    return None

                if show_warning:
                    QMessageBox.warning(self, "计算组合净值", "至少需要2个指数的回测结果才能计算组合净值！")
                return None

            if not sum_by_date:
                if show_warning:
                    QMessageBox.warning(self, "计算组合净值", "所选指数没有有效的交易日数据！")
                return None

            dates_sorted = sorted(sum_by_date.keys())
            portfolio_curve = [
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "portfolio_value": (sum_by_date[date] / count_by_date[date]) if count_by_date.get(date, 0) else np.nan,
                }
                for date in dates_sorted
            ]
            portfolio_curve = [row for row in portfolio_curve if not pd.isna(row["portfolio_value"])]

            logger.info(f"组合净值计算完成，包含 {len(portfolio_curve)} 个交易日 (指数数: {processed_indices})")

            if selected_indices is None:
                self.portfolio_curve = portfolio_curve

            return portfolio_curve
            
        except Exception as e:
            logger.error(f"计算组合净值时出错: {str(e)}", exc_info=True)
            if show_warning:
                QMessageBox.critical(self, "计算错误", f"计算组合净值时出错: {str(e)}")
            return None

    def _calculate_portfolio_metrics(self, portfolio_curve):
        """计算组合的性能指标"""
        try:
            if not portfolio_curve:
                return {}

            timeframe = getattr(self, "current_timeframe", "daily")
            periods_per_year = 252 if timeframe == "daily" else 52
            
            # 提取净值数据
            values = [entry['portfolio_value'] for entry in portfolio_curve]
            dates = [pd.to_datetime(entry['date']) for entry in portfolio_curve]
            
            # 计算总收益率
            total_return = (values[-1] - values[0]) / values[0]
            
            # 计算年化收益率
            if timeframe == "weekly":
                periods = len(values) - 1
                if periods > 0:
                    annual_return = (values[-1] / values[0]) ** (periods_per_year / periods) - 1
                else:
                    annual_return = total_return
            else:
                start_date = dates[0]
                end_date = dates[-1]
                days = (end_date - start_date).days
                years = days / 365.25
                if years > 0:
                    annual_return = (values[-1] / values[0]) ** (1 / years) - 1
                else:
                    annual_return = total_return
            
            # 计算最大回撤
            max_drawdown, max_drawdown_start, max_drawdown_end = self._calculate_max_drawdown_info(values, dates)
            max_drawdown_start_str = max_drawdown_start.strftime('%Y-%m-%d') if max_drawdown_start else None
            max_drawdown_end_str = max_drawdown_end.strftime('%Y-%m-%d') if max_drawdown_end else None
            
            # 计算周期收益率序列
            daily_returns = []
            for i in range(1, len(values)):
                daily_return = (values[i] - values[i-1]) / values[i-1]
                daily_returns.append(daily_return)
            
            # 计算夏普比率（假设无风险利率为3%）
            risk_free_rate = 0.03 / periods_per_year  # 按交易周期调整无风险利率
            avg_daily_return = 0
            if daily_returns:
                avg_daily_return = np.mean(daily_returns)
                std_daily_return = np.std(daily_returns)
                if std_daily_return > 0:
                    sharpe_ratio = (avg_daily_return - risk_free_rate) / std_daily_return * np.sqrt(periods_per_year)
                else:
                    sharpe_ratio = 0
            else:
                sharpe_ratio = 0
            
            # 计算Sortino比率
            negative_returns = [r for r in daily_returns if r < 0]
            if negative_returns:
                downside_std = np.std(negative_returns)
                if downside_std > 0:
                    sortino_ratio = (avg_daily_return - risk_free_rate) / downside_std * np.sqrt(periods_per_year)
                else:
                    sortino_ratio = 0
            else:
                sortino_ratio = sharpe_ratio

            # 计算最长新高修复时间
            max_recovery_days = self._calculate_max_recovery_time(values, dates)

            metrics = {
                'total_return': total_return,
                'annual_return': annual_return,
                'max_drawdown': max_drawdown,
                'max_drawdown_start_date': max_drawdown_start_str,
                'max_drawdown_end_date': max_drawdown_end_str,
                'sharpe_ratio': sharpe_ratio,
                'sortino_ratio': sortino_ratio,
                'max_recovery_days': max_recovery_days,
                'final_portfolio': values[-1],
                'trading_days': len(values)
            }
            
            logger.info(f"组合指标计算完成: 总收益率 {total_return*100:.2f}%, 年化收益率 {annual_return*100:.2f}%, 最大回撤 {max_drawdown*100:.2f}%")
            return metrics
            
        except Exception as e:
            logger.error(f"计算组合指标时出错: {str(e)}", exc_info=True)
            return {}

    def _calculate_max_drawdown_info(self, values, dates):
        """返回最大回撤数值及对应起止日期"""
        try:
            if not values or not dates:
                return 0, None, None

            peak = values[0]
            peak_date = dates[0]
            max_drawdown = 0
            max_drawdown_start = None
            max_drawdown_end = None

            for value, date in zip(values, dates):
                if value > peak:
                    peak = value
                    peak_date = date
                if peak == 0:
                    continue
                drawdown = (peak - value) / peak
                if drawdown > max_drawdown:
                    max_drawdown = drawdown
                    max_drawdown_start = peak_date
                    max_drawdown_end = date

            return max_drawdown, max_drawdown_start, max_drawdown_end

        except Exception as e:
            logger.error(f"计算最大回撤信息时出错: {str(e)}", exc_info=True)
            return 0, None, None

    def _calculate_max_recovery_time(self, values, dates):
        """计算最长新高修复时间（天数）"""
        try:
            if len(values) <= 1:
                return 0

            # 记录新高点和对应的日期索引
            high_points = []  # [(index, value, date)]
            current_high = values[0]
            high_points.append((0, current_high, dates[0]))

            # 找出所有新高点
            for i, value in enumerate(values):
                if value > current_high:
                    current_high = value
                    high_points.append((i, value, dates[i]))

            # 如果只有一个高点，说明净值一直在下跌，返回特殊值
            if len(high_points) <= 1:
                # 返回从第一天到最后一天的天数，表示从未恢复新高
                return (dates[-1] - dates[0]).days

            # 计算各个新高点之间的时间间隔
            max_recovery_days = 0
            for i in range(len(high_points) - 1):
                current_high_date = high_points[i][2]
                next_high_date = high_points[i + 1][2]
                recovery_days = (next_high_date - current_high_date).days
                max_recovery_days = max(max_recovery_days, recovery_days)

            return max_recovery_days

        except Exception as e:
            logger.error(f"计算最长新高修复时间时出错: {str(e)}", exc_info=True)
            return 0

    def _calculate_single_index_max_recovery_time(self, result):
        """计算单个指数的最长新高修复时间"""
        try:
            if not result or 'equity_curve' not in result:
                return 0

            equity_curve = result['equity_curve']
            if len(equity_curve) <= 1:
                return 0

            # 提取净值和日期
            values = [entry['portfolio_value'] for entry in equity_curve]
            dates = [pd.to_datetime(entry['date']) for entry in equity_curve]

            # 使用相同的计算逻辑
            return self._calculate_max_recovery_time(values, dates)

        except Exception as e:
            logger.error(f"计算单指数最长新高修复时间时出错: {str(e)}", exc_info=True)
            return 0

    def _calculate_rotation_statistics(self):
        """计算轮动统计：默认指数组合与每个临时指数的单独组合统计"""
        try:
            if not self.selected_default_indices or not self.selected_temp_indices:
                logger.warning("轮动统计需要同时有默认指数和临时指数")
                return

            logger.info(f"开始计算轮动统计: {len(self.selected_default_indices)} 个默认指数, {len(self.selected_temp_indices)} 个临时指数")

            # 清空之前的轮动统计结果
            self.rotation_statistics = []

            # 1. 添加默认组合统计（仅默认指数）
            if len(self.selected_default_indices) >= 1:
                logger.info("计算默认组合（仅默认指数）...")
                default_curve = self._calculate_portfolio_curve(self.selected_default_indices)
                if default_curve:
                    default_metrics = self._calculate_portfolio_metrics(default_curve)
                    default_combination = {
                        'combination_name': f"默认组合({len(self.selected_default_indices)}个指数)",
                        'combination_indices': self.selected_default_indices.copy(),
                        'combination_type': 'default',
                        'metrics': default_metrics
                    }
                    self.rotation_statistics.append(default_combination)
                    logger.info("默认组合统计计算完成")

            # 2. 添加总组合统计（已有的portfolio_metrics）
            if hasattr(self, 'portfolio_metrics') and self.portfolio_metrics:
                total_combination = {
                    'combination_name': f"总组合({len(self.selected_default_indices)}默认+{len(self.selected_temp_indices)}临时)",
                    'combination_indices': self.selected_default_indices + self.selected_temp_indices,
                    'combination_type': 'total',
                    'metrics': self.portfolio_metrics.copy()
                }
                self.rotation_statistics.append(total_combination)

            # 计算每个轮动组合（默认指数 + 单个临时指数）
            for temp_index in self.selected_temp_indices:
                combination_indices = self.selected_default_indices + [temp_index]

                # 获取临时指数的名称
                temp_index_name = temp_index
                for index_code, result in self.multi_results.items():
                    if index_code == temp_index:
                        temp_index_name = result.get('index_name', temp_index)
                        break

                combination_name = f"默认组合+{temp_index_name}"

                logger.info(f"计算轮动组合: {combination_name}")

                # 计算这个组合的净值曲线
                rotation_curve = self._calculate_portfolio_curve(combination_indices)

                if rotation_curve:
                    # 计算这个组合的指标
                    rotation_metrics = self._calculate_portfolio_metrics(rotation_curve)

                    rotation_combination = {
                        'combination_name': combination_name,
                        'combination_indices': combination_indices,
                        'combination_type': 'rotation',
                        'temp_index': temp_index,
                        'temp_index_name': temp_index_name,
                        'metrics': rotation_metrics
                    }

                    self.rotation_statistics.append(rotation_combination)
                    logger.info(f"轮动组合 {combination_name} 计算完成")
                else:
                    logger.warning(f"轮动组合 {combination_name} 计算失败")

            logger.info(f"轮动统计计算完成，共生成 {len(self.rotation_statistics)} 个组合统计")

        except Exception as e:
            logger.error(f"计算轮动统计时出错: {str(e)}", exc_info=True)
            self.rotation_statistics = []

    def _show_portfolio_curve(self):
        """显示组合净值曲线"""
        try:
            # 计算组合净值曲线
            portfolio_curve = self._calculate_portfolio_curve()
            if portfolio_curve is None:
                return
            
            # 计算组合性能指标
            portfolio_metrics = self._calculate_portfolio_metrics(portfolio_curve)
            self.portfolio_curve = portfolio_curve
            self.portfolio_metrics = portfolio_metrics
            
            # 清除当前图表
            self.fig.clear()
            
            # 创建新的子图
            ax = self.fig.add_subplot(111)
            
            # 绘制各个指数的净值曲线（半透明）
            for index_code, result in self.multi_results.items():
                if 'equity_curve' not in result:
                    continue
                
                equity_curve = result['equity_curve']
                dates = [pd.to_datetime(entry['date']) for entry in equity_curve]
                values = [entry['portfolio_value'] for entry in equity_curve]
                
                # 归一化（从1开始）
                if values and values[0] != 0:
                    normalized_values = [v / values[0] for v in values]
                else:
                    normalized_values = values
                
                index_name = result.get('index_name', index_code)
                ax.plot(dates, normalized_values, alpha=0.3, linewidth=1, 
                       label=f"{index_name}", color='gray')
            
            # 绘制组合净值曲线（突出显示）
            portfolio_dates = [pd.to_datetime(entry['date']) for entry in portfolio_curve]
            portfolio_values = [entry['portfolio_value'] for entry in portfolio_curve]
            
            ax.plot(portfolio_dates, portfolio_values, color='red', linewidth=3, 
                   label=f"投资组合 (等权重)", alpha=0.9)
            
            # 设置图表标题和标签
            ax.set_title("投资组合净值曲线对比", fontsize=14, fontweight='bold')
            ax.set_xlabel("日期")
            ax.set_ylabel("净值 (归一化)")
            ax.grid(True, alpha=0.3)
            ax.legend()
            
            # 格式化x轴日期
            self.fig.autofmt_xdate()
            
            # 更新画布
            self.canvas.draw()
            
            # 更新组合净值统计区域
            self._update_portfolio_summary()

            # 更新日度收益对比表格
            self._update_daily_comparison_table()

            # 更新月度收益表格以包含组合数据
            self._update_monthly_returns_table()
            self._update_annual_returns_table()

            logger.info("组合净值曲线显示完成")
            
        except Exception as e:
            logger.error(f"显示组合净值曲线时出错: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "显示错误", f"显示组合净值曲线时出错: {str(e)}")

    def _add_portfolio_to_summary(self, portfolio_metrics):
        """在汇总表格中添加组合统计行"""
        # 由于需求变更，现在组合净值将显示在独立区域，不再添加到汇总表格中
        # 保留此方法为空，以免影响现有调用
        pass

    def _update_portfolio_summary(self):
        """更新组合净值统计区域（支持轮动统计多行显示）"""
        try:
            # 暂时禁用排序以避免在填充数据时触发排序
            self.portfolio_summary_table.setSortingEnabled(False)

            # 清除表格
            self.portfolio_summary_table.setRowCount(0)

            # 确定要显示的数据
            display_data = []

            # 检查是否是动量轮动策略结果
            if hasattr(self, 'momentum_rotation_results'):
                logger.info("显示动量轮动策略数据")
                results = self.momentum_rotation_results

                # 计算动量轮动策略的指标
                portfolio_df = results['portfolio_curve']
                returns = portfolio_df['returns'].dropna()
                portfolio_values = portfolio_df['portfolio_value'].tolist()
                portfolio_dates_source = portfolio_df['date'] if 'date' in portfolio_df.columns else portfolio_df.index
                portfolio_dates = pd.to_datetime(portfolio_dates_source).tolist()

                max_drawdown_value, max_drawdown_start, max_drawdown_end = self._calculate_max_drawdown_info(
                    portfolio_values,
                    portfolio_dates
                )
                max_drawdown_start_str = max_drawdown_start.strftime('%Y-%m-%d') if max_drawdown_start else None
                max_drawdown_end_str = max_drawdown_end.strftime('%Y-%m-%d') if max_drawdown_end else None

                # 计算基本指标
                total_return = results['total_return']
                annual_return = results['annual_return']

                # 计算最大回撤
                cumulative = (1 + returns).cumprod()
                rolling_max = cumulative.expanding().max()
                drawdown = (cumulative - rolling_max) / rolling_max

                # 计算索提诺比率
                downside_returns = returns[returns < 0]
                if len(downside_returns) > 0:
                    downside_std = downside_returns.std() * np.sqrt(252)
                    sortino_ratio = annual_return / downside_std if downside_std != 0 else 0
                else:
                    sortino_ratio = 0

                # 计算最大恢复天数
                max_recovery_days = 0
                if len(drawdown) > 0:
                    in_drawdown = False
                    drawdown_start = 0
                    for i, dd in enumerate(drawdown):
                        if dd < 0 and not in_drawdown:
                            in_drawdown = True
                            drawdown_start = i
                        elif dd >= 0 and in_drawdown:
                            in_drawdown = False
                            recovery_days = i - drawdown_start
                            max_recovery_days = max(max_recovery_days, recovery_days)

                momentum_metrics = {
                    'final_portfolio': results['final_value'],
                    'total_return': total_return,
                    'annual_return': annual_return,
                    'max_drawdown': max_drawdown_value,
                    'max_drawdown_start_date': max_drawdown_start_str,
                    'max_drawdown_end_date': max_drawdown_end_str,
                    'sortino_ratio': sortino_ratio,
                    'max_recovery_days': max_recovery_days
                }

                momentum_combination = {
                    'combination_name': "动量轮动策略",
                    'combination_type': 'momentum_rotation',
                    'metrics': momentum_metrics
                }
                display_data = [momentum_combination]

            # 如果启用了轮动统计且有轮动统计数据
            elif (self.enable_rotation_stats.isChecked() and
                  hasattr(self, 'rotation_statistics') and
                  self.rotation_statistics):

                logger.info(f"显示轮动统计数据，共 {len(self.rotation_statistics)} 个组合")
                display_data = self.rotation_statistics

            # 否则只显示基础组合数据
            elif hasattr(self, 'portfolio_metrics') and self.portfolio_metrics:
                logger.info("显示基础组合数据")
                basic_combination = {
                    'combination_name': "基础组合",
                    'combination_type': 'basic',
                    'metrics': self.portfolio_metrics
                }
                display_data = [basic_combination]

            # 如果没有任何数据，显示空行
            if not display_data:
                self.portfolio_summary_table.setRowCount(1)
                for col in range(self.portfolio_summary_table.columnCount()):
                    value_item = QTableWidgetItem("--")
                    value_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.portfolio_summary_table.setItem(0, col, value_item)
                return

            # 设置表格行数
            self.portfolio_summary_table.setRowCount(len(display_data))

            # 填充表格数据
            for row, combination in enumerate(display_data):
                combination_name = combination.get('combination_name', f"组合{row+1}")
                combination_type = combination.get('combination_type', 'unknown')
                metrics = combination.get('metrics', {})

                # 获取战胜概率数据
                daily_win_prob = 0
                weekly_win_prob = 0
                monthly_win_prob = 0

                if hasattr(self, 'daily_win_probabilities') and self.daily_win_probabilities:
                    daily_win_prob = self.daily_win_probabilities.get('PORTFOLIO', {}).get('win_probability', 0)
                if hasattr(self, 'weekly_win_probabilities') and self.weekly_win_probabilities:
                    weekly_win_prob = self.weekly_win_probabilities.get('PORTFOLIO', {}).get('win_probability', 0)
                if hasattr(self, 'monthly_win_probabilities') and self.monthly_win_probabilities:
                    monthly_win_prob = self.monthly_win_probabilities.get('PORTFOLIO', {}).get('win_probability', 0)

                # 准备数值数据（用于排序）
                max_drawdown_value = metrics.get('max_drawdown', 0) * 100
                max_drawdown_start = metrics.get('max_drawdown_start_date')
                max_drawdown_end = metrics.get('max_drawdown_end_date')
                if max_drawdown_start and max_drawdown_end:
                    drawdown_date_display = f"{max_drawdown_start} ~ {max_drawdown_end}"
                elif max_drawdown_start:
                    drawdown_date_display = f"{max_drawdown_start} ~ --"
                elif max_drawdown_end:
                    drawdown_date_display = f"-- ~ {max_drawdown_end}"
                else:
                    drawdown_date_display = "--"

                # 准备数值数据（用于排序）
                numeric_values = [
                    combination_name,  # 组合类型（文本）
                    metrics.get('final_portfolio', 0),
                    metrics.get('total_return', 0) * 100,
                    metrics.get('annual_return', 0) * 100,
                    max_drawdown_value,
                    drawdown_date_display,
                    metrics.get('sortino_ratio', 0),
                    metrics.get('max_recovery_days', 0),
                    daily_win_prob,
                    weekly_win_prob,
                    monthly_win_prob
                ]

                # 准备显示文本
                max_recovery_days = metrics.get('max_recovery_days', 0)
                recovery_display = f"{max_recovery_days}" if max_recovery_days > 0 else "0"

                display_texts = [
                    combination_name,
                    f"{metrics.get('final_portfolio', 0):.4f}",
                    f"{metrics.get('total_return', 0)*100:.2f}",
                    f"{metrics.get('annual_return', 0)*100:.2f}",
                    f"{metrics.get('max_drawdown', 0)*100:.2f}",
                    drawdown_date_display,
                    f"{metrics.get('sortino_ratio', 0):.4f}",
                    recovery_display,
                    f"{daily_win_prob:.2f}",
                    f"{weekly_win_prob:.2f}",
                    f"{monthly_win_prob:.2f}"
                ]

                text_columns = {0, 5}

                # 填充每一列
                for col, (numeric_val, display_text) in enumerate(zip(numeric_values, display_texts)):
                    if col in text_columns:
                        # 指定列使用文本显示
                        item = QTableWidgetItem(display_text)
                    else:
                        # 数值列使用 NumericTableItem 以支持正确排序
                        item = NumericTableItem(numeric_val, display_text)

                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                    # 根据组合类型设置不同颜色
                    if combination_type == 'default':
                        # 默认组合用浅黄色
                        item.setBackground(QColor(255, 248, 220))
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                    elif combination_type == 'total':
                        # 总组合用蓝色
                        item.setBackground(QColor(230, 245, 255))
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                    elif combination_type == 'rotation':
                        # 轮动组合用浅绿色
                        item.setBackground(QColor(240, 255, 240))
                    else:
                        # 基础组合用浅蓝色
                        item.setBackground(QColor(230, 245, 255))
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)

                    self.portfolio_summary_table.setItem(row, col, item)

            # 调整表格高度以适应行数
            row_height = 30
            total_height = max(60, min(300, len(display_data) * row_height + 30))  # 最小60，最大300
            self.portfolio_summary_table.setMaximumHeight(total_height)

            # 重新启用排序功能
            self.portfolio_summary_table.setSortingEnabled(True)

            logger.info(f"组合净值统计区域已更新，显示 {len(display_data)} 个组合，已启用表头排序")

        except Exception as e:
            logger.error(f"更新组合净值统计区域时出错: {str(e)}", exc_info=True)

    def _on_portfolio_header_clicked(self, logical_index):
        """处理组合净值统计表格表头点击排序"""
        try:
            # 暂时禁用排序，然后重新启用以触发排序
            self.portfolio_summary_table.setSortingEnabled(False)
            self.portfolio_summary_table.setSortingEnabled(True)

            # 记录当前排序状态
            header = self.portfolio_summary_table.horizontalHeader()
            current_order = header.sortIndicatorOrder()

            logger.info(f"按列 {logical_index} 排序，顺序: {'升序' if current_order == Qt.SortOrder.AscendingOrder else '降序'}")

        except Exception as e:
            logger.error(f"处理表头点击排序时出错: {str(e)}", exc_info=True)

    def _load_benchmark_data(self):
        """加载沪深300基准数据"""
        try:
            benchmark_file = os.path.join(os.path.dirname(__file__), 'csi_data', '000300-沪深300指数.csv')
            if not os.path.exists(benchmark_file):
                logger.warning(f"沪深300数据文件不存在: {benchmark_file}")
                return None

            # 尝试不同编码读取数据
            encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']
            benchmark_data = None

            for encoding in encodings:
                try:
                    benchmark_data = pd.read_csv(benchmark_file, encoding=encoding)
                    logger.info(f"成功使用 {encoding} 编码读取沪深300数据")
                    break
                except UnicodeDecodeError:
                    continue

            if benchmark_data is None:
                logger.error("无法读取沪深300数据文件")
                return None

            # 数据预处理
            benchmark_data['date'] = pd.to_datetime(benchmark_data['date'])
            benchmark_data.set_index('date', inplace=True)
            benchmark_data.sort_index(inplace=True)

            # 计算日收益率 (如果没有现成的涨跌幅数据，则计算)
            if '涨跌幅' in benchmark_data.columns:
                benchmark_data['daily_return'] = benchmark_data['涨跌幅'] / 100.0
            else:
                benchmark_data['daily_return'] = benchmark_data['close'].pct_change(fill_method=None)

            logger.info(f"沪深300数据加载完成，包含 {len(benchmark_data)} 条记录")
            return benchmark_data

        except Exception as e:
            logger.error(f"加载沪深300数据时出错: {str(e)}", exc_info=True)
            return None

    def _calculate_daily_comparison_data(self):
        """计算组合净值与沪深300的日度收益对比数据"""
        try:
            if getattr(self, "current_timeframe", "daily") == "weekly":
                logger.info("周线模式跳过日度对比计算")
                return []

            # 检查组合净值数据
            if not hasattr(self, 'portfolio_curve') or not self.portfolio_curve:
                logger.warning("组合净值数据不存在")
                return []

            # 加载沪深300基准数据
            benchmark_data = self._load_benchmark_data()
            if benchmark_data is None:
                logger.warning("无法加载沪深300数据")
                return []

            # 将组合净值数据转换为DataFrame
            portfolio_data = []
            for entry in self.portfolio_curve:
                portfolio_data.append({
                    'date': pd.to_datetime(entry['date']),
                    'portfolio_value': entry['portfolio_value']
                })

            if not portfolio_data:
                logger.warning("组合净值数据为空")
                return []

            portfolio_df = pd.DataFrame(portfolio_data)
            portfolio_df.set_index('date', inplace=True)
            portfolio_df.sort_index(inplace=True)

            # 计算组合净值的日收益率
            portfolio_df['portfolio_daily_return'] = portfolio_df['portfolio_value'].pct_change(fill_method=None)

            # 找到共同的交易日期
            common_dates = portfolio_df.index.intersection(benchmark_data.index)
            if len(common_dates) == 0:
                logger.warning("组合净值与沪深300没有共同的交易日期")
                return []

            # 提取共同日期的数据
            portfolio_returns = portfolio_df.loc[common_dates, 'portfolio_daily_return']
            benchmark_returns = benchmark_data.loc[common_dates, 'daily_return']

            # 去除缺失值
            valid_mask = portfolio_returns.notna() & benchmark_returns.notna()
            valid_dates = common_dates[valid_mask]
            valid_portfolio_returns = portfolio_returns[valid_mask]
            valid_benchmark_returns = benchmark_returns[valid_mask]

            if len(valid_dates) == 0:
                logger.warning("没有有效的收益率对比数据")
                return []

            # 计算超额收益率和累计超额收益率
            excess_returns = valid_portfolio_returns - valid_benchmark_returns
            # 使用复利计算累计超额收益，而不是简单相加
            cumulative_excess_returns = (1 + excess_returns).cumprod() - 1

            # 构建对比数据列表
            comparison_data = []
            for i, date in enumerate(valid_dates):
                comparison_data.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'portfolio_return': valid_portfolio_returns.iloc[i] * 100,  # 转换为百分比
                    'benchmark_return': valid_benchmark_returns.iloc[i] * 100,
                    'excess_return': excess_returns.iloc[i] * 100,
                    'cumulative_excess_return': cumulative_excess_returns.iloc[i] * 100
                })

            # 计算统计指标
            win_count = sum(1 for excess in excess_returns if excess > 0)
            total_count = len(excess_returns)
            win_probability = (win_count / total_count * 100) if total_count > 0 else 0

            avg_excess_return = excess_returns.mean() * 100
            max_excess_return = excess_returns.max() * 100
            min_excess_return = excess_returns.min() * 100

            # 存储统计数据
            self.comparison_stats = {
                'win_probability': win_probability,
                'avg_excess_return': avg_excess_return,
                'max_excess_return': max_excess_return,
                'min_excess_return': min_excess_return,
                'total_days': total_count,
                'win_days': win_count
            }

            logger.info(f"日度收益对比数据计算完成，共 {len(comparison_data)} 个交易日，战胜概率: {win_probability:.1f}%")
            return comparison_data

        except Exception as e:
            logger.error(f"计算日度收益对比数据时出错: {str(e)}", exc_info=True)
            return []

    def _calculate_win_probability_daily(self):
        """计算各指数相对沪深300的日度战胜概率"""
        try:
            if getattr(self, "current_timeframe", "daily") == "weekly":
                logger.info("周线模式跳过日度战胜概率计算")
                return {}

            if not self.multi_results:
                return {}

            # 加载沪深300基准数据
            benchmark_data = self._load_benchmark_data()
            if benchmark_data is None:
                logger.warning("无法加载沪深300数据，跳过日度战胜概率计算")
                return {}

            win_probabilities = {}

            # 计算各个指数的日度战胜概率
            for index_code, result in self.multi_results.items():
                if 'equity_curve' not in result:
                    continue

                equity_curve = result['equity_curve']
                if not equity_curve:
                    continue

                # 转换为DataFrame
                df_data = []
                for entry in equity_curve:
                    df_data.append({
                        'date': pd.to_datetime(entry['date']),
                        'portfolio_value': entry['portfolio_value']
                    })

                if not df_data:
                    continue

                df = pd.DataFrame(df_data)
                df.set_index('date', inplace=True)
                df.sort_index(inplace=True)

                # 计算日收益率
                df['daily_return'] = df['portfolio_value'].pct_change(fill_method=None)
                df = df.dropna()

                # 对齐时间范围
                common_dates = df.index.intersection(benchmark_data.index)
                if len(common_dates) == 0:
                    logger.warning(f"指数 {index_code} 与沪深300无共同交易日")
                    continue

                portfolio_returns = df.loc[common_dates, 'daily_return']
                benchmark_returns = benchmark_data.loc[common_dates, 'daily_return']

                # 计算战胜次数和概率
                win_days = (portfolio_returns > benchmark_returns).sum()
                total_days = len(common_dates)
                win_probability = (win_days / total_days) * 100 if total_days > 0 else 0

                win_probabilities[index_code] = {
                    'win_days': win_days,
                    'total_days': total_days,
                    'win_probability': round(win_probability, 2)
                }

                logger.info(f"指数 {index_code} 日度战胜概率: {win_probability:.2f}% ({win_days}/{total_days})")

            # 计算组合的日度战胜概率
            portfolio_curve = self._calculate_portfolio_curve(allow_batch_loading=False, show_warning=False)
            if portfolio_curve:
                df_data = []
                for entry in portfolio_curve:
                    df_data.append({
                        'date': pd.to_datetime(entry['date']),
                        'portfolio_value': entry['portfolio_value']
                    })

                if df_data:
                    df_portfolio = pd.DataFrame(df_data)
                    df_portfolio.set_index('date', inplace=True)
                    df_portfolio.sort_index(inplace=True)

                    # 计算组合日收益率
                    df_portfolio['daily_return'] = df_portfolio['portfolio_value'].pct_change(fill_method=None)
                    df_portfolio = df_portfolio.dropna()

                    # 对齐时间范围
                    common_dates = df_portfolio.index.intersection(benchmark_data.index)
                    if len(common_dates) > 0:
                        portfolio_returns = df_portfolio.loc[common_dates, 'daily_return']
                        benchmark_returns = benchmark_data.loc[common_dates, 'daily_return']

                        # 计算组合战胜概率
                        win_days = (portfolio_returns > benchmark_returns).sum()
                        total_days = len(common_dates)
                        win_probability = (win_days / total_days) * 100 if total_days > 0 else 0

                        win_probabilities['PORTFOLIO'] = {
                            'win_days': win_days,
                            'total_days': total_days,
                            'win_probability': round(win_probability, 2)
                        }

                        logger.info(f"组合日度战胜概率: {win_probability:.2f}% ({win_days}/{total_days})")

            logger.info(f"日度战胜概率计算完成，包含 {len(win_probabilities)} 个指数/组合")
            return win_probabilities

        except Exception as e:
            logger.error(f"计算日度战胜概率时出错: {str(e)}", exc_info=True)
            return {}

    def _calculate_win_probability_weekly(self):
        """计算各指数相对沪深300的周度战胜概率"""
        try:
            if not self.multi_results:
                return {}

            # 加载沪深300基准数据
            benchmark_data = self._load_benchmark_data()
            if benchmark_data is None:
                logger.warning("无法加载沪深300数据，跳过周度战胜概率计算")
                return {}

            # 计算沪深300周度收益率
            benchmark_weekly = benchmark_data['close'].resample('W').last()
            benchmark_weekly_returns = benchmark_weekly.pct_change(fill_method=None).dropna()

            win_probabilities = {}

            # 计算各个指数的周度战胜概率
            for index_code, result in self.multi_results.items():
                if 'equity_curve' not in result:
                    continue

                equity_curve = result['equity_curve']
                if not equity_curve:
                    continue

                # 转换为DataFrame
                df_data = []
                for entry in equity_curve:
                    df_data.append({
                        'date': pd.to_datetime(entry['date']),
                        'portfolio_value': entry['portfolio_value']
                    })

                if not df_data:
                    continue

                df = pd.DataFrame(df_data)
                df.set_index('date', inplace=True)
                df.sort_index(inplace=True)

                # 计算周度收益率
                weekly = df['portfolio_value'].resample('W').last()
                weekly_returns = weekly.pct_change(fill_method=None).dropna()

                # 对齐时间范围
                common_weeks = weekly_returns.index.intersection(benchmark_weekly_returns.index)
                if len(common_weeks) == 0:
                    logger.warning(f"指数 {index_code} 与沪深300无共同周数据")
                    continue

                portfolio_weekly = weekly_returns.loc[common_weeks]
                benchmark_weekly_common = benchmark_weekly_returns.loc[common_weeks]

                # 计算战胜次数和概率
                win_weeks = (portfolio_weekly > benchmark_weekly_common).sum()
                total_weeks = len(common_weeks)
                win_probability = (win_weeks / total_weeks) * 100 if total_weeks > 0 else 0

                win_probabilities[index_code] = {
                    'win_weeks': win_weeks,
                    'total_weeks': total_weeks,
                    'win_probability': round(win_probability, 2)
                }

                logger.info(f"指数 {index_code} 周度战胜概率: {win_probability:.2f}% ({win_weeks}/{total_weeks})")

            # 计算组合的周度战胜概率
            portfolio_curve = self._calculate_portfolio_curve(allow_batch_loading=False, show_warning=False)
            if portfolio_curve:
                df_data = []
                for entry in portfolio_curve:
                    df_data.append({
                        'date': pd.to_datetime(entry['date']),
                        'portfolio_value': entry['portfolio_value']
                    })

                if df_data:
                    df_portfolio = pd.DataFrame(df_data)
                    df_portfolio.set_index('date', inplace=True)
                    df_portfolio.sort_index(inplace=True)

                    # 计算组合周度收益率
                    weekly_portfolio = df_portfolio['portfolio_value'].resample('W').last()
                    portfolio_weekly_returns = weekly_portfolio.pct_change(fill_method=None).dropna()

                    # 对齐时间范围
                    common_weeks = portfolio_weekly_returns.index.intersection(benchmark_weekly_returns.index)
                    if len(common_weeks) > 0:
                        portfolio_weekly = portfolio_weekly_returns.loc[common_weeks]
                        benchmark_weekly_common = benchmark_weekly_returns.loc[common_weeks]

                        # 计算组合战胜概率
                        win_weeks = (portfolio_weekly > benchmark_weekly_common).sum()
                        total_weeks = len(common_weeks)
                        win_probability = (win_weeks / total_weeks) * 100 if total_weeks > 0 else 0

                        win_probabilities['PORTFOLIO'] = {
                            'win_weeks': win_weeks,
                            'total_weeks': total_weeks,
                            'win_probability': round(win_probability, 2)
                        }

                        logger.info(f"组合周度战胜概率: {win_probability:.2f}% ({win_weeks}/{total_weeks})")

            logger.info(f"周度战胜概率计算完成，包含 {len(win_probabilities)} 个指数/组合")
            return win_probabilities

        except Exception as e:
            logger.error(f"计算周度战胜概率时出错: {str(e)}", exc_info=True)
            return {}

    def _calculate_win_probability_monthly(self):
        """计算各指数相对沪深300的月度战胜概率"""
        try:
            if not self.multi_results:
                return {}

            # 加载沪深300基准数据
            benchmark_data = self._load_benchmark_data()
            if benchmark_data is None:
                logger.warning("无法加载沪深300数据，跳过月度战胜概率计算")
                return {}

            # 计算沪深300月度收益率
            benchmark_monthly = benchmark_data['close'].resample('ME').last()
            benchmark_monthly_returns = benchmark_monthly.pct_change(fill_method=None).dropna()

            win_probabilities = {}

            # 计算各个指数的月度战胜概率
            for index_code, result in self.multi_results.items():
                if 'equity_curve' not in result:
                    continue

                equity_curve = result['equity_curve']
                if not equity_curve:
                    continue

                # 转换为DataFrame
                df_data = []
                for entry in equity_curve:
                    df_data.append({
                        'date': pd.to_datetime(entry['date']),
                        'portfolio_value': entry['portfolio_value']
                    })

                if not df_data:
                    continue

                df = pd.DataFrame(df_data)
                df.set_index('date', inplace=True)
                df.sort_index(inplace=True)

                # 计算月度收益率
                monthly = df['portfolio_value'].resample('ME').last()
                monthly_returns = monthly.pct_change(fill_method=None).dropna()

                # 对齐时间范围
                common_months = monthly_returns.index.intersection(benchmark_monthly_returns.index)
                if len(common_months) == 0:
                    logger.warning(f"指数 {index_code} 与沪深300无共同月数据")
                    continue

                portfolio_monthly = monthly_returns.loc[common_months]
                benchmark_monthly_common = benchmark_monthly_returns.loc[common_months]

                # 计算战胜次数和概率
                win_months = (portfolio_monthly > benchmark_monthly_common).sum()
                total_months = len(common_months)
                win_probability = (win_months / total_months) * 100 if total_months > 0 else 0

                win_probabilities[index_code] = {
                    'win_months': win_months,
                    'total_months': total_months,
                    'win_probability': round(win_probability, 2)
                }

                logger.info(f"指数 {index_code} 月度战胜概率: {win_probability:.2f}% ({win_months}/{total_months})")

            # 计算组合的月度战胜概率
            portfolio_curve = self._calculate_portfolio_curve(allow_batch_loading=False, show_warning=False)
            if portfolio_curve:
                df_data = []
                for entry in portfolio_curve:
                    df_data.append({
                        'date': pd.to_datetime(entry['date']),
                        'portfolio_value': entry['portfolio_value']
                    })

                if df_data:
                    df_portfolio = pd.DataFrame(df_data)
                    df_portfolio.set_index('date', inplace=True)
                    df_portfolio.sort_index(inplace=True)

                    # 计算组合月度收益率
                    monthly_portfolio = df_portfolio['portfolio_value'].resample('ME').last()
                    portfolio_monthly_returns = monthly_portfolio.pct_change(fill_method=None).dropna()

                    # 对齐时间范围
                    common_months = portfolio_monthly_returns.index.intersection(benchmark_monthly_returns.index)
                    if len(common_months) > 0:
                        portfolio_monthly = portfolio_monthly_returns.loc[common_months]
                        benchmark_monthly_common = benchmark_monthly_returns.loc[common_months]

                        # 计算组合战胜概率
                        win_months = (portfolio_monthly > benchmark_monthly_common).sum()
                        total_months = len(common_months)
                        win_probability = (win_months / total_months) * 100 if total_months > 0 else 0

                        win_probabilities['PORTFOLIO'] = {
                            'win_months': win_months,
                            'total_months': total_months,
                            'win_probability': round(win_probability, 2)
                        }

                        logger.info(f"组合月度战胜概率: {win_probability:.2f}% ({win_months}/{total_months})")

            logger.info(f"月度战胜概率计算完成，包含 {len(win_probabilities)} 个指数/组合")
            return win_probabilities

        except Exception as e:
            logger.error(f"计算月度战胜概率时出错: {str(e)}", exc_info=True)
            return {}

    def _calculate_monthly_returns(self):
        """计算所有指数的月度收益率"""
        try:
            if not self.multi_results:
                return {}
            
            monthly_data = {}
            
            # 计算各个指数的月度收益
            for index_code, result in self.multi_results.items():
                if 'equity_curve' not in result:
                    continue
                
                equity_curve = result['equity_curve']
                if not equity_curve:
                    continue
                
                df_data = []
                for entry in equity_curve:
                    df_data.append({
                        'date': pd.to_datetime(entry['date']),
                        'portfolio_value': entry['portfolio_value']
                    })
                
                if not df_data:
                    continue
                
                df = pd.DataFrame(df_data)
                df.set_index('date', inplace=True)
                df.sort_index(inplace=True)
                
                monthly_values = df['portfolio_value'].resample('ME').agg(['first', 'last'])
                monthly_values = monthly_values.dropna()
                if monthly_values.empty:
                    continue
                
                monthly_returns = ((monthly_values['last'] / monthly_values['first']) - 1) * 100
                monthly_returns = monthly_returns.replace([np.inf, -np.inf], np.nan).dropna()
                
                if len(monthly_returns) > 0:
                    monthly_data[index_code] = monthly_returns
            
            # 计算组合月度收益
            portfolio_curve = self._calculate_portfolio_curve(allow_batch_loading=False, show_warning=False)
            if portfolio_curve:
                df_data = []
                for entry in portfolio_curve:
                    df_data.append({
                        'date': pd.to_datetime(entry['date']),
                        'portfolio_value': entry['portfolio_value']
                    })
                
                if df_data:
                    df_portfolio = pd.DataFrame(df_data)
                    df_portfolio.set_index('date', inplace=True)
                    df_portfolio.sort_index(inplace=True)
                    
                    monthly_portfolio = df_portfolio['portfolio_value'].resample('ME').agg(['first', 'last'])
                    monthly_portfolio = monthly_portfolio.dropna()
                    if not monthly_portfolio.empty:
                        portfolio_monthly_returns = ((monthly_portfolio['last'] / monthly_portfolio['first']) - 1) * 100
                        portfolio_monthly_returns = portfolio_monthly_returns.replace([np.inf, -np.inf], np.nan).dropna()
                        
                        if len(portfolio_monthly_returns) > 0:
                            monthly_data['PORTFOLIO'] = portfolio_monthly_returns
            
            logger.info(f"计算月度收益完成，包含 {len(monthly_data)} 个指数/组合")
            return monthly_data
            
        except Exception as e:
            logger.error(f"计算月度收益时出错: {str(e)}", exc_info=True)
            return {}

    def _update_monthly_returns_table(self):
        """更新月度收益表格"""
        try:
            monthly_data = self._calculate_monthly_returns()
            if not monthly_data:
                self.monthly_returns_table.setRowCount(0)
                self.monthly_returns_table.setColumnCount(0)
                return
            
            all_months = set()
            for returns in monthly_data.values():
                all_months.update(returns.index)
            all_months = sorted(all_months, reverse=True)
            
            if not all_months:
                self.monthly_returns_table.setRowCount(0)
                self.monthly_returns_table.setColumnCount(0)
                return
            
            index_order = []
            if 'PORTFOLIO' in monthly_data:
                index_order.append('PORTFOLIO')
            if self.multi_results:
                for idx_code in self.multi_results.keys():
                    if idx_code in monthly_data and idx_code not in index_order:
                        index_order.append(idx_code)
            for idx_code in monthly_data.keys():
                if idx_code not in index_order and idx_code != 'PORTFOLIO':
                    index_order.append(idx_code)
            
            if not index_order:
                self.monthly_returns_table.setRowCount(0)
                self.monthly_returns_table.setColumnCount(0)
                return
            
            summary_rows = ["平均月收益", "累计收益"]
            row_count = len(all_months) + len(summary_rows)
            col_count = len(index_order) + 1
            
            self.monthly_returns_table.setSortingEnabled(False)
            self.monthly_returns_table.setRowCount(row_count)
            self.monthly_returns_table.setColumnCount(col_count)
            
            headers = ["月份"]
            for idx_code in index_order:
                if idx_code == 'PORTFOLIO':
                    headers.append("投资组合")
                else:
                    index_name = self.multi_results.get(idx_code, {}).get('index_name', idx_code)
                    headers.append(index_name)
            self.monthly_returns_table.setHorizontalHeaderLabels(headers)
            
            for row_idx, month in enumerate(all_months):
                month_item = QTableWidgetItem(month.strftime("%Y-%m"))
                self.monthly_returns_table.setItem(row_idx, 0, month_item)
                
                for col_idx, index_code in enumerate(index_order, start=1):
                    returns = monthly_data.get(index_code)
                    value = returns.loc[month] if returns is not None and month in returns.index else np.nan
                    if pd.isna(value):
                        item = QTableWidgetItem("--")
                    else:
                        item = NumericTableItem(value, f"{value:.2f}")
                        if value > 0:
                            item.setForeground(QColor('red'))
                        elif value < 0:
                            item.setForeground(QColor('green'))
                    if index_code == 'PORTFOLIO':
                        item.setBackground(QColor(255, 248, 220))
                    self.monthly_returns_table.setItem(row_idx, col_idx, item)
            
            for summary_offset, label in enumerate(summary_rows):
                row_idx = len(all_months) + summary_offset
                label_item = QTableWidgetItem(label)
                self.monthly_returns_table.setItem(row_idx, 0, label_item)
                
                for col_idx, index_code in enumerate(index_order, start=1):
                    returns = monthly_data.get(index_code)
                    valid_returns = returns.dropna() if returns is not None else pd.Series(dtype=float)
                    if len(valid_returns) == 0:
                        item = QTableWidgetItem("--")
                    else:
                        if label == "平均月收益":
                            value = valid_returns.mean()
                        else:
                            value = ((1 + valid_returns / 100).prod() - 1) * 100
                        item = NumericTableItem(value, f"{value:.2f}")
                        if value > 0:
                            item.setForeground(QColor('red'))
                        elif value < 0:
                            item.setForeground(QColor('green'))
                    if index_code == 'PORTFOLIO':
                        item.setBackground(QColor(255, 248, 220))
                    self.monthly_returns_table.setItem(row_idx, col_idx, item)
            
            self.monthly_returns_table.setSortingEnabled(True)
            logger.info(f"月度收益表格更新完成，{row_count} 行 x {col_count} 列")
            
        except Exception as e:
            logger.error(f"更新月度收益表格时出错: {str(e)}", exc_info=True)

    def _calculate_annual_returns(self):
        """计算所有指数的年度收益率"""
        try:
            if not self.multi_results:
                return {}

            annual_data = {}

            for index_code, result in self.multi_results.items():
                if 'equity_curve' not in result:
                    continue

                equity_curve = result['equity_curve']
                if not equity_curve:
                    continue

                df_data = []
                for entry in equity_curve:
                    df_data.append({
                        'date': pd.to_datetime(entry['date']),
                        'portfolio_value': entry['portfolio_value']
                    })

                if not df_data:
                    continue

                df = pd.DataFrame(df_data)
                df.set_index('date', inplace=True)
                df.sort_index(inplace=True)

                annual_values = df['portfolio_value'].resample('YE').agg(['first', 'last'])
                annual_values = annual_values.dropna()
                if annual_values.empty:
                    continue

                annual_returns = ((annual_values['last'] / annual_values['first']) - 1) * 100
                annual_returns = annual_returns.replace([np.inf, -np.inf], np.nan).dropna()

                if len(annual_returns) > 0:
                    annual_data[index_code] = annual_returns

            portfolio_curve = self._calculate_portfolio_curve(allow_batch_loading=False, show_warning=False)
            if portfolio_curve:
                df_data = []
                for entry in portfolio_curve:
                    df_data.append({
                        'date': pd.to_datetime(entry['date']),
                        'portfolio_value': entry['portfolio_value']
                    })

                if df_data:
                    df_portfolio = pd.DataFrame(df_data)
                    df_portfolio.set_index('date', inplace=True)
                    df_portfolio.sort_index(inplace=True)

                    annual_portfolio = df_portfolio['portfolio_value'].resample('YE').agg(['first', 'last'])
                    annual_portfolio = annual_portfolio.dropna()
                    if not annual_portfolio.empty:
                        portfolio_annual_returns = ((annual_portfolio['last'] / annual_portfolio['first']) - 1) * 100
                        portfolio_annual_returns = portfolio_annual_returns.replace([np.inf, -np.inf], np.nan).dropna()

                        if len(portfolio_annual_returns) > 0:
                            annual_data['PORTFOLIO'] = portfolio_annual_returns

            logger.info(f"计算年度收益完成，包含 {len(annual_data)} 个指数/组合")
            return annual_data

        except Exception as e:
            logger.error(f"计算年度收益时出错: {str(e)}", exc_info=True)
            return {}

    def _update_annual_returns_table(self):
        """更新年度收益表格"""
        try:
            annual_data = self._calculate_annual_returns()
            if not annual_data:
                self.annual_returns_table.setRowCount(0)
                self.annual_returns_table.setColumnCount(0)
                return

            all_years = set()
            for returns in annual_data.values():
                all_years.update(returns.index)
            all_years = sorted(all_years, reverse=True)

            if not all_years:
                self.annual_returns_table.setRowCount(0)
                self.annual_returns_table.setColumnCount(0)
                return

            index_order = []
            if 'PORTFOLIO' in annual_data:
                index_order.append('PORTFOLIO')
            if self.multi_results:
                for idx_code in self.multi_results.keys():
                    if idx_code in annual_data and idx_code not in index_order:
                        index_order.append(idx_code)
            for idx_code in annual_data.keys():
                if idx_code not in index_order and idx_code != 'PORTFOLIO':
                    index_order.append(idx_code)

            if not index_order:
                self.annual_returns_table.setRowCount(0)
                self.annual_returns_table.setColumnCount(0)
                return

            summary_rows = ["平均年收益", "累计收益"]
            row_count = len(all_years) + len(summary_rows)
            col_count = len(index_order) + 1

            self.annual_returns_table.setSortingEnabled(False)
            self.annual_returns_table.setRowCount(row_count)
            self.annual_returns_table.setColumnCount(col_count)

            headers = ["年份"]
            for idx_code in index_order:
                if idx_code == 'PORTFOLIO':
                    headers.append("投资组合")
                else:
                    index_name = self.multi_results.get(idx_code, {}).get('index_name', idx_code)
                    headers.append(index_name)
            self.annual_returns_table.setHorizontalHeaderLabels(headers)

            for row_idx, year in enumerate(all_years):
                year_item = QTableWidgetItem(year.strftime("%Y"))
                self.annual_returns_table.setItem(row_idx, 0, year_item)

                for col_idx, index_code in enumerate(index_order, start=1):
                    returns = annual_data.get(index_code)
                    value = returns.loc[year] if returns is not None and year in returns.index else np.nan
                    if pd.isna(value):
                        item = QTableWidgetItem("--")
                    else:
                        item = NumericTableItem(value, f"{value:.2f}")
                        if value > 0:
                            item.setForeground(QColor('red'))
                        elif value < 0:
                            item.setForeground(QColor('green'))
                    if index_code == 'PORTFOLIO':
                        item.setBackground(QColor(255, 248, 220))
                    self.annual_returns_table.setItem(row_idx, col_idx, item)

            for summary_offset, label in enumerate(summary_rows):
                row_idx = len(all_years) + summary_offset
                label_item = QTableWidgetItem(label)
                self.annual_returns_table.setItem(row_idx, 0, label_item)

                for col_idx, index_code in enumerate(index_order, start=1):
                    returns = annual_data.get(index_code)
                    valid_returns = returns.dropna() if returns is not None else pd.Series(dtype=float)
                    if len(valid_returns) == 0:
                        item = QTableWidgetItem("--")
                    else:
                        if label == "平均年收益":
                            value = valid_returns.mean()
                        else:
                            value = ((1 + valid_returns / 100).prod() - 1) * 100
                        item = NumericTableItem(value, f"{value:.2f}")
                        if value > 0:
                            item.setForeground(QColor('red'))
                        elif value < 0:
                            item.setForeground(QColor('green'))
                    if index_code == 'PORTFOLIO':
                        item.setBackground(QColor(255, 248, 220))
                    self.annual_returns_table.setItem(row_idx, col_idx, item)

            self.annual_returns_table.setSortingEnabled(True)
            logger.info(f"年度收益表格更新完成，{row_count} 行 x {col_count} 列")

        except Exception as e:
            logger.error(f"更新年度收益表格时出错: {str(e)}", exc_info=True)

    def _export_monthly_returns(self):
        """导出月度收益数据为CSV文件"""
        try:
            row_count = self.monthly_returns_table.rowCount()
            col_count = self.monthly_returns_table.columnCount()
            if row_count == 0:
                QMessageBox.warning(self, "导出月度收益", "没有月度收益数据可导出")
                return

            # 弹出文件保存对话框
            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出月度收益", "", "CSV文件 (*.csv);;所有文件 (*)"
            )
            if not file_path:
                return  # 用户取消

            # 获取表头
            headers = []
            for col in range(col_count):
                header_item = self.monthly_returns_table.horizontalHeaderItem(col)
                headers.append(header_item.text() if header_item else f"列{col}")

            # 收集表格数据
            data_rows = []
            for row in range(row_count):
                row_data = []
                for col in range(col_count):
                    item = self.monthly_returns_table.item(row, col)
                    row_data.append(item.text() if item else "")
                data_rows.append(row_data)

            # 创建DataFrame并保存
            df = pd.DataFrame(data_rows, columns=headers)
            df.to_csv(file_path, index=False, encoding='utf-8-sig')

            QMessageBox.information(self, "导出成功", f"月度收益数据已成功导出到:\n{file_path}")
            logger.info(f"月度收益数据导出成功: {file_path}")

        except Exception as e:
            logger.error(f"导出月度收益数据时出错: {e}", exc_info=True)
            QMessageBox.critical(self, "导出错误", f"导出月度收益数据时出错: {str(e)}")

    def _export_annual_returns(self):
        """导出年度收益数据为CSV文件"""
        try:
            row_count = self.annual_returns_table.rowCount()
            col_count = self.annual_returns_table.columnCount()
            if row_count == 0:
                QMessageBox.warning(self, "导出年度收益", "没有年度收益数据可导出")
                return

            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出年度收益", "", "CSV文件 (*.csv);;所有文件 (*)"
            )
            if not file_path:
                return

            headers = []
            for col in range(col_count):
                header_item = self.annual_returns_table.horizontalHeaderItem(col)
                headers.append(header_item.text() if header_item else f"列{col}")

            data_rows = []
            for row in range(row_count):
                row_data = []
                for col in range(col_count):
                    item = self.annual_returns_table.item(row, col)
                    row_data.append(item.text() if item else "")
                data_rows.append(row_data)

            df = pd.DataFrame(data_rows, columns=headers)
            df.to_csv(file_path, index=False, encoding='utf-8-sig')

            QMessageBox.information(self, "导出成功", f"年度收益数据已成功导出到:\n{file_path}")
            logger.info(f"年度收益数据导出成功: {file_path}")

        except Exception as e:
            logger.error(f"导出年度收益数据时出错: {e}", exc_info=True)
            QMessageBox.critical(self, "导出错误", f"导出年度收益数据时出错: {str(e)}")

if __name__ == "__main__":
    if hasattr(QApplication, "setAttribute"):
        if hasattr(Qt.ApplicationAttribute, "AA_EnableHighDpiScaling"):
            QApplication.setAttribute(Qt.ApplicationAttribute.AA_EnableHighDpiScaling, True)
        if hasattr(Qt.ApplicationAttribute, "AA_UseHighDpiPixmaps"):
            QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    
    # Determine the correct data_dir when running standalone
    # Assume csi_data is in the same directory as the script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    standalone_data_dir = os.path.join(script_dir, 'csi_data')
    
    # Check if the assumed path exists
    if not os.path.isdir(standalone_data_dir):
        print(f"Error: Standalone data directory not found at expected location: {standalone_data_dir}")
        # Optionally, you could fall back to another path or exit
        # For now, we'll proceed, but BacktestUI will likely fail later
        pass # Or maybe: sys.exit(f"Data directory not found: {standalone_data_dir}")
        
    window = MultiIndexBacktestUI(data_dir=standalone_data_dir)
    window.showMaximized()
    
    # 确保应用程序退出前正确清理资源
    app.aboutToQuit.connect(window.close)
    
    sys.exit(app.exec())
