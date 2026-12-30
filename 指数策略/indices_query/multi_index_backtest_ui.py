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
    QListWidget, QProgressDialog, QFileDialog, QGridLayout, QDialog
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject, QMutex
from PyQt6.QtGui import QColor
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import logging.handlers
from matplotlib.widgets import Button
from matplotlib.widgets import TextBox

# 导入单指数回测UI类
from backtest_ui import BacktestUI
from index_path_utils import resolve_data_dir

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

class MultiIndexBacktestUI(QMainWindow):
    def __init__(self, data_dir="csi_data"):
        # 设置异常钩子
        sys.excepthook = self._handle_exception
        
        super().__init__()
        
        # 初始化成员变量
        self.data_dir = resolve_data_dir(data_dir)
        self.single_backtest_ui = BacktestUI(self.data_dir)  # 创建单指数回测UI实例用于重用功能
        
        # 获取可用指数列表 - 直接使用single_backtest_ui的方法，该方法已修改为从ETF代码.xlsx读取
        self.available_indices = self.single_backtest_ui._get_available_indices()
        logger.info(f"从ETF代码.xlsx加载了 {len(self.available_indices)} 个指数")
        
        # 添加数据缓存和优化相关变量
        self.data_cache = {}  # 缓存已加载的指数数据
        self.indicators_cache = {}  # 缓存已计算的指标
        self.last_date_range = None  # 缓存上次使用的日期范围
        self.cache_lock = Lock()  # 线程安全锁
        
        # 动态设置线程数量，基于CPU核心数
        self.max_workers = self._get_optimal_thread_count()
        self.parallel_enabled = True  # 可通过UI控制是否启用并行处理
        
        # 储存选中的指数
        self.selected_indices = []
        
        # 存储多指数回测结果
        self.multi_results = {}
        self.aggregated_results = None
        
        # 初始化UI
        self.initUI()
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
    
    def initUI(self):
        """初始化多指数回测UI"""
        self.setWindowTitle('多指数回测系统')
        self.resize(1400, 800)
        
        # 创建主布局
        main_layout = QHBoxLayout()
        
        # 创建左侧面板（设置和控制）
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_panel.setLayout(left_layout)
        
        # 指数选择区域
        index_selection_group = QGroupBox("指数选择")
        index_selection_layout = QVBoxLayout()
        
        # 添加搜索框
        search_layout = QHBoxLayout()
        search_label = QLabel("搜索指数:")
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("输入指数代码或名称进行过滤")
        self.search_edit.textChanged.connect(self._filter_indices)
        
        search_layout.addWidget(search_label)
        search_layout.addWidget(self.search_edit)
        index_selection_layout.addLayout(search_layout)
        
        # 使用表格显示指数，并添加复选框
        self.index_table = QTableWidget()
        self.index_table.setColumnCount(2)  # 复选框列和指数名称列
        self.index_table.setHorizontalHeaderLabels(["选择", "指数名称"])
        self.index_table.setRowCount(len(self.available_indices))
        
        # 填充表格并添加复选框
        for i, (code, name) in enumerate(self.available_indices):
            # 创建复选框
            checkbox = QCheckBox()
            item_text = f"{code} - {name}"
            
            # 设置单元格内容
            self.index_table.setCellWidget(i, 0, checkbox)
            self.index_table.setItem(i, 1, QTableWidgetItem(item_text))
        
        # 设置表格属性
        self.index_table.setColumnWidth(0, 50)  # 设置复选框列宽
        self.index_table.setColumnWidth(1, 300)  # 设置名称列宽
        self.index_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # 禁止编辑
        
        index_selection_layout.addWidget(QLabel("选择要回测的指数:"))
        index_selection_layout.addWidget(self.index_table)
        
        # 添加全选/取消全选按钮
        select_buttons_layout = QHBoxLayout()
        select_all_btn = QPushButton("全选")
        select_all_btn.clicked.connect(self._select_all_indices)
        deselect_all_btn = QPushButton("取消全选")
        deselect_all_btn.clicked.connect(self._deselect_all_indices)
        
        select_buttons_layout.addWidget(select_all_btn)
        select_buttons_layout.addWidget(deselect_all_btn)
        index_selection_layout.addLayout(select_buttons_layout)
        
        index_selection_group.setLayout(index_selection_layout)
        left_layout.addWidget(index_selection_group)
        
        # 交易条件区域（重用单指数回测UI的条件设置）
        trading_cond_group = QGroupBox("交易条件")
        trading_cond_layout = QVBoxLayout()
        
        # 买入条件
        trading_cond_layout.addWidget(QLabel("买入条件:"))
        self.buy_conditions = QTextEdit()
        self.buy_conditions.setText("POSITION 大于 20")  # 默认买入条件，使用大写
        trading_cond_layout.addWidget(self.buy_conditions)
        
        # 条件添加按钮 - 买入
        buy_cond_buttons_layout = QHBoxLayout()
        add_buy_cond_btn = QPushButton("添加买入条件")
        add_buy_cond_btn.clicked.connect(lambda: self._add_condition_dialog("buy"))
        clear_buy_cond_btn = QPushButton("清空买入条件")
        clear_buy_cond_btn.clicked.connect(lambda: self.buy_conditions.clear())
        
        buy_cond_buttons_layout.addWidget(add_buy_cond_btn)
        buy_cond_buttons_layout.addWidget(clear_buy_cond_btn)
        trading_cond_layout.addLayout(buy_cond_buttons_layout)
        
        # 卖出条件
        trading_cond_layout.addWidget(QLabel("卖出条件:"))
        self.sell_conditions = QTextEdit()
        self.sell_conditions.setText("POSITION 小于 50\n持有天数 大于 20")  # 默认卖出条件，包含持有时间限制
        trading_cond_layout.addWidget(self.sell_conditions)
        
        # 条件添加按钮 - 卖出
        sell_cond_buttons_layout = QHBoxLayout()
        add_sell_cond_btn = QPushButton("添加卖出条件")
        add_sell_cond_btn.clicked.connect(lambda: self._add_condition_dialog("sell"))
        clear_sell_cond_btn = QPushButton("清空卖出条件")
        clear_sell_cond_btn.clicked.connect(lambda: self.sell_conditions.clear())
        
        sell_cond_buttons_layout.addWidget(add_sell_cond_btn)
        sell_cond_buttons_layout.addWidget(clear_sell_cond_btn)
        trading_cond_layout.addLayout(sell_cond_buttons_layout)
        
        trading_cond_group.setLayout(trading_cond_layout)
        left_layout.addWidget(trading_cond_group)
        
        # 回测参数区域
        params_group = QGroupBox("回测参数")
        params_layout = QGridLayout()
        
        # 日期范围
        params_layout.addWidget(QLabel("起始日期:"), 0, 0)
        self.start_date_edit = QLineEdit()
        self.start_date_edit.setText("2019-01-01")  # 默认起始日期
        params_layout.addWidget(self.start_date_edit, 0, 1)
        
        params_layout.addWidget(QLabel("结束日期:"), 1, 0)
        self.end_date_edit = QLineEdit()
        self.end_date_edit.setText(datetime.now().strftime("%Y-%m-%d"))  # 默认为当前日期
        params_layout.addWidget(self.end_date_edit, 1, 1)
        
        # 初始资金
        params_layout.addWidget(QLabel("每个指数初始资金:"), 2, 0)
        self.initial_capital_edit = QLineEdit()
        self.initial_capital_edit.setText("10000000")  # 默认1000万
        params_layout.addWidget(self.initial_capital_edit, 2, 1)
        
        # 手续费率
        params_layout.addWidget(QLabel("手续费率(%):"), 3, 0)
        self.commission_edit = QLineEdit()
        self.commission_edit.setText("0.02")  # 默认0.02%
        params_layout.addWidget(self.commission_edit, 3, 1)
        
        # 并行处理选项
        params_layout.addWidget(QLabel("并行处理:"), 4, 0)
        self.parallel_checkbox = QCheckBox("启用并行处理")
        self.parallel_checkbox.setChecked(True)  # 默认启用
        self.parallel_checkbox.setToolTip(f"使用 {self.max_workers} 个线程并行处理回测任务，提升大批量回测速度")
        params_layout.addWidget(self.parallel_checkbox, 4, 1)
        
        params_group.setLayout(params_layout)
        left_layout.addWidget(params_group)
        
        # 运行按钮
        run_btn = QPushButton("运行多指数回测")
        run_btn.clicked.connect(self._run_multi_backtest)
        left_layout.addWidget(run_btn)
        
        # 轮动策略按钮
        rotation_btn = QPushButton("指数轮动回测")
        rotation_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; }")
        rotation_btn.clicked.connect(self._open_rotation_ui)
        left_layout.addWidget(rotation_btn)
        
        # 导出结果按钮
        export_btn = QPushButton("导出回测结果")
        export_btn.clicked.connect(self._export_results)
        left_layout.addWidget(export_btn)

        # 新增：保存指标数据按钮
        save_metrics_btn = QPushButton("保存指标数据")
        save_metrics_btn.clicked.connect(self._save_metrics_data)
        left_layout.addWidget(save_metrics_btn)
        
        # 添加指标查询按钮
        query_btn = QPushButton("指标查询")
        query_btn.clicked.connect(self._open_query_ui)
        left_layout.addWidget(query_btn)
        
        # 创建右侧面板（结果显示）
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        right_panel.setLayout(right_layout)
        
        # 创建右侧垂直拆分器，包含汇总结果、交易明细和图表
        right_splitter = QSplitter(Qt.Orientation.Vertical)
        
        # 回测结果表格
        results_group = QGroupBox("汇总回测结果")
        results_layout = QVBoxLayout()
        
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(14)  # 增加列数以显示更多统计信息
        self.results_table.setHorizontalHeaderLabels([
            "指数代码", "指数名称", "最终资产(万)", "收益率(%)", "年化收益(%)", 
            "最大回撤(%)", "胜率(%)", "交易次数", "盈利次数", "平均盈利(%)", 
            "平均亏损(%)", "盈亏比", "预期盈利(%)", "索提诺比率"
        ])
        
        # 启用表格排序功能
        self.results_table.setSortingEnabled(True)
        
        results_layout.addWidget(self.results_table)
        
        # 导出汇总结果按钮
        export_summary_btn = QPushButton("导出汇总结果")
        export_summary_btn.clicked.connect(self._export_summary_table)
        results_layout.addWidget(export_summary_btn)
        
        results_group.setLayout(results_layout)
        
        # 交易明细表格
        trade_details_group = QGroupBox("交易明细")
        trade_details_layout = QVBoxLayout()
        
        self.trade_details_table = QTableWidget()
        self.trade_details_table.setColumnCount(8)  # 指数代码、买入日期、卖出日期、持仓天数、收益率、最大浮盈、交易回撤、最大亏损幅度
        self.trade_details_table.setHorizontalHeaderLabels([
            "指数代码", "买入日期", "卖出日期", "持仓天数", "收益率(%)", 
            "预估浮盈(%)", "预估回撤(%)", "最大亏损(%)"
        ])
        self.trade_details_table.setSortingEnabled(True)
        self.trade_details_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.trade_details_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.trade_details_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        
        # 设置列宽模式为根据内容调整
        from PyQt6.QtWidgets import QHeaderView
        trade_header = self.trade_details_table.horizontalHeader()
        trade_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        
        # 连接表头点击信号以自定义排序行为
        self.trade_details_table.horizontalHeader().sectionClicked.connect(
            lambda index: self._handle_table_sort(self.trade_details_table, index)
        )
        
        # 连接交易明细表格选择变更信号
        self.trade_details_table.itemSelectionChanged.connect(self._on_trade_details_selected)
        
        trade_details_layout.addWidget(self.trade_details_table)
        
        # 导出交易明细按钮
        export_trade_btn = QPushButton("导出交易明细")
        export_trade_btn.clicked.connect(self._export_trade_details)
        trade_details_layout.addWidget(export_trade_btn)
        
        trade_details_group.setLayout(trade_details_layout)
        
        # 图表区域
        chart_group = QGroupBox("收益曲线对比")
        chart_layout = QVBoxLayout()
        
        self.fig = Figure(figsize=(8, 6))
        self.canvas = FigureCanvas(self.fig)
        
        # 添加matplotlib导航工具栏
        self.toolbar = NavigationToolbar(self.canvas, self)
        chart_layout.addWidget(self.toolbar)  # 先添加工具栏
        chart_layout.addWidget(self.canvas)   # 再添加画布
        
        chart_group.setLayout(chart_layout)
        
        # 将三个区域添加到右侧垂直拆分器
        right_splitter.addWidget(results_group)
        right_splitter.addWidget(trade_details_group)
        right_splitter.addWidget(chart_group)
        
        # 设置各区域的高度比例：汇总结果20%、交易明细25%、图表55%
        total_height = 1000  # 总高度参考值
        right_splitter.setSizes([
            int(total_height * 0.20),  # 汇总结果
            int(total_height * 0.25),  # 交易明细
            int(total_height * 0.55)   # 图表
        ])
        
        # 将右侧拆分器添加到右侧布局
        right_layout.addWidget(right_splitter)
        
        # 设置拆分器并添加左右面板
        splitter = QSplitter(Qt.Orientation.Horizontal)
        left_container = QWidget()
        left_container.setLayout(left_layout)
        right_container = QWidget()
        right_container.setLayout(right_layout)
        
        splitter.addWidget(left_container)
        splitter.addWidget(right_container)
        # 根据窗口总宽度计算比例
        total_width = self.width()
        left_width = total_width // 5 # 1/5 的宽度
        right_width = total_width - left_width # 4/5 的宽度
        splitter.setSizes([left_width, right_width])
        
        # 设置主窗口控件
        central_widget = QWidget()
        central_widget.setLayout(QHBoxLayout())
        central_widget.layout().addWidget(splitter)
        self.setCentralWidget(central_widget)
        
        # 默认选中指定的指数：4个宽基 + 4个行业指数
        default_indices = ["399673", "000300", "000905", "000852", "980017", "000941", "930986", "930713"]
        selected_count = 0
        
        for i in range(self.index_table.rowCount()):
            name_item = self.index_table.item(i, 1)
            if name_item:
                # 从显示文本中提取指数代码（格式为 "代码 - 名称"）
                full_text = name_item.text()
                if ' - ' in full_text:
                    index_code = full_text.split(' - ')[0]
                    if index_code in default_indices:
                        checkbox = self.index_table.cellWidget(i, 0)
                        if isinstance(checkbox, QCheckBox):
                            checkbox.setChecked(True)
                            selected_count += 1
        
        # 提示已自动选择指数
        if selected_count > 0:
            self.statusBar().showMessage(f"已默认选择 {selected_count} 个指数: {', '.join(default_indices)}", 3000)
    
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
        event.accept()
    
    def _select_all_indices(self):
        """全选所有指数"""
        for i in range(self.index_table.rowCount()):
            checkbox = self.index_table.cellWidget(i, 0)
            if isinstance(checkbox, QCheckBox):
                checkbox.setChecked(True)
    
    def _deselect_all_indices(self):
        """取消选择所有指数"""
        for i in range(self.index_table.rowCount()):
            checkbox = self.index_table.cellWidget(i, 0)
            if isinstance(checkbox, QCheckBox):
                checkbox.setChecked(False)
    
    def _add_condition_dialog(self, condition_type):
        """打开添加条件对话框"""
        dialog = QDialog(self)
        dialog.setWindowTitle(f"添加{'买入' if condition_type == 'buy' else '卖出'}条件")
        dialog.setMinimumWidth(500)
        
        layout = QVBoxLayout()
        
        # 创建条件选择控件
        form_layout = QGridLayout()
        
        # 第一个指标
        form_layout.addWidget(QLabel("指标1:"), 0, 0)
        indicator1_combo = QComboBox()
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
        target_edit = self.buy_conditions if dialog.windowTitle().startswith("添加买入") else self.sell_conditions
        existing_text = target_edit.toPlainText()
        
        if existing_text and not existing_text.endswith('\n'):
            existing_text += '\n'
        
        target_edit.setText(existing_text + condition_str)
        dialog.accept()
    
    def _load_and_cache_index_data(self, index_code, index_name, start_date, end_date):
        """优化的指数数据加载和缓存方法"""
        try:
            cache_key = f"{index_code}_{start_date}_{end_date}"
            
            # 线程安全地检查缓存
            with self.cache_lock:
                if cache_key in self.data_cache:
                    logger.debug(f"从缓存加载指数数据: {index_code}")
                    return self.data_cache[cache_key].copy()  # 返回副本以避免并发修改
            
            # 优先使用processed_data文件夹中的预计算数据
            processed_dir = os.path.join(os.path.dirname(self.data_dir), "processed_data")
            processed_file = None
            original_file = None
            
            try:
                # 1. 首先查找processed_data文件夹中的预计算数据
                if os.path.exists(processed_dir):
                    for filename in os.listdir(processed_dir):
                        if filename.startswith(f"{index_code}-") and filename.endswith("_indicators.csv"):
                            processed_file = os.path.join(processed_dir, filename)
                            break
                
                # 2. 如果没有预计算数据，查找原始数据作为备选
                if processed_file is None:
                    for filename in os.listdir(self.data_dir):
                        if filename.startswith(f"{index_code}-") and filename.endswith(".csv"):
                            original_file = os.path.join(self.data_dir, filename)
                            break
                
                # 3. 确定使用的数据文件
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
    
    def _optimize_memory_usage(self):
        """优化内存使用，移除不需要的数据"""
        import gc
        # 强制垃圾回收
        gc.collect()
        
        # 限制缓存大小，保留最近使用的10个指数数据
        if len(self.data_cache) > 10:
            # 保留最新的10个缓存项
            cache_items = list(self.data_cache.items())
            self.data_cache = dict(cache_items[-10:])
        
        if len(self.indicators_cache) > 10:
            # 保留最新的10个缓存项
            cache_items = list(self.indicators_cache.items())
            self.indicators_cache = dict(cache_items[-10:])
    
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
        index_code, index_name, start_date, end_date, initial_capital, commission_rate, buy_conditions, sell_conditions, needed_indicators = index_data
        
        try:
            logger.debug(f"开始并行回测指数 {index_code} - {index_name}")
            
            # 使用优化的数据加载方法
            filtered_data = self._load_and_cache_index_data(
                index_code, index_name, start_date, end_date
            )
            
            if filtered_data is None or len(filtered_data) == 0:
                logger.error(f"无法加载指数 {index_code} 的数据")
                return None
            
            # 检查预计算数据是否包含所需指标
            data_type = "预计算数据" if any(col in filtered_data.columns for col in ['POSITION', 'STDBIAS', 'TREND']) else "原始数据"
            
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
                commission_rate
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
                             commission_rate, buy_conditions, sell_conditions, needed_indicators):
        """并行执行多指数回测"""
        try:
            # 准备并行任务数据
            tasks = []
            for index_code, index_name in selected_indices_info:
                task_data = (index_code, index_name, start_date, end_date, initial_capital,
                           commission_rate, buy_conditions, sell_conditions, needed_indicators)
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
    
    def _run_serial_backtest(self, selected_indices_info, start_date, end_date, initial_capital,
                           commission_rate, buy_conditions, sell_conditions, needed_indicators):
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
                           commission_rate, buy_conditions, sell_conditions, needed_indicators)
                
                result = self._backtest_single_index(task_data)
                
                if result:
                    self.multi_results[index_code] = result
                    logger.info(f"串行回测完成: {index_code}")
                
                # 每处理5个指数后进行一次内存优化
                if (index + 1) % 5 == 0:
                    self._optimize_memory_usage()
                    
        except Exception as e:
            logger.error(f"串行回测过程中出错: {str(e)}", exc_info=True)
    
    def _run_multi_backtest(self):
        """执行多指数回测（支持并行处理）"""
        try:
            # 获取选中的指数
            self.selected_indices = []
            selected_indices_info = []  # 存储选中的指数代码和名称
            
            for i in range(self.index_table.rowCount()):
                checkbox = self.index_table.cellWidget(i, 0)
                if isinstance(checkbox, QCheckBox) and checkbox.isChecked():
                    item_text = self.index_table.item(i, 1).text()
                    parts = item_text.split(" - ", 1)  # 最多分成两部分
                    index_code = parts[0]
                    # 保存完整的指数名称，而不是截断的
                    index_name = parts[1] if len(parts) > 1 else index_code
                    self.selected_indices.append(index_code)
                    selected_indices_info.append((index_code, index_name))
            
            if not self.selected_indices:
                QMessageBox.warning(self, "多指数回测", "请至少选择一个指数进行回测")
                return
                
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
            
            # 解析买入和卖出条件
            buy_conditions_text = self.buy_conditions.toPlainText()
            sell_conditions_text = self.sell_conditions.toPlainText()
            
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
                needed_indicators = self.single_backtest_ui._extract_indicators_from_conditions(
                    buy_conditions_text, sell_conditions_text
                )
            except Exception as e:
                QMessageBox.warning(self, "多指数回测", f"解析交易条件失败: {str(e)}")
                return
            
            if not buy_conditions or not sell_conditions:
                QMessageBox.warning(self, "多指数回测", "交易条件无效")
                return
            
            # 选择执行模式：并行或串行
            self.parallel_enabled = self.parallel_checkbox.isChecked()
            if self.parallel_enabled and len(selected_indices_info) > 1:
                logger.info(f"启用并行处理模式，使用 {self.max_workers} 个线程")
                self._run_parallel_backtest(selected_indices_info, start_date, end_date, initial_capital, 
                                          commission_rate, buy_conditions, sell_conditions, needed_indicators)
            else:
                logger.info("使用串行处理模式")
                self._run_serial_backtest(selected_indices_info, start_date, end_date, initial_capital,
                                        commission_rate, buy_conditions, sell_conditions, needed_indicators)
            
            # 回测完成，处理结果
            self.progress_dialog.setValue(num_indices)
            self.progress_dialog.close()
            
            # 更新结果表格和图表
            self._update_results_table()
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
                QMessageBox.warning(self, "结果更新", "没有有效的回测结果")
                return
            
            # 记录表格和曲线的对应关系
            self.table_index_map = {}
            
            # 修改表格列标题，明确百分比和万元单位
            self.results_table.setHorizontalHeaderLabels([
                "指数代码", "指数名称", "最终资产(万)", "收益率(%)", "年化收益(%)", 
                "最大回撤(%)", "胜率(%)", "交易次数", "盈利次数", "平均盈利(%)", 
                "平均亏损(%)", "盈亏比", "预期盈利(%)", "索提诺比率"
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
                
                # 最大回撤 - 数值排序 (显示为百分比，不带%符号)
                drawdown_percent = round(max_drawdown * 100, 2)
                drawdown_item = NumericTableItem(drawdown_percent, f"{drawdown_percent:.2f}")
                self.results_table.setItem(row, 5, drawdown_item)
                
                # 胜率 - 数值排序 (显示为百分比，不带%符号)
                winrate_percent = round(win_rate * 100, 2)
                winrate_item = NumericTableItem(winrate_percent, f"{winrate_percent:.2f}")
                self.results_table.setItem(row, 6, winrate_item)
                
                # 交易次数 - 数值排序 (显示为整数)
                trades_item = NumericTableItem(total_trades, f"{int(total_trades)}")
                self.results_table.setItem(row, 7, trades_item)
                
                # 盈利次数 - 数值排序 (显示为整数)
                wins_item = NumericTableItem(winning_trades, f"{int(winning_trades)}")
                self.results_table.setItem(row, 8, wins_item)
                
                # 平均盈利 - 数值排序 (显示为百分比，不带%符号)
                avg_profit = round(avg_profit, 2)
                avg_profit_item = NumericTableItem(avg_profit, f"{avg_profit:.2f}")
                self.results_table.setItem(row, 9, avg_profit_item)
                
                # 平均亏损 - 数值排序 (显示为百分比，不带%符号)
                avg_loss = round(avg_loss, 2)
                avg_loss_item = NumericTableItem(avg_loss, f"{avg_loss:.2f}")
                self.results_table.setItem(row, 10, avg_loss_item)
                
                # 盈亏比 - 数值排序 (保留两位小数)
                profit_loss_ratio = round(profit_loss_ratio, 2)
                pl_ratio_item = NumericTableItem(profit_loss_ratio, f"{profit_loss_ratio:.2f}")
                self.results_table.setItem(row, 11, pl_ratio_item)

                # 新增：计算并显示预期盈利
                expected_profit = (win_rate * avg_profit) - ((1 - win_rate) * abs(avg_loss))
                expected_profit_item = NumericTableItem(expected_profit, f"{expected_profit:.2f}")
                self.results_table.setItem(row, 12, expected_profit_item)

                # 索提诺比率 - 数值排序 (保留两位小数)
                sortino_ratio = round(sortino_ratio, 2)
                sortino_item = NumericTableItem(sortino_ratio, f"{sortino_ratio:.2f}")
                self.results_table.setItem(row, 13, sortino_item)
                
                # 为正收益和负收益添加颜色
                if total_return > 0:
                    return_item.setForeground(QColor('red'))
                elif total_return < 0:
                    return_item.setForeground(QColor('green'))
                
                if annual_return > 0:
                    annual_item.setForeground(QColor('red'))
                elif annual_return < 0:
                    annual_item.setForeground(QColor('green'))
                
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
            
            # 更新交易明细表格
            self._update_trade_details_table()
            
        except Exception as e:
            logger.error(f"更新结果表格时出错: {str(e)}", exc_info=True)
    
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
                elif logical_index == 5:  # 最大回撤
                    value = result.get('max_drawdown', 0) * 100
                elif logical_index == 6:  # 胜率
                    value = result.get('win_rate', 0) * 100
                elif logical_index == 7:  # 交易次数
                    value = result.get('total_trades', 0)
                elif logical_index == 8:  # 盈利次数
                    value = result.get('winning_trades', 0)
                elif logical_index == 9:  # 平均盈利
                    trade_stats = result.get('trade_stats', {})
                    value = trade_stats.get('avg_profit', 0)
                elif logical_index == 10:  # 平均亏损
                    trade_stats = result.get('trade_stats', {})
                    value = trade_stats.get('avg_loss', 0)
                elif logical_index == 11:  # 盈亏比
                    trade_stats = result.get('trade_stats', {})
                    value = trade_stats.get('profit_loss_ratio', 0)
                elif logical_index == 12:  # 预期盈利
                    trade_stats = result.get('trade_stats', {})
                    win_rate = result.get('win_rate', 0)
                    avg_profit = trade_stats.get('avg_profit', 0)
                    avg_loss = trade_stats.get('avg_loss', 0)
                    value = (win_rate * avg_profit) - ((1 - win_rate) * abs(avg_loss))
                elif logical_index == 13:  # 索提诺比率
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
                
                # 最大回撤 - 数值排序 (显示为百分比，不带%符号)
                drawdown_percent = round(max_drawdown * 100, 2)
                drawdown_item = NumericTableItem(drawdown_percent, f"{drawdown_percent:.2f}")
                self.results_table.setItem(row, 5, drawdown_item)
                
                # 胜率 - 数值排序 (显示为百分比，不带%符号)
                winrate_percent = round(win_rate * 100, 2)
                winrate_item = NumericTableItem(winrate_percent, f"{winrate_percent:.2f}")
                self.results_table.setItem(row, 6, winrate_item)
                
                # 交易次数 - 数值排序 (显示为整数)
                trades_item = NumericTableItem(total_trades, f"{int(total_trades)}")
                self.results_table.setItem(row, 7, trades_item)
                
                # 盈利次数 - 数值排序 (显示为整数)
                wins_item = NumericTableItem(winning_trades, f"{int(winning_trades)}")
                self.results_table.setItem(row, 8, wins_item)
                
                # 平均盈利 - 数值排序 (显示为百分比，不带%符号)
                avg_profit = round(avg_profit, 2)
                avg_profit_item = NumericTableItem(avg_profit, f"{avg_profit:.2f}")
                self.results_table.setItem(row, 9, avg_profit_item)
                
                # 平均亏损 - 数值排序 (显示为百分比，不带%符号)
                avg_loss = round(avg_loss, 2)
                avg_loss_item = NumericTableItem(avg_loss, f"{avg_loss:.2f}")
                self.results_table.setItem(row, 10, avg_loss_item)
                
                # 盈亏比 - 数值排序 (保留两位小数)
                profit_loss_ratio = round(profit_loss_ratio, 2)
                pl_ratio_item = NumericTableItem(profit_loss_ratio, f"{profit_loss_ratio:.2f}")
                self.results_table.setItem(row, 11, pl_ratio_item)

                # 新增：计算并显示预期盈利
                expected_profit = (win_rate * avg_profit) - ((1 - win_rate) * abs(avg_loss))
                expected_profit_item = NumericTableItem(expected_profit, f"{expected_profit:.2f}")
                self.results_table.setItem(row, 12, expected_profit_item)

                # 索提诺比率 - 数值排序 (保留两位小数)
                sortino_ratio = round(sortino_ratio, 2)
                sortino_item = NumericTableItem(sortino_ratio, f"{sortino_ratio:.2f}")
                self.results_table.setItem(row, 13, sortino_item)
                
                # 为正收益和负收益添加颜色
                if total_return > 0:
                    return_item.setForeground(QColor('red'))
                elif total_return < 0:
                    return_item.setForeground(QColor('green'))
                
                if annual_return > 0:
                    annual_item.setForeground(QColor('red'))
                elif annual_return < 0:
                    annual_item.setForeground(QColor('green'))
                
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
                if isinstance(checkbox, QCheckBox):
                    row_data.append((col, None, checkbox.isChecked()))
                else:
                    row_data.append((col, None, False))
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
        """绘制多指数收益曲线对比图"""
        try:
            if not self.multi_results:
                return
            
            # 清空图表并禁用tight_layout
            self.fig.clear()
            self.fig.set_tight_layout(False)  # 显式禁用tight_layout
            
            # 创建图表和日期输入控件的布局
            # 主图表占据90%的高度，底部控件占据10%
            chart_ax = self.fig.add_subplot(111)
            # 调整主图表的位置，为底部控件留出空间
            chart_ax.set_position([0.1, 0.2, 0.8, 0.7])  # [左, 下, 宽, 高]
            
            # 在画布外部创建按钮区域
            buttonbar_height = 0.08
            button_width = 0.15
            button_height = 0.04
            button_y = 0.01  # 所有控件使用相同的y位置
            
            # 创建日期文本输入框
            start_date_ax = self.fig.add_axes([0.1, button_y, button_width, button_height/1.5])
            self.start_date_textbox = TextBox(start_date_ax, '起始: ', initial=self.start_date_edit.text())
            # 使用正确的方法更新文本值
            self.start_date_textbox.on_submit(lambda text: self.start_date_textbox.set_val(text))
            
            end_date_ax = self.fig.add_axes([0.27, button_y, button_width, button_height/1.5])
            self.end_date_textbox = TextBox(end_date_ax, '结束: ', initial=self.end_date_edit.text())
            # 使用正确的方法更新文本值
            self.end_date_textbox.on_submit(lambda text: self.end_date_textbox.set_val(text))
            
            # 创建日期选择按钮（放在日期输入框右侧）
            date_button_ax = self.fig.add_axes([0.44, button_y, button_width, button_height/1.5])
            self.date_button = Button(date_button_ax, '应用日期范围')
            self.date_button.on_clicked(self._apply_date_range)
            
            # 创建重置按钮（继续向右）
            reset_ax = self.fig.add_axes([0.61, button_y, button_width, button_height/1.5])
            self.reset_button = Button(reset_ax, '重置图表')
            self.reset_button.on_clicked(self._on_reset)
            
            # 创建Y轴调整按钮（最右侧）
            adjust_ax = self.fig.add_axes([0.78, button_y, button_width, button_height/1.5])
            self.adjust_button = Button(adjust_ax, '自动调整Y轴')
            self.adjust_button.on_clicked(self._auto_adjust_y_axis)
            # 连接TextBox的submit信号到更新函数
            self.start_date_textbox.on_submit(self._update_start_date)
            self.end_date_textbox.on_submit(self._update_end_date)
            
            # 存储曲线与指数代码的映射关系
            self.line_index_map = {}
            
            # 保存原始数据，用于reset时恢复
            self.original_chart_data = {}
            
            # 记录当前选中的指数代码
            self.selected_index_code = None
            
            # 初始化annotation为None
            self.annotation = None
            
            # 首先收集所有指数的所有交易日
            all_trading_dates_set = set()
            index_dates_map = {}
            
            # 第一次循环：收集所有指数的所有交易日
            for index_code, result in self.multi_results.items():
                if 'equity_curve' not in result:
                    continue
                    
                equity_curve = result['equity_curve']
                try:
                    dates_raw = [entry['date'] for entry in equity_curve]
                    if not dates_raw:
                        continue
                    dates = pd.to_datetime(dates_raw)
                    # 保存每个指数的日期列表
                    index_dates_map[index_code] = dates
                    # 收集所有不同的交易日期
                    all_trading_dates_set.update(dates)
                except Exception as e:
                    logger.warning(f"指数 {index_code} 的日期转换失败: {e}")
                    continue
            
            # 将所有交易日期排序
            all_trading_dates = sorted(list(all_trading_dates_set))
            
            # 创建统一的日期索引映射
            date_to_index_map = {date: i for i, date in enumerate(all_trading_dates)}
            
            # 第二次循环：绘制曲线，使用统一的日期索引
            for index_code, result in self.multi_results.items():
                if 'equity_curve' not in result or index_code not in index_dates_map:
                    continue

                equity_curve = result['equity_curve']
                index_name = result.get('index_name', f"指数{index_code}")
                dates = index_dates_map[index_code]
                portfolio_values = [entry['portfolio_value'] for entry in equity_curve]

                # 检查数据是否为空
                if len(dates) == 0 or len(portfolio_values) == 0 or len(dates) != len(portfolio_values):
                    logger.warning(f"指数 {index_code} 在转换后无有效数据或数据长度不匹配")
                    continue

                # 计算归一化的收益率曲线（从1开始）
                initial_value = portfolio_values[0]
                if initial_value == 0:
                    logger.warning(f"指数 {index_code} 的初始值为零，无法归一化")
                    normalized_values = [1.0] * len(portfolio_values)
                else:
                    normalized_values = [value / initial_value for value in portfolio_values]

                # 创建DataFrame以处理数据
                df = pd.DataFrame({
                    'date': dates,
                    'value': normalized_values
                })
                df.set_index('date', inplace=True)
                df.sort_index(inplace=True)
                
                # 将日期映射到统一的索引值
                x_values = [date_to_index_map[date] for date in df.index]
                
                # 绘制曲线
                line, = chart_ax.plot(x_values, df['value'].values, picker=5)

                # 保存曲线和指数的对应关系
                self.line_index_map[line] = {
                    'code': index_code,
                    'name': index_name,
                    'return': result.get('total_return', 0) * 100,
                    'dates': df.index.tolist(),
                    'values': df['value'].tolist(),
                    'x_values': x_values
                }

                # 保存原始数据，用于reset时恢复
                self.original_chart_data[index_code] = {
                    'code': index_code,
                    'name': index_name,
                    'return': result.get('total_return', 0) * 100,
                    'dates': df.index.tolist(),
                    'values': df['value'].tolist(),
                    'x_values': x_values,
                    'color': line.get_color()
                }
            
            # 添加基准线（1.0）
            chart_ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
            
            # 添加图表标签
            chart_ax.set_title('多指数回测收益对比 (点击曲线查看详情，使用工具栏交互)')
            chart_ax.set_xlabel('日期')
            chart_ax.set_ylabel('归一化收益（初始值=1）')
            chart_ax.grid(True, alpha=0.3)

            # 格式化x轴日期标签
            import matplotlib.dates as mdates
            from matplotlib.ticker import FuncFormatter, MultipleLocator
            
            # 收集所有交易日并创建映射
            all_trading_dates = []
            for index_code, data in self.original_chart_data.items():
                all_trading_dates.extend(data['dates'])
            all_trading_dates = sorted(list(set(all_trading_dates)))  # 去重并排序
            
            # 只保留交易日索引，完全忽略日历日期的间隔
            # 创建日期到索引的双向映射
            date_index_map = {date: i for i, date in enumerate(all_trading_dates)}
            index_date_map = {i: date for i, date in enumerate(all_trading_dates)}
            
            # 定义格式化函数，将索引转换为对应的日期字符串
            def date_formatter(x, pos):
                idx = int(round(x))
                if idx in index_date_map:
                    return index_date_map[idx].strftime('%Y-%m-%d')
                return ''
            
            # 设置自定义刻度定位器和格式化器
            chart_ax.xaxis.set_major_formatter(FuncFormatter(date_formatter))
            
            # 根据总交易日数量设置适当的刻度间隔
            total_days = len(all_trading_dates)
            
            # 根据交易日数量确定合适的刻度间隔
            if total_days <= 20:
                tick_interval = 1  # 少于20天，每天显示
            elif total_days <= 60:
                tick_interval = 5  # 1-2个月，每5天左右
            elif total_days <= 120:
                tick_interval = 10  # 约4个月，每10天
            elif total_days <= 250:
                tick_interval = 20  # 约1年，每20个交易日(约1个月)
            elif total_days <= 500:
                tick_interval = 40  # 约2年，每40个交易日(约2个月)
            else:
                tick_interval = 60  # 更长期，每60个交易日(约3个月)
            
            # 使用MultipleLocator设置刻度位置，完全基于索引间隔而非日期间隔
            chart_ax.xaxis.set_major_locator(MultipleLocator(tick_interval))
            
            # 设置X轴范围，避免边界处显示不完整
            x_min, x_max = 0, len(all_trading_dates) - 1
            chart_ax.set_xlim(x_min - 0.5, x_max + 0.5)  # 添加边距
            
            # 防止X轴边缘出现重复标签
            chart_ax.xaxis.set_tick_params(which='major', pad=10)  # 增加标签与轴的距离
            
            # 显式处理X轴刻度位置，确保最右边的标签不重复
            tick_positions = np.arange(0, len(all_trading_dates), tick_interval)
            # 去除可能导致重复的最后一个刻度
            if len(tick_positions) >= 2 and tick_positions[-1] > len(all_trading_dates) - tick_interval/2:
                tick_positions = tick_positions[:-1]
            chart_ax.set_xticks(tick_positions)

            # 自动格式化日期标签
            self.fig.autofmt_xdate(rotation=45, ha='right')

            # 增加底部边距，确保日期标签完全可见
            # 使用 autofmt_xdate 后，可以减少手动调整或者用 tight_layout
            # self.fig.subplots_adjust(bottom=0.2)
            self.fig.tight_layout(rect=[0, 0.1, 1, 1]) # 为底部控件留出空间

            # 添加点击事件处理
            self.fig.canvas.mpl_connect('pick_event', self._on_pick)
            
            # 保存ax引用，以便后续调用
            self.chart_ax = chart_ax
            
            # 添加信息显示的文本标签
            self.info_text = chart_ax.text(0.02, 0.98, '', transform=chart_ax.transAxes,
                                    verticalalignment='top', bbox=dict(boxstyle='round', 
                                    facecolor='wheat', alpha=0.5))
            self.info_text.set_visible(False)
            
            # 连接缩放事件
            self.zoom_id = self.fig.canvas.mpl_connect('draw_event', self._on_draw_event)
            
            # 确保工具栏更新为当前图形
            self.toolbar.update()
            
            # 更新画布
            self.canvas.draw()
            
            # 添加使用提示
            self.statusBar().showMessage("提示: 使用日期范围控制查看指定时段，点击右侧按钮自动调整Y轴", 5000)
            
            # 增加底部边距，确保日期标签完全可见
            # 使用更安全的布局调整方式
            try:
                self.fig.subplots_adjust(left=0.1, right=0.95, bottom=0.2, top=0.9)
            except Exception as e:
                logger.debug(f"调整布局时出错: {e}")
                # 备选方案
                self.fig.tight_layout(rect=[0, 0.1, 1, 1])
            
        except Exception as e:
            logger.error(f"绘制对比图表时出错: {str(e)}", exc_info=True)
            import traceback
            traceback.print_exc()
    
    def _apply_date_range(self, event=None):
        """应用用户输入的日期范围"""
        try:
            if not hasattr(self, 'chart_ax') or not self.line_index_map:
                return
                
            # 从日期文本框获取日期值
            try:
                # 直接从PyQt控件获取日期文本，而不是从matplotlib TextBox获取
                start_date_str = self.start_date_edit.text().strip()
                end_date_str = self.end_date_edit.text().strip()
                
                # 验证日期格式
                import pandas as pd
                start_date = pd.to_datetime(start_date_str)
                end_date = pd.to_datetime(end_date_str)
                
                if start_date >= end_date:
                    self.statusBar().showMessage("错误: 起始日期必须早于结束日期", 5000)
                    return
                    
            except ValueError:
                self.statusBar().showMessage("错误: 日期格式无效，请使用YYYY-MM-DD格式", 5000)
                return
            
            # 清空当前图表
            self.chart_ax.clear()
            
            # 添加基准线
            self.chart_ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
            self.chart_ax.grid(True, alpha=0.3)
            
            # 重置曲线索引映射
            self.line_index_map = {}
            
            # 记录是否找到有效数据
            found_valid_data = False
            
            # 重新绘制每个指数的曲线，但只显示选定日期范围内的数据
            for index_code, result in self.multi_results.items():
                if 'equity_curve' not in result:
                    continue

                equity_curve = result['equity_curve']
                index_name = result.get('index_name', f"指数{index_code}")

                # 提取日期和组合价值，并确保日期为datetime对象
                try:
                    all_dates_raw = [entry['date'] for entry in equity_curve]
                    if not all_dates_raw:
                        logger.warning(f"指数 {index_code} (应用日期范围时) 缺少日期数据")
                        continue
                    all_dates = pd.to_datetime(all_dates_raw)
                except Exception as e:
                    logger.warning(f"指数 {index_code} (应用日期范围时) 的日期转换失败: {e}")
                    continue
                all_values = [entry['portfolio_value'] for entry in equity_curve]

                # Ensure lengths match after potential date conversion issues
                if len(all_dates) != len(all_values):
                     logger.warning(f"指数 {index_code} (应用日期范围时) 日期和数值长度不匹配")
                     continue

                # 过滤指定日期范围内的数据
                mask = (all_dates >= start_date) & (all_dates <= end_date)
                filtered_dates = all_dates[mask]
                # Need to filter values based on the mask too
                filtered_values = [val for val, m in zip(all_values, mask) if m]

                # 如果在日期范围内没有数据，则跳过该指数
                if len(filtered_dates) == 0 or len(filtered_values) == 0:
                    continue

                found_valid_data = True

                # 计算归一化的收益率曲线（从1开始）
                initial_value = filtered_values[0]
                if initial_value == 0:
                    normalized_values = [1.0] * len(filtered_values)
                else:
                    normalized_values = [value / initial_value for value in filtered_values]

                # 创建pandas DataFrame以处理交易日数据
                df = pd.DataFrame({
                    'date': filtered_dates,
                    'value': normalized_values
                })
                # 将日期设为索引
                df.set_index('date', inplace=True)
                # 确保数据按日期排序
                df.sort_index(inplace=True)
                
                # 将日期转换为连续编号，完全去除非交易日间隔
                trading_dates = df.index.tolist()
                x_values = list(range(len(trading_dates)))
                
                # 绘制曲线 - 使用连续的交易日索引绘图
                line, = self.chart_ax.plot(x_values, df['value'].values, picker=5,
                                        label=f"{index_code} - {index_name}")

                # 保存曲线和指数的对应关系
                total_return = (filtered_values[-1] / filtered_values[0] - 1) * 100  # 计算范围内的收益率
                self.line_index_map[line] = {
                    'code': index_code,
                    'name': index_name,
                    'return': total_return,
                    'dates': trading_dates,
                    'values': df['value'].tolist(),
                    'x_values': x_values  # 保存x轴坐标值
                }
            
            if not found_valid_data:
                self.statusBar().showMessage("错误: 所选日期范围内没有数据", 5000)
                # 重置为原始数据
                self._on_reset(None)
                return
            
            # 调整X轴日期格式
            import matplotlib.dates as mdates
            from matplotlib.ticker import FuncFormatter, MultipleLocator
            
            # 收集所有交易日并创建映射
            all_trading_dates = []
            for line, info in self.line_index_map.items():
                all_trading_dates.extend(info['dates'])
            all_trading_dates = sorted(list(set(all_trading_dates)))  # 去重并排序
            
            # 只保留交易日索引，完全忽略日历日期的间隔
            # 创建日期到索引的双向映射
            date_index_map = {date: i for i, date in enumerate(all_trading_dates)}
            index_date_map = {i: date for i, date in enumerate(all_trading_dates)}
            
            # 定义格式化函数，将索引转换为对应的日期字符串
            def date_formatter(x, pos):
                idx = int(round(x))
                if idx in index_date_map:
                    return index_date_map[idx].strftime('%Y-%m-%d')
                return ''
            
            # 设置自定义刻度定位器和格式化器
            chart_ax.xaxis.set_major_formatter(FuncFormatter(date_formatter))
            
            # 根据总交易日数量设置适当的刻度间隔
            total_days = len(all_trading_dates)
            
            # 根据交易日数量确定合适的刻度间隔
            if total_days <= 20:
                tick_interval = 1  # 少于20天，每天显示
            elif total_days <= 60:
                tick_interval = 5  # 1-2个月，每5天左右
            elif total_days <= 120:
                tick_interval = 10  # 约4个月，每10天
            elif total_days <= 250:
                tick_interval = 20  # 约1年，每20个交易日(约1个月)
            elif total_days <= 500:
                tick_interval = 40  # 约2年，每40个交易日(约2个月)
            else:
                tick_interval = 60  # 更长期，每60个交易日(约3个月)
            
            # 使用MultipleLocator设置刻度位置，完全基于索引间隔而非日期间隔
            chart_ax.xaxis.set_major_locator(MultipleLocator(tick_interval))

            # 让 matplotlib 自动处理刻度和旋转
            self.fig.autofmt_xdate(rotation=45, ha='right')

            # 增加底部边距，确保日期标签完全可见
            # 使用 autofmt_xdate 后，可以减少手动调整或者用 tight_layout
            # self.fig.subplots_adjust(bottom=0.2)
            self.fig.tight_layout(rect=[0, 0.1, 1, 1]) # 为底部控件留出空间

            # 创建新的信息文本框
            self.info_text = self.chart_ax.text(0.02, 0.98, '', transform=self.chart_ax.transAxes,
                                    verticalalignment='top', bbox=dict(boxstyle='round', 
                                    facecolor='lightyellow', alpha=0.8, edgecolor='orange', pad=0.5))
            self.info_text.set_visible(False)
            
            # 更新图表
            self.canvas.draw()
            
            # 显示成功消息
            self.statusBar().showMessage(f"已应用日期范围: {start_date_str} 至 {end_date_str}", 3000)
            
            # 调整布局
            try:
                self.fig.subplots_adjust(left=0.1, right=0.95, bottom=0.2, top=0.9)
            except Exception as e:
                logger.debug(f"调整布局时出错: {e}")
                self.fig.tight_layout(rect=[0, 0.1, 1, 1])
            
        except Exception as e:
            logger.error(f"应用日期范围时出错: {str(e)}", exc_info=True)
            import traceback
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
                
                # 绘制曲线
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
        """根据搜索框内容过滤指数列表"""
        search_text = self.search_edit.text().lower()
        
        # 如果搜索框为空，显示所有指数
        if not search_text:
            for row in range(self.index_table.rowCount()):
                self.index_table.setRowHidden(row, False)
            return
        
        # 过滤显示包含搜索文本的指数
        for row in range(self.index_table.rowCount()):
            item = self.index_table.item(row, 1)
            if item:
                text = item.text().lower()
                # 如果指数代码或名称包含搜索文本，则显示该行
                self.index_table.setRowHidden(row, search_text not in text)

    def _update_start_date(self, text):
        """更新起始日期"""
        try:
            # 验证日期格式
            import pandas as pd
            pd.to_datetime(text)
            # 更新TextBox和QLineEdit
            self.start_date_textbox.set_val(text)
            self.start_date_edit.setText(text)
            self.statusBar().showMessage(f"已更新起始日期: {text}", 2000)
        except ValueError:
            # 恢复为之前的有效值
            self.start_date_textbox.set_val(self.start_date_edit.text())
            self.statusBar().showMessage("错误: 日期格式无效，请使用YYYY-MM-DD格式", 3000)

    def _update_end_date(self, text):
        """更新结束日期"""
        try:
            # 验证日期格式
            import pandas as pd
            pd.to_datetime(text)
            # 更新TextBox和QLineEdit
            self.end_date_textbox.set_val(text)
            self.end_date_edit.setText(text)
            self.statusBar().showMessage(f"已更新结束日期: {text}", 2000)
        except ValueError:
            # 恢复为之前的有效值
            self.end_date_textbox.set_val(self.end_date_edit.text())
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

    def _update_trade_details_table(self):
        """更新交易明细表格，包含每个指数的交易记录和买入条件值"""
        try:
            # 禁用默认排序
            self.trade_details_table.setSortingEnabled(False)
            self.trade_details_table.setRowCount(0)

            # 预设要显示的买入条件数量
            max_conditions_to_display = 5 
            
            # 更新表头以包含买入条件
            base_headers = [
                "指数代码", "买入日期", "卖出日期", "持仓天数", "收益率(%)", 
                "预估浮盈(%)", "预估回撤(%)", "最大亏损(%)"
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
                        
                        try:
                            if isinstance(buy_date_obj, pd.Timestamp) and isinstance(sell_date_obj, pd.Timestamp):
                                holding_days = (sell_date_obj - buy_date_obj).days
                            else:
                                buy_dt = pd.to_datetime(buy_date_obj)
                                sell_dt = pd.to_datetime(sell_date_obj)
                                holding_days = (sell_dt - buy_dt).days
                        except Exception:
                            holding_days = 0
                            
                        holding_item = NumericTableItem(holding_days, str(holding_days))
                        self.trade_details_table.setItem(row_index, 3, holding_item)
                        
                        trade_return = trade.get('return', 0)
                        return_pct = trade_return * 100 if trade_return is not None else 0
                        return_item = NumericTableItem(return_pct, f"{return_pct:.2f}")
                        if return_pct > 0: 
                            return_item.setForeground(QColor('red'))
                        elif return_pct < 0: 
                            return_item.setForeground(QColor('green'))
                        self.trade_details_table.setItem(row_index, 4, return_item)

                        max_gain_pct = max(0, return_pct)
                        max_gain_item = NumericTableItem(max_gain_pct, f"{max_gain_pct:.2f}")
                        max_gain_item.setForeground(QColor('orange'))
                        self.trade_details_table.setItem(row_index, 5, max_gain_item)

                        intra_drawdown_pct = abs(min(0, return_pct))
                        intra_drawdown_item = NumericTableItem(intra_drawdown_pct, f"{intra_drawdown_pct:.2f}")
                        intra_drawdown_item.setForeground(QColor('purple'))
                        self.trade_details_table.setItem(row_index, 6, intra_drawdown_item)

                        max_loss_pct = min(0, return_pct)
                        max_loss_item = NumericTableItem(abs(max_loss_pct), f"{abs(max_loss_pct):.2f}")
                        max_loss_item.setForeground(QColor('darkGreen'))
                        self.trade_details_table.setItem(row_index, 7, max_loss_item)
                        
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
                    return_item = self.trade_details_table.item(row, 4)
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

if __name__ == "__main__":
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
    window.show()
    
    # 确保应用程序退出前正确清理资源
    app.aboutToQuit.connect(window.close)
    
    sys.exit(app.exec())
