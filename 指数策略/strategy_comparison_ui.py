import os
import sys
import logging
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from functools import partial
import glob
import json
import re
from font_config import ensure_chinese_font

# 配置日志
logger = logging.getLogger("strategy_comparison")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# 导入PyQt6相关库
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, 
    QLineEdit, QComboBox, QPushButton, QTextEdit, QGroupBox, QWidget, QTableWidget, 
    QTableWidgetItem, QFileDialog, QMessageBox, QCalendarWidget, QDialog, 
    QSizePolicy, QCheckBox, QListWidget, QListWidgetItem, QProgressDialog,
    QFrame, QSplitter, QAbstractItemView, QScrollArea, QTabWidget
)
from PyQt6.QtCore import QDate, Qt
from PyQt6.QtGui import QColor, QFont

# 导入matplotlib相关库
import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from technical_indicators import TechnicalIndicatorCalculator
from custom_indicators import register_custom_indicators
from index_path_utils import resolve_data_dir, find_codebook_file

# 配置中文字体支持
ensure_chinese_font()
plt.rcParams['figure.autolayout'] = True
plt.rcParams['figure.figsize'] = [12, 8]

class StrategyComparisonUI(QMainWindow):
    def __init__(self, data_dir="指数策略/csi_data"):
        super().__init__()
        
        # 设置异常钩子
        sys.excepthook = self._handle_exception
        
        # 初始化成员变量
        self.data_dir = resolve_data_dir(data_dir)
        parent_data_dir = os.path.dirname(self.data_dir)
        self.processed_dir = os.path.join(parent_data_dir, "processed_data")
        os.makedirs(self.processed_dir, exist_ok=True)
        
        # 初始化技术指标计算器
        self.calculator = TechnicalIndicatorCalculator(data_dir=self.data_dir)
        register_custom_indicators(self.calculator)
        
        # 获取可用指数列表
        self.available_indices = self._get_available_indices()
        self.available_indicators = self._get_available_indicators()
        self.condition_types = ["大于", "小于", "等于", "穿越向上", "穿越向下", "增加", "减少"]
        
        # 初始化数据相关变量
        self.data = None
        self.current_index = None
        self.current_index_name = None
        self.strategies = []  # 存储所有策略配置
        self.comparison_results = {}  # 存储对比结果
        
        # 初始化matplotlib
        self.fig = None
        self.canvas = None
        
        # 初始化UI
        self.initUI()
        logger.info("策略对比界面初始化完成")
    
    def _handle_exception(self, exc_type, exc_value, exc_traceback):
        """处理未捕获的异常"""
        logger.error("未捕获的异常", exc_info=(exc_type, exc_value, exc_traceback))
        QMessageBox.critical(self, "错误", f"发生错误: {exc_type.__name__}: {exc_value}")
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
    
    def _get_available_indices(self):
        """获取可用指数列表"""
        indices = []
        try:
            etf_file = find_codebook_file("ETF代码.xlsx", self.data_dir)
            if etf_file and os.path.exists(etf_file):
                try:
                    etf_df = pd.read_excel(etf_file)
                    code_column = '指数代码'
                    name_column = etf_df.columns[1] if len(etf_df.columns) > 1 else '指数名称'
                    self.index_name_mapping = dict(zip(etf_df[code_column].astype(str), etf_df[name_column].astype(str)))
                    for code, name in self.index_name_mapping.items():
                        indices.append((code, name))
                except Exception as e:
                    logger.error(f"读取ETF代码.xlsx文件时出错: {e}")
                    self.index_name_mapping = {}
            else:
                logger.warning(
                    "ETF代码.xlsx文件不存在，改为扫描CSV: %s",
                    etf_file or "未找到候选路径",
                )
                self.index_name_mapping = {}
                if not os.path.isdir(self.data_dir):
                    logger.error("指数数据目录不存在，无法列举CSV文件: %s", self.data_dir)
                    return indices
                for file in os.listdir(self.data_dir):
                    if file.endswith('.csv') and not file.startswith('all_'):
                        if '-' in file:
                            parts = file.split('-', 1)
                            index_code = parts[0]
                            index_name = parts[1].replace('.csv', '')
                        else:
                            parts = file.split('_')
                            index_code = parts[0]
                            index_name = index_code
                        indices.append((index_code, index_name))
                        self.index_name_mapping[index_code] = index_name
        except Exception as e:
            logger.error(f"获取可用指数列表时出错: {e}")
            return []
        
        indices.sort(key=lambda x: x[1])
        return indices
    
    def get_index_name(self, index_code):
        """根据指数代码获取指数名称"""
        if not hasattr(self, 'index_name_mapping'):
            self._get_available_indices()
        return self.index_name_mapping.get(index_code, f"指数{index_code}")
    
    def _get_available_indicators(self):
        """获取可用指标列表"""
        indicators = list(self.calculator.indicators.keys())
        base_indicators = ["close", "open", "high", "low", "volume", "amount"]
        return base_indicators + indicators
    
    def initUI(self):
        """初始化UI"""
        try:
            self.resize(1600, 900)
            self.setWindowTitle('策略对比系统')
            
            # 创建主布局
            main_layout = QHBoxLayout()
            
            # 左侧面板：指数选择和回测参数
            left_panel = self._create_left_panel()
            main_layout.addWidget(left_panel, 2)
            
            # 中间面板：策略配置
            middle_panel = self._create_middle_panel()
            main_layout.addWidget(middle_panel, 3)
            
            # 右侧面板：对比结果
            right_panel = self._create_right_panel()
            main_layout.addWidget(right_panel, 5)
            
            # 设置主布局
            central_widget = QWidget()
            central_widget.setLayout(main_layout)
            self.setCentralWidget(central_widget)
            
            self.statusBar().showMessage('策略对比系统已启动')
            logger.info("初始化UI完成")
            
        except Exception as e:
            logger.error(f"UI初始化失败: {str(e)}")
            QMessageBox.critical(self, "初始化错误", f"UI初始化失败: {str(e)}")
    
    def _create_left_panel(self):
        """创建左侧面板"""
        panel = QWidget()
        layout = QVBoxLayout()
        
        # 指数选择区域
        layout.addWidget(self._create_index_selection())
        
        # 回测参数区域
        layout.addWidget(self._create_backtest_parameters())
        
        # 对比执行按钮
        compare_button = QPushButton('运行策略对比')
        compare_button.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;")
        compare_button.clicked.connect(self._run_comparison)
        layout.addWidget(compare_button)
        
        panel.setLayout(layout)
        return panel
    
    def _create_index_selection(self):
        """创建指数选择组件"""
        group = QGroupBox('指数选择')
        layout = QVBoxLayout()
        
        index_layout = QHBoxLayout()
        index_label = QLabel('选择指数:')
        self.index_combo = QComboBox()
        
        for index_code, index_name in self.available_indices:
            self.index_combo.addItem(f"{index_code} - {index_name}", index_code)
        
        index_layout.addWidget(index_label)
        index_layout.addWidget(self.index_combo)
        
        self.data_status_label = QLabel('未加载数据')
        self.data_status_label.setStyleSheet('color: gray;')
        
        layout.addLayout(index_layout)
        layout.addWidget(self.data_status_label)
        
        group.setLayout(layout)
        return group
    
    def _create_backtest_parameters(self):
        """创建回测参数组件"""
        group = QGroupBox('回测参数')
        layout = QGridLayout()
        
        # 日期选择
        start_date_label = QLabel('起始日期:')
        self.start_date_edit = QLineEdit('2019-01-01')
        self.start_date_button = QPushButton('选择')
        self.start_date_button.clicked.connect(lambda: self._select_date(self.start_date_edit))
        
        end_date_label = QLabel('结束日期:')
        self.end_date_edit = QLineEdit(datetime.now().strftime('%Y-%m-%d'))
        self.end_date_button = QPushButton('选择')
        self.end_date_button.clicked.connect(lambda: self._select_date(self.end_date_edit))
        
        # 其他参数
        initial_capital_label = QLabel('初始资金:')
        self.initial_capital_edit = QLineEdit('10000000')
        
        position_size_label = QLabel('持仓比例(%):')
        self.position_size_edit = QLineEdit('100')
        
        commission_label = QLabel('手续费(%):')
        self.commission_edit = QLineEdit('0.02')
        
        # 添加到布局
        layout.addWidget(start_date_label, 0, 0)
        layout.addWidget(self.start_date_edit, 0, 1)
        layout.addWidget(self.start_date_button, 0, 2)
        
        layout.addWidget(end_date_label, 1, 0)
        layout.addWidget(self.end_date_edit, 1, 1)
        layout.addWidget(self.end_date_button, 1, 2)
        
        layout.addWidget(initial_capital_label, 2, 0)
        layout.addWidget(self.initial_capital_edit, 2, 1)
        
        layout.addWidget(position_size_label, 3, 0)
        layout.addWidget(self.position_size_edit, 3, 1)
        
        layout.addWidget(commission_label, 4, 0)
        layout.addWidget(self.commission_edit, 4, 1)
        
        group.setLayout(layout)
        return group
    
    def _create_middle_panel(self):
        """创建中间面板 - 策略配置"""
        panel = QWidget()
        layout = QVBoxLayout()
        
        # 策略管理按钮
        button_layout = QHBoxLayout()
        add_strategy_btn = QPushButton('添加策略')
        add_strategy_btn.clicked.connect(self._add_strategy)
        clear_strategies_btn = QPushButton('清空所有策略')
        clear_strategies_btn.clicked.connect(self._clear_strategies)
        
        button_layout.addWidget(add_strategy_btn)
        button_layout.addWidget(clear_strategies_btn)
        layout.addLayout(button_layout)
        
        # 策略配置区域 - 使用滚动区域
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        
        self.strategies_widget = QWidget()
        self.strategies_layout = QVBoxLayout()
        self.strategies_widget.setLayout(self.strategies_layout)
        scroll_area.setWidget(self.strategies_widget)
        
        layout.addWidget(scroll_area)
        panel.setLayout(layout)
        
        # 添加默认策略
        self._add_default_strategies()
        
        return panel
    
    def _create_right_panel(self):
        """创建右侧面板 - 对比结果"""
        panel = QWidget()
        layout = QVBoxLayout()
        
        # 对比结果表格
        layout.addWidget(self._create_comparison_table())
        
        # 对比图表
        layout.addWidget(self._create_comparison_chart())
        
        panel.setLayout(layout)
        return panel
    
    def _create_comparison_table(self):
        """创建对比结果表格"""
        group = QGroupBox('策略对比结果')
        layout = QVBoxLayout()
        
        self.comparison_table = QTableWidget()
        self.comparison_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        
        # 设置表格列
        headers = ['策略名称', '总收益率(%)', '年化收益率(%)', '最大回撤(%)', 
                  '索提诺比率', '交易次数', '胜率(%)', '盈亏比']
        self.comparison_table.setColumnCount(len(headers))
        self.comparison_table.setHorizontalHeaderLabels(headers)
        
        layout.addWidget(self.comparison_table)
        group.setLayout(layout)
        return group
    
    def _create_comparison_chart(self):
        """创建对比图表"""
        group = QGroupBox("策略对比图表")
        layout = QVBoxLayout()
        
        # 创建matplotlib图表
        self.fig = plt.figure(figsize=(12, 8), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setMinimumHeight(400)
        
        # 添加初始显示
        ax = self.fig.add_subplot(111)
        ax.set_title('策略对比结果将在此显示')
        ax.text(0.5, 0.5, '请运行策略对比获取结果', 
                horizontalalignment='center', verticalalignment='center',
                transform=ax.transAxes, fontsize=14)
        ax.grid(True)
        self.fig.tight_layout()
        
        layout.addWidget(self.canvas)
        group.setLayout(layout)
        return group
    
    def _add_default_strategies(self):
        """添加默认策略"""
        # 策略1: POSITION指标策略
        self._add_strategy_widget("POSITION策略", 
                                ["POSITION 大于 20"], 
                                ["POSITION 小于 50"])
        
        # 策略2: POSITIONTEST指标策略
        self._add_strategy_widget("POSITIONTEST策略", 
                                ["POSITIONTEST 大于 20"], 
                                ["POSITIONTEST 小于 50"])
    
    def _add_strategy(self):
        """添加新策略"""
        strategy_name = f"策略{len(self.strategies) + 1}"
        self._add_strategy_widget(strategy_name, [], [])
    
    def _add_strategy_widget(self, name, buy_conditions=None, sell_conditions=None):
        """添加策略配置组件"""
        if buy_conditions is None:
            buy_conditions = []
        if sell_conditions is None:
            sell_conditions = []
            
        strategy_group = QGroupBox(f'策略配置')
        strategy_layout = QVBoxLayout()
        
        # 策略名称
        name_layout = QHBoxLayout()
        name_label = QLabel('策略名称:')
        name_edit = QLineEdit(name)
        name_layout.addWidget(name_label)
        name_layout.addWidget(name_edit)
        
        # 买入条件
        buy_label = QLabel('买入条件:')
        buy_list = QListWidget()
        buy_list.setMaximumHeight(100)
        for condition in buy_conditions:
            buy_list.addItem(condition)
        
        buy_buttons = QHBoxLayout()
        add_buy_btn = QPushButton('添加买入条件')
        del_buy_btn = QPushButton('删除选中')
        add_buy_btn.clicked.connect(lambda: self._add_condition_to_list(buy_list))
        del_buy_btn.clicked.connect(lambda: self._delete_from_list(buy_list))
        buy_buttons.addWidget(add_buy_btn)
        buy_buttons.addWidget(del_buy_btn)
        
        # 卖出条件
        sell_label = QLabel('卖出条件:')
        sell_list = QListWidget()
        sell_list.setMaximumHeight(100)
        for condition in sell_conditions:
            sell_list.addItem(condition)
        
        sell_buttons = QHBoxLayout()
        add_sell_btn = QPushButton('添加卖出条件')
        del_sell_btn = QPushButton('删除选中')
        add_sell_btn.clicked.connect(lambda: self._add_condition_to_list(sell_list))
        del_sell_btn.clicked.connect(lambda: self._delete_from_list(sell_list))
        sell_buttons.addWidget(add_sell_btn)
        sell_buttons.addWidget(del_sell_btn)
        
        # 删除策略按钮
        delete_strategy_btn = QPushButton('删除此策略')
        delete_strategy_btn.setStyleSheet("background-color: #f44336; color: white;")
        delete_strategy_btn.clicked.connect(lambda: self._delete_strategy(strategy_group))
        
        # 添加到布局
        strategy_layout.addLayout(name_layout)
        strategy_layout.addWidget(buy_label)
        strategy_layout.addWidget(buy_list)
        strategy_layout.addLayout(buy_buttons)
        strategy_layout.addWidget(sell_label)
        strategy_layout.addWidget(sell_list)
        strategy_layout.addLayout(sell_buttons)
        strategy_layout.addWidget(delete_strategy_btn)
        
        strategy_group.setLayout(strategy_layout)
        
        # 存储策略信息
        strategy_info = {
            'widget': strategy_group,
            'name_edit': name_edit,
            'buy_list': buy_list,
            'sell_list': sell_list
        }
        self.strategies.append(strategy_info)
        
        # 添加到界面
        self.strategies_layout.addWidget(strategy_group)
    
    def _add_condition_to_list(self, condition_list):
        """为指定的条件列表添加条件"""
        dialog = QDialog(self)
        dialog.setWindowTitle('添加条件')
        dialog_layout = QVBoxLayout()
        
        # 指标1
        ind1_layout = QHBoxLayout()
        ind1_label = QLabel('指标1:')
        ind1_combo = QComboBox()
        ind1_combo.addItems(self.available_indicators)
        ind1_layout.addWidget(ind1_label)
        ind1_layout.addWidget(ind1_combo)
        
        # 条件类型
        cond_layout = QHBoxLayout()
        cond_label = QLabel('条件:')
        cond_combo = QComboBox()
        cond_combo.addItems(self.condition_types)
        cond_layout.addWidget(cond_label)
        cond_layout.addWidget(cond_combo)
        
        # 指标2/数值
        ind2_layout = QHBoxLayout()
        ind2_label = QLabel('指标2/数值:')
        ind2_combo = QComboBox()
        ind2_combo.addItems(self.available_indicators + ['自定义数值'])
        ind2_layout.addWidget(ind2_label)
        ind2_layout.addWidget(ind2_combo)
        
        # 自定义数值
        value_layout = QHBoxLayout()
        value_label = QLabel('自定义数值:')
        value_edit = QLineEdit()
        value_layout.addWidget(value_label)
        value_layout.addWidget(value_edit)
        
        value_frame = QFrame()
        value_frame.setLayout(value_layout)
        value_frame.setVisible(False)
        
        # 根据选择显示/隐藏自定义数值
        ind2_combo.currentTextChanged.connect(
            lambda text: value_frame.setVisible(text == '自定义数值'))
        
        # 根据条件类型显示/隐藏指标2区域
        def update_visibility(condition_text):
            show_ind2 = condition_text not in ["增加", "减少"]
            for widget in [ind2_layout.parent(), value_frame]:
                if widget:
                    widget.setVisible(show_ind2)
        
        cond_combo.currentTextChanged.connect(update_visibility)
        
        # 按钮
        buttons = QHBoxLayout()
        ok_btn = QPushButton('确定')
        cancel_btn = QPushButton('取消')
        buttons.addWidget(ok_btn)
        buttons.addWidget(cancel_btn)
        
        # 布局
        dialog_layout.addLayout(ind1_layout)
        dialog_layout.addLayout(cond_layout)
        dialog_layout.addLayout(ind2_layout)
        dialog_layout.addWidget(value_frame)
        dialog_layout.addLayout(buttons)
        
        dialog.setLayout(dialog_layout)
        
        def add_condition():
            ind1 = ind1_combo.currentText()
            cond = cond_combo.currentText()
            
            if cond in ["增加", "减少"]:
                condition_text = f"{ind1} {cond}"
            else:
                if ind2_combo.currentText() == '自定义数值':
                    if not value_edit.text():
                        QMessageBox.warning(dialog, '警告', '请输入自定义数值')
                        return
                    condition_text = f"{ind1} {cond} {value_edit.text()}"
                else:
                    condition_text = f"{ind1} {cond} {ind2_combo.currentText()}"
            
            condition_list.addItem(condition_text)
            dialog.accept()
        
        ok_btn.clicked.connect(add_condition)
        cancel_btn.clicked.connect(dialog.reject)
        
        dialog.exec()
    
    def _delete_from_list(self, condition_list):
        """从列表中删除选中项"""
        current_item = condition_list.currentItem()
        if current_item:
            condition_list.takeItem(condition_list.row(current_item))
    
    def _delete_strategy(self, strategy_widget):
        """删除策略"""
        # 从策略列表中移除
        self.strategies = [s for s in self.strategies if s['widget'] != strategy_widget]
        
        # 从界面中移除
        self.strategies_layout.removeWidget(strategy_widget)
        strategy_widget.deleteLater()
    
    def _clear_strategies(self):
        """清空所有策略"""
        for strategy in self.strategies:
            strategy['widget'].deleteLater()
        self.strategies.clear()
    
    def _select_date(self, target_edit):
        """选择日期"""
        dialog = QDialog(self)
        dialog.setWindowTitle('选择日期')
        layout = QVBoxLayout()
        
        calendar = QCalendarWidget()
        ok_button = QPushButton('确定')
        
        layout.addWidget(calendar)
        layout.addWidget(ok_button)
        dialog.setLayout(layout)
        
        def set_date():
            selected_date = calendar.selectedDate()
            target_edit.setText(selected_date.toString('yyyy-MM-dd'))
            dialog.accept()
        
        ok_button.clicked.connect(set_date)
        dialog.exec()
    
    def _load_data(self):
        """加载数据"""
        try:
            index_code = self.index_combo.currentData()
            if not index_code:
                QMessageBox.warning(self, "加载数据", "请选择一个有效的指数")
                return False
            
            index_name = self.get_index_name(index_code)
            logger.info(f"开始加载指数 {index_code}({index_name}) 的数据")
            
            self.data_status_label.setText(f"正在加载 {index_code}({index_name}) 数据...")
            self.data_status_label.setStyleSheet('color: blue;')
            QApplication.processEvents()
            
            # 尝试从processed_data加载
            processed_file = os.path.join(self.processed_dir, f"{index_code}-{index_name}_indicators.csv")
            if os.path.exists(processed_file):
                encodings = ['utf-8-sig', 'gbk', 'gb2312', 'utf-8']
                for encoding in encodings:
                    try:
                        self.data = pd.read_csv(processed_file, encoding=encoding)
                        self.data['date'] = pd.to_datetime(self.data['date'])
                        
                        self.data_status_label.setText(f"已加载 {index_code}({index_name}) 数据，共 {len(self.data)} 条记录")
                        self.data_status_label.setStyleSheet('color: green;')
                        
                        self.current_index = index_code
                        self.current_index_name = index_name
                        
                        logger.info(f"成功从已处理文件加载数据")
                        return True
                    except UnicodeDecodeError:
                        continue
                    except Exception as e:
                        logger.error(f"读取已处理数据出错: {e}")
                        continue
            
            # 从原始数据加载
            file_patterns = [f"{index_code}-{index_name}.csv", f"{index_code}.csv"]
            
            for pattern in file_patterns:
                file_path = os.path.join(self.data_dir, pattern)
                if os.path.exists(file_path):
                    encodings = ['utf-8-sig', 'gbk', 'gb2312', 'utf-8']
                    for encoding in encodings:
                        try:
                            raw_data = pd.read_csv(file_path, encoding=encoding)
                            
                            # 处理列名
                            columns = raw_data.columns.tolist()
                            if 'date' not in columns and '日期' in columns:
                                raw_data = raw_data.rename(columns={'日期': 'date'})
                            if 'close' not in columns and '收盘' in columns:
                                raw_data = raw_data.rename(columns={'收盘': 'close'})
                            # 添加其他列名处理...
                            
                            raw_data['date'] = pd.to_datetime(raw_data['date'])
                            
                            # 计算指标
                            self.data = self.calculator.calculate_indicators(raw_data.copy())
                            
                            self.data_status_label.setText(f"已加载并计算 {index_code}({index_name}) 数据，共 {len(self.data)} 条记录")
                            self.data_status_label.setStyleSheet('color: green;')
                            
                            self.current_index = index_code
                            self.current_index_name = index_name
                            
                            logger.info(f"成功从原始文件加载并计算数据")
                            return True
                        except UnicodeDecodeError:
                            continue
                        except Exception as e:
                            logger.error(f"读取原始数据出错: {e}")
                            continue
            
            # 加载失败
            error_msg = f"无法加载指数 {index_code}({index_name}) 的数据"
            self.data_status_label.setText(error_msg)
            self.data_status_label.setStyleSheet('color: red;')
            QMessageBox.critical(self, "加载数据错误", error_msg)
            return False
            
        except Exception as e:
            error_msg = f"加载数据时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            self.data_status_label.setText(error_msg)
            self.data_status_label.setStyleSheet('color: red;')
            QMessageBox.critical(self, "加载数据错误", error_msg)
            return False
    
    def _run_comparison(self):
        """运行策略对比"""
        try:
            logger.info("开始运行策略对比")
            
            # 检查是否有策略
            if not self.strategies:
                QMessageBox.warning(self, "策略对比", "请至少添加一个策略")
                return
            
            # 加载数据
            if not self._load_data():
                return
            
            # 获取回测参数
            try:
                start_date = pd.to_datetime(self.start_date_edit.text())
                end_date = pd.to_datetime(self.end_date_edit.text())
                initial_capital = float(self.initial_capital_edit.text())
                position_size = float(self.position_size_edit.text()) / 100
                commission_rate = float(self.commission_edit.text()) / 100
            except ValueError as e:
                QMessageBox.warning(self, "参数错误", f"请检查回测参数: {str(e)}")
                return
            
            # 筛选数据
            filtered_data = self.data[(self.data['date'] >= start_date) & (self.data['date'] <= end_date)].copy()
            if len(filtered_data) == 0:
                QMessageBox.warning(self, "数据错误", "在选定日期范围内没有数据")
                return
            
            # 执行每个策略的回测
            progress = QProgressDialog("正在执行策略对比...", "取消", 0, len(self.strategies), self)
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.show()
            
            self.comparison_results = {}
            
            for i, strategy in enumerate(self.strategies):
                progress.setValue(i)
                progress.setLabelText(f"正在回测策略: {strategy['name_edit'].text()}")
                QApplication.processEvents()
                
                if progress.wasCanceled():
                    break
                
                # 获取策略条件
                strategy_name = strategy['name_edit'].text()
                buy_conditions = self._get_conditions_from_list(strategy['buy_list'])
                sell_conditions = self._get_conditions_from_list(strategy['sell_list'])
                
                if not buy_conditions or not sell_conditions:
                    logger.warning(f"策略 {strategy_name} 的条件不完整，跳过")
                    continue
                
                # 执行回测
                result = self._perform_backtest(
                    filtered_data, buy_conditions, sell_conditions,
                    initial_capital, position_size, commission_rate
                )
                
                if result:
                    self.comparison_results[strategy_name] = result
                    logger.info(f"策略 {strategy_name} 回测完成")
                else:
                    logger.warning(f"策略 {strategy_name} 回测失败")
            
            progress.setValue(len(self.strategies))
            progress.close()
            
            # 更新结果显示
            self._update_comparison_results()
            self._draw_comparison_chart()
            
            logger.info("策略对比完成")
            self.statusBar().showMessage("策略对比完成", 3000)
            
        except Exception as e:
            error_msg = f"策略对比时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            QMessageBox.critical(self, "对比错误", error_msg)
    
    def _get_conditions_from_list(self, condition_list):
        """从QListWidget获取条件列表"""
        conditions = []
        for i in range(condition_list.count()):
            condition_text = condition_list.item(i).text()
            parsed = self._parse_condition(condition_text)
            if parsed:
                conditions.append(parsed)
        return conditions
    
    def _parse_condition(self, condition_text):
        """解析条件文本"""
        parts = condition_text.split()
        if len(parts) < 2:
            return None
        
        indicator1 = parts[0]
        condition_type = parts[1]
        
        if condition_type in ["增加", "减少"]:
            return {
                'indicator1': indicator1,
                'condition_type': condition_type,
                'indicator2_or_value': "0",
                'is_value': True
            }
        
        if len(parts) < 3:
            return None
        
        indicator2_or_value = ' '.join(parts[2:])
        try:
            float(indicator2_or_value)
            is_value = True
        except ValueError:
            is_value = False
        
        return {
            'indicator1': indicator1,
            'condition_type': condition_type,
            'indicator2_or_value': indicator2_or_value,
            'is_value': is_value
        }
    
    def _update_comparison_results(self):
        """更新对比结果表格"""
        try:
            if not self.comparison_results:
                return
            
            # 设置表格行数
            self.comparison_table.setRowCount(len(self.comparison_results))
            
            # 填充数据
            row = 0
            for strategy_name, result in self.comparison_results.items():
                # 策略名称
                self.comparison_table.setItem(row, 0, QTableWidgetItem(strategy_name))
                
                # 总收益率
                total_return = result['total_return'] * 100
                item = QTableWidgetItem(f"{total_return:.2f}")
                item.setForeground(QColor('red' if total_return > 0 else 'green'))
                self.comparison_table.setItem(row, 1, item)
                
                # 年化收益率
                annual_return = result.get('annual_return', 0) * 100
                item = QTableWidgetItem(f"{annual_return:.2f}")
                item.setForeground(QColor('red' if annual_return > 0 else 'green'))
                self.comparison_table.setItem(row, 2, item)
                
                # 最大回撤
                max_drawdown = result.get('max_drawdown', 0) * 100
                item = QTableWidgetItem(f"{max_drawdown:.2f}")
                self.comparison_table.setItem(row, 3, item)
                
                # 索提诺比率
                sortino_ratio = result.get('sortino_ratio', 0)
                item = QTableWidgetItem(f"{sortino_ratio:.2f}")
                item.setForeground(QColor('red' if sortino_ratio > 1 else 'green'))
                self.comparison_table.setItem(row, 4, item)
                
                # 交易次数
                total_trades = result.get('total_trades', 0)
                self.comparison_table.setItem(row, 5, QTableWidgetItem(str(total_trades)))
                
                # 胜率
                win_rate = result.get('win_rate', 0) * 100
                item = QTableWidgetItem(f"{win_rate:.2f}")
                item.setForeground(QColor('red' if win_rate > 50 else 'green'))
                self.comparison_table.setItem(row, 6, item)
                
                # 盈亏比
                trade_stats = result.get('trade_stats', {})
                profit_loss_ratio = trade_stats.get('profit_loss_ratio', 0)
                item = QTableWidgetItem(f"{profit_loss_ratio:.2f}")
                item.setForeground(QColor('red' if profit_loss_ratio > 1 else 'green'))
                self.comparison_table.setItem(row, 7, item)
                
                row += 1
            
            # 调整列宽
            self.comparison_table.resizeColumnsToContents()
            
        except Exception as e:
            logger.error(f"更新对比结果表格出错: {str(e)}")
    
    def _draw_comparison_chart(self):
        """绘制对比图表"""
        try:
            if not self.comparison_results:
                return
            
            self.fig.clear()
            
            # 创建子图
            gs = self.fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
            
            # 1. 权益曲线对比
            ax1 = self.fig.add_subplot(gs[0, :])
            colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
            
            for i, (strategy_name, result) in enumerate(self.comparison_results.items()):
                equity_curve = result['equity_curve']
                dates = [d['date'] for d in equity_curve]
                cum_returns = [d['cum_return'] * 100 for d in equity_curve]
                
                color = colors[i % len(colors)]
                ax1.plot(dates, cum_returns, color=color, label=strategy_name, linewidth=2)
            
            ax1.set_title('策略权益曲线对比')
            ax1.set_ylabel('累计收益率 (%)')
            ax1.grid(True)
            ax1.legend()
            ax1.axhline(y=0, color='black', linestyle='--', alpha=0.3)
            
            # 2. 收益率对比柱状图
            ax2 = self.fig.add_subplot(gs[1, 0])
            strategy_names = list(self.comparison_results.keys())
            total_returns = [result['total_return'] * 100 for result in self.comparison_results.values()]
            
            bars = ax2.bar(range(len(strategy_names)), total_returns)
            for i, bar in enumerate(bars):
                if total_returns[i] > 0:
                    bar.set_color('red')
                else:
                    bar.set_color('green')
            
            ax2.set_title('总收益率对比')
            ax2.set_ylabel('收益率 (%)')
            ax2.set_xticks(range(len(strategy_names)))
            ax2.set_xticklabels(strategy_names, rotation=45)
            ax2.grid(True)
            ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            
            # 3. 风险指标对比
            ax3 = self.fig.add_subplot(gs[1, 1])
            max_drawdowns = [result.get('max_drawdown', 0) * 100 for result in self.comparison_results.values()]
            
            bars = ax3.bar(range(len(strategy_names)), max_drawdowns, color='orange', alpha=0.7)
            ax3.set_title('最大回撤对比')
            ax3.set_ylabel('回撤 (%)')
            ax3.set_xticks(range(len(strategy_names)))
            ax3.set_xticklabels(strategy_names, rotation=45)
            ax3.grid(True)
            
            # 格式化日期
            self.fig.autofmt_xdate()
            self.fig.tight_layout()
            self.canvas.draw()
            
        except Exception as e:
            logger.error(f"绘制对比图表出错: {str(e)}")
    
    def _check_condition(self, row, prev_row, condition):
        """检查单个条件"""
        ind1 = condition['indicator1']
        cond_type = condition['condition_type']
        ind2_or_val = condition['indicator2_or_value']
        is_value = condition['is_value']
        
        # 获取第一个指标的值
        if ind1 not in row:
            return False
        val1 = row[ind1]
        
        # 对于"增加"和"减少"条件
        if cond_type in ["增加", "减少"]:
            if prev_row is None or ind1 not in prev_row:
                return False
            prev_val1 = prev_row[ind1]
            if pd.isna(val1) or pd.isna(prev_val1):
                return False
            if cond_type == "增加":
                return val1 > prev_val1
            else:  # "减少"
                return val1 < prev_val1
        
        # 获取第二个指标/值
        if is_value:
            val2 = float(ind2_or_val)
        elif ind2_or_val in row:
            val2 = row[ind2_or_val]
        else:
            return False
        
        # 检查NaN值
        if pd.isna(val1) or pd.isna(val2):
            return False
        
        # 执行比较
        if cond_type == "大于":
            return val1 > val2
        elif cond_type == "小于":
            return val1 < val2
        elif cond_type == "等于":
            return abs(val1 - val2) < 0.000001
        elif cond_type == "穿越向上":
            if prev_row is None:
                return False
            prev_val1 = prev_row.get(ind1, np.nan)
            prev_val2 = val2 if is_value else prev_row.get(ind2_or_val, np.nan)
            return prev_val1 < prev_val2 and val1 > val2
        elif cond_type == "穿越向下":
            if prev_row is None:
                return False
            prev_val1 = prev_row.get(ind1, np.nan)
            prev_val2 = val2 if is_value else prev_row.get(ind2_or_val, np.nan)
            return prev_val1 > prev_val2 and val1 < val2
        
        return False
    
    def _check_conditions(self, row, prev_row, conditions):
        """检查所有条件"""
        if not conditions:
            return False
        # 所有条件必须满足
        for condition in conditions:
            if not self._check_condition(row, prev_row, condition):
                return False
        return True
    
    def _perform_backtest(self, data, buy_conditions, sell_conditions, initial_capital, position_size, commission_rate):
        """执行回测"""
        try:
            # 初始化变量
            position = 0  # 持仓数量
            cash = initial_capital  # 现金
            equity_curve = []  # 权益曲线
            trades = []  # 交易记录
            
            # 确保数据按日期排序
            data = data.sort_values('date').reset_index(drop=True)
            
            if len(data) < 2:
                return None
            
            # 执行回测
            for i in range(1, len(data)):
                row = data.iloc[i]
                prev_row = data.iloc[i-1]
                
                date = row['date']
                close_price = row['close']
                
                # 计算当前持仓市值
                position_value = position * close_price
                portfolio_value = cash + position_value
                
                # 计算收益率
                daily_return = 0
                cum_return = 0
                if len(equity_curve) > 0:
                    prev_portfolio = equity_curve[-1]['portfolio_value']
                    if prev_portfolio > 0:
                        daily_return = (portfolio_value - prev_portfolio) / prev_portfolio
                        cum_return = (portfolio_value - initial_capital) / initial_capital
                
                # 保存当日数据
                equity_curve.append({
                    'date': date,
                    'portfolio_value': portfolio_value,
                    'cash': cash,
                    'position': position,
                    'position_value': position_value,
                    'close_price': close_price,
                    'daily_return': daily_return,
                    'cum_return': cum_return
                })
                
                # 检查卖出条件
                if position > 0 and self._check_conditions(row, prev_row, sell_conditions):
                    sell_value = position * close_price
                    commission = sell_value * commission_rate
                    cash += sell_value - commission
                    
                    if trades:
                        trade_profit = sell_value - commission - trades[-1]['cost']
                        trade_return = trade_profit / trades[-1]['cost']
                        
                        trades[-1].update({
                            'sell_date': date,
                            'sell_price': close_price,
                            'sell_value': sell_value,
                            'sell_commission': commission,
                            'profit': trade_profit,
                            'return': trade_return
                        })
                    
                    position = 0
                
                # 检查买入条件
                elif position == 0 and self._check_conditions(row, prev_row, buy_conditions):
                    available_cash = cash * position_size
                    max_shares = int(available_cash * 0.99 / close_price)
                    
                    if max_shares > 0:
                        position = max_shares
                        buy_value = position * close_price
                        commission = buy_value * commission_rate
                        cash -= (buy_value + commission)
                        
                        trades.append({
                            'buy_date': date,
                            'buy_price': close_price,
                            'shares': position,
                            'cost': buy_value + commission,
                            'buy_value': buy_value,
                            'buy_commission': commission
                        })
            
            # 最后平仓
            if position > 0:
                last_row = data.iloc[-1]
                last_date = last_row['date']
                last_price = last_row['close']
                
                sell_value = position * last_price
                commission = sell_value * commission_rate
                cash += sell_value - commission
                
                if trades:
                    trade_profit = sell_value - commission - trades[-1]['cost']
                    trade_return = trade_profit / trades[-1]['cost']
                    
                    trades[-1].update({
                        'sell_date': last_date,
                        'sell_price': last_price,
                        'sell_value': sell_value,
                        'sell_commission': commission,
                        'profit': trade_profit,
                        'return': trade_return
                    })
                
                position = 0
            
            # 计算统计数据
            total_trades = len(trades)
            winning_trades = sum(1 for trade in trades if trade.get('profit', 0) > 0)
            
            final_portfolio = cash
            total_return = (final_portfolio - initial_capital) / initial_capital
            
            # 计算年化收益率
            if equity_curve:
                start_date = equity_curve[0]['date']
                end_date = equity_curve[-1]['date']
                days = (end_date - start_date).days
                if days > 0:
                    annual_return = (1 + total_return) ** (365.0 / days) - 1
                else:
                    annual_return = 0
            else:
                annual_return = 0
            
            # 计算最大回撤
            if equity_curve:
                portfolio_values = [d['portfolio_value'] for d in equity_curve]
                max_so_far = [portfolio_values[0]]
                for value in portfolio_values[1:]:
                    max_so_far.append(max(max_so_far[-1], value))
                
                drawdowns = [(max_so_far[i] - portfolio_values[i]) / max_so_far[i] 
                            for i in range(len(portfolio_values))]
                max_drawdown = max(drawdowns) if drawdowns else 0
            else:
                max_drawdown = 0
            
            # 计算索提诺比率
            if equity_curve and len(equity_curve) > 1:
                daily_returns = [d['daily_return'] for d in equity_curve]
                negative_returns = [r for r in daily_returns if r < 0]
                
                if negative_returns:
                    downside_risk = np.std(negative_returns) * np.sqrt(252)
                    sortino_ratio = annual_return / downside_risk if downside_risk > 0 else 0
                else:
                    sortino_ratio = annual_return * 10 if annual_return > 0 else 0
            else:
                sortino_ratio = 0
            
            # 计算交易统计
            trade_stats = {'avg_profit': 0.0, 'avg_loss': 0.0, 'profit_loss_ratio': 0.0}
            if trades:
                returns = [trade.get('return', 0) * 100 for trade in trades]
                if returns:
                    profitable_returns = [ret for ret in returns if ret > 0]
                    losing_returns = [abs(ret) for ret in returns if ret < 0]
                    
                    avg_profit = np.mean(profitable_returns) if profitable_returns else 0
                    avg_loss = np.mean(losing_returns) if losing_returns else 1
                    profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else 0
                    
                    trade_stats = {
                        'avg_profit': avg_profit,
                        'avg_loss': avg_loss,
                        'profit_loss_ratio': profit_loss_ratio
                    }
            
            return {
                'equity_curve': equity_curve,
                'trades': trades,
                'initial_capital': initial_capital,
                'final_portfolio': final_portfolio,
                'total_return': total_return,
                'annual_return': annual_return,
                'max_drawdown': max_drawdown,
                'sortino_ratio': sortino_ratio,
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'win_rate': winning_trades / total_trades if total_trades > 0 else 0,
                'trade_stats': trade_stats
            }
            
        except Exception as e:
            logger.error(f"执行回测时出错: {str(e)}")
            return None


if __name__ == "__main__":
    app = QApplication(sys.argv)
    ui = StrategyComparisonUI()
    ui.show()
    sys.exit(app.exec()) 
