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
logger = logging.getLogger("backtest")
# 避免重复添加处理器，导致日志重复
if not logger.handlers:
    # 控制台处理程序
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    # 文件处理程序
    file_handler = logging.FileHandler('backtest_debug.log', mode='w')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)  # 文件记录DEBUG及以上级别
    logger.addHandler(file_handler)

    logger.setLevel(logging.WARNING)  # 控制台显示WARNING及以上级别
logger.propagate = False

# 导入PyQt6相关库
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, 
    QLineEdit, QComboBox, QPushButton, QTextEdit, QGroupBox, QWidget, QTableWidget, 
    QTableWidgetItem, QFileDialog, QMessageBox, QCalendarWidget, QDialog, 
    QSizePolicy, QCheckBox, QListWidget, QListWidgetItem, QProgressDialog,
    QFrame, QSplitter, QAbstractItemView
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
from stdbias_strategy import STDBIASStrategy
from index_path_utils import (
    find_codebook_file,
    is_excluded_index_code,
    normalize_index_code,
    resolve_data_dir,
)

# 配置中文字体支持
ensure_chinese_font()
plt.rcParams['figure.autolayout'] = True  # 自动调整布局
plt.rcParams['figure.figsize'] = [8, 6]  # 设置默认图表大小

class BacktestUI(QMainWindow):
    def __init__(self, data_dir="指数策略/csi_data"):
        # 设置异常钩子
        sys.excepthook = self._handle_exception
        
        super().__init__()
        
        # 初始化成员变量
        self.data_dir = resolve_data_dir(data_dir)
        # Place processed_data in the parent directory of data_dir
        parent_data_dir = os.path.dirname(self.data_dir)
        self.processed_dir = os.path.join(parent_data_dir, "processed_data")
        # Ensure the processed directory exists
        os.makedirs(self.processed_dir, exist_ok=True)
        logger.info(f"Data directory set to: {self.data_dir}")
        logger.info(f"Processed data directory set to: {self.processed_dir}")
        
        # 初始化技术指标计算器
        self.calculator = TechnicalIndicatorCalculator(data_dir=self.data_dir)
        
        # 注册自定义指标
        register_custom_indicators(self.calculator)
        
        # 获取可用指数列表
        self.available_indices = self._get_available_indices()
        
        # 获取可用指标列表
        self.available_indicators = self._get_available_indicators()
        
        # 定义条件类型
        self.condition_types = ["大于", "小于", "等于", "不等于", "穿越向上", "穿越向下", "增加", "减少"]
        
        # 初始化数据相关变量
        self.data = None
        self.current_index = None
        self.current_index_name = None
        self.results = None
        
        # 初始化策略相关变量
        self.strategy_mode = "normal"  # "normal" 或 "stdbias"
        self.stdbias_strategy = None
        
        # 初始化matplotlib
        ensure_chinese_font()
        plt.rcParams['figure.autolayout'] = True  # 自动调整布局
        plt.rcParams['figure.figsize'] = [8, 6]  # 设置默认图表大小
        
        self.fig = None
        self.canvas = None
        
        # 初始化UI
        self.initUI()
        logger.info("界面初始化完成")
        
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
        
    def _get_available_indices(self):
        """获取可用指数列表，从ETF代码.xlsx中读取"""
        indices = []
        
        try:
            # 从ETF代码.xlsx读取指数列表
            etf_file = find_codebook_file("ETF代码.xlsx", self.data_dir)

            if etf_file and os.path.exists(etf_file):
                try:
                    # 读取Excel文件
                    etf_df = pd.read_excel(etf_file)
                    logger.info(f"从ETF代码.xlsx加载了 {len(etf_df)} 个指数")
                    
                    # 获取指数代码列和名称列
                    code_column = '指数代码'
                    # 确定名称列 - 通常是第二列
                    name_column = etf_df.columns[1] if len(etf_df.columns) > 1 else '指数名称'
                    
                    # 创建映射字典（规范化代码 + 过滤不支持的指数）
                    mapping = {}
                    excluded_codes = []
                    for raw_code, raw_name in zip(etf_df[code_column], etf_df[name_column]):
                        code = normalize_index_code(raw_code)
                        if not code:
                            continue
                        if is_excluded_index_code(code):
                            excluded_codes.append(code)
                            continue
                        name = "" if pd.isna(raw_name) else str(raw_name).strip()
                        mapping[code] = name

                    self.index_name_mapping = mapping

                    # 构建指数列表
                    for code, name in mapping.items():
                        indices.append((code, name))
                    
                    if excluded_codes:
                        logger.info(
                            "已从ETF代码.xlsx指数池移除 %d 个不支持指数（避免回测提示）：%s",
                            len(set(excluded_codes)),
                            ", ".join(sorted(set(excluded_codes))),
                        )
                    
                    logger.info(f"成功从ETF代码.xlsx加载了 {len(indices)} 个指数映射")
                except Exception as e:
                    logger.error(f"读取ETF代码.xlsx文件时出错: {e}")
                    self.index_name_mapping = {}
            else:
                logger.warning(
                    "ETF代码.xlsx文件不存在，改为扫描CSV: %s",
                    etf_file or "未找到候选路径",
                )
                self.index_name_mapping = {}

                # 如果Excel文件不存在，回退到从CSV文件中读取
                if not os.path.isdir(self.data_dir):
                    logger.error("指数数据目录不存在，无法列举CSV文件: %s", self.data_dir)
                    return indices

                for file in os.listdir(self.data_dir):
                    if file.endswith('.csv') and not file.startswith('all_') and file != 'index_names_mapping.csv':
                        # 处理文件命名格式：代码-名称.csv
                        if '-' in file:
                            parts = file.split('-', 1)  # 只在第一个'-'处分割
                            index_code = normalize_index_code(parts[0])
                            index_name = parts[1].replace('.csv', '')
                        else:
                            # 兼容旧格式
                            parts = file.split('_')
                            index_code = normalize_index_code(parts[0])
                            index_name = index_code

                        if not index_code or is_excluded_index_code(index_code):
                            continue
                        
                        indices.append((index_code, index_name))
                        # 同时更新映射字典
                        self.index_name_mapping[index_code] = index_name
        
        except Exception as e:
            logger.error(f"获取可用指数列表时出错: {e}")
            return []
            
        # 按指数名称排序，便于在UI中查找
        indices.sort(key=lambda x: x[1])
        return indices
    
    def get_index_name(self, index_code):
        """根据指数代码获取指数名称"""
        # 如果映射字典不存在，先尝试初始化
        if not hasattr(self, 'index_name_mapping'):
            self._get_available_indices()
            
        # 从映射中查找名称
        if index_code in self.index_name_mapping:
            return self.index_name_mapping[index_code]
        
        # 如果在映射中找不到，查找匹配的CSV文件
        for code, name in self.available_indices:
            if code == index_code:
                return name
                
        # 都找不到就返回代码本身
        return f"指数{index_code}"
    
    def _get_available_indicators(self):
        # 获取已注册的技术指标
        indicators = list(self.calculator.indicators.keys())
        # 添加常见基础指标
        base_indicators = ["close", "open", "high", "low", "volume", "amount"]
        # 添加特殊指标
        special_indicators = ["持有天数"]
        return base_indicators + indicators + special_indicators
    
    def initUI(self):
        """初始化UI"""
        try:
            # 设置窗口大小，增加宽度以适应新的资产明细表格
            self.resize(1400, 800)
            self.setWindowTitle('回测系统')
            
            # 创建垂直布局
            main_layout = QHBoxLayout()
            
            # 创建左侧面板（占50%）
            left_panel = QWidget()
            left_layout = QVBoxLayout()
            
            # 加载数据区域
            left_layout.addWidget(self._create_data_loading_ui())
            
            # 交易条件区域
            left_layout.addWidget(self._create_trading_conditions())
            
            # 回测参数区域
            left_layout.addWidget(self._create_backtest_parameters())
            
            left_panel.setLayout(left_layout)
            
            # 创建右侧面板（占50%）
            right_panel = QWidget()
            right_layout = QVBoxLayout()
            
            # 回测结果区域
            right_layout.addWidget(self._create_results_display())
            
            # 图表展示区域
            right_layout.addWidget(self._create_chart_display())
            
            right_panel.setLayout(right_layout)
            
            # 创建资产明细面板
            asset_panel = self._create_asset_details_display()
            
            # 添加左右两个面板和资产明细面板到主布局
            main_layout.addWidget(left_panel, 2)  # 左侧面板，权重2
            main_layout.addWidget(right_panel, 6)  # 右侧面板，权重6
            main_layout.addWidget(asset_panel, 3)  # 资产明细面板，权重3
            
            # 设置主布局
            central_widget = QWidget()
            central_widget.setLayout(main_layout)
            self.setCentralWidget(central_widget)
            
            # 设置状态栏
            self.statusBar().showMessage('回测系统已启动')
            
            logger.info("初始化UI完成")
            
        except Exception as e:
            import traceback
            logger.error(f"UI初始化失败: {str(e)}\n{traceback.format_exc()}")
            QMessageBox.critical(self, "初始化错误", f"UI初始化失败: {str(e)}")
    
    def _create_data_loading_ui(self):
        # 创建数据加载UI组件
        group = QGroupBox('指数选择')
        layout = QVBoxLayout()
        
        # 选择指数区域
        index_layout = QHBoxLayout()
        index_label = QLabel('选择指数:')
        self.index_combo = QComboBox()
        self.index_combo.setObjectName('index_combo')
        
        # 添加可用指数到下拉框
        for index_code, index_name in self.available_indices:
            # 只显示"代码 - 名称"的格式，避免重复
            self.index_combo.addItem(f"{index_code} - {index_name}", index_code)
        
        index_layout.addWidget(index_label)
        index_layout.addWidget(self.index_combo)
        
        # 数据显示状态
        self.data_status_label = QLabel('未加载数据')
        self.data_status_label.setStyleSheet('color: gray;')
        
        # 添加到主布局
        layout.addLayout(index_layout)
        layout.addWidget(self.data_status_label)
        
        group.setLayout(layout)
        return group
    
    def _load_data(self):
        """加载选中的指数数据"""
        try:
            # 获取选中的指数代码
            index_code = self.index_combo.currentData()
            if not index_code:
                if self.show_ui_messages:
                    QMessageBox.warning(self, "加载数据", "请选择一个有效的指数")
                return
            
            # 获取指数名称
            index_name = self.get_index_name(index_code)
                
            logger.info(f"开始加载指数 {index_code}({index_name}) 的数据")
            self.data_status_label.setText(f"正在加载 {index_code}({index_name}) 数据...")
            self.data_status_label.setStyleSheet('color: blue;')
            QApplication.processEvents()  # 更新UI
            
            # 第1步：优先尝试从processed_data目录加载已计算好的指标数据
            processed_file_path = os.path.join(self.processed_dir, f"{index_code}-{index_name}_indicators.csv")
            if os.path.exists(processed_file_path):
                # 尝试多种编码方式读取文件
                encodings = ['utf-8-sig', 'gbk', 'gb2312', 'utf-8']
                for encoding in encodings:
                    try:
                        self.data = pd.read_csv(processed_file_path, encoding=encoding)
                        
                        # 转换日期列为datetime类型
                        self.data['date'] = pd.to_datetime(self.data['date'])
                        
                        # 更新UI状态
                        self.data_status_label.setText(f"已加载 {index_code}({index_name}) 数据，共 {len(self.data)} 条记录")
                        self.data_status_label.setStyleSheet('color: green;')
                        
                        # 设置当前指数信息
                        self.current_index = index_code
                        self.current_index_name = index_name
                        
                        logger.info(f"成功从已处理文件加载指数 {index_code}({index_name}) 数据，共 {len(self.data)} 条记录")
                        return True
                    except UnicodeDecodeError:
                        continue  # 尝试下一种编码
                    except Exception as e:
                        logger.error(f"尝试使用 {encoding} 编码读取已处理数据时出错: {e}")
                        continue
            
            # 第2步：如果没有找到已处理数据，从原始数据文件加载
            # 构建可能的文件名
            file_patterns = [
                f"{index_code}-{index_name}.csv",  # 新格式：代码-名称.csv
                f"{index_code}.csv",               # 旧格式：仅代码.csv
            ]
            
            data_loaded = False
            for file_pattern in file_patterns:
                file_path = os.path.join(self.data_dir, file_pattern)
                if os.path.exists(file_path):
                    # 尝试多种编码方式读取文件
                    encodings = ['utf-8-sig', 'gbk', 'gb2312', 'utf-8']
                    for encoding in encodings:
                        try:
                            raw_data = pd.read_csv(file_path, encoding=encoding)
                            
                            # 检查并处理列名
                            columns = raw_data.columns.tolist()
                            if 'date' not in columns and '日期' in columns:
                                raw_data = raw_data.rename(columns={'日期': 'date'})
                            if 'close' not in columns and '收盘' in columns:
                                raw_data = raw_data.rename(columns={'收盘': 'close'})
                            if 'open' not in columns and '开盘' in columns:
                                raw_data = raw_data.rename(columns={'开盘': 'open'})
                            if 'high' not in columns and '最高' in columns:
                                raw_data = raw_data.rename(columns={'最高': 'high'})
                            if 'low' not in columns and '最低' in columns:
                                raw_data = raw_data.rename(columns={'最低': 'low'})
                            if 'volume' not in columns and '成交量' in columns:
                                raw_data = raw_data.rename(columns={'成交量': 'volume'})
                            if 'amount' not in columns and '成交额' in columns:
                                raw_data = raw_data.rename(columns={'成交额': 'amount'})
                            
                            # 转换日期列为datetime类型
                            raw_data['date'] = pd.to_datetime(raw_data['date'])
                            
                            # 计算所有指标 (FIX: Use correct method name)
                            self.data = self.calculator.calculate_indicators(raw_data.copy())
                            
                            # 更新UI状态
                            self.data_status_label.setText(f"已加载并计算 {index_code}({index_name}) 数据，共 {len(self.data)} 条记录")
                            self.data_status_label.setStyleSheet('color: green;')
                            
                            # 设置当前指数信息
                            self.current_index = index_code
                            self.current_index_name = index_name
                            
                            data_loaded = True
                            logger.info(f"成功从原始文件加载并计算指数 {index_code}({index_name}) 数据，共 {len(self.data)} 条记录")
                            break  # 成功读取后跳出编码循环
                        except UnicodeDecodeError:
                            continue  # 尝试下一种编码
                        except Exception as e:
                            logger.error(f"尝试使用 {encoding} 编码读取原始数据时出错: {e}")
                            continue
                
                if data_loaded:
                    break  # 成功加载数据后跳出文件模式循环
            
            if not data_loaded:
                error_msg = f"无法加载指数 {index_code}({index_name}) 的数据，请确保数据文件存在"
                logger.error(error_msg)
                self.data_status_label.setText(f"加载失败: {error_msg}")
                self.data_status_label.setStyleSheet('color: red;')
                if self.show_ui_messages:
                    QMessageBox.critical(self, "加载数据错误", error_msg)
                return False
            
            # 提示用户是否保存计算结果
            if self.show_ui_messages:
                reply = QMessageBox.question(self, '保存计算结果', 
                                           f"是否将计算好的指标数据保存到 {self.processed_dir} 目录？\n这样下次可以更快地加载。",
                                           QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, 
                                           QMessageBox.StandardButton.Yes)
                
                if reply == QMessageBox.StandardButton.Yes:
                    try:
                        # 确保输出目录存在
                        if not os.path.exists(self.processed_dir):
                            os.makedirs(self.processed_dir)
                            
                        # 保存计算结果
                        output_file = f"{index_code}-{index_name}_indicators.csv"
                        output_path = os.path.join(self.processed_dir, output_file)
                        self.data.to_csv(output_path, index=False, encoding='utf-8-sig')
                        logger.info(f"已保存计算结果到: {output_path}")
                        if self.show_ui_messages:
                            QMessageBox.information(self, "保存成功", f"已将计算结果保存到:\n{output_path}")
                    except Exception as save_e:
                        logger.error(f"保存计算结果时出错: {str(save_e)}")
                        if self.show_ui_messages:
                            QMessageBox.warning(self, "保存失败", f"保存计算结果时出错: {str(save_e)}")
            else:
                # 在非UI模式下，默认保存处理结果
                try:
                    # 确保输出目录存在
                    if not os.path.exists(self.processed_dir):
                        os.makedirs(self.processed_dir)
                        
                    # 保存计算结果
                    output_file = f"{index_code}-{index_name}_indicators.csv"
                    output_path = os.path.join(self.processed_dir, output_file)
                    self.data.to_csv(output_path, index=False, encoding='utf-8-sig')
                    logger.info(f"已保存计算结果到: {output_path}")
                except Exception as save_e:
                    logger.error(f"保存计算结果时出错: {str(save_e)}")
            
            return True
            
        except Exception as e:
            error_msg = f"加载数据时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            if self.show_ui_messages:
                QMessageBox.critical(self, "加载数据错误", error_msg)
            self.data_status_label.setText(f"加载出错: {str(e)}")
            self.data_status_label.setStyleSheet('color: red;')
            return False
    
    def _create_trading_conditions(self):
        group = QGroupBox('交易条件')
        group_layout = QVBoxLayout()
        
        # 策略模式选择
        strategy_layout = QHBoxLayout()
        strategy_label = QLabel('策略模式:')
        self.strategy_combo = QComboBox()
        self.strategy_combo.setObjectName('strategy_combo')
        self.strategy_combo.addItem("普通策略", "normal")
        self.strategy_combo.addItem("优化POSITION策略", "position_opt")
        self.strategy_combo.addItem("STDBIAS策略", "stdbias")
        self.strategy_combo.currentTextChanged.connect(self._on_strategy_changed)
        
        strategy_layout.addWidget(strategy_label)
        strategy_layout.addWidget(self.strategy_combo)
        strategy_layout.addStretch()
        
        group_layout.addLayout(strategy_layout)
        
        # 买入条件
        buy_label = QLabel('买入条件:')
        # 将QTextEdit替换为QListWidget
        self.buy_conditions_list = QListWidget()
        self.buy_conditions_list.setObjectName('buy_conditions_list')
        self.buy_conditions_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        
        # 设置默认买入条件
        self.buy_conditions_list.addItem("POSITION 大于 20")
        
        # 创建买入条件按钮布局
        buy_buttons_layout = QHBoxLayout()
        add_buy_button = QPushButton('添加买入条件')
        add_buy_button.clicked.connect(lambda: self._add_condition('buy'))
        clear_buy_button = QPushButton('清空买入条件')
        clear_buy_button.clicked.connect(self._clear_buy_conditions)
        delete_buy_button = QPushButton('删除选中条件')
        delete_buy_button.clicked.connect(self._delete_selected_buy_condition)
        
        buy_buttons_layout.addWidget(add_buy_button)
        buy_buttons_layout.addWidget(delete_buy_button)
        buy_buttons_layout.addWidget(clear_buy_button)
        
        # 卖出条件
        sell_label = QLabel('卖出条件:')
        # 将QTextEdit替换为QListWidget
        self.sell_conditions_list = QListWidget()
        self.sell_conditions_list.setObjectName('sell_conditions_list')
        self.sell_conditions_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        
        # 设置默认卖出条件
        self.sell_conditions_list.addItem("POSITION 小于 50")
        
        # 创建卖出条件按钮布局
        sell_buttons_layout = QHBoxLayout()
        add_sell_button = QPushButton('添加卖出条件')
        add_sell_button.clicked.connect(lambda: self._add_condition('sell'))
        clear_sell_button = QPushButton('清空卖出条件')
        clear_sell_button.clicked.connect(self._clear_sell_conditions)
        delete_sell_button = QPushButton('删除选中条件')
        delete_sell_button.clicked.connect(self._delete_selected_sell_condition)
        
        sell_buttons_layout.addWidget(add_sell_button)
        sell_buttons_layout.addWidget(delete_sell_button)
        sell_buttons_layout.addWidget(clear_sell_button)
        
        # 添加到布局
        group_layout.addWidget(buy_label)
        group_layout.addWidget(self.buy_conditions_list)
        group_layout.addLayout(buy_buttons_layout)
        group_layout.addWidget(sell_label)
        group_layout.addWidget(self.sell_conditions_list)
        group_layout.addLayout(sell_buttons_layout)
        
        group.setLayout(group_layout)
        return group
        
    def _delete_selected_buy_condition(self):
        """删除选中的买入条件"""
        selected_items = self.buy_conditions_list.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "提示", "请先选择要删除的买入条件")
            return
            
        for item in selected_items:
            row = self.buy_conditions_list.row(item)
            self.buy_conditions_list.takeItem(row)
            
    def _delete_selected_sell_condition(self):
        """删除选中的卖出条件"""
        selected_items = self.sell_conditions_list.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "提示", "请先选择要删除的卖出条件")
            return
            
        for item in selected_items:
            row = self.sell_conditions_list.row(item)
            self.sell_conditions_list.takeItem(row)
            
    def _clear_buy_conditions(self):
        """清空所有买入条件"""
        self.buy_conditions_list.clear()
    
    def _clear_sell_conditions(self):
        """清空所有卖出条件"""
        self.sell_conditions_list.clear()
    
    def _on_strategy_changed(self):
        """策略模式改变时的处理"""
        try:
            selected_strategy = self.strategy_combo.currentData()
            self.strategy_mode = selected_strategy
            
            if selected_strategy == "stdbias":
                # STDBIAS策略模式
                self.stdbias_strategy = STDBIASStrategy()
                
                # 设置固定的买入和卖出条件
                self.buy_conditions_list.clear()
                self.buy_conditions_list.addItem("STDBIAS 小于 -1.5")
                
                self.sell_conditions_list.clear()
                self.sell_conditions_list.addItem("STDBIAS 大于 0")
                self.sell_conditions_list.addItem("连续4天没有创新低")
                
                # 禁用条件编辑功能
                self.buy_conditions_list.setEnabled(False)
                self.sell_conditions_list.setEnabled(False)
                
                logger.info("切换到STDBIAS策略模式")

            elif selected_strategy == "position_opt":
                # 优化POSITION策略模式（使用 POSITION_OPT 指标）
                self.stdbias_strategy = None

                # 启用条件编辑功能（可在此基础上自行微调）
                self.buy_conditions_list.setEnabled(True)
                self.sell_conditions_list.setEnabled(True)

                self.buy_conditions_list.clear()
                self.buy_conditions_list.addItem("POSITION_OPT 大于 70")

                self.sell_conditions_list.clear()
                self.sell_conditions_list.addItem("POSITION_OPT 小于 45")

                logger.info("切换到优化POSITION策略模式")
                
            else:
                # 普通策略模式
                self.stdbias_strategy = None
                
                # 启用条件编辑功能
                self.buy_conditions_list.setEnabled(True)
                self.sell_conditions_list.setEnabled(True)
                
                # 恢复默认条件
                if not self.buy_conditions_list.count():
                    self.buy_conditions_list.clear()
                    self.buy_conditions_list.addItem("POSITION 大于 20")
                
                if not self.sell_conditions_list.count():
                    self.sell_conditions_list.clear()
                    self.sell_conditions_list.addItem("POSITION 小于 50")
                
                logger.info("切换到普通策略模式")
                
        except Exception as e:
            logger.error(f"策略模式切换失败: {e}")
            QMessageBox.warning(self, "策略切换", f"策略模式切换失败: {e}")
        
    # 兼容性方法：获取买入条件文本
    @property
    def buy_conditions(self):
        """返回类似QTextEdit的文本接口"""
        class TextInterface:
            def __init__(self, list_widget):
                self.list_widget = list_widget
                
            def toPlainText(self):
                return "\n".join([self.list_widget.item(i).text() 
                                for i in range(self.list_widget.count())])
                
            def setText(self, text):
                self.list_widget.clear()
                if text:
                    for line in text.split('\n'):
                        if line.strip():
                            self.list_widget.addItem(line.strip())
                            
            def clear(self):
                self.list_widget.clear()
                
        return TextInterface(self.buy_conditions_list)
        
    # 兼容性方法：获取卖出条件文本
    @property
    def sell_conditions(self):
        """返回类似QTextEdit的文本接口"""
        class TextInterface:
            def __init__(self, list_widget):
                self.list_widget = list_widget
                
            def toPlainText(self):
                return "\n".join([self.list_widget.item(i).text() 
                                for i in range(self.list_widget.count())])
                
            def setText(self, text):
                self.list_widget.clear()
                if text:
                    for line in text.split('\n'):
                        if line.strip():
                            self.list_widget.addItem(line.strip())
                            
            def clear(self):
                self.list_widget.clear()
                
        return TextInterface(self.sell_conditions_list)
    
    def _create_backtest_parameters(self):
        group = QGroupBox('回测参数')
        group_layout = QGridLayout()
        
        # 创建日期选择
        start_date_label = QLabel('回测起始日期:')
        self.start_date_edit = QLineEdit('2019-01-01')  # 设置默认起始日期
        self.start_date_edit.setObjectName('start_date_edit')
        self.start_date_button = QPushButton('选择')
        self.start_date_button.clicked.connect(lambda: self._select_date(self.start_date_edit))
        
        end_date_label = QLabel('回测结束日期:')
        self.end_date_edit = QLineEdit(datetime.now().strftime('%Y-%m-%d'))  # 设置默认结束日期为当前日期
        self.end_date_edit.setObjectName('end_date_edit')
        self.end_date_button = QPushButton('选择')
        self.end_date_button.clicked.connect(lambda: self._select_date(self.end_date_edit))
        
        # 创建其他参数
        initial_capital_label = QLabel('初始资金:')
        self.initial_capital_edit = QLineEdit('10000000')
        self.initial_capital_edit.setObjectName('initial_capital_edit')
        
        position_size_label = QLabel('持仓比例 (%):')
        self.position_size_edit = QLineEdit('100')
        self.position_size_edit.setObjectName('position_size_edit')
        
        commission_label = QLabel('交易手续费 (%):')
        self.commission_edit = QLineEdit('0.02')
        self.commission_edit.setObjectName('commission_edit')
        
        # 添加回测按钮
        self.run_backtest_button = QPushButton('运行回测')
        self.run_backtest_button.setObjectName('run_backtest_button')
        self.run_backtest_button.clicked.connect(self._run_backtest)
        self.run_backtest_button.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 8px;")
        
        # 添加到布局
        group_layout.addWidget(start_date_label, 0, 0)
        group_layout.addWidget(self.start_date_edit, 0, 1)
        group_layout.addWidget(self.start_date_button, 0, 2)
        
        group_layout.addWidget(end_date_label, 1, 0)
        group_layout.addWidget(self.end_date_edit, 1, 1)
        group_layout.addWidget(self.end_date_button, 1, 2)
        
        group_layout.addWidget(initial_capital_label, 2, 0)
        group_layout.addWidget(self.initial_capital_edit, 2, 1)
        
        group_layout.addWidget(position_size_label, 3, 0)
        group_layout.addWidget(self.position_size_edit, 3, 1)
        
        group_layout.addWidget(commission_label, 4, 0)
        group_layout.addWidget(self.commission_edit, 4, 1)
        
        # 添加回测按钮（占据整行）
        group_layout.addWidget(self.run_backtest_button, 5, 0, 1, 3)
        
        group.setLayout(group_layout)
        return group
    
    def _select_date(self, target_edit):
        dialog = QDialog(self)
        dialog.setWindowTitle('选择日期')
        dialog_layout = QVBoxLayout()
        
        calendar = QCalendarWidget()
        ok_button = QPushButton('确定')
        
        dialog_layout.addWidget(calendar)
        dialog_layout.addWidget(ok_button)
        
        dialog.setLayout(dialog_layout)
        
        ok_button.clicked.connect(lambda: self._set_date(calendar, target_edit, dialog))
        
        dialog.exec()
        
    def _set_date(self, calendar, target_edit, dialog):
        selected_date = calendar.selectedDate()
        date_str = selected_date.toString('yyyy-MM-dd')
        target_edit.setText(date_str)
        dialog.accept()
    
    def _create_results_display(self):
        group = QGroupBox('回测结果')
        group_layout = QGridLayout()
        
        # 结果标签 - 初始资金和最终资产
        initial_capital_label_desc = QLabel('初始资金:')
        self.initial_capital_label = QLabel('0.00')
        self.initial_capital_label.setObjectName('initial_capital_label')
        
        final_portfolio_label_desc = QLabel('最终资产:')
        self.final_portfolio_label = QLabel('0.00')  
        self.final_portfolio_label.setObjectName('final_portfolio_label')
        
        # 收益率标签
        total_return_label_desc = QLabel('总收益率:')
        self.total_return_label = QLabel('0.00%')
        self.total_return_label.setObjectName('total_return_label')
        
        annual_return_label_desc = QLabel('年化收益率:')
        self.annual_return_label = QLabel('0.00%')
        self.annual_return_label.setObjectName('annual_return_label')
        
        # 风险指标
        max_drawdown_label_desc = QLabel('最大回撤:')
        self.max_drawdown_label = QLabel('0.00%')
        self.max_drawdown_label.setObjectName('max_drawdown_label')
        
        sharpe_ratio_label_desc = QLabel('索提诺比率:')
        self.sharpe_ratio_label = QLabel('0.00')
        self.sharpe_ratio_label.setObjectName('sharpe_ratio_label')
        
        # 交易统计
        total_trades_label_desc = QLabel('交易次数:')
        self.total_trades_label = QLabel('0')
        self.total_trades_label.setObjectName('total_trades_label')
        
        winning_trades_label_desc = QLabel('盈利交易:')
        self.winning_trades_label = QLabel('0')
        self.winning_trades_label.setObjectName('winning_trades_label')
        
        win_rate_label_desc = QLabel('胜率:')
        self.win_rate_label = QLabel('0.00%')
        self.win_rate_label.setObjectName('win_rate_label')
        
        # 添加更多交易统计标签（从盈亏分布图中提取）
        avg_profit_label_desc = QLabel('平均盈利:')
        self.avg_profit_label = QLabel('0.00%')
        self.avg_profit_label.setObjectName('avg_profit_label')
        
        avg_loss_label_desc = QLabel('平均亏损:')
        self.avg_loss_label = QLabel('0.00%')
        self.avg_loss_label.setObjectName('avg_loss_label')
        
        profit_loss_ratio_label_desc = QLabel('盈亏比:')
        self.profit_loss_ratio_label = QLabel('0.00')
        self.profit_loss_ratio_label.setObjectName('profit_loss_ratio_label')
        
        # 添加到布局
        group_layout.addWidget(initial_capital_label_desc, 0, 0)
        group_layout.addWidget(self.initial_capital_label, 0, 1)
        
        group_layout.addWidget(final_portfolio_label_desc, 1, 0)
        group_layout.addWidget(self.final_portfolio_label, 1, 1)
        
        group_layout.addWidget(total_return_label_desc, 2, 0)
        group_layout.addWidget(self.total_return_label, 2, 1)
        
        group_layout.addWidget(annual_return_label_desc, 3, 0)
        group_layout.addWidget(self.annual_return_label, 3, 1)
        
        group_layout.addWidget(max_drawdown_label_desc, 4, 0)
        group_layout.addWidget(self.max_drawdown_label, 4, 1)
        
        group_layout.addWidget(sharpe_ratio_label_desc, 5, 0)
        group_layout.addWidget(self.sharpe_ratio_label, 5, 1)
        
        # 添加分隔线
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        group_layout.addWidget(separator, 6, 0, 1, 2)
        
        # 交易统计区域标题
        trades_stats_title = QLabel("交易统计")
        trades_stats_title.setStyleSheet("font-weight: bold;")
        group_layout.addWidget(trades_stats_title, 7, 0, 1, 2)
        
        group_layout.addWidget(total_trades_label_desc, 8, 0)
        group_layout.addWidget(self.total_trades_label, 8, 1)
        
        group_layout.addWidget(winning_trades_label_desc, 9, 0)
        group_layout.addWidget(self.winning_trades_label, 9, 1)
        
        group_layout.addWidget(win_rate_label_desc, 10, 0)
        group_layout.addWidget(self.win_rate_label, 10, 1)
        
        group_layout.addWidget(avg_profit_label_desc, 11, 0)
        group_layout.addWidget(self.avg_profit_label, 11, 1)
        
        group_layout.addWidget(avg_loss_label_desc, 12, 0)
        group_layout.addWidget(self.avg_loss_label, 12, 1)
        
        group_layout.addWidget(profit_loss_ratio_label_desc, 13, 0)
        group_layout.addWidget(self.profit_loss_ratio_label, 13, 1)
        
        group.setLayout(group_layout)
        return group
    
    def _create_chart_display(self):
        try:
            # 创建图表显示区域
            logger.info("创建图表显示区域")
            
            # 创建matplotlib图表
            self.fig = plt.figure(figsize=(8, 6), dpi=100)
            
            # 创建FigureCanvas作为QWidget显示图表
            self.canvas = FigureCanvas(self.fig)
            
            # 确保Canvas大小合适
            self.canvas.setMinimumHeight(500)
            self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            
            # 添加初始显示内容
            ax = self.fig.add_subplot(111)
            ax.set_title('回测结果将在此显示')
            ax.set_xlabel('日期')
            ax.set_ylabel('价值')
            ax.grid(True)
            
            # 添加提示文本
            ax.text(0.5, 0.5, '请运行回测获取结果', 
                    horizontalalignment='center',
                    verticalalignment='center',
                    transform=ax.transAxes,
                    fontsize=14)
            
            # 设置布局并绘制
            self.fig.tight_layout()
            
            # 创建图表容器
            chart_group = QGroupBox("回测图表")
            chart_layout = QVBoxLayout()
            
            # 添加指标选择控件
            indicator_layout = QHBoxLayout()
            indicator_label = QLabel("选择指标:")
            self.indicator_combo = QComboBox()
            self.indicator_combo.addItem("无", "none")
            
            # 添加各种技术指标到下拉框
            for indicator in sorted(self.available_indicators):
                self.indicator_combo.addItem(indicator, indicator)
            
            # 连接指标选择信号
            self.indicator_combo.currentIndexChanged.connect(self._on_indicator_changed)
            
            indicator_layout.addWidget(indicator_label)
            indicator_layout.addWidget(self.indicator_combo)
            indicator_layout.addStretch(1)  # 添加伸缩项，使控件靠左对齐
            
            chart_layout.addLayout(indicator_layout)
            chart_layout.addWidget(self.canvas)
            chart_group.setLayout(chart_layout)
            
            # 初始绘制
            self.canvas.draw()
            
            logger.info("图表显示区域创建完成")
            return chart_group
            
        except Exception as e:
            logger.error(f"创建图表区域时出错: {str(e)}", exc_info=True)
            import sys
            import traceback
            exc_type, exc_value, exc_traceback = sys.exc_info()
            lines = traceback.format_exception(exc_type, exc_value, exc_traceback)
            logger.error(''.join(lines))
            # 创建一个空的组以防止应用崩溃
            empty_group = QGroupBox("图表显示区域（创建失败）")
            empty_layout = QVBoxLayout()
            error_label = QLabel(f"创建图表失败: {str(e)}")
            empty_layout.addWidget(error_label)
            empty_group.setLayout(empty_layout)
            return empty_group
    
    def _on_indicator_changed(self, index):
        """处理指标选择变化事件"""
        # 获取当前选中的指标
        indicator = self.indicator_combo.currentData()
        logger.info(f"选择了指标: {indicator}")
        
        # 如果已经有回测结果且选择了有效指标，则重新绘制图表
        if hasattr(self, 'last_backtest_results') and self.last_backtest_results:
            self._draw_backtest_chart(self.last_backtest_results)
    
    def _create_asset_details_display(self):
        """创建资产明细展示区域"""
        try:
            # 创建分组框
            group_box = QGroupBox("资产明细")
            layout = QVBoxLayout()
            
            # 创建表格
            self.asset_table = QTableWidget()
            self.asset_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)  # 不可编辑
            self.asset_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)  # 选择整行
            
            # 设置列
            headers = ['日期', '累计收益率', '当日收益', '资产总值', '现金', '持仓股数', '持仓价值', 'POSITION值', '指数价格']
            self.asset_table.setColumnCount(len(headers))
            self.asset_table.setHorizontalHeaderLabels(headers)
            
            # 设置列宽
            self.asset_table.setColumnWidth(0, 80)  # 日期
            self.asset_table.setColumnWidth(1, 80)  # 累计收益率
            self.asset_table.setColumnWidth(2, 80)  # 当日收益
            self.asset_table.setColumnWidth(3, 80)  # 资产总值
            self.asset_table.setColumnWidth(4, 80)  # 现金
            self.asset_table.setColumnWidth(5, 70)  # 持仓股数
            self.asset_table.setColumnWidth(6, 80)  # 持仓价值
            self.asset_table.setColumnWidth(7, 80)  # POSITION值
            self.asset_table.setColumnWidth(8, 80)  # 指数价格
            
            # 设置表格高度策略
            self.asset_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            
            layout.addWidget(self.asset_table)
            group_box.setLayout(layout)
            
            return group_box
            
        except Exception as e:
            logger.error(f"创建资产明细展示区域时出错: {str(e)}", exc_info=True)
            QMessageBox.warning(self, "界面创建错误", f"创建资产明细展示区域时出错: {str(e)}")
            return QGroupBox("资产明细（创建失败）")
    
    def _add_state_buy_condition(self):
        """添加基于STATE指标的买入条件"""
        current_text = self.buy_conditions.toPlainText()
        state_condition = "STATE 大于 0"
        
        if current_text:
            new_text = current_text + "\n" + state_condition
        else:
            new_text = state_condition
            
        self.buy_conditions.setText(new_text)
        logger.info("添加了STATE指标买入条件")
    
    def _add_state_sell_condition(self):
        """添加基于STATE指标的卖出条件"""
        current_text = self.sell_conditions.toPlainText()
        state_condition = "STATE 小于等于 0"
        
        if current_text:
            new_text = current_text + "\n" + state_condition
        else:
            new_text = state_condition
            
        self.sell_conditions.setText(new_text)
        logger.info("添加了STATE指标卖出条件")
    
    def _add_liquidity_buy_condition(self):
        """添加基于LIQUIDITY_SCORE的买入条件"""
        current_text = self.buy_conditions.toPlainText()
        liquidity_condition = "LIQUIDITY_SCORE 大于 0"
        
        if current_text:
            new_text = current_text + "\n" + liquidity_condition
        else:
            new_text = liquidity_condition
            
        self.buy_conditions.setText(new_text)
        logger.info("添加了LIQUIDITY_SCORE买入条件")
    
    def _add_maadx_buy_condition(self):
        """添加基于MAADXSTATE的买入条件"""
        current_text = self.buy_conditions.toPlainText()
        maadx_condition = "MAADXSTATE 大于 0"
        
        if current_text:
            new_text = current_text + "\n" + maadx_condition
        else:
            new_text = maadx_condition
            
        self.buy_conditions.setText(new_text)
        logger.info("添加了MAADXSTATE买入条件")
    
    def _add_position_buy_condition(self):
        """添加基于POSITION指标的买入条件"""
        current_text = self.buy_conditions.toPlainText()
        position_condition = "POSITION 大于 0"
        
        if current_text:
            new_text = current_text + "\n" + position_condition
        else:
            new_text = position_condition
            
        self.buy_conditions.setText(new_text)
        logger.info("添加了POSITION指标买入条件")
    
    def _add_position_sell_condition(self):
        """添加基于POSITION指标的卖出条件"""
        current_text = self.sell_conditions.toPlainText()
        position_condition = "POSITION 小于等于 0"
        
        if current_text:
            new_text = current_text + "\n" + position_condition
        else:
            new_text = position_condition
            
        self.sell_conditions.setText(new_text)
        logger.info("添加了POSITION指标卖出条件")
    
    def _force_refresh_chart(self):
        """强制刷新图表"""
        try:
            logger.info("强制刷新图表开始")
            if self.canvas is None:
                logger.error("无法刷新图表：canvas为None")
                return
            
            # 保存原始图表大小
            original_size = self.canvas.size()
            
            # 尝试多种方法刷新图表
            self.canvas.draw_idle()
            self.canvas.flush_events()
            QApplication.processEvents()
            
            # 确保图表尺寸正确
            if original_size.width() > 0 and original_size.height() > 0:
                self.canvas.resize(original_size)
            
            logger.info("强制刷新图表完成")
        except Exception as e:
            logger.error(f"刷新图表时出错: {str(e)}", exc_info=True)
            import sys
            import traceback
            exc_type, exc_value, exc_traceback = sys.exc_info()
            lines = traceback.format_exception(exc_type, exc_value, exc_traceback)
            logger.error(''.join(lines))
    
    def _prepare_indicators_for_comparison(self, data, indicators):
        """
        为"增加"和"减少"条件准备指标数据，计算今天和昨天的差值
        
        Args:
            data: 原始数据DataFrame
            indicators: 需要计算差值的指标列表
            
        Returns:
            处理后的DataFrame
        """
        if data.empty or len(data) < 2:
            logger.warning("数据量不足，无法计算指标变化")
            return data
            
        # 创建数据副本
        result_df = data.copy()
        
        # 确保数据按日期排序
        result_df = result_df.sort_values('date').reset_index(drop=True)
        
        # 为每个指标创建前一天的值和差值列（跳过周线指标）
        for indicator in indicators:
            # 跳过周线指标，它们会通过weekly_data_manager的align_daily_weekly_data方法添加
            if indicator.startswith('WEEKLY_'):
                logger.debug(f"跳过周线指标 {indicator}，由weekly_data_manager处理")
                continue
                
            if indicator in result_df.columns:
                # 创建前一天的值列
                prev_col_name = f"{indicator}_prev"
                result_df[prev_col_name] = result_df[indicator].shift(1)
                
                # 创建差值列
                diff_col_name = f"{indicator}_diff"
                result_df[diff_col_name] = result_df[indicator] - result_df[prev_col_name]
                
                # 创建百分比变化列
                pct_col_name = f"{indicator}_pct_change"
                result_df[pct_col_name] = result_df[indicator].pct_change(fill_method=None)
                
                logger.info(f"已为指标 {indicator} 创建变化列")
            else:
                logger.warning(f"指标 {indicator} 不在数据列中，无法创建变化列")
        
        return result_df

    def _run_backtest(self):
        """运行回测"""
        try:
            logger.info("开始运行回测")
            
            # 获取当前选择的指数代码
            current_selected_index = self.index_combo.currentData()
            if not current_selected_index:
                QMessageBox.warning(self, "运行回测", "请选择一个有效的指数")
                return
            
            # 获取当前选择的指数名称
            current_selected_name = self.get_index_name(current_selected_index)
            
            # 检查数据是否已加载，或者已加载的指数是否与当前选择的指数不同
            if (self.data is None or len(self.data) == 0 or 
                self.current_index != current_selected_index):
                
                logger.info(f"需要加载新的指数数据: {current_selected_index}({current_selected_name})")
                
                # 加载数据
                self.statusBar().showMessage(f"正在加载指数 {current_selected_index}({current_selected_name}) 数据...", 2000)
                QApplication.processEvents()  # 更新UI

                # 直接调用加载数据方法
                self._load_data()
                
                # 再次检查数据是否成功加载
                if self.data is None or len(self.data) == 0:
                    # 如果加载数据方法内部已经弹出警告消息，这里不需要重复提示
                    self.statusBar().showMessage("数据加载失败，无法执行回测", 3000)
                    return
            
            # 解析买入和卖出条件
            buy_conditions_text = self.buy_conditions.toPlainText()
            sell_conditions_text = self.sell_conditions.toPlainText()
            
            buy_conditions = self._parse_trading_conditions(buy_conditions_text)
            sell_conditions = self._parse_trading_conditions(sell_conditions_text)
            
            if not buy_conditions or not sell_conditions:
                QMessageBox.warning(self, "运行回测", "请输入有效的买入和卖出条件")
                return
            
            # 获取回测日期范围
            try:
                start_date_str = self.start_date_edit.text().strip()
                end_date_str = self.end_date_edit.text().strip()
                
                # 转换为日期对象进行验证
                start_date = pd.to_datetime(start_date_str)
                end_date = pd.to_datetime(end_date_str)
                
                if start_date >= end_date:
                    QMessageBox.warning(self, "运行回测", "起始日期必须早于结束日期")
                    return
                    
                logger.info(f"回测日期范围: {start_date_str} 至 {end_date_str}")
            except ValueError:
                QMessageBox.warning(self, "运行回测", "请输入有效的日期格式 (YYYY-MM-DD)")
                return
            
            # 获取初始资金
            try:
                initial_capital = float(self.initial_capital_edit.text().strip())
                if initial_capital <= 0:
                    QMessageBox.warning(self, "运行回测", "初始资金必须大于0")
                    return
            except ValueError:
                QMessageBox.warning(self, "运行回测", "请输入有效的初始资金数值")
                return
                
            # 获取持仓比例
            try:
                position_size = float(self.position_size_edit.text().strip()) / 100  # 将百分比转换为小数
                if position_size <= 0 or position_size > 1:
                    QMessageBox.warning(self, "运行回测", "持仓比例必须大于0且不超过100%")
                    return
                logger.info(f"持仓比例设置为: {position_size*100}%")
            except ValueError:
                QMessageBox.warning(self, "运行回测", "请输入有效的持仓比例")
                return
            
            # 获取手续费率
            try:
                commission_rate = float(self.commission_edit.text().strip()) / 100  # 将百分比转换为小数
                if commission_rate < 0:
                    QMessageBox.warning(self, "运行回测", "手续费率不能为负数")
                    return
            except ValueError:
                QMessageBox.warning(self, "运行回测", "请输入有效的手续费率")
                return
            
            # 设置进度对话框
            progress = QProgressDialog("正在进行回测计算...", "取消", 0, 100, self)
            progress.setWindowTitle("回测进度")
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setMinimumDuration(0)
            progress.setValue(10)
            progress.show()
            
            # 按日期筛选数据
            filtered_data = self.data[(self.data['date'] >= start_date) & (self.data['date'] <= end_date)].copy()
            
            if len(filtered_data) == 0:
                progress.close()
                QMessageBox.warning(self, "运行回测", f"在选定的日期范围内没有可用数据")
                return
                
            logger.info(f"筛选后的数据范围: {filtered_data['date'].min()} 至 {filtered_data['date'].max()}, 共 {len(filtered_data)} 行")
            progress.setValue(30)
            
            # 从条件中提取需要计算的指标
            needed_indicators = self._extract_indicators_from_conditions(buy_conditions_text, sell_conditions_text)
            
            # 确保所有需要的指标都已计算
            missing_indicators = []
            for indicator in needed_indicators:
                if indicator not in filtered_data.columns and indicator.lower() not in filtered_data.columns:
                    missing_indicators.append(indicator)
            
            if missing_indicators:
                logger.info(f"检测到缺少的指标: {missing_indicators}，将进行计算")
                progress.setLabelText(f"正在计算缺少的指标: {', '.join(missing_indicators)}...")
                progress.setValue(40)
                QApplication.processEvents()
                
                # 对所有需要的指标进行计算
                try:
                    filtered_data = self.calculator.calculate_indicators(filtered_data, needed_indicators)
                    logger.info(f"成功计算了 {len(missing_indicators)} 个指标")
                except Exception as e:
                    logger.error(f"计算指标时出错: {str(e)}", exc_info=True)
                    progress.close()
                    QMessageBox.critical(self, "回测错误", f"计算指标时出错: {str(e)}")
                    return
            else:
                logger.info("所有需要的指标已存在，无需额外计算")
            
            # 为"增加"和"减少"条件准备指标比较数据
            filtered_data = self._prepare_indicators_for_comparison(filtered_data, needed_indicators)
            
            progress.setValue(50)
            QApplication.processEvents()
            
            # 执行回测
            backtest_results = self._perform_backtest(
                filtered_data, 
                buy_conditions, 
                sell_conditions, 
                initial_capital,
                position_size,  # 添加持仓比例参数 
                commission_rate
            )
            
            progress.setValue(70)
            
            # 检查是否有足够的交易
            if backtest_results and backtest_results['total_trades'] == 0:
                logger.warning("回测结果中没有交易记录")
                QMessageBox.warning(self, "回测结果", "没有产生任何交易，请检查您的买入和卖出条件")
            
            progress.setValue(70)
                
            # 更新回测结果
            self._update_results(backtest_results)
            
            progress.setValue(80)
            
            # 绘制回测图表
            try:
                self._draw_backtest_chart(backtest_results)
                self._force_refresh_chart()
                logger.info("回测图表绘制完成")
            except Exception as e:
                error_msg = f"绘制回测图表时出错: {str(e)}"
                logger.error(error_msg, exc_info=True)
                import traceback
                traceback.print_exc()
                # 显示错误消息，但不中断回测流程
                QMessageBox.warning(self, "图表绘制", error_msg)
                # 清空并绘制一个空图表
                try:
                    self.fig.clear()
                    ax = self.fig.add_subplot(111)
                    ax.text(0.5, 0.5, f"图表绘制出错: {str(e)}", 
                            horizontalalignment='center',
                            verticalalignment='center',
                            transform=ax.transAxes)
                    self.canvas.draw()
                except:
                    pass
            
            progress.setValue(100)
            progress.close()
            
            # 显示完成消息
            self.statusBar().showMessage("回测完成", 3000)
            logger.info("回测执行完成")
            
        except Exception as e:
            error_msg = f"运行回测时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "回测错误", error_msg)
    
    def _parse_trading_conditions(self, conditions_text):
        """
        解析交易条件文本
        
        Args:
            conditions_text: 条件文本
            
        Returns:
            条件列表
        """
        if not conditions_text:
            return []
            
        parsed_conditions = []
        lines = conditions_text.strip().split('\n')
        
        for line in lines:
            parts = line.split()
            if len(parts) < 2:  # 修改为至少需要两个部分
                continue
                
            indicator1 = parts[0]
            condition_type = parts[1]
            
            # 对于"增加"和"减少"条件，不需要第二个指标
            if condition_type in ["增加", "减少"]:
                parsed_conditions.append({
                    'indicator1': indicator1,
                    'condition_type': condition_type,
                    'indicator2_or_value': "0",  # 使用占位符
                    'is_value': True
                })
                continue
            
            # 对于其他条件类型，需要至少3个部分
            if len(parts) < 3:
                logger.warning(f"解析条件失败，格式错误: {line}")
                continue
                
            indicator2_or_value = ' '.join(parts[2:])
            
            try:
                # 检查是否是数值
                value = float(indicator2_or_value)
                is_value = True
            except ValueError:
                is_value = False
                
            parsed_conditions.append({
                'indicator1': indicator1,
                'condition_type': condition_type,
                'indicator2_or_value': indicator2_or_value,
                'is_value': is_value
            })
            
        return parsed_conditions
    
    def _extract_indicators_from_conditions(self, buy_conditions_text, sell_conditions_text):
        """从条件文本中提取所有使用的指标，并添加必要的依赖指标"""
        all_indicators = set()
        
        # 合并买入卖出条件文本
        conditions_text = buy_conditions_text + "\n" + sell_conditions_text
        
        if not conditions_text.strip():
            return list(all_indicators)
            
        # 按行解析
        lines = conditions_text.strip().split('\n')
        for line in lines:
            parts = line.split()
            if len(parts) < 2:  # 至少包含指标和条件类型
                continue
                
            # 第一个指标总是需要的，但排除"持有天数"这个特殊指标
            if parts[0] != "持有天数":
                all_indicators.add(parts[0])
            
            # 检查条件类型，如果是"增加"或"减少"，只需第一个指标
            if len(parts) >= 2 and parts[1] in ["增加", "减少"]:
                continue
                
            # 对于其他条件类型，还需检查第三个部分
            if len(parts) >= 3:
                indicator2_or_value = ' '.join(parts[2:])
                try:
                    # 尝试将其转换为浮点数，如果失败则认为是指标名称
                    float(indicator2_or_value)
                except ValueError:
                    # 不是数值，认为是指标名，但排除"持有天数"
                    if indicator2_or_value != "持有天数":
                        all_indicators.add(indicator2_or_value)
        
        # 添加依赖指标
        dependencies = set()
        for indicator in all_indicators.copy():  # 使用copy避免在迭代时修改集合
            if indicator == 'STATE':
                # STATE需要的依赖
                dependencies.update(['TREND', 'MA10', 'MA20', 'MA30', 'BUY2', 'BUY3', 'SELL1', 'SELL2', 'ADX'])
                logger.info("检测到STATE指标，添加所有依赖指标")
            elif indicator == 'TREND':
                # TREND需要的依赖
                dependencies.update(['MA20', 'MA30', 'ADX'])
                logger.info("检测到TREND指标，添加所有依赖指标")
            elif indicator in ['BUY1', 'BUY2', 'BUY3', 'SELL1', 'SELL2']:
                # 这些信号需要ADX
                dependencies.add('ADX')
                logger.info(f"检测到{indicator}信号，添加ADX依赖")
            elif indicator.startswith('MA') and len(indicator) > 2:
                # 移动平均线不需要添加额外依赖
                pass
            elif indicator == 'MAADX' or indicator == 'MAADXSTATE':
                # MAADX和MAADXSTATE依赖ADX
                dependencies.add('ADX')
                # MAADXSTATE依赖MAADX
                if indicator == 'MAADXSTATE':
                    dependencies.add('MAADX')
                logger.info(f"检测到{indicator}指标，添加相关依赖")
            elif indicator == 'LIQUIDITY_SCORE':
                # 流动性中枢不依赖其他指标，仅使用成交额
                logger.info("检测到流动性中枢指标")
            elif indicator == 'POSITION':
                # POSITION依赖LIQUIDITY_SCORE、TREND、MAADXSTATE和STDBIAS，以及所有分解指标
                dependencies.update(['LIQUIDITY_SCORE', 'TREND', 'MAADX', 'MAADXSTATE', 'STDBIAS', 'ADX'])
                # 添加POSITION分解指标
                dependencies.update(['POSITION_A1', 'POSITION_A2', 'POSITION_A3', 'POSITION_A4', 
                                   'POSITION_A51', 'POSITION_A52', 'POSITION_A53', 'POSITION_A_TOTAL',
                                   'POSITION_AA', 'POSITION_AA1', 'POSITION_AA2', 'POSITION_AA3', 'POSITION_AA4'])
                logger.info("检测到POSITION指标，添加所有依赖指标和分解指标")
        
        # 合并依赖指标
        all_indicators.update(dependencies)
        
        # 按依赖关系对指标进行排序，确保先计算基础指标，再计算复杂指标
        sorted_indicators = []
        
        # 1. 首先添加基础价格指标
        base_indicators = ["close", "open", "high", "low", "volume", "amount"]
        for ind in base_indicators:
            if ind in all_indicators:
                sorted_indicators.append(ind)
                all_indicators.remove(ind)
        
        # 2. 添加移动平均线指标
        ma_indicators = [ind for ind in all_indicators.copy() if ind.startswith('MA') and len(ind) > 2]
        for ind in ma_indicators:
            sorted_indicators.append(ind)
            all_indicators.remove(ind)
        
        # 3. 优先添加ADX (提前到这里计算)
        if 'ADX' in all_indicators:
            sorted_indicators.append('ADX')
            all_indicators.remove('ADX')
            logger.info("ADX指标将被优先计算")
        
        # 4. 添加MAADX (必须在ADX之后)
        if 'MAADX' in all_indicators:
            sorted_indicators.append('MAADX')
            all_indicators.remove('MAADX')
            logger.info("MAADX指标将在ADX之后计算")
        
        # 5. 添加MAADXSTATE (必须在MAADX之后)
        if 'MAADXSTATE' in all_indicators:
            sorted_indicators.append('MAADXSTATE')
            all_indicators.remove('MAADXSTATE')
            logger.info("MAADXSTATE指标将在MAADX之后计算")
        
        # 6. 添加STDBIAS (基础指标，没有依赖)
        if 'STDBIAS' in all_indicators:
            sorted_indicators.append('STDBIAS')
            all_indicators.remove('STDBIAS')
            logger.info("STDBIAS指标将被计算")
        
        # 7. 添加LIQUIDITY_SCORE (可以与其他指标并行计算，但放在这里方便管理)
        if 'LIQUIDITY_SCORE' in all_indicators:
            sorted_indicators.append('LIQUIDITY_SCORE')
            all_indicators.remove('LIQUIDITY_SCORE')
            logger.info("LIQUIDITY_SCORE指标将被计算")
        
        # 8. 添加买卖信号
        signal_indicators = ['BUY1', 'BUY2', 'BUY3', 'SELL1', 'SELL2']
        for ind in signal_indicators:
            if ind in all_indicators:
                sorted_indicators.append(ind)
                all_indicators.remove(ind)
        
        # 9. 添加TREND
        if 'TREND' in all_indicators:
            sorted_indicators.append('TREND')
            all_indicators.remove('TREND')
        
        # 10. 添加STATE
        if 'STATE' in all_indicators:
            sorted_indicators.append('STATE')
            all_indicators.remove('STATE')
            
        # 11. 添加POSITION (必须在所有依赖指标之后)
        if 'POSITION' in all_indicators:
            sorted_indicators.append('POSITION')
            all_indicators.remove('POSITION')
            logger.info("POSITION指标将在所有依赖指标之后计算")
        
        # 12. 添加其他剩余指标
        sorted_indicators.extend(list(all_indicators))
        
        logger.info(f"排序后的指标计算顺序: {sorted_indicators}")
        # 明确记录ADX是否在计算列表中
        if 'ADX' in sorted_indicators:
            logger.info(f"ADX在计算序列中的位置: {sorted_indicators.index('ADX')}")
        else:
            logger.warning("警告: ADX不在计算序列中，这可能导致STATE计算失败")
            
        return sorted_indicators
    
    def _parse_conditions(self, conditions_text, df):
        """解析条件文本"""
        if not conditions_text:
            return []
            
        parsed_conditions = []
        lines = conditions_text.strip().split('\n')
        
        for line in lines:
            parts = line.split()
            if len(parts) < 2:  # 修改这里，至少需要两个部分
                continue
                
            indicator1 = parts[0]
            condition_type = parts[1]
            
            # 对于"增加"和"减少"条件，不需要第二个指标
            if condition_type in ["增加", "减少"]:
                parsed_conditions.append({
                    'indicator1': indicator1,
                    'condition_type': condition_type,
                    'indicator2_or_value': "0",  # 使用占位符
                    'is_value': True
                })
                continue
            
            # 对于其他条件，需要至少3个部分
            if len(parts) < 3:
                logger.warning(f"解析条件失败，格式错误: {line}")
                continue
                
            indicator2_or_value = ' '.join(parts[2:])
            
            try:
                # 检查是否是数值
                value = float(indicator2_or_value)
                is_value = True
            except ValueError:
                is_value = False
                
            parsed_conditions.append({
                'indicator1': indicator1,
                'condition_type': condition_type,
                'indicator2_or_value': indicator2_or_value,
                'is_value': is_value
            })
            
        return parsed_conditions
    
    def _calculate_trading_days_from_equity(self, buy_date, current_date, equity_curve):
        """
        根据权益曲线计算买入后到当前日期的交易日数量
        
        Args:
            buy_date: 买入日期
            current_date: 当前日期
            equity_curve: 权益曲线数据列表
            
        Returns:
            int: 交易日天数
        """
        try:
            if not equity_curve:
                return 0
            
            trading_days = 0
            for daily_data in equity_curve:
                data_date = daily_data.get('date')
                if data_date is None:
                    continue
                    
                # 确保日期类型一致
                if isinstance(data_date, pd.Timestamp):
                    data_date = data_date
                else:
                    data_date = pd.to_datetime(data_date)
                    
                if isinstance(buy_date, pd.Timestamp):
                    buy_date_normalized = buy_date
                else:
                    buy_date_normalized = pd.to_datetime(buy_date)
                    
                if isinstance(current_date, pd.Timestamp):
                    current_date_normalized = current_date
                else:
                    current_date_normalized = pd.to_datetime(current_date)
                
                # 统计买入后到当前日期（不包括买入当天）的交易日数量
                if buy_date_normalized < data_date <= current_date_normalized:
                    trading_days += 1
            
            return trading_days
            
        except Exception as e:
            logger.warning(f"计算交易日数量时出错: {e}")
            return 0
    
    def _check_condition(self, row, prev_row, condition, holding_days=0):
        """检查单个条件"""
        ind1 = condition['indicator1']
        cond_type = condition['condition_type']
        ind2_or_val = condition['indicator2_or_value']
        is_value = condition['is_value']
        
        # 获取日期信息用于日志
        date_str = "未知日期"
        if isinstance(row.get('date'), pd.Timestamp):
            date_str = row['date'].strftime('%Y-%m-%d')
        elif isinstance(row.get('date'), str):
            date_str = row.get('date')
        
        # 添加详细的日志记录
        logger.info(f"检查条件: 日期={date_str}, 条件={ind1} {cond_type} {ind2_or_val if not is_value else str(ind2_or_val)}")
        
        # 获取第一个指标的值
        if ind1 == "持有天数":
            val1 = holding_days
            prev_val1 = max(0, holding_days - 1)  # 前一天的持有天数
            logger.info(f"指标值: {ind1}={val1}, 前一天={prev_val1}")
        elif ind1 in row:
            val1 = row[ind1]
            prev_val1 = prev_row[ind1] if prev_row is not None and ind1 in prev_row else None
            logger.info(f"指标值: {ind1}={val1}, 前一天={prev_val1}")
        else:
            logger.warning(f"指标1 '{ind1}' 不在数据中, 日期: {date_str}")
            return False
        
        # 对于"增加"和"减少"条件，只需要比较当前值和前一天的值
        if cond_type in ["增加", "减少"]:
            # 首先尝试使用我们专门创建的差值列
            diff_col = f"{ind1}_diff"
            
            if diff_col in row:
                # 使用专门创建的差值列
                logger.info(f"使用差值列 {diff_col}={row[diff_col]}")
                if cond_type == "增加":
                    result = row[diff_col] > 0
                else:  # "减少"
                    result = row[diff_col] < 0
                    
                # 记录日志
                if hasattr(row, 'name') and row.name % 10 == 0:
                    prev_val_col = f"{ind1}_prev"
                    prev_val = row[prev_val_col] if prev_val_col in row else None
                    log_msg = f"条件检查: 日期={date_str}, {ind1}({val1}) {cond_type} 前值({prev_val}), 差值={row[diff_col]}, 结果={result}"
                    logger.debug(log_msg)
                    
                # 记录满足条件的结果
                logger.info(f"条件检查结果: {ind1} {cond_type} 差值={row[diff_col]}, 结果={result}")
                    
                return result
            
            # 如果没有找到专门创建的差值列，回退到使用前一行的值进行比较
            if prev_row is None or prev_val1 is None:
                logger.warning(f"无法获取前一天的数据，无法比较 '{ind1}' 的变化, 日期: {date_str}")
                return False
                
            # 检查NaN值
            if pd.isna(val1) or pd.isna(prev_val1):
                logger.warning(f"日期 {date_str} 存在NaN值: val1={val1}, prev_val1={prev_val1}")
                return False
                
            # 执行比较
            if cond_type == "增加":
                result = val1 > prev_val1
            else:  # "减少"
                result = val1 < prev_val1
                
            # 记录详细日志
            logger.info(f"使用回退方法比较: 当前={val1}, 前一天={prev_val1}, 差值={val1-prev_val1}, 结果={result}")
                
            # 记录满足条件的结果
            if result:
                logger.info(f"条件满足(回退方法): 日期={date_str}, {ind1}({val1}) {cond_type} 前值({prev_val1})")
                
            return result
            
        # 对于其他条件类型，按原有逻辑处理
        # 获取第二个指标/值
        if is_value:
            val2 = float(ind2_or_val)
            prev_val2 = val2
            logger.info(f"使用固定值: {val2}")
        elif ind2_or_val == "持有天数":
            val2 = holding_days
            prev_val2 = max(0, holding_days - 1)  # 前一天的持有天数
            logger.info(f"指标2值: {ind2_or_val}={val2}, 前一天={prev_val2}")
        elif ind2_or_val in row:
            val2 = row[ind2_or_val]
            prev_val2 = prev_row[ind2_or_val] if prev_row is not None and ind2_or_val in prev_row else None
            logger.info(f"指标2值: {ind2_or_val}={val2}, 前一天={prev_val2}")
        else:
            logger.warning(f"指标2 '{ind2_or_val}' 不在数据中, 日期: {date_str}")
            return False
        
        # 检查NaN值
        if pd.isna(val1) or pd.isna(val2) or (prev_val1 is not None and pd.isna(prev_val1)) or (prev_val2 is not None and pd.isna(prev_val2)):
            # 条件中有NaN值，无法计算
            logger.warning(f"日期 {date_str} 存在NaN值: val1={val1}, val2={val2}, prev_val1={prev_val1}, prev_val2={prev_val2}")
            return False
            
        # 检查条件
        result = False
        if cond_type == "大于":
            result = val1 > val2
        elif cond_type == "小于":
            result = val1 < val2
        elif cond_type == "等于":
            # 对于数值类型，允许一定的精度误差
            if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                result = abs(val1 - val2) < 1e-10  # 允许小精度误差，使用更严格的阈值
            else:
                result = val1 == val2
        elif cond_type == "不等于":
            # 对于数值类型，允许一定的精度误差
            if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                result = abs(val1 - val2) >= 1e-10  # 数值不相等，使用更严格的阈值
            else:
                result = val1 != val2
        elif cond_type == "穿越向上":
            result = prev_val1 is not None and prev_val2 is not None and prev_val1 < prev_val2 and val1 > val2
        elif cond_type == "穿越向下":
            result = prev_val1 is not None and prev_val2 is not None and prev_val1 > prev_val2 and val1 < val2
        
        # 记录详细日志
        logger.info(f"条件检查结果: {ind1}({val1}) {cond_type} {ind2_or_val}({val2}), 结果={result}")
            
        # 所有的信号结果都记录
        if result:
            logger.info(f"条件满足: 日期={date_str}, {ind1}({val1}) {cond_type} {ind2_or_val}({val2})")
        
        return result
    
    def _check_conditions(self, row, prev_row, conditions, holding_days=0):
        """检查所有条件"""
        if not conditions:
            return False
            
        # 获取日期信息用于日志
        date_str = "未知日期"
        if isinstance(row.get('date'), pd.Timestamp):
            date_str = row['date'].strftime('%Y-%m-%d')
        elif isinstance(row.get('date'), str):
            date_str = row.get('date')
        
        logger.info(f"日期 {date_str}: 检查 {len(conditions)} 个条件")
            
        # 所有条件必须同时满足（AND逻辑）
        for idx, condition in enumerate(conditions):
            condition_desc = f"{condition['indicator1']} {condition['condition_type']} {condition['indicator2_or_value']}"
            logger.info(f"日期 {date_str}: 检查条件 #{idx+1}: {condition_desc}")
            
            if not self._check_condition(row, prev_row, condition, holding_days):
                logger.info(f"日期 {date_str}: 条件 #{idx+1} 不满足，返回False")
                return False
                
        logger.info(f"日期 {date_str}: 所有条件都满足，返回True")
        return True
    
    def _perform_backtest(self, data, buy_conditions, sell_conditions, initial_capital, position_size, commission_rate):
        """
        执行回测逻辑
        
        Args:
            data: 回测数据DataFrame
            buy_conditions: 买入条件列表
            sell_conditions: 卖出条件列表
            initial_capital: 初始资金
            position_size: 持仓比例（小数形式）
            commission_rate: 手续费率（小数形式）
            
        Returns:
            包含回测结果的字典
        """
        try:
            logger.debug(f"开始执行回测计算，初始资金: {initial_capital}，持仓比例: {position_size*100}%, 手续费率: {commission_rate*100}%")
            
            # 检查是否使用STDBIAS策略
            if self.strategy_mode == "stdbias":
                logger.info("使用STDBIAS策略执行回测")
                # 为每次回测创建新的策略实例，避免状态污染
                stdbias_strategy = STDBIASStrategy()
                return self._perform_stdbias_backtest(data, initial_capital, position_size, commission_rate, stdbias_strategy)
            
            # 记录回测使用的数据范围
            if not data.empty:
                min_date = data['date'].min()
                max_date = data['date'].max()
                date_range_str = f"{min_date.strftime('%Y-%m-%d') if isinstance(min_date, pd.Timestamp) else min_date} 至 {max_date.strftime('%Y-%m-%d') if isinstance(max_date, pd.Timestamp) else max_date}"
                logger.debug(f"回测数据范围: {date_range_str}, 数据量: {len(data)}行")
            
            # 初始化变量
            position = 0  # 持仓数量
            cash = initial_capital  # 现金
            portfolio_value = initial_capital  # 组合价值
            buy_dates = []  # 买入日期
            sell_dates = []  # 卖出日期
            equity_curve = []  # 权益曲线
            trades = []  # 交易记录
            holding_days = 0  # 持有天数计数器
            buy_date_for_holding = None  # 买入日期(用于计算持有天数)
            
            # 确保数据按日期排序并重置索引
            data = data.sort_values('date').reset_index(drop=True)
            
            # 检查是否有足够多的数据行进行回测
            if len(data) < 2:
                logger.warning("数据量不足，至少需要2行数据用于比较前一天的指标")
                return None
            
            # 每行数据执行交易逻辑 - 从第二行开始，确保总是有前一天的数据
            for i in range(1, len(data)):
                row = data.iloc[i]
                prev_row = data.iloc[i-1]  # 始终获取前一天的数据
                
                date = row['date']
                close_price = row['close']
                date_str = date.strftime('%Y-%m-%d') if isinstance(date, pd.Timestamp) else str(date)
                
                # 更新持有天数（如果有持仓）- 使用交易日计算
                if position > 0 and buy_date_for_holding is not None:
                    try:
                        # 使用权益曲线计算交易日数量，而不是日历天数
                        holding_days = self._calculate_trading_days_from_equity(buy_date_for_holding, date, equity_curve)
                    except Exception as e:
                        logger.warning(f"计算持有天数时出错: {e}")
                        holding_days = 0
                
                # 计算当前持仓市值
                position_value = position * close_price
                
                # 更新组合价值
                portfolio_value = cash + position_value

                # 更新当前持仓的最大收益率
                if position > 0 and trades:
                    current_value = position_value
                    potential_commission = current_value * commission_rate
                    current_cost = trades[-1].get('cost', 0)
                    if current_cost > 0:
                        current_profit = current_value - potential_commission - current_cost
                        current_return = current_profit / current_cost
                        prev_max_return = trades[-1].get('max_return', 0.0)
                        if current_return > prev_max_return:
                            trades[-1]['max_return'] = current_return
                
                # 保存当日数据到权益曲线
                daily_return = 0
                cum_return = 0
                
                if len(equity_curve) > 0:
                    prev_portfolio = equity_curve[-1]['portfolio_value']
                    if prev_portfolio > 0:
                        daily_return = (portfolio_value - prev_portfolio) / prev_portfolio
                        cum_return = (portfolio_value - initial_capital) / initial_capital
                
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
                
                # 检查卖出条件（如果有持仓）
                if position > 0:
                    for condition in sell_conditions:
                        sell_signal = self._check_condition(row, prev_row, condition, holding_days)
                        if sell_signal:
                            # 执行卖出
                            sell_value = position * close_price
                            commission = sell_value * commission_rate
                            cash += sell_value - commission
                            
                            # 确保trades列表不为空，避免IndexError
                            if not trades:
                                logger.warning(f"卖出信号 {date_str}: 但交易记录为空，无法记录卖出信息")
                                break
                            
                            trade_profit = sell_value - commission - trades[-1]['cost']
                            trade_return = trade_profit / trades[-1]['cost']
                            prev_max_return = trades[-1].get('max_return', 0.0)
                            if trade_return > prev_max_return:
                                trades[-1]['max_return'] = trade_return
                            
                            trades[-1].update({
                                'sell_date': date,
                                'sell_price': close_price,
                                'sell_value': sell_value,
                                'sell_commission': commission,
                                'profit': trade_profit,
                                'return': trade_return
                            })
                            
                            sell_dates.append(date)
                            position = 0
                            # 重置持有天数相关变量
                            holding_days = 0
                            buy_date_for_holding = None
                            
                            logger.debug(f"卖出信号 {date_str}: 卖出价格={close_price}, 卖出金额={sell_value:.2f}, 手续费={commission:.2f}, 收益={trade_profit:.2f} ({trade_return*100:.2f}%)")
                            break
                
                # 检查买入条件（如果没有持仓）
                elif position == 0:
                    # 移除此处不必要的日志输出
                    # logger.info(f"日期 {date_str}: 检查买入条件，共 {len(buy_conditions)} 个条件")
                    all_conditions_met = True
                    
                    for idx, condition in enumerate(buy_conditions):
                        buy_signal = self._check_condition(row, prev_row, condition, holding_days)
                        # 移除每个条件检查结果的日志输出
                        # logger.info(f"日期 {date_str}: 买入条件 #{idx+1} 结果: {buy_signal}")
                        
                        if not buy_signal:
                            all_conditions_met = False
                            # 移除这个不满足条件的日志输出
                            # logger.info(f"日期 {date_str}: 条件 #{idx+1} 不满足，跳过后续检查")
                            break
                    
                    if all_conditions_met and buy_conditions:
                        # 移除到debug级别
                        logger.debug(f"日期 {date_str}: 所有买入条件满足，生成买入信号")
                        # 计算可买入的最大股数，使用持仓比例计算实际使用的资金
                        available_cash = cash * position_size
                        max_shares = int(available_cash * 0.99 / close_price)  # 保留1%的现金以防手续费不足
                        
                        # 移除到debug级别
                        logger.debug(f"日期 {date_str}: 可用资金={available_cash:.2f}（{position_size*100}%的{cash:.2f}），计算可买入股数={max_shares}")
                        
                        if max_shares > 0:
                            position = max_shares
                            buy_value = position * close_price
                            commission = buy_value * commission_rate
                            cash -= (buy_value + commission)
                            
                            # 记录买入时的条件及其值
                            buy_conditions_values = {}
                            for cond_idx, buy_cond in enumerate(buy_conditions):
                                # 获取条件字符串的易读表示 (用于字典的键)
                                cond_text_for_key = f"{buy_cond['indicator1']} {buy_cond['condition_type']}"
                                if buy_cond['condition_type'] not in ["增加", "减少"]:
                                    cond_text_for_key += f" {buy_cond['indicator2_or_value']}"
                                
                                # 获取条件中指标的实际值 (用于显示)
                                val1 = row.get(buy_cond['indicator1'], 'N/A')
                                val1_display_str = ""
                                if isinstance(val1, (float, int, np.number)):
                                    val1_display_str = f"{val1:.2f}"
                                else:
                                    val1_display_str = str(val1)

                                condition_runtime_display_value = f"{buy_cond['indicator1']}: {val1_display_str}"

                                # --- BEGIN MODIFICATION FOR COMPOSITE INDICATORS ---
                                # Define known composite indicators and their components
                                composite_indicator_definitions = {
                                    "POSITION": ['POSITION_A1', 'POSITION_A2', 'POSITION_A3', 'POSITION_A4', 'POSITION_A51', 'POSITION_A52', 'POSITION_A53']
                                    # Add other composite indicators here if needed in the future
                                }

                                indicator_in_condition = buy_cond['indicator1']
                                if indicator_in_condition in composite_indicator_definitions:
                                    component_details = []
                                    for component_indicator_name in composite_indicator_definitions[indicator_in_condition]:
                                        comp_val = row.get(component_indicator_name, 'N/A')
                                        comp_val_display_str = f"{comp_val:.2f}" if isinstance(comp_val, (float, int, np.number)) else str(comp_val)
                                        component_details.append(f"{component_indicator_name}: {comp_val_display_str}")
                                    if component_details:
                                        condition_runtime_display_value += f" ({', '.join(component_details)})"
                                # --- END MODIFICATION FOR COMPOSITE INDICATORS ---

                                if buy_cond['condition_type'] not in ["增加", "减少"]:
                                    if not buy_cond['is_value']: # 比较两个指标
                                        indicator2_name = buy_cond['indicator2_or_value']
                                        val2 = row.get(indicator2_name, 'N/A')
                                        val2_display_str = ""
                                        if isinstance(val2, (float, int, np.number)):
                                            val2_display_str = f"{val2:.2f}"
                                        else:
                                            val2_display_str = str(val2)
                                        condition_runtime_display_value += f", {indicator2_name}: {val2_display_str}"
                                    # else: comparing with a literal value, val1's value is enough.
                                elif buy_cond['condition_type'] in ["增加", "减少"]:
                                    prev_val1 = prev_row.get(buy_cond['indicator1'], 'N/A')
                                    prev_val1_display_str = ""
                                    if isinstance(prev_val1, (float, int, np.number)):
                                        prev_val1_display_str = f"{prev_val1:.2f}"
                                    else:
                                        prev_val1_display_str = str(prev_val1)
                                    condition_runtime_display_value += f" (Prev: {prev_val1_display_str})"

                                buy_conditions_values[f"条件{cond_idx+1}: {cond_text_for_key}"] = condition_runtime_display_value
                            
                            trades.append({
                                'buy_date': date,
                                'buy_price': close_price,
                                'shares': position,
                                'cost': buy_value + commission,
                                'buy_value': buy_value,
                                'buy_commission': commission,
                                'buy_conditions_values': buy_conditions_values,  # 添加买入条件值
                                'max_return': 0.0
                            })
                            
                            buy_dates.append(date)
                            # 设置买入日期用于计算持有天数
                            buy_date_for_holding = date
                            holding_days = 0  # 买入当天持有天数为0
                        else:
                            logger.warning(f"买入信号 {date_str}: 资金不足，无法买入")
                            break
            
            # 如果回测结束时仍有持仓，按最后价格平仓
            if position > 0:
                last_row = data.iloc[-1]
                last_date = last_row['date']
                last_price = last_row['close']
                
                sell_value = position * last_price
                commission = sell_value * commission_rate
                cash += sell_value - commission
                
                # 确保trades列表不为空，避免IndexError
                if not trades:
                    logger.warning(f"回测结束平仓: 但交易记录为空，无法记录平仓信息")
                else:
                    trade_profit = sell_value - commission - trades[-1]['cost']
                    trade_return = trade_profit / trades[-1]['cost']
                    prev_max_return = trades[-1].get('max_return', 0.0)
                    if trade_return > prev_max_return:
                        trades[-1]['max_return'] = trade_return
                    
                    trades[-1].update({
                        'sell_date': last_date,
                        'sell_price': last_price,
                        'sell_value': sell_value,
                        'sell_commission': commission,
                        'profit': trade_profit,
                        'return': trade_return
                    })
                    
                    sell_dates.append(last_date)
                    date_str = last_date.strftime('%Y-%m-%d') if isinstance(last_date, pd.Timestamp) else str(last_date)
                    logger.debug(f"回测结束平仓 {date_str}: 卖出价格={last_price}, 卖出金额={sell_value:.2f}, 手续费={commission:.2f}, 收益={trade_profit:.2f} ({trade_return*100:.2f}%)")
                
                position = 0
            
            # 计算回测统计数据
            total_trades = len(trades)
            winning_trades = sum(1 for trade in trades if trade.get('profit', 0) > 0)
            
            final_portfolio = cash
            total_return = (final_portfolio - initial_capital) / initial_capital
            
            # 计算交易统计信息（平均盈利、平均亏损和盈亏比）
            trade_stats = {'avg_profit': 0.0, 'avg_loss': 0.0, 'profit_loss_ratio': 0.0}
            
            if trades:
                # 提取每笔交易的收益率
                returns = [trade.get('return', 0) * 100 for trade in trades]  # 转换为百分比
                
                if returns:
                    # 计算平均盈利和平均亏损
                    profitable_returns = [ret for ret in returns if ret > 0]
                    losing_returns = [abs(ret) for ret in returns if ret < 0]
                    
                    avg_profit = np.mean(profitable_returns) if profitable_returns else 0
                    avg_loss = np.mean(losing_returns) if losing_returns else 1  # 避免除以0
                    profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else 0
                    
                    trade_stats = {
                        'avg_profit': avg_profit,
                        'avg_loss': avg_loss,
                        'profit_loss_ratio': profit_loss_ratio
                    }
            
            # 计算年化收益率
            try:
                start_date = equity_curve[0]['date'] if equity_curve else None
                end_date = equity_curve[-1]['date'] if equity_curve else None
                
                if start_date and end_date:
                    # 计算交易天数
                    if isinstance(start_date, pd.Timestamp) and isinstance(end_date, pd.Timestamp):
                        days = (end_date - start_date).days
                    else:
                        # 如果不是时间戳类型，尝试转换
                        start_date = pd.to_datetime(start_date)
                        end_date = pd.to_datetime(end_date)
                        days = (end_date - start_date).days
                    
                    # 确保天数大于0，避免除0错误
                    if days > 0:
                        # 计算年化收益率 (1+r)^(365/days) - 1
                        annual_return = (1 + total_return) ** (365.0 / days) - 1
                    else:
                        annual_return = 0
                else:
                    annual_return = 0
            except Exception as e:
                logger.error(f"计算年化收益率出错: {str(e)}")
                annual_return = 0
            
            # 计算最大回撤
            try:
                if equity_curve:
                    # 提取每日组合价值
                    portfolio_values = [d['portfolio_value'] for d in equity_curve]
                    
                    # 计算累计最大值
                    max_so_far = [portfolio_values[0]]
                    for value in portfolio_values[1:]:
                        max_so_far.append(max(max_so_far[-1], value))
                    
                    # 计算回撤并找出最大回撤
                    drawdowns = [(max_so_far[i] - portfolio_values[i]) / max_so_far[i] 
                                for i in range(len(portfolio_values))]
                    max_drawdown = max(drawdowns) if drawdowns else 0
                else:
                    max_drawdown = 0
            except Exception as e:
                logger.error(f"计算最大回撤出错: {str(e)}")
                max_drawdown = 0
            
            # 计算夏普比率（使用年化收益率除以年化波动率）
            try:
                if equity_curve and len(equity_curve) > 1:
                    # 提取每日收益率
                    daily_returns = [d['daily_return'] for d in equity_curve]
                    
                    # 计算索提诺比率 - 只考虑下行风险（负收益）
                    # 筛选出负收益
                    negative_returns = [r for r in daily_returns if r < 0]
                    
                    if negative_returns:
                        # 计算下行风险（负收益的标准差）并年化
                        downside_risk = np.std(negative_returns) * np.sqrt(252)  # 假设一年252个交易日
                        
                        # 计算索提诺比率（假设无风险利率为0）
                        sortino_ratio = annual_return / downside_risk if downside_risk > 0 else 0
                    else:
                        # 如果没有负收益，设置为一个较大的值，表示风险极小
                        sortino_ratio = annual_return * 10 if annual_return > 0 else 0
                else:
                    sortino_ratio = 0
            except Exception as e:
                logger.error(f"计算索提诺比率出错: {str(e)}")
                sortino_ratio = 0
            
            logger.info(f"回测完成: 总交易次数={total_trades}, 盈利交易={winning_trades}, 总收益率={total_return*100:.2f}%")
            logger.info(f"年化收益率={annual_return*100:.2f}%, 最大回撤={max_drawdown*100:.2f}%, 索提诺比率={sortino_ratio:.2f}")
            
            # 返回结果
            return {
                'equity_curve': equity_curve,
                'trades': trades,
                'buy_dates': buy_dates,
                'sell_dates': sell_dates,
                'initial_capital': initial_capital,
                'final_portfolio': final_portfolio,
                'total_return': total_return,
                'annual_return': annual_return,  # 添加年化收益率
                'max_drawdown': max_drawdown,   # 添加最大回撤
                'sortino_ratio': sortino_ratio,   # 添加索提诺比率
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'win_rate': winning_trades / total_trades if total_trades > 0 else 0,
                'trade_stats': trade_stats
            }
            
        except Exception as e:
            error_msg = f"执行回测计算时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            QMessageBox.critical(self, "回测错误", error_msg)
            return None

    def _perform_stdbias_backtest(self, data, initial_capital, position_size, commission_rate, stdbias_strategy):
        """
        执行STDBIAS策略回测
        
        Args:
            data: 回测数据DataFrame
            initial_capital: 初始资金
            position_size: 持仓比例（小数形式）
            commission_rate: 手续费率（小数形式）
            stdbias_strategy: STDBIAS策略实例
            
        Returns:
            包含回测结果的字典
        """
        try:
            logger.info(f"开始执行STDBIAS策略回测，初始资金: {initial_capital}，持仓比例: {position_size*100}%, 手续费率: {commission_rate*100}%")
            
            # 验证数据是否包含STDBIAS列
            if 'STDBIAS' not in data.columns:
                logger.error("数据中缺少STDBIAS指标，无法执行STDBIAS策略")
                QMessageBox.critical(self, "策略错误", "数据中缺少STDBIAS指标，请确保数据包含此指标")
                return None
            
            # 重置策略状态
            stdbias_strategy.reset_state()
            
            # 初始化变量
            position = 0  # 持仓数量
            cash = initial_capital  # 现金
            portfolio_value = initial_capital  # 组合价值
            buy_dates = []  # 买入日期
            sell_dates = []  # 卖出日期
            equity_curve = []  # 权益曲线
            trades = []  # 交易记录
            
            # 确保数据按日期排序并重置索引
            data = data.sort_values('date').reset_index(drop=True)
            
            # 检查是否有足够多的数据行进行回测
            if len(data) < 2:
                logger.warning("数据量不足，至少需要2行数据")
                return None
            
            logger.info(f"开始STDBIAS策略回测，数据量：{len(data)}行")
            
            # 逐行执行策略逻辑
            for i, (index, row) in enumerate(data.iterrows()):
                current_row = row.to_dict()
                prev_row = data.iloc[i-1].to_dict() if i > 0 else None
                
                date = current_row['date']
                close_price = current_row['close']
                stdbias = current_row['STDBIAS']
                
                date_str = date.strftime('%Y-%m-%d') if isinstance(date, pd.Timestamp) else str(date)
                
                # 计算当前持仓市值和组合价值
                position_value = position * close_price
                portfolio_value = cash + position_value

                # 更新当前持仓的最大收益率
                if position > 0 and trades:
                    current_value = position_value
                    potential_commission = current_value * commission_rate
                    current_cost = trades[-1].get('cost', 0)
                    if current_cost > 0:
                        current_profit = current_value - potential_commission - current_cost
                        current_return = current_profit / current_cost
                        prev_max_return = trades[-1].get('max_return', 0.0)
                        if current_return > prev_max_return:
                            trades[-1]['max_return'] = current_return
                
                # 保存当日数据到权益曲线
                daily_return = 0
                cum_return = 0
                
                if len(equity_curve) > 0:
                    prev_portfolio = equity_curve[-1]['portfolio_value']
                    if prev_portfolio > 0:
                        daily_return = (portfolio_value - prev_portfolio) / prev_portfolio
                        cum_return = (portfolio_value - initial_capital) / initial_capital
                
                equity_curve.append({
                    'date': date,
                    'portfolio_value': portfolio_value,
                    'cash': cash,
                    'position': position,
                    'position_value': position_value,
                    'close_price': close_price,
                    'daily_return': daily_return,
                    'cum_return': cum_return,
                    'STDBIAS': stdbias
                })
                
                # 检查卖出信号（如果有持仓）
                if position > 0:
                    should_sell, sell_reason = stdbias_strategy.check_sell_signal(current_row, prev_row)
                    if should_sell:
                        # 执行卖出
                        sell_value = position * close_price
                        commission = sell_value * commission_rate
                        cash += sell_value - commission
                        
                        # 记录交易
                        if trades:
                            trade_cost = trades[-1].get('cost', 0)
                            if trade_cost > 0:
                                realized_return = (sell_value - commission - trade_cost) / trade_cost
                                prev_max_return = trades[-1].get('max_return', 0.0)
                                if realized_return > prev_max_return:
                                    trades[-1]['max_return'] = realized_return
                            trades[-1].update({
                                'sell_date': date,
                                'sell_price': close_price,
                                'sell_value': sell_value,
                                'sell_commission': commission,
                                'profit': sell_value - commission - trades[-1]['cost'],
                                'return': (sell_value - commission - trades[-1]['cost']) / trades[-1]['cost'],
                                'sell_reason': sell_reason
                            })
                        
                        sell_dates.append(date)
                        position = 0
                        stdbias_strategy.execute_sell(current_row, sell_reason)
                        
                        logger.debug(f"卖出信号 {date_str}: STDBIAS={stdbias:.4f}, 卖出价格={close_price}, 原因: {sell_reason}")
                
                # 检查买入信号（如果没有持仓）
                elif position == 0 and stdbias_strategy.check_buy_signal(current_row, prev_row):
                    # 计算可买入股数
                    available_cash = cash * position_size
                    max_shares = int(available_cash * 0.99 / close_price)
                    
                    if max_shares > 0:
                        position = max_shares
                        buy_value = position * close_price
                        commission = buy_value * commission_rate
                        cash -= (buy_value + commission)
                        
                        # 记录交易
                        trades.append({
                            'buy_date': date,
                            'buy_price': close_price,
                            'shares': position,
                            'cost': buy_value + commission,
                            'buy_value': buy_value,
                            'buy_commission': commission,
                            'buy_stdbias': stdbias,
                            'max_return': 0.0
                        })
                        
                        buy_dates.append(date)
                        stdbias_strategy.execute_buy(current_row)
                        
                        logger.debug(f"买入信号 {date_str}: STDBIAS={stdbias:.4f}, 买入价格={close_price}")
            
            # 如果回测结束时仍有持仓，按最后价格平仓
            if position > 0:
                last_row = data.iloc[-1]
                last_date = last_row['date']
                last_price = last_row['close']
                
                sell_value = position * last_price
                commission = sell_value * commission_rate
                cash += sell_value - commission
                
                if trades:
                    trade_cost = trades[-1].get('cost', 0)
                    if trade_cost > 0:
                        realized_return = (sell_value - commission - trade_cost) / trade_cost
                        prev_max_return = trades[-1].get('max_return', 0.0)
                        if realized_return > prev_max_return:
                            trades[-1]['max_return'] = realized_return
                    trades[-1].update({
                        'sell_date': last_date,
                        'sell_price': last_price,
                        'sell_value': sell_value,
                        'sell_commission': commission,
                        'profit': sell_value - commission - trades[-1]['cost'],
                        'return': (sell_value - commission - trades[-1]['cost']) / trades[-1]['cost'],
                        'sell_reason': '回测结束强制平仓'
                    })
                    
                    sell_dates.append(last_date)
                    date_str = last_date.strftime('%Y-%m-%d') if isinstance(last_date, pd.Timestamp) else str(last_date)
                    logger.debug(f"回测结束平仓 {date_str}: 卖出价格={last_price}")
                
                position = 0
            
            # 计算回测统计数据
            total_trades = len(trades)
            winning_trades = sum(1 for trade in trades if trade.get('profit', 0) > 0)
            
            final_portfolio = cash
            total_return = (final_portfolio - initial_capital) / initial_capital
            
            # 计算年化收益率
            try:
                if equity_curve and len(equity_curve) > 1:
                    start_date = equity_curve[0]['date']
                    end_date = equity_curve[-1]['date']
                    
                    if isinstance(start_date, pd.Timestamp) and isinstance(end_date, pd.Timestamp):
                        days = (end_date - start_date).days
                    else:
                        days = (pd.to_datetime(end_date) - pd.to_datetime(start_date)).days
                    
                    if days > 0:
                        years = days / 365.25
                        annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
                    else:
                        annual_return = 0
                else:
                    annual_return = 0
            except Exception as e:
                logger.error(f"计算年化收益率出错: {str(e)}")
                annual_return = 0
            
            # 计算最大回撤
            try:
                if equity_curve and len(equity_curve) > 1:
                    portfolio_values = [d['portfolio_value'] for d in equity_curve]
                    max_so_far = [portfolio_values[0]]
                    for value in portfolio_values[1:]:
                        max_so_far.append(max(max_so_far[-1], value))
                    
                    drawdowns = [(max_so_far[i] - portfolio_values[i]) / max_so_far[i] 
                                for i in range(len(portfolio_values))]
                    max_drawdown = max(drawdowns) if drawdowns else 0
                else:
                    max_drawdown = 0
            except Exception as e:
                logger.error(f"计算最大回撤出错: {str(e)}")
                max_drawdown = 0
            
            # 计算索提诺比率
            try:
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
            except Exception as e:
                logger.error(f"计算索提诺比率出错: {str(e)}")
                sortino_ratio = 0
            
            # 计算交易统计信息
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
            
            logger.info(f"STDBIAS策略回测完成: 总交易次数={total_trades}, 盈利交易={winning_trades}, 总收益率={total_return*100:.2f}%")
            logger.info(f"年化收益率={annual_return*100:.2f}%, 最大回撤={max_drawdown*100:.2f}%, 索提诺比率={sortino_ratio:.2f}")
            
            # 返回结果
            return {
                'equity_curve': equity_curve,
                'trades': trades,
                'buy_dates': buy_dates,
                'sell_dates': sell_dates,
                'initial_capital': initial_capital,
                'final_portfolio': final_portfolio,
                'total_return': total_return,
                'annual_return': annual_return,
                'max_drawdown': max_drawdown,
                'sortino_ratio': sortino_ratio,
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'win_rate': winning_trades / total_trades if total_trades > 0 else 0,
                'trade_stats': trade_stats,
                'strategy_name': 'STDBIAS策略'
            }
            
        except Exception as e:
            error_msg = f"执行STDBIAS策略回测时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            QMessageBox.critical(self, "STDBIAS策略回测错误", error_msg)
            return None

    def _update_asset_table(self, equity_curve):
        """更新资产明细表格"""
        try:
            logger.info(f"开始更新资产表格，数据量: {len(equity_curve)}")
            
            # 清空表格
            self.asset_table.setRowCount(0)
            
            # 按日期对数据进行排序（降序，最新日期在上）
            sorted_equity = sorted(equity_curve, key=lambda x: x['date'], reverse=True)
            
            # 设置行数
            self.asset_table.setRowCount(len(sorted_equity))
            
            # 填充数据
            for i, data in enumerate(sorted_equity):
                # 日期
                date = data['date']
                date_str = date.strftime('%Y-%m-%d')
                date_item = QTableWidgetItem(date_str)
                self.asset_table.setItem(i, 0, date_item)
                
                # 累计收益率
                cum_return = data['cum_return'] * 100
                cum_return_item = QTableWidgetItem(f"{cum_return:.2f}%")
                # 设置颜色：收益为红色，亏损为绿色（中国风格）
                if cum_return > 0:
                    cum_return_item.setForeground(QColor('red'))
                elif cum_return < 0:
                    cum_return_item.setForeground(QColor('green'))
                self.asset_table.setItem(i, 1, cum_return_item)
                
                # 每日收益率
                daily_return = data['daily_return'] * 100
                daily_return_item = QTableWidgetItem(f"{daily_return:.2f}%")
                # 设置颜色：收益为红色，亏损为绿色（中国风格）
                if daily_return > 0:
                    daily_return_item.setForeground(QColor('red'))
                elif daily_return < 0:
                    daily_return_item.setForeground(QColor('green'))
                self.asset_table.setItem(i, 2, daily_return_item)
                
                # 组合价值
                portfolio_item = QTableWidgetItem(f"{data['portfolio_value']:.2f}")
                self.asset_table.setItem(i, 3, portfolio_item)
                
                # 现金
                cash_item = QTableWidgetItem(f"{data['cash']:.2f}")
                self.asset_table.setItem(i, 4, cash_item)
                
                # 持仓股数
                position_item = QTableWidgetItem(f"{data['position']}")
                self.asset_table.setItem(i, 5, position_item)
                
                # 持仓价值
                position_value_item = QTableWidgetItem(f"{data['position_value']:.2f}")
                self.asset_table.setItem(i, 6, position_value_item)
                
                # POSITION值
                position_value = "N/A"
                if 'POSITION' in self.data.columns:
                    # 尝试在self.data中找到对应日期的POSITION值
                    matching_data = self.data[self.data['date'] == date]
                    if not matching_data.empty and 'POSITION' in matching_data.columns:
                        position_value = matching_data['POSITION'].values[0]
                        if not pd.isna(position_value):
                            position_value = f"{position_value:.2f}"
                        else:
                            position_value = "N/A"
                
                position_indicator_item = QTableWidgetItem(position_value)
                # 设置颜色：正值为红色，负值为绿色
                if position_value != "N/A":
                    try:
                        pos_val = float(position_value)
                        if pos_val > 0:
                            position_indicator_item.setForeground(QColor('red'))
                        elif pos_val < 0:
                            position_indicator_item.setForeground(QColor('green'))
                    except ValueError:
                        pass
                self.asset_table.setItem(i, 7, position_indicator_item)
                
                # 指数价格
                index_price = "N/A"
                if self.data is not None:
                    # 尝试在self.data中找到对应日期的收盘价
                    matching_data = self.data[self.data['date'] == date]
                    if not matching_data.empty and 'close' in matching_data.columns:
                        close_price = matching_data['close'].values[0]
                        if not pd.isna(close_price):
                            index_price = f"{close_price:.2f}"
                
                index_price_item = QTableWidgetItem(index_price)
                self.asset_table.setItem(i, 8, index_price_item)
            
            # 调整列宽以适应内容
            self.asset_table.resizeColumnsToContents()
            
            logger.info(f"资产表格更新完成，共 {len(sorted_equity)} 行数据")
            
        except Exception as e:
            error_msg = f"更新资产表格时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
    
    def _draw_backtest_chart(self, results):
        """
        绘制回测图表
        
        Args:
            results: 回测结果字典
        """
        try:
            logger.info("开始绘制回测图表")
            
            if not results or 'equity_curve' not in results:
                logger.warning("没有权益曲线数据，无法绘制图表")
                return
            
            # 保存最近的回测结果，用于指标切换时重绘
            self.last_backtest_results = results
            
            # 清空图表
            self.fig.clear()
            
            # 获取权益曲线数据
            equity_curve = sorted(results['equity_curve'], key=lambda x: x['date'])
            dates = [data['date'] for data in equity_curve]
            portfolio_values = [data['portfolio_value'] for data in equity_curve]
            cum_returns = [data['cum_return'] * 100 for data in equity_curve]  # 转换为百分比
            
            # 获取指数价格数据
            if self.data is not None:
                # 确保按日期排序
                index_data = self.data.sort_values('date')
                # 筛选回测日期范围内的数据
                min_date = min(dates)
                max_date = max(dates)
                index_data = index_data[(index_data['date'] >= min_date) & (index_data['date'] <= max_date)]
                
                index_dates = index_data['date'].tolist()
                index_values = index_data['close'].tolist()
            else:
                index_dates = []
                index_values = []
            
            # 创建四个子图
            gs = self.fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1], hspace=0.3)
            
            # 子图1：收益率曲线
            ax1 = self.fig.add_subplot(gs[0])
            ax1.plot(dates, cum_returns, 'r-', linewidth=1.5)
            ax1.set_title('累计收益率 (%)')
            ax1.grid(True)
            ax1.axhline(y=0, color='k', linestyle='--', alpha=0.3)  # 添加0线
            
            # 设置收益率y轴标签颜色（正红负绿）
            min_return = min(cum_returns) if cum_returns else 0
            max_return = max(cum_returns) if cum_returns else 0
            y_ticks = ax1.get_yticks()
            for tick in y_ticks:
                if tick > 0:
                    ax1.axhline(y=tick, color='r', linestyle='-', alpha=0.1)
                elif tick < 0:
                    ax1.axhline(y=tick, color='g', linestyle='-', alpha=0.1)
            
            # 子图2：指数走势
            ax2 = self.fig.add_subplot(gs[1])
            if index_dates and index_values:
                ax2.plot(index_dates, index_values, 'b-', linewidth=1.5)
                ax2.set_title(f'指数走势 ({self.current_index})' if self.current_index else '指数走势')
            else:
                ax2.set_title('指数走势 (无数据)')
            ax2.grid(True)
            
            # 子图3：交易盈亏分布图
            ax3 = self.fig.add_subplot(gs[2])
            
            # 获取交易记录
            trades = results.get('trades', [])
            
            # 使用已计算好的交易统计信息
            trade_stats = results.get('trade_stats', {
                'avg_profit': 0.0,
                'avg_loss': 0.0,
                'profit_loss_ratio': 0.0
            })
            
            if trades:
                # 提取每笔交易的收益率
                returns = [trade.get('return', 0) * 100 for trade in trades]  # 转换为百分比
                
                if returns:
                    # 设置区间宽度
                    bin_width = 1  # 1%一个区间
                    min_return = min(returns)
                    max_return = max(returns)
                    
                    # 确保区间范围足够大
                    min_bin = math.floor(min_return / bin_width) * bin_width
                    max_bin = math.ceil(max_return / bin_width) * bin_width
                    bins = np.arange(min_bin, max_bin + bin_width, bin_width)
                    
                    # 绘制直方图
                    n, bins, patches = ax3.hist(returns, bins=bins, alpha=0.7, color='skyblue', edgecolor='black')
                    
                    # 计算平均收益率
                    mean_return = np.mean(returns)
                    
                    # 获取统计信息
                    total_trades = len(returns)
                    win_trades = sum(1 for ret in returns if ret > 0)
                    win_rate = results.get('win_rate', 0) * 100
                    avg_profit = trade_stats.get('avg_profit', 0)
                    avg_loss = trade_stats.get('avg_loss', 0)
                    profit_loss_ratio = trade_stats.get('profit_loss_ratio', 0)
                    
                    # 添加平均收益率线
                    ax3.axvline(mean_return, color='r', linestyle='--', 
                              label=f'平均收益率: {mean_return:.2f}%')
                    
                    # 不再显示统计信息文本，但保留计算过程
                    # 记录日志中的统计信息
                    logger.info(f"盈亏分布统计: 交易次数={total_trades}, 胜率={win_rate:.2f}%, "
                               f"平均盈利={avg_profit:.2f}%, 平均亏损={avg_loss:.2f}%, 盈亏比={profit_loss_ratio:.2f}")
                    
                    # 添加0线
                    ax3.axvline(0, color='k', linestyle='-', alpha=0.3)
                    
                    # 设置颜色：收益为红色，亏损为绿色（中国风格）
                    for i, patch in enumerate(patches):
                        if bins[i] >= 0:
                            patch.set_facecolor('red')
                            patch.set_alpha(0.6)
                        else:
                            patch.set_facecolor('green')
                            patch.set_alpha(0.6)
                    
                    ax3.set_title('交易盈亏分布')
                    ax3.set_xlabel('收益率(%)')
                    ax3.set_ylabel('交易次数')
                    ax3.grid(True)
                    ax3.legend()
                else:
                    ax3.text(0.5, 0.5, '没有足够的交易数据生成分布图', 
                            horizontalalignment='center',
                            verticalalignment='center',
                            transform=ax3.transAxes)
                    ax3.set_title('交易盈亏分布')
            else:
                ax3.text(0.5, 0.5, '没有交易记录数据', 
                        horizontalalignment='center',
                        verticalalignment='center',
                        transform=ax3.transAxes)
                ax3.set_title('交易盈亏分布')
            
            # 子图4：选择的指标
            ax4 = self.fig.add_subplot(gs[3])
            selected_indicator = self.indicator_combo.currentData()
            
            if selected_indicator and selected_indicator != "none" and self.data is not None:
                if selected_indicator in self.data.columns:
                    indicator_data = index_data[selected_indicator].tolist()
                    ax4.plot(index_dates, indicator_data, 'g-', linewidth=1.5)
                    ax4.set_title(f'指标: {selected_indicator}')
                    ax4.grid(True)
                    
                    # 如果是状态类指标，添加0线
                    if selected_indicator in ['STATE', 'TREND', 'POSITION', 'LIQUIDITY_SCORE', 'MAADXSTATE']:
                        ax4.axhline(y=0, color='k', linestyle='--', alpha=0.3)
                else:
                    ax4.text(0.5, 0.5, f'指标 {selected_indicator} 不存在', 
                            horizontalalignment='center',
                            verticalalignment='center',
                            transform=ax4.transAxes)
                    ax4.set_title(f'指标: {selected_indicator} (无数据)')
            else:
                ax4.text(0.5, 0.5, '请选择要显示的指标', 
                        horizontalalignment='center',
                        verticalalignment='center',
                        transform=ax4.transAxes)
                ax4.set_title('技术指标')
            ax4.grid(True)
            
            # 绘制买入点和卖出点
            buy_dates = results.get('buy_dates', [])
            sell_dates = results.get('sell_dates', [])
            
            # 在收益率图上标记买卖点（移除此部分）
            # for buy_date in buy_dates:
            #     idx = dates.index(buy_date) if buy_date in dates else -1
            #     if idx >= 0:
            #         ax1.plot(buy_date, cum_returns[idx], 'ro', markersize=4)
            
            # for sell_date in sell_dates:
            #     idx = dates.index(sell_date) if sell_date in dates else -1
            #     if idx >= 0:
            #         ax1.plot(sell_date, cum_returns[idx], 'go', markersize=4)
            
            # 在指数图上标记买卖点（修改逻辑：根据交易盈亏情况和程度标记不同颜色的点）
            if index_dates and index_values and trades:
                # 创建交易结果映射表：卖出日期 -> 收益率
                trade_results = {}
                for trade in trades:
                    if 'sell_date' in trade and 'return' in trade:
                        trade_results[trade['sell_date']] = trade['return']
                
                # 只在卖出日期位置画点，根据盈亏情况和程度决定颜色
                for sell_date in sell_dates:
                    if sell_date in index_dates and sell_date in trade_results:
                        idx = index_dates.index(sell_date)
                        return_rate = trade_results[sell_date]
                        
                        # 根据收益率确定点的颜色和形状
                        if return_rate <= -0.1:  # 亏损超过10%，黄色点
                            marker_style = 'yo'
                            marker_size = 4
                        elif return_rate <= 0:   # 亏损但不超过10%，绿色点（缩小）
                            marker_style = 'go'
                            marker_size = 1.5  # 缩小到原来的1/3
                        elif return_rate <= 0.1: # 盈利但不超过10%，红色点（缩小）
                            marker_style = 'ro'
                            marker_size = 1.5  # 缩小到原来的1/3
                        else:                   # 盈利超过10%，深红色五角星
                            marker_style = 'm*'  # 深红色五角星
                            marker_size = 6  # 五角星稍大一些，更明显
                        
                        ax2.plot(sell_date, index_values[idx], marker_style, markersize=marker_size)
            
            # 格式化x轴日期显示
            self.fig.autofmt_xdate()
            
            # 设置布局
            self.fig.tight_layout()
            
            # 绘制图表
            self.canvas.draw()
            
            logger.info("回测图表绘制完成")
            
        except Exception as e:
            error_msg = f"绘制回测图表时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            import traceback
            traceback.print_exc()
            raise
    
    def _update_results(self, results):
        """
        更新回测结果显示
        
        Args:
            results: 回测结果字典
        """
        if not results:
            logger.warning("回测结果为空，无法更新结果")
            return
        
        try:
            logger.info("开始更新回测结果")
            
            # 更新结果标签
            self.initial_capital_label.setText(f"{results['initial_capital']:.2f}")
            self.final_portfolio_label.setText(f"{results['final_portfolio']:.2f}")
            
            # 计算总收益率
            total_return = results['total_return'] * 100
            self.total_return_label.setText(f"{total_return:.2f}%")
            
            # 设置收益率颜色
            if total_return > 0:
                self.total_return_label.setStyleSheet("color: red;")
            elif total_return < 0:
                self.total_return_label.setStyleSheet("color: green;")
            else:
                self.total_return_label.setStyleSheet("")
                
            # 更新年化收益率
            if 'annual_return' in results:
                annual_return = results['annual_return'] * 100
                self.annual_return_label.setText(f"{annual_return:.2f}%")
                # 设置颜色
                if annual_return > 0:
                    self.annual_return_label.setStyleSheet("color: red;")
                elif annual_return < 0:
                    self.annual_return_label.setStyleSheet("color: green;")
                else:
                    self.annual_return_label.setStyleSheet("")
            
            # 更新最大回撤
            if 'max_drawdown' in results:
                max_drawdown = results['max_drawdown'] * 100
                self.max_drawdown_label.setText(f"{max_drawdown:.2f}%")
                # 回撤为负值更好，但显示为正值
                self.max_drawdown_label.setStyleSheet("color: green;")
            
            # 更新索提诺比率
            if 'sortino_ratio' in results:
                sortino_ratio = results['sortino_ratio']
                self.sharpe_ratio_label.setText(f"{sortino_ratio:.2f}")
                # 设置颜色，高于1为好
                if sortino_ratio > 1:
                    self.sharpe_ratio_label.setStyleSheet("color: red;")
                elif sortino_ratio > 0:
                    self.sharpe_ratio_label.setStyleSheet("color: orange;")
                else:
                    self.sharpe_ratio_label.setStyleSheet("color: green;")
            
            # 更新交易统计信息
            self.total_trades_label.setText(f"{results['total_trades']}")
            self.winning_trades_label.setText(f"{results['winning_trades']}")
            
            win_rate = results['win_rate'] * 100
            self.win_rate_label.setText(f"{win_rate:.2f}%")
            
            # 设置胜率颜色
            if win_rate > 50:
                self.win_rate_label.setStyleSheet("color: red;")
            else:
                self.win_rate_label.setStyleSheet("color: green;")
            
            # 更新盈亏分布统计信息
            if 'trade_stats' in results:
                trade_stats = results['trade_stats']
                
                # 更新平均盈利
                avg_profit = trade_stats['avg_profit']
                self.avg_profit_label.setText(f"{avg_profit:.2f}%")
                self.avg_profit_label.setStyleSheet("color: red;")
                
                # 更新平均亏损
                avg_loss = trade_stats['avg_loss']
                self.avg_loss_label.setText(f"{avg_loss:.2f}%")
                self.avg_loss_label.setStyleSheet("color: green;")
                
                # 更新盈亏比
                profit_loss_ratio = trade_stats['profit_loss_ratio']
                self.profit_loss_ratio_label.setText(f"{profit_loss_ratio:.2f}")
                # 设置颜色，高于1为好
                if profit_loss_ratio > 1:
                    self.profit_loss_ratio_label.setStyleSheet("color: red;")
                else:
                    self.profit_loss_ratio_label.setStyleSheet("color: green;")
            
            # 更新资产表格
            self._update_asset_table(results['equity_curve'])
            
            logger.info("回测结果更新完成")
            
        except Exception as e:
            error_msg = f"更新回测结果时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
    
    def _add_condition(self, condition_type):
        dialog = QDialog(self)
        dialog.setWindowTitle('添加条件')
        dialog_layout = QVBoxLayout()
        
        # 创建组件
        indicator1_layout = QHBoxLayout()
        indicator1_label = QLabel('指标 1:')
        indicator1_combo = QComboBox()
        indicator1_combo.addItems(self.available_indicators)
        indicator1_layout.addWidget(indicator1_label)
        indicator1_layout.addWidget(indicator1_combo)
        
        condition_layout = QHBoxLayout()
        condition_label = QLabel('条件:')
        condition_combo = QComboBox()
        condition_combo.addItems(self.condition_types)
        condition_layout.addWidget(condition_label)
        condition_layout.addWidget(condition_combo)
        
        # 第二个指标容器
        indicator2_container = QWidget()
        indicator2_layout = QVBoxLayout(indicator2_container)
        
        # 第二个指标选择
        indicator2_row = QHBoxLayout()
        indicator2_label = QLabel('指标 2/数值:')
        indicator2_combo = QComboBox()
        indicator2_combo.addItems(self.available_indicators + ['自定义数值'])
        indicator2_row.addWidget(indicator2_label)
        indicator2_row.addWidget(indicator2_combo)
        indicator2_layout.addLayout(indicator2_row)
        
        # 自定义值输入框
        custom_value_layout = QHBoxLayout()
        custom_value_label = QLabel('自定义数值:')
        custom_value_edit = QLineEdit()
        custom_value_layout.addWidget(custom_value_label)
        custom_value_layout.addWidget(custom_value_edit)
        
        # 初始隐藏自定义数值
        custom_frame = QFrame()
        custom_frame.setLayout(custom_value_layout)
        custom_frame.setVisible(False)
        indicator2_layout.addWidget(custom_frame)
        
        # 连接信号 - 更新自定义值的可见性
        indicator2_combo.currentTextChanged.connect(
            lambda text: custom_frame.setVisible(text == '自定义数值'))
        
        # 连接信号 - 根据条件类型更新第二个指标容器的可见性
        def update_indicator2_visibility(condition_text):
            # 对于"增加"和"减少"，隐藏第二个指标选择区域
            indicator2_container.setVisible(condition_text not in ["增加", "减少"])
        
        condition_combo.currentTextChanged.connect(update_indicator2_visibility)
        
        # 按钮
        buttons_layout = QHBoxLayout()
        ok_button = QPushButton('确定')
        cancel_button = QPushButton('取消')
        buttons_layout.addWidget(ok_button)
        buttons_layout.addWidget(cancel_button)
        
        # 添加到主布局
        dialog_layout.addLayout(indicator1_layout)
        dialog_layout.addLayout(condition_layout)
        dialog_layout.addWidget(indicator2_container)
        dialog_layout.addLayout(buttons_layout)
        
        dialog.setLayout(dialog_layout)
        
        # 连接按钮事件
        ok_button.clicked.connect(lambda: self._add_condition_confirmed(
            dialog, condition_type, indicator1_combo.currentText(),
            condition_combo.currentText(), indicator2_combo.currentText(),
            custom_value_edit.text()))
        cancel_button.clicked.connect(dialog.reject)
        
        # 显示对话框
        dialog.exec()
    
    def _add_condition_confirmed(self, dialog, condition_type, ind1, cond, ind2, custom_value):
        if not ind1 or not cond:
            QMessageBox.warning(self, '警告', '请选择指标和条件')
            return
        
        # 构建条件文本
        if cond in ["增加", "减少"]:
            # 对于"增加"和"减少"条件，不需要第二个指标
            condition_text = f"{ind1} {cond}"
        else:
            # 对于其他条件，按原来的逻辑处理
            condition_text = f"{ind1} {cond} "
            if ind2 == '自定义数值':
                if not custom_value:
                    QMessageBox.warning(self, '警告', '请输入自定义数值')
                    return
                condition_text += custom_value
            else:
                condition_text += ind2
        
        # 更新条件列表
        if condition_type == 'buy':
            self.buy_conditions_list.addItem(condition_text)
        else:  # sell
            self.sell_conditions_list.addItem(condition_text)
        
        dialog.accept()
    
    def _perform_backtest(self, data, buy_conditions, sell_conditions, initial_capital, position_size, commission_rate,
                         weekly_conditions=None, weekly_conditions_enabled=False, use_next_open=False, timeframe="daily"):
        """
        执行回测逻辑 - 支持分层决策（周线条件 + 日线条件）
        
        Args:
            data: 回测数据DataFrame
            buy_conditions: 日线买入条件列表
            sell_conditions: 日线卖出条件列表
            initial_capital: 初始资金
            position_size: 持仓比例（小数形式）
            commission_rate: 手续费率（小数形式）
            weekly_conditions: 周线条件列表（可选）
            weekly_conditions_enabled: 是否启用周线条件（可选）
            use_next_open: 是否按信号次日开盘价成交（买卖一致）。为True时，信号日生成，次日开盘成交；若无次日数据则回退到当日收盘价。
            timeframe: 交易周期，支持 "daily" 或 "weekly"
            
        Returns:
            包含回测结果的字典
        """
        try:
            logger.debug(f"开始执行分层回测，周线条件启用: {weekly_conditions_enabled}，周期: {timeframe}")

            periods_per_year = 252 if timeframe == "daily" else 52
            is_weekly_mode = timeframe == "weekly"

            # 周线交易模式下，不再做日线+周线分层过滤
            if is_weekly_mode:
                weekly_conditions_enabled = False
            
            # 初始化变量
            position = 0  # 持仓数量
            cash = initial_capital  # 现金
            equity_curve = []  # 权益曲线
            trades = []  # 交易记录
            buy_dates = []  # 买入日期列表
            sell_dates = []  # 卖出日期列表
            holding_days = 0  # 持有天数
            buy_date_for_holding = None  # 买入日期（用于计算持有天数）
            
            # 确保数据按日期排序
            data = data.sort_values('date').reset_index(drop=True)
            
            if len(data) < 2:
                logger.warning("数据不足，无法执行回测")
                return None
            
            # 加载周线数据（如果启用周线条件）
            weekly_data = None
            if weekly_conditions_enabled and weekly_conditions:
                try:
                    from weekly_data_manager import get_weekly_data_manager
                    weekly_manager = get_weekly_data_manager()
                    
                    # 从数据中获取指数信息
                    if 'index_code' in data.columns and len(data) > 0:
                        index_code = data['index_code'].iloc[0]
                        index_name = data.get('index_name', {}).iloc[0] if 'index_name' in data.columns else None
                        logger.debug(f"成功获取指数信息: {index_code} - {index_name}")
                    else:
                        # 数据中缺少指数代码信息，无法加载周线数据
                        logger.warning("数据中缺少index_code，无法加载周线数据，禁用周线条件")
                        index_code = None
                        index_name = None
                        weekly_conditions_enabled = False
                    
                    if index_code:
                        # 获取数据的日期范围
                        start_date = data['date'].min().strftime('%Y-%m-%d')
                        end_date = data['date'].max().strftime('%Y-%m-%d')
                        
                        # 加载周线数据
                        weekly_data = weekly_manager.load_weekly_data(
                            index_code, index_name, start_date, end_date, use_indicators=True
                        )
                        
                        if weekly_data is not None:
                            logger.info(f"成功加载周线数据，数据行数: {len(weekly_data)}")
                            # 对齐周线数据到日线数据
                            data = weekly_manager.align_daily_weekly_data(data, weekly_data)
                        else:
                            logger.warning(f"无法加载指数 {index_code} 的周线数据")
                            weekly_conditions_enabled = False
                    else:
                        weekly_conditions_enabled = False
                
                except Exception as e:
                    logger.error(f"加载周线数据时出错: {e}")
                    weekly_conditions_enabled = False
            
            # 获取执行价格：默认当日收盘，若启用则用次日开盘（若存在且有效）
            def _get_execution_price(next_row, fallback_price):
                if use_next_open and next_row is not None:
                    try:
                        next_open = next_row.get('open', None)
                    except Exception:
                        next_open = None
                    if next_open is not None and not pd.isna(next_open) and next_open > 0:
                        return next_open
                return fallback_price

            # 执行回测主循环
            for i in range(1, len(data)):
                row = data.iloc[i]
                prev_row = data.iloc[i-1]
                next_row = data.iloc[i+1] if i + 1 < len(data) else None
                
                date = row['date']
                close_price = row['close']
                
                # 计算持有天数
                if buy_date_for_holding is not None:
                    if is_weekly_mode:
                        holding_days = holding_days + 1  # 以bar为单位计数
                    else:
                        holding_days = (date - buy_date_for_holding).days
                
                # 更新权益曲线
                current_portfolio = cash + (position * close_price if position > 0 else 0)
                daily_return = (current_portfolio / equity_curve[-1]['portfolio_value'] - 1) if equity_curve else 0
                cum_return = (current_portfolio / initial_capital - 1)

                # 更新当前持仓的最大收益率
                if position > 0 and trades:
                    current_value = position * close_price
                    potential_commission = current_value * commission_rate
                    current_cost = trades[-1].get('cost', 0)
                    if current_cost > 0:
                        current_profit = current_value - potential_commission - current_cost
                        current_return = current_profit / current_cost
                        prev_max_return = trades[-1].get('max_return', 0.0)
                        if current_return > prev_max_return:
                            trades[-1]['max_return'] = current_return
                
                equity_curve.append({
                    'date': date,
                    'portfolio_value': current_portfolio,
                    'daily_return': daily_return,
                    'cum_return': cum_return,
                    'position': position,
                    'cash': cash,
                    'price': close_price
                })
                
                # 检查卖出条件（如果有持仓）
                if position > 0:
                    for condition in sell_conditions:
                        if self._check_condition(row, prev_row, condition, holding_days):
                            # 执行卖出
                            sell_price = _get_execution_price(next_row, close_price)
                            sell_value = position * sell_price
                            commission = sell_value * commission_rate
                            cash += sell_value - commission
                            
                            # 计算交易收益
                            if trades:  # 确保有买入记录
                                trade_profit = sell_value - commission - trades[-1]['cost']
                                trade_return = trade_profit / trades[-1]['cost']
                                prev_max_return = trades[-1].get('max_return', 0.0)
                                if trade_return > prev_max_return:
                                    trades[-1]['max_return'] = trade_return
                                
                                # 更新最后一笔交易记录
                                trades[-1].update({
                                    'sell_date': date,
                                    'sell_price': sell_price,
                                    'sell_value': sell_value,
                                    'sell_commission': commission,
                                    'profit': trade_profit,
                                    'return': trade_return
                                })
                            
                            sell_dates.append(date)
                            position = 0
                            # 重置持有天数相关变量
                            holding_days = 0
                            buy_date_for_holding = None
                            
                            date_str = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)
                            logger.debug(f"卖出信号 {date_str}: 价格={sell_price}, 金额={sell_value:.2f}")
                            break
                
                # 检查买入条件（如果没有持仓）
                elif position == 0:
                    # 第一层：检查周线条件（如果启用）
                    weekly_conditions_met = True
                    if weekly_conditions_enabled and weekly_conditions:
                        for condition in weekly_conditions:
                            if not self._check_weekly_condition(row, prev_row, condition):
                                weekly_conditions_met = False
                                break
                    
                    # 第二层：只有周线条件满足时才检查日线买入条件
                    if weekly_conditions_met:
                        daily_conditions_met = True
                        for condition in buy_conditions:
                            if not self._check_condition(row, prev_row, condition, holding_days):
                                daily_conditions_met = False
                                break
                        
                        # 只有所有条件都满足才执行买入
                        if daily_conditions_met and buy_conditions:
                            # 计算可买入股数
                            available_cash = cash * position_size
                            buy_price = _get_execution_price(next_row, close_price)
                            if buy_price <= 0 or pd.isna(buy_price):
                                logger.warning(f"买入信号 {date_str}: 开盘价无效，使用收盘价 {close_price}")
                                buy_price = close_price
                            max_shares = int(available_cash * 0.99 / buy_price)  # 留一点余量避免精度问题
                            
                            if max_shares > 0:
                                position = max_shares
                                buy_value = position * buy_price
                                commission = buy_value * commission_rate
                                cash -= (buy_value + commission)
                                
                                # 记录交易
                                trades.append({
                                    'buy_date': date,
                                    'buy_price': buy_price,
                                    'shares': position,
                                    'cost': buy_value + commission,
                                    'buy_value': buy_value,
                                    'buy_commission': commission,
                                    'max_return': 0.0
                                })
                                
                                buy_dates.append(date)
                                buy_date_for_holding = date
                                holding_days = 0
                                
                                date_str = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)
                                logger.debug(f"买入信号 {date_str}: 价格={buy_price}, 股数={position}, 成本={buy_value + commission:.2f}")
            
            # 如果回测结束时仍有持仓，按最后价格平仓
            if position > 0:
                last_row = data.iloc[-1]
                last_date = last_row['date']
                last_price = last_row['close']
                
                sell_value = position * last_price
                commission = sell_value * commission_rate
                cash += sell_value - commission
                
                if trades:  # 确保有买入记录
                    trade_profit = sell_value - commission - trades[-1]['cost']
                    trade_return = trade_profit / trades[-1]['cost']
                    prev_max_return = trades[-1].get('max_return', 0.0)
                    if trade_return > prev_max_return:
                        trades[-1]['max_return'] = trade_return
                    
                    trades[-1].update({
                        'sell_date': last_date,
                        'sell_price': last_price,
                        'sell_value': sell_value,
                        'sell_commission': commission,
                        'profit': trade_profit,
                        'return': trade_return
                    })
                    
                    sell_dates.append(last_date)
                
                position = 0
            
            # 计算回测统计数据
            total_trades = len(trades)
            winning_trades = sum(1 for trade in trades if trade.get('profit', 0) > 0)
            
            final_portfolio = cash
            total_return = (final_portfolio - initial_capital) / initial_capital
            
            # 计算交易统计信息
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
            
            # 计算年化收益率
            try:
                if equity_curve:
                    if is_weekly_mode:
                        periods = len(equity_curve)
                        if periods > 0:
                            annual_return = (1 + total_return) ** (periods_per_year / periods) - 1
                        else:
                            annual_return = 0
                    else:
                        start_date = equity_curve[0]['date']
                        end_date = equity_curve[-1]['date']
                        
                        if hasattr(start_date, 'date') and hasattr(end_date, 'date'):
                            days = (end_date - start_date).days
                        else:
                            start_date = pd.to_datetime(start_date)
                            end_date = pd.to_datetime(end_date)
                            days = (end_date - start_date).days
                        
                        if days > 0:
                            annual_return = (1 + total_return) ** (365.0 / days) - 1
                        else:
                            annual_return = 0
                else:
                    annual_return = 0
            except Exception as e:
                logger.error(f"计算年化收益率出错: {e}")
                annual_return = 0
            
            # 计算最大回撤
            max_drawdown = 0
            if equity_curve:
                portfolio_values = [d['portfolio_value'] for d in equity_curve]
                peak = portfolio_values[0]
                
                for value in portfolio_values:
                    if value > peak:
                        peak = value
                    drawdown = (peak - value) / peak
                    if drawdown > max_drawdown:
                        max_drawdown = drawdown
            
            # 计算索提诺比率
            sortino_ratio = 0
            if equity_curve:
                period_returns = [d['daily_return'] for d in equity_curve]
                if period_returns:
                    # 计算下行风险（负收益的标准差）
                    negative_returns = [r for r in period_returns if r < 0]
                    if negative_returns:
                        downside_deviation = np.std(negative_returns) * np.sqrt(periods_per_year)  # 年化
                        if downside_deviation > 0:
                            sortino_ratio = annual_return / downside_deviation
            
            logger.info(f"分层回测完成: 总交易={total_trades}, 盈利交易={winning_trades}, 总收益率={total_return*100:.2f}%")
            logger.info(f"年化收益率={annual_return*100:.2f}%, 最大回撤={max_drawdown*100:.2f}%, 索提诺比率={sortino_ratio:.2f}")
            
            # 返回结果
            return {
                'equity_curve': equity_curve,
                'trades': trades,
                'buy_dates': buy_dates,
                'sell_dates': sell_dates,
                'initial_capital': initial_capital,
                'final_portfolio': final_portfolio,
                'total_return': total_return,
                'annual_return': annual_return,
                'max_drawdown': max_drawdown,
                'sortino_ratio': sortino_ratio,
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'win_rate': winning_trades / total_trades if total_trades > 0 else 0,
                'trade_stats': trade_stats,
                'strategy_name': '分层决策策略' if weekly_conditions_enabled else ('周线策略' if is_weekly_mode else '日线策略'),
                'timeframe': timeframe
            }
            
        except Exception as e:
            error_msg = f"执行分层回测时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return None
    
    def _check_weekly_condition(self, row, prev_row, condition):
        """
        检查周线条件
        
        Args:
            row: 当前数据行（包含周线指标，以WEEKLY_前缀）
            prev_row: 前一行数据
            condition: 条件字典或字符串
            
        Returns:
            布尔值，表示条件是否满足
        """
        try:
            # 处理字典格式的条件
            if isinstance(condition, dict):
                indicator1 = condition.get('indicator1', '')
                condition_type = condition.get('condition_type', '')
                indicator2_or_value = condition.get('indicator2_or_value', '')
                is_value = condition.get('is_value', False)
            else:
                # 处理字符串格式的条件（向后兼容）
                condition = condition.strip()
                # 这里需要解析字符串格式的条件
                # 为简化，我们主要处理字典格式
                logger.warning(f"收到字符串格式的周线条件: {condition}")
                return True
            
            # 验证条件类型
            if condition_type not in ['大于', '小于', '大于等于', '小于等于', '等于', '不等于', '增加', '减少']:
                logger.warning(f"未识别的周线条件类型: {condition_type}")
                return False
            
            if condition_type in ['增加', '减少']:
                # 对于增加/减少条件，只需要一个指标
                indicator = indicator1
                
                # 确保周线指标有WEEKLY_前缀
                if not indicator.startswith('WEEKLY_'):
                    indicator = f"WEEKLY_{indicator}"
                
                if indicator not in row or indicator not in prev_row:
                    logger.debug(f"周线指标不存在: {indicator}，跳过此条件")
                    return True  # 如果周线指标不存在，跳过此条件而不是阻止买入
                
                current_val = row[indicator]
                prev_val = prev_row[indicator]
                
                if pd.isna(current_val) or pd.isna(prev_val):
                    return False
                
                if condition_type == '增加':
                    return current_val > prev_val
                else:  # '减少'
                    return current_val < prev_val
            
            else:
                # 对于其他条件，需要两个值进行比较
                left_part = indicator1
                
                # 确保周线指标有WEEKLY_前缀
                if not left_part.startswith('WEEKLY_'):
                    left_part = f"WEEKLY_{left_part}"
                
                if left_part not in row:
                    logger.debug(f"周线指标不存在: {left_part}，跳过此条件")
                    return True  # 如果周线指标不存在，跳过此条件而不是阻止买入
                
                left_val = row[left_part]
                
                if pd.isna(left_val):
                    return False
                
                # 判断右边是数值还是指标
                if is_value:
                    # 右边是数值
                    try:
                        right_val = float(indicator2_or_value)
                    except ValueError:
                        logger.warning(f"无法解析周线条件中的数值: {indicator2_or_value}")
                        return False
                else:
                    # 右边是指标
                    right_part = indicator2_or_value
                    if not right_part.startswith('WEEKLY_'):
                        right_part = f"WEEKLY_{right_part}"
                    
                    if right_part not in row:
                        logger.debug(f"周线指标不存在: {right_part}，跳过此条件")
                        return True  # 如果周线指标不存在，跳过此条件而不是阻止买入
                    
                    right_val = row[right_part]
                    
                    if pd.isna(right_val):
                        return False
                
                # 执行比较
                if condition_type == '大于':
                    return left_val > right_val
                elif condition_type == '小于':
                    return left_val < right_val
                elif condition_type == '大于等于':
                    return left_val >= right_val
                elif condition_type == '小于等于':
                    return left_val <= right_val
                elif condition_type == '等于':
                    return abs(left_val - right_val) < 1e-10  # 浮点数相等比较
                elif condition_type == '不等于':
                    return abs(left_val - right_val) >= 1e-10  # 浮点数不相等比较
                
            return False
            
        except Exception as e:
            logger.error(f"检查周线条件时出错 {condition}: {str(e)}")
            return False

if __name__ == "__main__":
    app = QApplication(sys.argv)
    ui = BacktestUI()
    ui.show()
    sys.exit(app.exec())
