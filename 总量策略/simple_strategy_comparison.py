#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化策略对比UI - 专门用于保证盈利策略优化对比

功能：
1. 固化的策略配置 - 无需用户设置条件
2. 专注于策略A(保证盈利) vs 策略B(优化保证盈利)的对比
3. 简洁的界面 - 仅选择股票和查看结果
4. 自动运行对比分析

作者: AI Assistant
创建日期: 2025年
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime
import concurrent.futures
from pathlib import Path

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 添加日志控制标志，避免在多进程环境下重复打印
_performance_optimization_logged = False
_ultra_fast_engine_logged = False

# 导入性能优化模块
try:
    from performance_optimizer import (
        BacktestPerformanceOptimizer, 
        MemoryMonitor, 
        ChartOptimizer, 
        DataFrameOptimizer,
        create_optimized_executor_manager,
        PERFORMANCE_CONFIG
    )
    from performance_monitor import (
        RealTimePerformanceMonitor,
        PerformanceDiagnostics,
        create_performance_monitor_for_backtest
    )
    PERFORMANCE_OPTIMIZATION_AVAILABLE = True
    # 只在主进程中打印一次
    if not _performance_optimization_logged:
        logger.info("性能优化模块加载成功")
        _performance_optimization_logged = True
except ImportError as e:
    if not _performance_optimization_logged:
        logger.warning(f"性能优化模块未找到: {e}，将使用标准模式")
        _performance_optimization_logged = True
    PERFORMANCE_OPTIMIZATION_AVAILABLE = False

# 导入超高性能回测引擎
try:
    from ultra_fast_backtest_engine import (
        enable_ultra_fast_mode, 
        check_indicators_ready,
        get_ultra_fast_engine
    )
    ULTRA_FAST_ENGINE_AVAILABLE = True
    # 只在主进程中打印一次
    if not _ultra_fast_engine_logged:
        logger.info("🚀 超高性能回测引擎可用")
        _ultra_fast_engine_logged = True
except ImportError as e:
    ULTRA_FAST_ENGINE_AVAILABLE = False
    if not _ultra_fast_engine_logged:
        logger.warning(f"超高性能回测引擎不可用: {e}")
        _ultra_fast_engine_logged = True

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QLineEdit, QGroupBox, QComboBox, QFrame,
    QTableWidget, QTableWidgetItem, QMessageBox, QCheckBox,
    QProgressDialog, QFileDialog, QGridLayout, QTabWidget,
    QScrollArea, QHeaderView, QComboBox, QSplitter, QDialog,
    QTextEdit, QWidget
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QEventLoop
from PyQt6.QtGui import QFont, QBrush, QColor

# 导入回测相关模块
from multi_stock_backtest_ui import _run_single_stock_backtest_task
from strategy_comparison_analyzer import StrategyComparisonAnalyzer
from simple_backtest_ui import BacktestSystem
from utils.market_indicators import MarketIndicators


class NumericTableWidgetItem(QTableWidgetItem):
    """支持数值排序的表格项"""
    def __init__(self, text, numeric_value=None):
        super().__init__(text)
        if numeric_value is not None:
            self.setData(Qt.ItemDataRole.UserRole, numeric_value)
    
    def __lt__(self, other):
        """重写比较方法，用于排序"""
        # 优先使用UserRole中的数值数据
        self_data = self.data(Qt.ItemDataRole.UserRole)
        other_data = other.data(Qt.ItemDataRole.UserRole)
        
        if self_data is not None and other_data is not None:
            try:
                return float(self_data) < float(other_data)
            except (ValueError, TypeError):
                pass
        
        # 回退到文本比较
        return super().__lt__(other)


class SimpleStrategyComparisonUI(QMainWindow):
    """简化的策略对比UI - 专门用于保证盈利策略优化对比"""
    
    def __init__(self, data_dir="data"):
        super().__init__()
        self.data_dir = data_dir
        
        # 初始化高性能日志配置
        self.original_log_level = logging.getLogger().level
        self._setup_performance_logging()
        
        # 初始化性能优化组件
        if PERFORMANCE_OPTIMIZATION_AVAILABLE:
            self.performance_optimizer = BacktestPerformanceOptimizer(
                max_memory_mb=PERFORMANCE_CONFIG['max_memory_mb'],
                ui_update_interval=PERFORMANCE_CONFIG['ui_update_interval']
            )
            self.performance_monitor = None  # 将在开始回测时创建
            if not _performance_optimization_logged:
                logger.info("性能优化器初始化完成")
        else:
            self.performance_optimizer = None
            self.performance_monitor = None
        
        # 初始化超高性能回测引擎
        self.ultra_fast_mode_enabled = False
        if ULTRA_FAST_ENGINE_AVAILABLE:
            try:
                # 检查技术指标是否已预计算
                if check_indicators_ready():
                    logger.info("✅ 技术指标已预计算，可启用超高性能模式")
                    self.ultra_fast_mode_available = True
                else:
                    logger.warning("⚠️ 技术指标未预计算，超高性能模式不可用")
                    logger.info("请运行: python update_indicators.py")
                    self.ultra_fast_mode_available = False
            except Exception as e:
                logger.error(f"检查超高性能模式可用性时出错: {e}")
                self.ultra_fast_mode_available = False
        else:
            self.ultra_fast_mode_available = False
        
        # 固化的策略配置
        self.setup_fixed_strategies()
        
        # 结果数据
        self.strategy_a_results = {}
        self.strategy_b_results = {}
        self.comparison_analyzer = StrategyComparisonAnalyzer()
        self.comparison_report = ""
        
        # 性能优化：添加结果缓存和数据预加载缓存
        self.backtest_cache = {}
        self.data_cache = {}  # 数据预加载缓存
        
        # 加载股票列表
        self.load_stock_data()
        
        # 初始化UI
        self.initUI()
    
    def _setup_performance_logging(self):
        """设置高性能日志配置"""
        # 创建高性能日志配置
        self.high_performance_log_level = logging.WARNING  # 回测时只显示警告和错误
        self.normal_log_level = logging.INFO  # 正常时显示所有信息
    
    def enable_high_performance_logging(self):
        """启用高性能日志模式 - 减少日志输出以提升性能"""
        logging.getLogger().setLevel(self.high_performance_log_level)
        logging.getLogger('ultra_fast_backtest_engine').setLevel(logging.ERROR)
        logging.getLogger('multi_stock_backtest_ui').setLevel(logging.ERROR)
        logging.getLogger('performance_optimizer').setLevel(logging.ERROR)
        logger.debug("🔇 已启用高性能日志模式，减少日志输出")
    
    def restore_normal_logging(self):
        """恢复正常日志模式"""
        logging.getLogger().setLevel(self.normal_log_level)
        logging.getLogger('ultra_fast_backtest_engine').setLevel(logging.INFO)
        logging.getLogger('multi_stock_backtest_ui').setLevel(logging.INFO)
        logging.getLogger('performance_optimizer').setLevel(logging.INFO)
        logger.debug("🔊 已恢复正常日志模式")
    
    def setup_fixed_strategies(self):
        """设置固化的策略配置"""
        # 策略A：保证盈利策略
        self.strategy_a_config = {
            'name': '保证盈利策略',
            'description': '传统保证盈利策略：33信号买入，盈利后卖出50%，剩余采用跟踪止盈',
            'strategy_type': 'advanced_strategy',
            'buy_conditions': [
                {'indicator1': '33信号', 'condition': '大于', 'indicator2': '', 'use_value': True, 'value': 0, 'sell_ratio': '100'}
            ],
            'buy_logic': 'OR',
            'stop_loss_conditions': [],
            'take_profit_conditions': [],
            'stop_loss_logic': 'OR',
            'take_profit_logic': 'OR'
        }
        
        # 策略B：优化保证盈利策略
        self.strategy_b_config = {
            'name': '优化保证盈利策略 (AO+ADX优化)',
            'description': '在保证盈利策略基础上，增加AO连续下降+ADX≤40的优化条件',
            'strategy_type': 'optimized_strategy',
            'buy_conditions': [
                {'indicator1': '33信号', 'condition': '大于', 'indicator2': '', 'use_value': True, 'value': 0, 'sell_ratio': '100'}
            ],
            'buy_logic': 'OR',
            'stop_loss_conditions': [],
            'take_profit_conditions': [],
            'stop_loss_logic': 'OR',
            'take_profit_logic': 'OR'
        }
        
        logger.info("策略配置已固化完成")
    
    def load_stock_data(self):
        """加载股票数据"""
        try:
            # 使用BacktestSystem加载股票列表（和原版本相同的方式）
            logger.info("正在初始化回测系统...")
            self.backtest_system = BacktestSystem()
            self.available_stocks = self.backtest_system.stock_list
            logger.info(f"通过BacktestSystem加载了 {len(self.available_stocks)} 只股票")
            
            # 使用MarketIndicators加载股票名称和行业信息
            logger.info("正在加载股票名称和行业信息...")
            self.market_indicators = MarketIndicators(self.data_dir)
            
            # 加载行业个股对应关系
            try:
                self.industry_stocks_df = self.market_indicators.load_industry_stocks()
                
                if self.industry_stocks_df is None:
                    logger.warning("MarketIndicators返回None，尝试直接加载申万行业文件")
                    
                    # 尝试直接加载行业文件
                    industry_file_paths = [
                        os.path.join(self.data_dir, "industry", "sw_industry_stocks.pkl"),
                        os.path.join("总量策略", "data", "industry", "sw_industry_stocks.pkl"),
                        os.path.join("data", "industry", "sw_industry_stocks.pkl"),
                        os.path.join(".", "data", "industry", "sw_industry_stocks.pkl")
                    ]
                    
                    for file_path in industry_file_paths:
                        if os.path.exists(file_path):
                            logger.info(f"找到行业文件: {file_path}")
                            try:
                                self.industry_stocks_df = pd.read_pickle(file_path)
                                logger.info(f"成功加载行业文件，包含 {len(self.industry_stocks_df)} 条记录")
                                break
                            except Exception as e:
                                logger.error(f"加载文件 {file_path} 失败: {e}")
                    
                    if self.industry_stocks_df is None:
                        logger.warning("未能找到或加载行业文件，创建空DataFrame")
                        self.industry_stocks_df = pd.DataFrame(columns=['代码', '名称', '行业'])
                else:
                    logger.info(f"通过MarketIndicators成功加载了行业个股对应关系，共 {len(self.industry_stocks_df)} 条记录")
                
                # 创建代码到名称和行业的映射
                self.stock_info_map = {}
                
                for _, row in self.industry_stocks_df.iterrows():
                    code = row['代码']
                    name = row['名称']
                    industry = row['行业']
                    self.stock_info_map[code] = {'name': name, 'industry': industry}
                
                logger.info(f"成功创建股票信息映射，包含 {len(self.stock_info_map)} 只股票")
                
            except Exception as e:
                logger.error(f"加载行业个股对应关系失败: {e}")
                logger.warning("将使用股票代码作为名称")
                self.stock_info_map = {}
                
                # 为可用的股票创建默认映射
                for code in self.available_stocks:
                    self.stock_info_map[code] = {'name': code, 'industry': '未知'}
                
        except Exception as e:
            logger.error(f"加载股票数据时出错: {e}")
            # 回退到默认股票列表
            self.available_stocks = [
                '000001', '000002', '000004', '000005', '000006',
                '000007', '000008', '000009', '000010', '000011'
            ]
            self.stock_info_map = {}
            for code in self.available_stocks:
                self.stock_info_map[code] = {'name': f'股票{code}', 'industry': '未知'}
            logger.warning(f"使用默认股票列表，共 {len(self.available_stocks)} 只股票")
            
    def initUI(self):
        """初始化用户界面"""
        self.setWindowTitle('保证盈利策略优化对比分析')
        self.resize(1400, 800)
        
        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QHBoxLayout(central_widget)
        
        # 左侧配置面板
        left_panel = self.create_config_panel()
        main_layout.addWidget(left_panel, 1)
        
        # 右侧结果面板
        right_panel = self.create_results_panel()
        main_layout.addWidget(right_panel, 2)
        
        # 状态栏
        self.statusBar().showMessage('准备就绪 - 选择股票后点击开始对比分析')
        
    def create_config_panel(self):
        """创建配置面板"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # 策略说明区域
        strategy_info_group = QGroupBox("策略对比说明")
        strategy_info_layout = QVBoxLayout(strategy_info_group)
        
        strategy_info_text = QTextEdit()
        strategy_info_text.setMaximumHeight(150)
        strategy_info_text.setReadOnly(True)
        strategy_info_text.setPlainText(
            "策略A（基准）：保证盈利策略\n"
            "• 买入条件：33信号触发\n"
            "• 卖出逻辑：盈利后卖出50%，剩余采用跟踪止盈\n\n"
            "策略B（优化）：优化保证盈利策略 (AO+ADX优化)\n"
            "• 买入条件：与策略A相同\n"
            "• 优化条件：买入后第一次AO连续2天下降且ADX≤40时，立即100%清仓\n"
            "• 目标：提高胜率，降低亏损，控制回撤\n\n"
            "交易成本设置：\n"
            "• 初始资金：1000万元  • 手续费：双边万分之1.5\n"
            "• 印花税：卖出万分之5  • 滑点：万分之1"
        )
        strategy_info_layout.addWidget(strategy_info_text)
        layout.addWidget(strategy_info_group)
        
        # 回测参数设置
        params_group = QGroupBox("回测参数")
        params_layout = QGridLayout(params_group)
        
        params_layout.addWidget(QLabel("开始日期:"), 0, 0)
        self.start_date_edit = QLineEdit("2020-01-02")
        params_layout.addWidget(self.start_date_edit, 0, 1)
        
        params_layout.addWidget(QLabel("结束日期:"), 0, 2)
        self.end_date_edit = QLineEdit("2024-12-31")
        params_layout.addWidget(self.end_date_edit, 0, 3)
        
        params_layout.addWidget(QLabel("初始资金:"), 1, 0)
        self.initial_capital_edit = QLineEdit("10000000")
        params_layout.addWidget(self.initial_capital_edit, 1, 1)
        
        params_layout.addWidget(QLabel("手续费率(%):"), 1, 2)
        self.commission_edit = QLineEdit("0.015")
        params_layout.addWidget(self.commission_edit, 1, 3)
        
        params_layout.addWidget(QLabel("印花税率(%):"), 2, 0)
        self.stamp_duty_edit = QLineEdit("0.05")
        params_layout.addWidget(self.stamp_duty_edit, 2, 1)
        
        params_layout.addWidget(QLabel("滑点率(%):"), 2, 2)
        self.slippage_edit = QLineEdit("0.01")
        params_layout.addWidget(self.slippage_edit, 2, 3)
        
        layout.addWidget(params_group)
        
        # 股票选择区域
        stock_group = QGroupBox("股票选择")
        stock_layout = QVBoxLayout(stock_group)
        
        # 快速选择按钮
        btn_layout = QHBoxLayout()
        select_all_btn = QPushButton("全选")
        select_all_btn.clicked.connect(self.select_all_stocks)
        btn_layout.addWidget(select_all_btn)
        
        deselect_all_btn = QPushButton("全不选")
        deselect_all_btn.clicked.connect(self.deselect_all_stocks)
        btn_layout.addWidget(deselect_all_btn)
        
        select_top300_btn = QPushButton("选择前300只")
        select_top300_btn.clicked.connect(self.select_top300_stocks)
        btn_layout.addWidget(select_top300_btn)
        
        stock_layout.addLayout(btn_layout)
        
        # 股票表格
        self.stock_table = QTableWidget()
        self.stock_table.setColumnCount(3)
        self.stock_table.setHorizontalHeaderLabels(["选择", "代码", "名称"])
        self.stock_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        
        # 填充股票数据
        self.populate_stock_table()
        
        stock_layout.addWidget(self.stock_table)
        layout.addWidget(stock_group)
        
        # 性能统计显示
        performance_group = QGroupBox("性能统计")
        performance_layout = QVBoxLayout(performance_group)
        
        self.cache_status_label = QLabel("缓存状态：0 条回测结果")
        performance_layout.addWidget(self.cache_status_label)
        
        # 性能操作按钮布局
        perf_buttons_layout = QHBoxLayout()
        
        clear_cache_btn = QPushButton("清空缓存")
        clear_cache_btn.clicked.connect(self.clear_cache)
        perf_buttons_layout.addWidget(clear_cache_btn)
        
        # 性能诊断按钮
        if PERFORMANCE_OPTIMIZATION_AVAILABLE:
            perf_diag_btn = QPushButton("性能诊断")
            perf_diag_btn.setToolTip("查看详细的性能状态和优化建议")
            perf_diag_btn.clicked.connect(self.show_performance_diagnostics)
            perf_diag_btn.setStyleSheet("""
                QPushButton {
                    background-color: #2196F3;
                    color: white;
                    border: none;
                    border-radius: 3px;
                    padding: 5px;
                }
                QPushButton:hover {
                    background-color: #1976D2;
                }
            """)
            perf_buttons_layout.addWidget(perf_diag_btn)
        
        performance_layout.addLayout(perf_buttons_layout)
        
        # 添加优化状态指示
        if PERFORMANCE_OPTIMIZATION_AVAILABLE:
            opt_status_label = QLabel("✅ 性能优化已启用")
            opt_status_label.setStyleSheet("color: green; font-weight: bold;")
        else:
            opt_status_label = QLabel("⚠️ 标准模式运行")
            opt_status_label.setStyleSheet("color: orange; font-weight: bold;")
        
        performance_layout.addWidget(opt_status_label)
        
        # 添加超高性能模式状态
        if ULTRA_FAST_ENGINE_AVAILABLE:
            if self.ultra_fast_mode_available:
                ultra_fast_label = QLabel("🚀 超高性能引擎就绪 (预计算指标可用)")
                ultra_fast_label.setStyleSheet("color: blue; font-weight: bold;")
                ultra_fast_label.setToolTip("技术指标已预计算，可启用超高性能模式\n预期性能提升：300-500%")
            else:
                ultra_fast_label = QLabel("⚠️ 超高性能引擎不可用 (需要预计算指标)")
                ultra_fast_label.setStyleSheet("color: orange; font-weight: bold;")
                ultra_fast_label.setToolTip("请先运行 update_indicators.py 预计算技术指标")
        else:
            ultra_fast_label = QLabel("💻 标准回测引擎")
            ultra_fast_label.setStyleSheet("color: gray; font-weight: bold;")
        
        performance_layout.addWidget(ultra_fast_label)
        
        layout.addWidget(performance_group)
        
        # 开始对比按钮
        start_btn = QPushButton("开始策略对比分析")
        start_btn.setMinimumHeight(50)
        start_btn.setStyleSheet("""
            QPushButton {
                font-size: 16px;
                font-weight: bold;
                background-color: #4CAF50;
                color: white;
                border: none;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        start_btn.clicked.connect(self.start_comparison)
        layout.addWidget(start_btn)
        
        layout.addStretch()
        return panel
    
    def create_sortable_table(self):
        """创建支持数值排序的表格"""
        table = QTableWidget()
        table.setSortingEnabled(True)
        table.setAlternatingRowColors(True)
        return table
    
    def populate_stock_table(self):
        """填充股票表格"""
        if not self.available_stocks:
            logger.warning("没有可用的股票数据")
            return
            
        self.stock_table.setRowCount(len(self.available_stocks))
        
        for i, stock_code in enumerate(self.available_stocks):
            # 选择框
            checkbox = QCheckBox()
            if i < 10:  # 默认选择前10只
                checkbox.setChecked(True)
            self.stock_table.setCellWidget(i, 0, checkbox)
            
            # 股票代码
            self.stock_table.setItem(i, 1, QTableWidgetItem(stock_code))
            
            # 股票名称 - 优先使用真实名称，如果没有就用代码
            stock_info = self.stock_info_map.get(stock_code, {})
            stock_name = stock_info.get('name', stock_code)
            
            # 如果名称为空或None，使用股票代码
            if not stock_name or stock_name == stock_code:
                stock_name = f"股票{stock_code}"
            
            self.stock_table.setItem(i, 2, QTableWidgetItem(stock_name))
        
        self.stock_table.resizeColumnsToContents()
        logger.info(f"股票表格已填充，共 {len(self.available_stocks)} 只股票")
    
    def create_results_panel(self):
        """创建结果面板"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # 创建选项卡
        results_tabs = QTabWidget()
        
        # 对比报告选项卡
        report_widget = QWidget()
        report_layout = QVBoxLayout(report_widget)
        
        # 工具栏
        toolbar_layout = QHBoxLayout()
        export_report_btn = QPushButton("导出报告")
        export_report_btn.clicked.connect(self.export_report)
        toolbar_layout.addWidget(export_report_btn)
        
        export_csv_btn = QPushButton("导出统计CSV")
        export_csv_btn.clicked.connect(self.export_csv)
        toolbar_layout.addWidget(export_csv_btn)
        
        export_trades_btn = QPushButton("导出交易明细")
        export_trades_btn.clicked.connect(self.export_trades)
        toolbar_layout.addWidget(export_trades_btn)
        
        show_charts_btn = QPushButton("显示盈亏分布图")
        show_charts_btn.clicked.connect(self.show_pnl_distribution)
        toolbar_layout.addWidget(show_charts_btn)
        
        toolbar_layout.addStretch()
        report_layout.addLayout(toolbar_layout)
        
        # 报告文本区域
        self.report_text = QTextEdit()
        self.report_text.setFont(QFont("Consolas", 10))
        self.report_text.setPlainText("等待运行策略对比分析...")
        report_layout.addWidget(self.report_text)
        
        results_tabs.addTab(report_widget, "📊 对比报告")
        
        # 详细结果选项卡
        details_widget = QWidget()
        details_layout = QVBoxLayout(details_widget)
        
        # 添加选项卡说明
        details_info = QLabel("股票回测结果统计对比")
        details_info.setFont(QFont("Microsoft YaHei", 10, QFont.Weight.Bold))
        details_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        details_layout.addWidget(details_info)
        
        self.results_table = QTableWidget()
        details_layout.addWidget(self.results_table)
        
        results_tabs.addTab(details_widget, "📋 详细结果")
        
        # 交易明细选项卡
        trades_widget = QWidget()
        trades_layout = QVBoxLayout(trades_widget)
        
        # 标题
        trades_title = QLabel("交易记录详细对比")
        trades_title.setFont(QFont("Microsoft YaHei", 12, QFont.Weight.Bold))
        trades_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        trades_layout.addWidget(trades_title)
        
        # 创建左右分栏布局
        trades_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # 策略A交易记录
        strategy_a_widget = QWidget()
        strategy_a_layout = QVBoxLayout(strategy_a_widget)
        
        strategy_a_label = QLabel("策略A（保证盈利策略）- 交易记录")
        strategy_a_label.setFont(QFont("Microsoft YaHei", 10, QFont.Weight.Bold))
        strategy_a_label.setStyleSheet("color: #2E86AB; padding: 5px;")
        strategy_a_layout.addWidget(strategy_a_label)
        
        self.trades_table_a = self.create_sortable_table()
        strategy_a_layout.addWidget(self.trades_table_a)
        
        trades_splitter.addWidget(strategy_a_widget)
        
        # 策略B交易记录
        strategy_b_widget = QWidget()
        strategy_b_layout = QVBoxLayout(strategy_b_widget)
        
        strategy_b_label = QLabel("策略B（优化保证盈利策略）- 交易记录")
        strategy_b_label.setFont(QFont("Microsoft YaHei", 10, QFont.Weight.Bold))
        strategy_b_label.setStyleSheet("color: #A23B72; padding: 5px;")
        strategy_b_layout.addWidget(strategy_b_label)
        
        self.trades_table_b = self.create_sortable_table()
        strategy_b_layout.addWidget(self.trades_table_b)
        
        trades_splitter.addWidget(strategy_b_widget)
        
        # 设置分栏比例
        trades_splitter.setSizes([1, 1])
        trades_layout.addWidget(trades_splitter)
        
        results_tabs.addTab(trades_widget, "📈 交易明细")
        
        layout.addWidget(results_tabs)
        return panel
    
    def select_all_stocks(self):
        """全选股票"""
        for i in range(self.stock_table.rowCount()):
            checkbox = self.stock_table.cellWidget(i, 0)
            if checkbox:
                checkbox.setChecked(True)
    
    def deselect_all_stocks(self):
        """全不选股票"""
        for i in range(self.stock_table.rowCount()):
            checkbox = self.stock_table.cellWidget(i, 0)
            if checkbox:
                checkbox.setChecked(False)
    
    def select_top300_stocks(self):
        """选择前300只股票"""
        for i in range(self.stock_table.rowCount()):
            checkbox = self.stock_table.cellWidget(i, 0)
            if checkbox:
                checkbox.setChecked(i < 300)
    
    def get_selected_stocks(self):
        """获取选中的股票"""
        selected_stocks = []
        for i in range(self.stock_table.rowCount()):
            checkbox = self.stock_table.cellWidget(i, 0)
            if checkbox and checkbox.isChecked():
                stock_code = self.stock_table.item(i, 1).text()
                selected_stocks.append(stock_code)
        return selected_stocks
    
    def clear_cache(self):
        """清理缓存 - 性能优化版本"""
        try:
            # 统计清理前的状态
            backtest_cache_size = len(self.backtest_cache)
            data_cache_size = len(self.data_cache)
            
            # 性能优化：获取内存使用情况
            if PERFORMANCE_OPTIMIZATION_AVAILABLE and self.performance_optimizer:
                memory_monitor = self.performance_optimizer.memory_monitor
                memory_before = memory_monitor.get_memory_usage_mb()
                logger.info(f"清理前：回测缓存 {backtest_cache_size} 条，数据缓存 {data_cache_size} 只股票，内存使用 {memory_before:.1f}MB")
            else:
                logger.info(f"清理前：回测缓存 {backtest_cache_size} 条，数据缓存 {data_cache_size} 只股票")
            
            # 清理缓存
            self.backtest_cache.clear()
            self.data_cache.clear()
            
            # 性能优化：强制垃圾回收
            if PERFORMANCE_OPTIMIZATION_AVAILABLE and self.performance_optimizer:
                freed_memory = memory_monitor.force_garbage_collection()
                memory_after = memory_monitor.get_memory_usage_mb()
                memory_reduction = memory_before - memory_after
                
                logger.info(f"缓存清理完成：释放内存 {freed_memory:.1f}MB，"
                           f"内存使用从 {memory_before:.1f}MB 降至 {memory_after:.1f}MB，"
                           f"减少 {memory_reduction:.1f}MB")
            else:
                import gc
                gc.collect()
                logger.info("缓存清理完成，已执行垃圾回收")
            
            # 更新显示
            self.update_cache_status()
            
            # 显示清理结果
            QMessageBox.information(self, "缓存清理", 
                f"缓存清理完成！\n"
                f"已清理：\n"
                f"- 回测结果缓存：{backtest_cache_size} 条\n"
                f"- 股票数据缓存：{data_cache_size} 只股票\n"
                f"- 内存已优化释放"
            )
            
        except Exception as e:
            logger.error(f"清理缓存时出错: {e}")
            QMessageBox.warning(self, "清理失败", f"清理缓存时出错:\n{str(e)}")
    
    def update_cache_status(self):
        """更新缓存状态显示"""
        backtest_cache_size = len(self.backtest_cache)
        data_cache_size = len(self.data_cache)
        self.cache_status_label.setText(f"缓存状态：{backtest_cache_size} 条回测结果，{data_cache_size} 只股票数据")
        
        # 如果缓存过大，显示警告
        if backtest_cache_size > 1000:
            self.cache_status_label.setStyleSheet("color: orange;")
            self.cache_status_label.setText(f"缓存状态：{backtest_cache_size} 条回测结果，{data_cache_size} 只股票数据 (建议清理)")
        elif backtest_cache_size > 0 or data_cache_size > 0:
            self.cache_status_label.setStyleSheet("color: green;")
        else:
            self.cache_status_label.setStyleSheet("color: black;")
    
    def preload_stock_data(self, selected_stocks):
        """数据预加载优化：64GB大内存全量预加载策略 - 最高性能版本"""
        logger.info(f"开始高性能全量预加载 {len(selected_stocks)} 只股票的数据...")
        start_time = pd.Timestamp.now()
        
        # 【64GB内存优化】总是全部预加载以最大化性能
        stocks_to_preload = selected_stocks
        logger.info(f"64GB大内存模式：全量预加载 {len(stocks_to_preload)} 只股票")
        
        # 检查哪些数据需要加载
        stocks_to_load = [code for code in stocks_to_preload if code not in self.data_cache]
        
        if not stocks_to_load:
            logger.info("所有股票数据已在缓存中，无需预加载")
            return
        
        logger.info(f"需要加载 {len(stocks_to_load)} 只股票的新数据")
        
        # 【大内存优化】更高的并发数和更大的批次大小
        if PERFORMANCE_OPTIMIZATION_AVAILABLE and self.performance_optimizer:
            max_workers, batch_size = self.performance_optimizer.optimize_process_pool_config(len(stocks_to_load))
            # 64GB内存：使用最大并发数
            max_workers = min(max_workers * 4, 40, len(stocks_to_load))  # 更高并发
            batch_size = min(batch_size * 2, 100)  # 更大批次，减少批次切换开销
            
            # 内存监控
            memory_monitor = self.performance_optimizer.memory_monitor
            initial_memory = memory_monitor.get_memory_usage_mb()
            logger.info(f"64GB大内存预加载，初始内存: {initial_memory:.1f}MB，最大并发数: {max_workers}")
        else:
            max_workers = min(32, len(stocks_to_load), os.cpu_count() * 4)  # 标准模式也提升
            batch_size = 80  # 更大批次大小
        
        def load_single_stock_data(stock_code):
            try:
                # 使用BacktestSystem的方法加载数据
                data = self.backtest_system.load_stock_data(stock_code)
                if data is not None and not data.empty:
                    # 性能优化：优化DataFrame内存使用
                    if PERFORMANCE_OPTIMIZATION_AVAILABLE:
                        data = DataFrameOptimizer.optimize_memory_usage(data)
                    return stock_code, data
                else:
                    return stock_code, None
            except Exception as e:
                logger.warning(f"预加载股票 {stock_code} 数据失败: {e}")
                return stock_code, None
        
        # 【64GB优化】大批次高并发处理
        loaded_count = 0
        
        for i in range(0, len(stocks_to_load), batch_size):
            batch_stocks = stocks_to_load[i:i + batch_size]
            
            # 【大内存优化】宽松的内存检查，充分利用64GB内存
            if PERFORMANCE_OPTIMIZATION_AVAILABLE and self.performance_optimizer:
                current_memory = memory_monitor.get_memory_usage_mb()
                # 64GB = 65536MB，设置更高的阈值
                if current_memory > 50000:  # 50GB阈值，预留14GB给系统
                    logger.info(f"内存使用接近50GB({current_memory:.1f}MB)，执行轻量垃圾回收")
                    freed_memory = memory_monitor.force_garbage_collection()
                    logger.info(f"垃圾回收释放内存: {freed_memory:.1f}MB")
                elif current_memory > 30000:  # 30GB时记录日志
                    logger.info(f"当前内存使用: {current_memory:.1f}MB（64GB内存充足）")
            
            # 并行加载当前批次
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(load_single_stock_data, code) for code in batch_stocks]
                
                for future in concurrent.futures.as_completed(futures):
                    try:
                        stock_code, data = future.result()
                        if data is not None:
                            self.data_cache[stock_code] = data
                            loaded_count += 1
                        else:
                            logger.debug(f"股票 {stock_code} 数据加载失败或为空")
                    except Exception as e:
                        logger.error(f"处理预加载结果时出错: {e}")
            
            # 批次完成日志（降低日志频率）
            if i == 0 or (i // batch_size + 1) % 3 == 0 or i + batch_size >= len(stocks_to_load):
                progress_percent = (loaded_count / len(stocks_to_load)) * 100
                logger.info(f"预加载进度: {loaded_count}/{len(stocks_to_load)} 只股票 ({progress_percent:.1f}%)")
        
        end_time = pd.Timestamp.now()
        duration = (end_time - start_time).total_seconds()
        
        # 性能统计
        if PERFORMANCE_OPTIMIZATION_AVAILABLE and self.performance_optimizer:
            final_memory = memory_monitor.get_memory_usage_mb()
            memory_increase = final_memory - initial_memory
            logger.info(f"64GB大内存全量预加载完成：{loaded_count}/{len(stocks_to_load)} 只股票，"
                       f"耗时 {duration:.2f} 秒，内存增加 {memory_increase:.1f}MB，"
                       f"总内存使用 {final_memory:.1f}MB")
        else:
            logger.info(f"全量预加载完成：{loaded_count}/{len(stocks_to_load)} 只股票，耗时 {duration:.2f} 秒")
        
        self.update_cache_status()
    
    def start_comparison(self):
        """开始策略对比"""
        try:
            # 获取选中的股票
            selected_stocks = self.get_selected_stocks()
            if not selected_stocks:
                QMessageBox.warning(self, "选择错误", "请至少选择一只股票进行对比分析")
                return
            
            # 检查并启用超高性能模式
            if self.ultra_fast_mode_available and not self.ultra_fast_mode_enabled:
                try:
                    # 启用超高性能模式
                    original_functions = enable_ultra_fast_mode()
                    if original_functions[0] is not None:
                        self.ultra_fast_mode_enabled = True
                        logger.info("🚀 超高性能模式已启用！预期性能提升300-500%")
                        
                        # 显示性能提升提示
                        performance_improvement_msg = (
                            "🚀 超高性能模式已启用！\n\n"
                            "⚡ 性能提升预期：\n"
                            "• 回测速度提升：300-500%\n"
                            "• 利用预计算指标，避免重复计算\n"
                            "• numba JIT编译加速核心算法\n"
                            "• 向量化操作替代逐日循环\n\n"
                            f"🎯 处理 {len(selected_stocks)} 只股票预计节省大量时间！"
                        )
                        QMessageBox.information(self, "超高性能模式", performance_improvement_msg)
                    else:
                        logger.warning("启用超高性能模式失败，将使用标准模式")
                except Exception as e:
                    logger.error(f"启用超高性能模式时出错: {e}")
                    logger.info("将使用标准模式继续分析")
            
            # 【64GB内存优化】大数据处理提示和优化
            if len(selected_stocks) > 2000:
                performance_mode = "超高性能模式" if self.ultra_fast_mode_enabled else "64GB大内存模式"
                estimated_time_ultra = len(selected_stocks)*2/120  # 超高性能模式预估
                estimated_time_standard = len(selected_stocks)*2/40  # 标准64GB模式预估
                
                estimated_time = estimated_time_ultra if self.ultra_fast_mode_enabled else estimated_time_standard
                
                reply = QMessageBox.question(
                    self, "大数据处理确认", 
                    f"您选择了 {len(selected_stocks)} 只股票进行分析，这是一个大规模任务。\n\n"
                    f"🚀 当前模式：{performance_mode}\n"
                    f"⏱️ 预计处理时间：约 {estimated_time:.1f}-{estimated_time*1.5:.1f} 分钟\n\n"
                    f"🎯 性能优势：\n"
                    f"{'• 超高性能：向量化+JIT编译，300-500%提升' if self.ultra_fast_mode_enabled else '• 64GB大内存：全量预加载，最大化性能'}\n"
                    f"• 智能并发：{'最多120线程' if self.ultra_fast_mode_enabled else '最多48线程'}并行处理\n"
                    f"• 智能缓存：保持数据缓存加速分析\n\n"
                    f"是否继续？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes
                )
                if reply == QMessageBox.StandardButton.No:
                    return
                    
                # 大数据时自动清理缓存
                if len(self.backtest_cache) > 100:
                    logger.info("大数据分析前自动清理缓存...")
                    self.clear_cache()
            
            # 验证参数
            try:
                start_date = pd.to_datetime(self.start_date_edit.text())
                end_date = pd.to_datetime(self.end_date_edit.text())
                initial_capital = float(self.initial_capital_edit.text())
                commission_rate = float(self.commission_edit.text()) / 100
                stamp_duty_rate = float(self.stamp_duty_edit.text()) / 100
                slippage = float(self.slippage_edit.text()) / 100
                
                if start_date >= end_date:
                    QMessageBox.warning(self, "参数错误", "开始日期必须早于结束日期")
                    return
                    
            except (ValueError, TypeError):
                QMessageBox.warning(self, "参数错误", "请检查参数格式是否正确")
                return
            
            # 智能进度对话框，基于当前性能模式预估
            total_tasks = len(selected_stocks) * 2
            if self.ultra_fast_mode_enabled:
                estimated_speed = 120  # 超高性能模式的处理速度
                mode_description = "超高性能向量化分析"
            else:
                estimated_speed = 40   # 64GB大内存模式的处理速度
                mode_description = "64GB大内存高性能分析"
            
            estimated_time = total_tasks / estimated_speed
            
            self.progress_dialog = QProgressDialog(
                f"🚀 {mode_description}中...\n"
                f"股票数量: {len(selected_stocks)} 只\n"
                f"预计耗时: {estimated_time:.1f} 分钟\n"
                f"{'利用预计算指标 + 向量化算法' if self.ultra_fast_mode_enabled else '使用全量预加载 + 超高并发'}", 
                "取消", 0, total_tasks, self
            )
            self.progress_dialog.setWindowTitle(f"{mode_description}")
            self.progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
            self.progress_dialog.show()
            
            # 运行对比分析
            self.run_comparison_analysis(selected_stocks, start_date, end_date, initial_capital, commission_rate, stamp_duty_rate, slippage)
            
        except Exception as e:
            logger.error(f"启动对比分析时出错: {e}")
            QMessageBox.critical(self, "分析错误", f"启动分析失败:\n{str(e)}")
            if hasattr(self, 'progress_dialog'):
                self.progress_dialog.close()
    
    def run_comparison_analysis(self, selected_stocks, start_date, end_date, initial_capital, commission_rate, stamp_duty_rate, slippage):
        """运行对比分析 - 性能优化版本"""
        try:
            # 启用高性能日志模式，减少回测过程中的日志开销
            logger.info("🔇 启用高性能日志模式以提升回测性能...")
            self.enable_high_performance_logging()
            
            # 初始化性能监控
            total_tasks = len(selected_stocks) * 2  # 两个策略
            if PERFORMANCE_OPTIMIZATION_AVAILABLE and self.performance_optimizer:
                self.performance_monitor = RealTimePerformanceMonitor(max_history=500)
                self.performance_monitor.start_monitoring(total_tasks)
                print(f"启动性能监控，总任务数: {total_tasks}")  # 使用print避免被日志过滤
            
            # 性能优化：预加载所有股票数据
            print("开始数据预加载以提升性能...")  # 关键信息使用print
            self.progress_dialog.setLabelText("正在预加载股票数据...")
            QApplication.processEvents()
            self.preload_stock_data(selected_stocks)
            
            # 运行策略A
            print("开始运行策略A（保证盈利策略）")
            self.progress_dialog.setLabelText("正在运行策略A...")
            QApplication.processEvents()
            self.strategy_a_results = self.run_single_strategy(
                self.strategy_a_config, selected_stocks, 
                start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'),
                initial_capital, commission_rate, stamp_duty_rate, slippage
            )
            
            if self.progress_dialog.wasCanceled():
                if self.performance_monitor:
                    self.performance_monitor.stop_monitoring()
                self.restore_normal_logging()  # 确保恢复日志
                return
            
            # 更新性能监控进度
            if self.performance_monitor:
                self.performance_monitor.update_progress(len(selected_stocks))
            
            # 运行策略B
            print("开始运行策略B（优化保证盈利策略）")
            self.progress_dialog.setLabelText("正在运行策略B...")
            QApplication.processEvents()
            self.strategy_b_results = self.run_single_strategy(
                self.strategy_b_config, selected_stocks,
                start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'),
                initial_capital, commission_rate, stamp_duty_rate, slippage
            )
            
            if self.progress_dialog.wasCanceled():
                if self.performance_monitor:
                    self.performance_monitor.stop_monitoring()
                self.restore_normal_logging()  # 确保恢复日志
                return
            
            # 恢复正常日志模式
            self.restore_normal_logging()
            logger.info("🔊 回测完成，已恢复正常日志模式")
            
            # 关闭进度对话框
            self.progress_dialog.close()
            
            # 性能监控结束
            if self.performance_monitor:
                self.performance_monitor.stop_monitoring()
                performance_summary = self.performance_monitor.get_performance_summary()
                logger.info(f"性能监控完成，平均处理速度: {performance_summary.get('avg_processing_speed', 0):.2f}任务/秒")
            
            # 生成对比报告
            self.generate_comparison_report()
            
            # 更新UI
            self.update_results_display()
            
            # 更新缓存状态显示
            self.update_cache_status()
            
            # 性能优化：分析完成后清理预加载数据缓存以释放内存
            if PERFORMANCE_OPTIMIZATION_AVAILABLE and self.performance_optimizer:
                memory_monitor = self.performance_optimizer.memory_monitor
                memory_usage = memory_monitor.get_memory_usage_mb()
                
                data_cache_size = len(self.data_cache)
                # 【64GB内存优化】宽松的内存清理策略，充分利用大内存优势
                if memory_usage > 50000:  # 只有超过50GB才考虑清理
                    logger.info(f"64GB大内存模式，当前使用 {memory_usage:.1f}MB，保持数据缓存以优化性能")
                    # 只清理部分数据，保留最近使用的
                    if data_cache_size > 3000:  # 超过3000只股票才清理一半
                        cache_keys = list(self.data_cache.keys())
                        keys_to_remove = cache_keys[::2]  # 清理一半
                        for key in keys_to_remove:
                            del self.data_cache[key]
                        logger.info(f"部分清理缓存：从 {data_cache_size} 降至 {len(self.data_cache)} 只股票")
                        freed_memory = memory_monitor.force_garbage_collection()
                        logger.info(f"内存优化完成，释放内存: {freed_memory:.1f}MB")
                    else:
                        logger.info(f"64GB内存充足，保持 {data_cache_size} 只股票数据缓存")
                else:
                    logger.info(f"64GB内存模式运行良好，内存使用: {memory_usage:.1f}MB，保持所有缓存")
            else:
                data_cache_size = len(self.data_cache)
                # 标准模式：保守的清理策略
                if data_cache_size > 1000:  # 标准模式1000只以上才清理
                    logger.info(f"标准模式清理：{data_cache_size} 只股票数据")
                    self.data_cache.clear()
                    import gc
                    gc.collect()
                else:
                    logger.info(f"标准模式保持 {data_cache_size} 只股票数据缓存")
            
            # 显示完成消息（包含64GB内存优化的性能统计）
            backtest_cache_size = len(self.backtest_cache)
            data_cache_size = len(self.data_cache)
            success_message = (f"🎉 64GB大内存高性能分析完成！\n\n"
                             f"📊 分析统计：\n"
                             f"• 共分析了 {len(selected_stocks)} 只股票\n"
                             f"• 策略A成功回测: {len(self.strategy_a_results)} 只\n"
                             f"• 策略B成功回测: {len(self.strategy_b_results)} 只\n"
                             f"• 缓存了 {backtest_cache_size} 条回测结果\n"
                             f"• 保持了 {data_cache_size} 只股票数据缓存\n")
            
            if PERFORMANCE_OPTIMIZATION_AVAILABLE and hasattr(self, 'performance_monitor') and self.performance_monitor:
                performance_summary = self.performance_monitor.get_performance_summary()
                avg_speed = performance_summary.get('avg_processing_speed', 0)
                total_duration = performance_summary.get('total_duration', 0)
                max_memory = performance_summary.get('max_memory_mb', 0)
                
                # 计算相对于12.83任务/秒基准的提升
                speed_improvement = ((avg_speed - 12.83) / 12.83 * 100) if avg_speed > 12.83 else 0
                
                success_message += (f"\n⚡ 64GB大内存性能统计：\n"
                                  f"• 平均处理速度: {avg_speed:.2f} 任务/秒\n"
                                  f"• 相比基准提升: {speed_improvement:.1f}%\n"
                                  f"• 总耗时: {total_duration:.2f} 秒\n"
                                  f"• 峰值内存使用: {max_memory:.0f}MB / 64GB ({max_memory/65536*100:.1f}%)")
            
            success_message += "\n\n📋 请查看对比报告选项卡的详细结果"
            
            self.statusBar().showMessage(f"64GB大内存分析完成 - 缓存 {backtest_cache_size} 条结果，{data_cache_size} 只股票数据")
            QMessageBox.information(self, "高性能分析完成", success_message)
            
        except Exception as e:
            # 确保在任何情况下都恢复日志
            self.restore_normal_logging()
            logger.error(f"对比分析失败: {e}")
            if hasattr(self, 'progress_dialog'):
                self.progress_dialog.close()
            if hasattr(self, 'performance_monitor') and self.performance_monitor:
                self.performance_monitor.stop_monitoring()
            QMessageBox.critical(self, "分析失败", f"对比分析过程中出错:\n{str(e)}")
    
    def generate_cache_key(self, strategy_config, stock_code, start_date_str, end_date_str, initial_capital, commission_rate, stamp_duty_rate, slippage):
        """生成缓存键"""
        import hashlib
        key_data = f"{strategy_config['strategy_type']}_{stock_code}_{start_date_str}_{end_date_str}_{initial_capital}_{commission_rate}_{stamp_duty_rate}_{slippage}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def run_single_strategy(self, strategy_config, selected_stocks, start_date_str, end_date_str, initial_capital, commission_rate, stamp_duty_rate, slippage):
        """运行单个策略的回测 - 64GB大内存高性能版本"""
        results = {}
        completed_count = 0
        cache_hits = 0
        
        # 【64GB内存优化】最大化并发配置
        if PERFORMANCE_OPTIMIZATION_AVAILABLE and self.performance_optimizer:
            max_workers, batch_size = self.performance_optimizer.optimize_process_pool_config(len(selected_stocks))
            # 64GB内存：使用最高并发数
            if len(selected_stocks) > 2000:
                max_workers = min(max_workers * 5, 48, len(selected_stocks))  # 超大并发
                batch_size = min(batch_size, 30)  # 适中批次保证响应性
            elif len(selected_stocks) > 1000:
                max_workers = min(max_workers * 4, 40, len(selected_stocks))  # 大并发
                batch_size = min(batch_size, 40)
            else:
                max_workers = min(max_workers * 3, 32, len(selected_stocks))  # 中等并发
                batch_size = min(batch_size, 50)
            
            # 内存监控
            memory_monitor = self.performance_optimizer.memory_monitor
            initial_memory = memory_monitor.get_memory_usage_mb()
            logger.info(f"64GB大内存回测模式，初始内存: {initial_memory:.1f}MB，超高并发数: {max_workers}")
        else:
            # 标准模式也使用高并发
            max_workers = min(40, len(selected_stocks), os.cpu_count() * 4)
            batch_size = 40
        
        # 优化：检查缓存，准备任务参数
        tasks_params = []
        for stock_code in selected_stocks:
            # 生成缓存键
            cache_key = self.generate_cache_key(strategy_config, stock_code, start_date_str, end_date_str, 
                                              initial_capital, commission_rate, stamp_duty_rate, slippage)
            
            # 检查缓存
            if cache_key in self.backtest_cache:
                results[stock_code] = self.backtest_cache[cache_key]
                cache_hits += 1
                completed_count += 1
                continue
            
            # 准备回测参数，优化内存使用，添加预加载数据
            params = {
                'stock_code': stock_code,
                'cache_key': cache_key,
                'start_date_str': start_date_str,
                'end_date_str': end_date_str,
                'buy_conditions': strategy_config['buy_conditions'],
                'buy_logic': strategy_config['buy_logic'],
                'stop_loss_conditions': strategy_config['stop_loss_conditions'],
                'stop_loss_logic': strategy_config['stop_loss_logic'],
                'take_profit_conditions': strategy_config['take_profit_conditions'],
                'take_profit_logic': strategy_config['take_profit_logic'],
                'sell_conditions': strategy_config['stop_loss_conditions'] + strategy_config['take_profit_conditions'],
                'sell_combine_method': "OR (任一条件满足)",
                'strategy_type': strategy_config['strategy_type'],
                'initial_capital': initial_capital,
                'commission_rate': commission_rate,
                'slippage': slippage,
                'stamp_duty_rate': stamp_duty_rate,
                'data_dir': self.data_dir
            }
            
            # 性能优化：添加预加载数据
            if stock_code in self.data_cache:
                params['preloaded_data'] = self.data_cache[stock_code]
            
            tasks_params.append(params)
        
        if cache_hits > 0:
            logger.info(f"缓存命中 {cache_hits}/{len(selected_stocks)} 只股票，加速 {cache_hits/len(selected_stocks)*100:.1f}%")
        
        # 优化：如果没有需要处理的任务，直接返回
        if not tasks_params:
            logger.info("所有股票都命中缓存，无需回测")
            return results
        
        logger.info(f"64GB大内存超高性能模式：{max_workers} 并发线程处理 {len(tasks_params)} 个任务")
        
        # 【64GB优化】更大批次的处理，减少批次切换开销
        processed_results = 0
        total_tasks = len(tasks_params)
        
        # 64GB内存可以使用更大的批次
        if total_tasks > 3000:
            batch_size = min(batch_size, 25)  # 超大任务时保持响应性
        elif total_tasks > 1000:
            batch_size = min(batch_size, 35)
        
        for batch_start in range(0, total_tasks, batch_size):
            batch_end = min(batch_start + batch_size, total_tasks)
            batch_tasks = tasks_params[batch_start:batch_end]
            
            # 【64GB优化】宽松的内存管理策略
            if PERFORMANCE_OPTIMIZATION_AVAILABLE and self.performance_optimizer:
                current_memory = memory_monitor.get_memory_usage_mb()
                if current_memory > 55000:  # 55GB阈值，预留9GB给系统
                    logger.info(f"内存使用接近55GB({current_memory:.1f}MB)，执行轻量垃圾回收")
                    freed_memory = memory_monitor.force_garbage_collection()
                    logger.info(f"垃圾回收释放内存: {freed_memory:.1f}MB")
                elif current_memory > 40000:  # 40GB时记录日志
                    logger.info(f"当前内存使用: {current_memory:.1f}MB（64GB内存运行良好）")
                
                # 只有在极端情况下才降低并发数
                if current_memory > 60000:  # 60GB时才降低并发
                    original_max_workers = max_workers
                    max_workers = max(8, max_workers // 2)
                    logger.warning(f"内存使用超过60GB，临时降低并发数：{original_max_workers} → {max_workers}")
            
            # 【64GB优化】使用最优执行器管理
            if PERFORMANCE_OPTIMIZATION_AVAILABLE:
                executor_manager = create_optimized_executor_manager()
                with executor_manager(max_workers) as executor:
                    futures = [executor.submit(_cached_backtest_task_wrapper, params) for params in batch_tasks]
                    
                    for future in executor.as_completed():
                        if self.progress_dialog.wasCanceled():
                            executor.cancel_remaining()
                            break
                        
                        try:
                            stock_code, result_or_error, cache_key = future.result()
                            if isinstance(result_or_error, dict):
                                # 优化结果数据
                                if 'trade_log' in result_or_error and isinstance(result_or_error['trade_log'], pd.DataFrame):
                                    result_or_error['trade_log'] = DataFrameOptimizer.compress_trade_log(result_or_error['trade_log'])
                                
                                results[stock_code] = result_or_error
                                # 保存到缓存
                                if cache_key:
                                    self.backtest_cache[cache_key] = result_or_error
                            else:
                                logger.debug(f"股票 {stock_code} 回测失败: {result_or_error}")
                        except Exception as e:
                            logger.error(f"处理回测结果时出错: {e}")
                        
                        processed_results += 1
                        
                        # 更新性能监控
                        if self.performance_monitor:
                            self.performance_monitor.update_progress(processed_results)
                        
                        # 【64GB优化】更频繁的UI更新以提供更好的反馈
                        if processed_results % 25 == 0 or self.performance_optimizer.should_update_ui(processed_results, total_tasks, force=False):
                            current_progress = self.progress_dialog.value() + (processed_results - completed_count)
                            self.progress_dialog.setValue(current_progress)
                            
                            # 显示更详细的进度信息
                            if PERFORMANCE_OPTIMIZATION_AVAILABLE:
                                current_memory = memory_monitor.get_memory_usage_mb()
                                self.progress_dialog.setLabelText(f"已完成 {processed_results}/{total_tasks} 只股票回测\n内存使用: {current_memory:.0f}MB / 64GB")
                            else:
                                self.progress_dialog.setLabelText(f"已完成 {processed_results}/{total_tasks} 只股票回测")
                            
                            QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
                            self.performance_optimizer.update_ui_timestamp()
            
            else:
                # 标准模式也使用高性能配置
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [executor.submit(_cached_backtest_task_wrapper, params) for params in batch_tasks]
                    
                    for future in concurrent.futures.as_completed(futures):
                        if self.progress_dialog.wasCanceled():
                            break
                        
                        try:
                            stock_code, result_or_error, cache_key = future.result()
                            if isinstance(result_or_error, dict):
                                results[stock_code] = result_or_error
                                if cache_key:
                                    self.backtest_cache[cache_key] = result_or_error
                            else:
                                logger.debug(f"股票 {stock_code} 回测失败: {result_or_error}")
                        except Exception as e:
                            logger.error(f"处理回测结果时出错: {e}")
                        
                        processed_results += 1
                        
                        # 标准UI更新：每50个更新一次
                        if processed_results % 50 == 0 or processed_results == total_tasks:
                            current_progress = self.progress_dialog.value() + 50
                            if processed_results == total_tasks:
                                current_progress = self.progress_dialog.value() + (total_tasks - self.progress_dialog.value())
                            self.progress_dialog.setValue(current_progress)
                            self.progress_dialog.setLabelText(f"已完成 {processed_results}/{total_tasks} 只股票回测")
                            QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            
            # 【64GB优化】降低批次日志频率，减少IO开销
            batch_num = batch_start // batch_size + 1
            total_batches = (total_tasks + batch_size - 1) // batch_size
            if batch_num == 1 or batch_num % 20 == 0 or batch_num == total_batches:  # 每20个批次记录一次
                progress_percent = (processed_results / total_tasks) * 100
                logger.info(f"批次 {batch_num}/{total_batches} 完成，已处理 {processed_results}/{total_tasks} 只股票 ({progress_percent:.1f}%)")
        
        # 性能统计
        if PERFORMANCE_OPTIMIZATION_AVAILABLE and self.performance_optimizer:
            final_memory = memory_monitor.get_memory_usage_mb()
            memory_increase = final_memory - initial_memory
            logger.info(f"64GB大内存高性能回测完成，处理 {processed_results}/{total_tasks} 只股票，"
                       f"内存增加 {memory_increase:.1f}MB，总内存使用 {final_memory:.1f}MB")
        
        return results
    
    def generate_comparison_report(self):
        """生成对比报告"""
        try:
            # 【修复】重置分析器状态，确保每次都是全新的分析
            self.comparison_analyzer = StrategyComparisonAnalyzer()
            
            # 加载数据到分析器
            self.comparison_analyzer.load_strategy_results(self.strategy_a_results, 'A')
            self.comparison_analyzer.load_strategy_results(self.strategy_b_results, 'B')
            
            # 生成报告
            self.comparison_report = self.comparison_analyzer.generate_comparison_report()
            
            # 【新增】添加按行业内持有时间排名的分析
            ranking_analysis = self.analyze_by_industry_ranking()
            if ranking_analysis:
                self.comparison_report += "\n\n" + ranking_analysis
            
            # 生成盈亏分布图表
            try:
                logger.info("正在生成盈亏分布图表...")
                self.comparison_analyzer.plot_pnl_distribution()
                logger.info("盈亏分布图表生成完成")
            except ValueError as chart_error:
                # 数据相关的错误，提供更友好的提示
                if "无法提取交易收益率数据" in str(chart_error):
                    logger.warning(f"盈亏分布图表生成跳过: 当前分析的股票可能没有产生交易记录，这是正常现象")
                else:
                    logger.warning(f"盈亏分布图表生成失败: {chart_error}")
            except Exception as chart_error:
                logger.warning(f"生成盈亏分布图表失败: {chart_error}")
                # 图表生成失败不影响主要功能
            
        except Exception as e:
            logger.error(f"生成对比报告失败: {e}")
            self.comparison_report = f"生成对比报告时出错: {str(e)}"
    
    def analyze_by_industry_ranking(self):
        """按行业内持有时间排名分析策略效果 - 基于买入时排名"""
        try:
            logger.info("开始分析行业内持有时间排名与策略效果的关系（基于买入时排名）...")
            
            # 收集所有交易记录及其买入时的排名
            ranking_trades = {rank: {'strategy_a': [], 'strategy_b': []} for rank in range(1, 11)}
            processed_trades = 0
            ranking_not_found = 0
            
            # 处理策略A的交易
            for stock_code, result in self.strategy_a_results.items():
                trades_with_ranking = self.get_trades_with_buy_ranking(stock_code, result, 'A')
                processed_trades += len(trades_with_ranking)
                
                for trade_data in trades_with_ranking:
                    rank = trade_data['buy_ranking']
                    if 1 <= rank <= 10:
                        ranking_trades[rank]['strategy_a'].append(trade_data['return'])
                    else:
                        ranking_not_found += 1
            
            # 处理策略B的交易
            for stock_code, result in self.strategy_b_results.items():
                trades_with_ranking = self.get_trades_with_buy_ranking(stock_code, result, 'B')
                processed_trades += len(trades_with_ranking)
                
                for trade_data in trades_with_ranking:
                    rank = trade_data['buy_ranking']
                    if 1 <= rank <= 10:
                        ranking_trades[rank]['strategy_b'].append(trade_data['return'])
                    else:
                        ranking_not_found += 1
            
            if processed_trades == 0:
                logger.warning("未找到任何包含买入时排名的交易记录")
                return None
            
            logger.info(f"成功分析 {processed_trades} 笔交易的买入时排名，其中 {ranking_not_found} 笔无排名数据")
            
            # 生成分析报告
            analysis_lines = []
            analysis_lines.append("=" * 70)
            analysis_lines.append("        按买入时行业内持有时间排名分析策略效果")
            analysis_lines.append("=" * 70)
            analysis_lines.append("")
            analysis_lines.append("📊 验证假设：买入时排名越靠前的股票，策略效果是否越好？")
            analysis_lines.append("💡 分析逻辑：基于每笔交易买入时刻的行业排名进行分组分析")
            analysis_lines.append("")
            
            # 策略A分析
            analysis_lines.append("【策略A - 保证盈利策略】（基于买入时排名）")
            analysis_lines.append(f"{'买入时排名':<12} {'交易次数':<10} {'胜率':<10} {'平均盈利':<12} {'平均亏损':<12}")
            analysis_lines.append("-" * 70)
            
            for rank in range(1, 11):
                trades = ranking_trades[rank]['strategy_a']
                stats = self.calculate_trading_stats(trades)
                
                analysis_lines.append(
                    f"第{rank}名        {stats['total_trades']:<10} "
                    f"{stats['win_rate']:<10} {stats['avg_profit']:<12} {stats['avg_loss']:<12}"
                )
            
            analysis_lines.append("")
            
            # 策略B分析
            analysis_lines.append("【策略B - 优化保证盈利策略】（基于买入时排名）")
            analysis_lines.append(f"{'买入时排名':<12} {'交易次数':<10} {'胜率':<10} {'平均盈利':<12} {'平均亏损':<12}")
            analysis_lines.append("-" * 70)
            
            for rank in range(1, 11):
                trades = ranking_trades[rank]['strategy_b']
                stats = self.calculate_trading_stats(trades)
                
                analysis_lines.append(
                    f"第{rank}名        {stats['total_trades']:<10} "
                    f"{stats['win_rate']:<10} {stats['avg_profit']:<12} {stats['avg_loss']:<12}"
                )
            
            analysis_lines.append("")
            
            # 对比改善分析
            analysis_lines.append("【策略B相对策略A的改善情况】（按买入时排名）")
            analysis_lines.append(f"{'买入时排名':<12} {'胜率改善':<12} {'平均盈利改善':<15} {'平均亏损改善':<15}")
            analysis_lines.append("-" * 65)
            
            for rank in range(1, 11):
                a_trades = ranking_trades[rank]['strategy_a']
                b_trades = ranking_trades[rank]['strategy_b']
                a_stats = self.calculate_trading_stats(a_trades)
                b_stats = self.calculate_trading_stats(b_trades)
                
                if a_stats['total_trades'] > 0 and b_stats['total_trades'] > 0:
                    win_rate_improvement = (float(b_stats['win_rate'].rstrip('%')) - float(a_stats['win_rate'].rstrip('%')))
                    profit_improvement = (float(b_stats['avg_profit'].rstrip('%')) - float(a_stats['avg_profit'].rstrip('%')))
                    loss_improvement = (float(a_stats['avg_loss'].rstrip('%')) - float(b_stats['avg_loss'].rstrip('%')))  # 亏损减少是好事
                    
                    analysis_lines.append(
                        f"第{rank}名        {win_rate_improvement:+.1f}%         {profit_improvement:+.1f}%              {loss_improvement:+.1f}%"
                    )
                else:
                    analysis_lines.append(f"第{rank}名        无足够数据")
            
            analysis_lines.append("")
            analysis_lines.append("📈 结论分析（基于买入时排名）：")
            analysis_lines.append("• 如果买入时排名靠前的股票胜率更高，说明排名是有效的选股指标")
            analysis_lines.append("• 如果策略B在各排名层级都有改善，说明优化策略具有普适性")
            analysis_lines.append("• 重点关注买入时第1-3名股票的表现，这些是当时的优质标的")
            analysis_lines.append("• 这种分析更贴近实际投资决策：基于买入时可获得的信息进行判断")
            
            return "\n".join(analysis_lines)
            
        except Exception as e:
            logger.error(f"按买入时排名分析时出错: {e}")
            return f"\n\n=== 按买入时行业内持有时间排名分析 ===\n分析时出错: {str(e)}"
    
    def get_trades_with_buy_ranking(self, stock_code, stock_result, strategy_name):
        """获取交易记录及其买入时的排名信息"""
        trades_with_ranking = []
        
        if not stock_result:
            return trades_with_ranking
        
        # 加载股票数据获取排名信息
        try:
            if stock_code in self.data_cache:
                stock_data = self.data_cache[stock_code]
            else:
                stock_data = self.backtest_system.load_stock_data(stock_code)
            
            if stock_data is None or stock_data.empty or '行业持有时间排名' not in stock_data.columns:
                logger.debug(f"股票 {stock_code} 无排名数据")
                return trades_with_ranking
            
        except Exception as e:
            logger.debug(f"加载股票 {stock_code} 数据失败: {e}")
            return trades_with_ranking
        
        # 从trade_log提取交易记录（DataFrame格式）
        trade_log = stock_result.get('trade_log', None)
        if trade_log is not None and isinstance(trade_log, pd.DataFrame) and not trade_log.empty:
            for _, trade in trade_log.iterrows():
                buy_date = trade.get('买入日期', '')
                trade_return = trade.get('交易收益率(%)', 0)
                
                if pd.notna(trade_return) and buy_date:
                    # 获取买入时的排名
                    buy_ranking = self.get_ranking_on_date(stock_data, buy_date)
                    if buy_ranking > 0:  # 有效排名
                        trades_with_ranking.append({
                            'stock_code': stock_code,
                            'buy_date': buy_date,
                            'buy_ranking': buy_ranking,
                            'return': float(trade_return),
                            'strategy': strategy_name
                        })
        
        # 兼容：从trades字段提取（列表格式）
        trades_list = stock_result.get('trades', [])
        if isinstance(trades_list, list):
            for trade in trades_list:
                if isinstance(trade, dict):
                    buy_date = trade.get('买入日期', '')
                    trade_return = trade.get('交易收益率(%)', 0)
                    
                    if pd.notna(trade_return) and buy_date:
                        # 获取买入时的排名
                        buy_ranking = self.get_ranking_on_date(stock_data, buy_date)
                        if buy_ranking > 0:  # 有效排名
                            trades_with_ranking.append({
                                'stock_code': stock_code,
                                'buy_date': buy_date,
                                'buy_ranking': buy_ranking,
                                'return': float(trade_return),
                                'strategy': strategy_name
                            })
        
        return trades_with_ranking
    
    def get_ranking_on_date(self, stock_data, target_date):
        """获取指定日期的排名"""
        try:
            # 转换日期格式
            if isinstance(target_date, str):
                target_date = pd.to_datetime(target_date)
            
            # 检查该日期是否在数据中
            if target_date in stock_data.index:
                ranking = stock_data.loc[target_date, '行业持有时间排名']
                return int(ranking) if pd.notna(ranking) else 0
            else:
                # 如果精确日期不存在，查找最近的前一个交易日
                available_dates = stock_data.index[stock_data.index <= target_date]
                if len(available_dates) > 0:
                    nearest_date = available_dates.max()
                    ranking = stock_data.loc[nearest_date, '行业持有时间排名']
                    return int(ranking) if pd.notna(ranking) else 0
                else:
                    return 0
        except Exception as e:
            logger.debug(f"获取日期 {target_date} 排名失败: {e}")
            return 0
    
    def extract_stock_trades(self, stock_result):
        """从股票回测结果中提取交易数据"""
        trades = []
        
        if not stock_result:
            return trades
        
        # 从trade_log提取交易记录（DataFrame格式）
        trade_log = stock_result.get('trade_log', None)
        if trade_log is not None and isinstance(trade_log, pd.DataFrame) and not trade_log.empty:
            for _, trade in trade_log.iterrows():
                trade_return = trade.get('交易收益率(%)', 0)
                if pd.notna(trade_return):
                    trades.append(float(trade_return))
        
        # 兼容：从trades字段提取（列表格式）
        trades_list = stock_result.get('trades', [])
        if isinstance(trades_list, list):
            for trade in trades_list:
                if isinstance(trade, dict):
                    trade_return = trade.get('交易收益率(%)', 0)
                    if pd.notna(trade_return):
                        trades.append(float(trade_return))
        
        return trades
    
    def calculate_trading_stats(self, trades):
        """计算交易统计数据"""
        if not trades or len(trades) == 0:
            return {
                'total_trades': 0,
                'win_rate': '0.0%',
                'avg_profit': '0.0%',
                'avg_loss': '0.0%'
            }
        
        trades_array = np.array(trades)
        
        # 基本统计
        total_trades = len(trades)
        profitable_trades = trades_array[trades_array > 0]
        losing_trades = trades_array[trades_array < 0]
        
        # 胜率
        win_rate = (len(profitable_trades) / total_trades * 100) if total_trades > 0 else 0
        
        # 平均盈利（只计算盈利交易）
        avg_profit = profitable_trades.mean() if len(profitable_trades) > 0 else 0
        
        # 平均亏损（只计算亏损交易，取绝对值）
        avg_loss = abs(losing_trades.mean()) if len(losing_trades) > 0 else 0
        
        return {
            'total_trades': total_trades,
            'win_rate': f"{win_rate:.1f}%",
            'avg_profit': f"{avg_profit:.1f}%",
            'avg_loss': f"{avg_loss:.1f}%"
        }
    
    def update_results_display(self):
        """更新结果显示"""
        # 【修复】强制清空报告文本再重新设置，确保UI能够正确刷新
        self.report_text.clear()
        QApplication.processEvents()  # 强制处理UI事件
        
        # 更新报告文本
        self.report_text.setPlainText(self.comparison_report)
        
        # 更新详细结果表格
        self.update_results_table()
        
        # 更新交易记录表格
        self.update_trades_tables()
        
        # 【修复】强制刷新UI
        self.report_text.repaint()
        QApplication.processEvents()
    
    def update_results_table(self):
        """更新结果表格"""
        if not self.strategy_b_results:
            return
        
        # 设置表格
        headers = ["股票代码", "总收益率", "年化收益率", "最大回撤", "夏普比率", "交易次数", "胜率"]
        self.results_table.setColumnCount(len(headers))
        self.results_table.setHorizontalHeaderLabels(headers)
        self.results_table.setRowCount(len(self.strategy_b_results))
        
        # 填充数据
        for i, (stock_code, result) in enumerate(self.strategy_b_results.items()):
            self.results_table.setItem(i, 0, QTableWidgetItem(stock_code))
            self.results_table.setItem(i, 1, QTableWidgetItem(f"{result.get('total_return', 0):.2%}"))
            self.results_table.setItem(i, 2, QTableWidgetItem(f"{result.get('annual_return', 0):.2%}"))
            self.results_table.setItem(i, 3, QTableWidgetItem(f"{result.get('max_drawdown', 0):.2%}"))
            self.results_table.setItem(i, 4, QTableWidgetItem(f"{result.get('sharpe_ratio', 0):.2f}"))
            self.results_table.setItem(i, 5, QTableWidgetItem(str(result.get('total_trades', 0))))
            self.results_table.setItem(i, 6, QTableWidgetItem(f"{result.get('win_rate', 0):.2%}"))
        
        self.results_table.resizeColumnsToContents()
    
    def update_trades_tables(self):
        """更新交易记录表格"""
        try:
            # 更新策略A交易记录
            self.populate_trades_table(self.trades_table_a, self.strategy_a_results, "策略A")
            
            # 更新策略B交易记录
            self.populate_trades_table(self.trades_table_b, self.strategy_b_results, "策略B")
            
        except Exception as e:
            logger.error(f"更新交易记录表格失败: {e}")
    
    def populate_trades_table(self, table, strategy_results, strategy_name):
        """填充交易记录表格"""
        if not strategy_results:
            table.setRowCount(0)
            table.setColumnCount(1)
            table.setHorizontalHeaderLabels(["无交易数据"])
            return
        
        # 收集所有交易记录
        all_trades = []
        
        for stock_code, result in strategy_results.items():
            if not result:
                continue
            
            stock_name = self.stock_info_map.get(stock_code, {}).get('name', stock_code)
            
            # 从trade_log提取交易记录（DataFrame格式）
            trade_log = result.get('trade_log', None)
            if trade_log is not None and isinstance(trade_log, pd.DataFrame) and not trade_log.empty:
                for _, trade in trade_log.iterrows():
                    trade_record = {
                        '股票代码': stock_code,
                        '股票名称': stock_name,
                        '买入日期': trade.get('买入日期', ''),
                        '卖出日期': trade.get('卖出日期', ''),
                        '买入价格': trade.get('买入价格', 0),
                        '卖出价格': trade.get('卖出价格', 0),
                        '交易收益率(%)': trade.get('交易收益率(%)', 0),
                        '保盈天数': trade.get('保盈天数', 0),
                        '清仓天数': trade.get('清仓天数', 0),
                        '最大浮盈(%)': trade.get('最大浮盈(%)', 0),
                        '交易回撤(%)': trade.get('交易回撤(%)', 0),
                        '卖出原因': trade.get('卖出原因', '')
                    }
                    all_trades.append(trade_record)
            
            # 兼容：从trades字段提取（列表格式）
            trades = result.get('trades', [])
            if isinstance(trades, list):
                for trade in trades:
                    if isinstance(trade, dict):
                        trade_record = {
                            '股票代码': stock_code,
                            '股票名称': stock_name,
                            '买入日期': trade.get('买入日期', ''),
                            '卖出日期': trade.get('卖出日期', ''),
                            '买入价格': trade.get('买入价格', 0),
                            '卖出价格': trade.get('卖出价格', 0),
                            '交易收益率(%)': trade.get('交易收益率(%)', 0),
                            '保盈天数': trade.get('保盈天数', 0),
                            '清仓天数': trade.get('清仓天数', 0),
                            '最大浮盈(%)': trade.get('最大浮盈(%)', 0),
                            '交易回撤(%)': trade.get('交易回撤(%)', 0),
                            '卖出原因': trade.get('卖出原因', '')
                        }
                        all_trades.append(trade_record)
        
        if not all_trades:
            table.setRowCount(1)
            table.setColumnCount(1)
            table.setHorizontalHeaderLabels([f"{strategy_name} - 无交易记录"])
            table.setItem(0, 0, QTableWidgetItem("分析完成，但没有产生交易记录"))
            return
        
        # 设置表格
        headers = ['股票代码', '股票名称', '买入日期', '卖出日期', '买入价格', '卖出价格', 
                  '交易收益率(%)', '保盈天数', '清仓天数', '最大浮盈(%)', '交易回撤(%)', '卖出原因']
        
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setRowCount(len(all_trades))
        
        # 填充数据
        for i, trade in enumerate(all_trades):
            for j, header in enumerate(headers):
                value = trade.get(header, '')
                
                # 格式化数据显示
                if header in ['买入价格', '卖出价格']:
                    if isinstance(value, (int, float)) and value != 0:
                        display_value = f"{value:.2f}"
                        item = NumericTableWidgetItem(display_value, float(value))
                    else:
                        display_value = str(value)
                        item = QTableWidgetItem(display_value)
                elif header in ['交易收益率(%)', '最大浮盈(%)', '交易回撤(%)']:
                    if isinstance(value, (int, float)):
                        display_value = f"{value:.2f}%"
                        item = NumericTableWidgetItem(display_value, float(value))
                    else:
                        display_value = str(value)
                        item = QTableWidgetItem(display_value)
                elif header in ['保盈天数', '清仓天数']:
                    if isinstance(value, (int, float)):
                        display_value = f"{int(value)}"
                        item = NumericTableWidgetItem(display_value, int(value))
                    else:
                        display_value = str(value)
                        item = QTableWidgetItem(display_value)
                else:
                    display_value = str(value)
                    item = QTableWidgetItem(display_value)
                
                # 根据收益率设置颜色
                if header == '交易收益率(%)' and isinstance(value, (int, float)):
                    if value > 0:
                        # 盈利显示红色
                        item.setForeground(QBrush(QColor(220, 20, 60)))  # 深红色
                        font = QFont()
                        font.setBold(True)
                        item.setFont(font)
                    elif value < 0:
                        # 亏损显示绿色
                        item.setForeground(QBrush(QColor(34, 139, 34)))  # 森林绿
                        font = QFont()
                        font.setBold(True)
                        item.setFont(font)
                
                table.setItem(i, j, item)
        
        # 调整列宽
        table.resizeColumnsToContents()
        
        # 设置表头
        header = table.horizontalHeader()
        header.setSortIndicatorShown(True)
        header.setSectionsClickable(True)
        
        logger.info(f"{strategy_name} 交易记录表格更新完成，共 {len(all_trades)} 条交易记录")


    def export_report(self):
        """导出报告"""
        if not self.comparison_report:
            QMessageBox.warning(self, "导出失败", "没有可导出的报告")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存对比报告",
            f"策略对比报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            "文本文件 (*.txt)"
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(self.comparison_report)
                QMessageBox.information(self, "导出成功", f"报告已保存至:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "导出失败", f"保存失败:\n{str(e)}")
    
    def export_csv(self):
        """导出CSV数据"""
        if not self.strategy_a_results or not self.strategy_b_results:
            QMessageBox.warning(self, "导出失败", "没有可导出的数据")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存CSV数据",
            f"策略对比数据_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "CSV文件 (*.csv)"
        )
        
        if file_path:
            try:
                # 创建对比数据表
                data_rows = []
                for stock_code in set(self.strategy_a_results.keys()) & set(self.strategy_b_results.keys()):
                    a_result = self.strategy_a_results[stock_code]
                    b_result = self.strategy_b_results[stock_code]
                    
                    data_rows.append({
                        '股票代码': stock_code,
                        '策略A_总收益率': a_result.get('total_return', 0),
                        '策略A_胜率': a_result.get('win_rate', 0),
                        '策略A_最大回撤': a_result.get('max_drawdown', 0),
                        '策略B_总收益率': b_result.get('total_return', 0),
                        '策略B_胜率': b_result.get('win_rate', 0),
                        '策略B_最大回撤': b_result.get('max_drawdown', 0),
                        '胜率改善': b_result.get('win_rate', 0) - a_result.get('win_rate', 0),
                        '回撤改善': a_result.get('max_drawdown', 0) - b_result.get('max_drawdown', 0)
                    })
                
                df = pd.DataFrame(data_rows)
                df.to_csv(file_path, index=False, encoding='utf-8-sig')
                QMessageBox.information(self, "导出成功", f"数据已保存至:\n{file_path}")
                
            except Exception as e:
                QMessageBox.critical(self, "导出失败", f"保存失败:\n{str(e)}")

    def export_trades(self):
        """导出交易明细对比数据"""
        if not self.strategy_a_results or not self.strategy_b_results:
            QMessageBox.warning(self, "导出失败", "没有可导出的交易数据")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存交易明细",
            f"策略对比交易明细_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            "Excel文件 (*.xlsx)"
        )
        
        if file_path:
            try:
                # 创建Excel写入器
                try:
                    with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
                        # 策略A交易明细
                        trades_a = self.extract_all_trades(self.strategy_a_results, "策略A")
                        if trades_a:
                            df_a = pd.DataFrame(trades_a)
                            df_a.to_excel(writer, sheet_name='策略A交易明细', index=False)
                        
                        # 策略B交易明细
                        trades_b = self.extract_all_trades(self.strategy_b_results, "策略B")
                        if trades_b:
                            df_b = pd.DataFrame(trades_b)
                            df_b.to_excel(writer, sheet_name='策略B交易明细', index=False)
                        
                        # 对比汇总
                        summary_data = self.create_trades_summary()
                        if summary_data:
                            df_summary = pd.DataFrame(summary_data)
                            df_summary.to_excel(writer, sheet_name='交易汇总对比', index=False)
                    
                    QMessageBox.information(self, "导出成功", f"交易明细已保存至:\n{file_path}")
                
                except ImportError:
                    # 如果openpyxl不可用，回退到CSV导出
                    csv_path = file_path.replace('.xlsx', '.csv')
                    trades_a = self.extract_all_trades(self.strategy_a_results, "策略A")
                    trades_b = self.extract_all_trades(self.strategy_b_results, "策略B")
                    
                    if trades_a or trades_b:
                        all_trades = trades_a + trades_b
                        df_all = pd.DataFrame(all_trades)
                        df_all.to_csv(csv_path, index=False, encoding='utf-8-sig')
                        QMessageBox.information(self, "导出成功", f"交易明细已保存至CSV格式:\n{csv_path}")
                    else:
                        QMessageBox.warning(self, "导出失败", "没有交易数据可导出")
                
            except Exception as e:
                QMessageBox.critical(self, "导出失败", f"保存失败:\n{str(e)}")
    
    def extract_all_trades(self, strategy_results, strategy_name):
        """提取策略的所有交易记录"""
        all_trades = []
        
        for stock_code, result in strategy_results.items():
            if not result:
                continue
            
            stock_name = self.stock_info_map.get(stock_code, {}).get('name', stock_code)
            industry = self.stock_info_map.get(stock_code, {}).get('industry', '未知')
            
            # 从trade_log提取交易记录
            trade_log = result.get('trade_log', None)
            if trade_log is not None and isinstance(trade_log, pd.DataFrame) and not trade_log.empty:
                for _, trade in trade_log.iterrows():
                    trade_record = {
                        '策略名称': strategy_name,
                        '股票代码': stock_code,
                        '股票名称': stock_name,
                        '所属行业': industry,
                        '买入日期': trade.get('买入日期', ''),
                        '卖出日期': trade.get('卖出日期', ''),
                        '买入价格': trade.get('买入价格', 0),
                        '卖出价格': trade.get('卖出价格', 0),
                        '交易收益率(%)': trade.get('交易收益率(%)', 0),
                        '保盈天数': trade.get('保盈天数', 0),
                        '清仓天数': trade.get('清仓天数', 0),
                        '最大浮盈(%)': trade.get('最大浮盈(%)', 0),
                        '交易回撤(%)': trade.get('交易回撤(%)', 0),
                        '最大本金亏损幅度(%)': trade.get('最大本金亏损幅度(%)', 0),
                        '卖出原因': trade.get('卖出原因', ''),
                        '保证盈利价格': trade.get('保证盈利价格', 0)
                    }
                    all_trades.append(trade_record)
        
        return all_trades
    
    def create_trades_summary(self):
        """生成交易统计摘要"""
        if not hasattr(self, 'strategy_results') or not self.strategy_results:
            return "暂无交易数据"
        
        # 【增强】支持多种字段名格式
        possible_return_fields = [
            '交易收益率(%)',  # 标准字段名
            '收益率',         # 压缩后可能的字段名
            '收益',           # 简化字段名
            'return_pct',     # 英文字段名
            'trade_return',   # 英文交易收益
            'profit_rate'     # 盈利率
        ]
        
        def extract_trade_data_robust(results_data):
            """健壮的交易数据提取"""
            all_trades = []
            
            for stock_code, result in results_data.items():
                if not result:
                    continue
                
                # 优先从 trade_log (DataFrame) 提取
                trade_log = result.get('trade_log', None)
                if trade_log is not None and isinstance(trade_log, pd.DataFrame) and not trade_log.empty:
                    # 查找收益率字段
                    return_field = None
                    for field in possible_return_fields:
                        if field in trade_log.columns:
                            return_field = field
                            break
                    
                    if return_field:
                        try:
                            # 将DataFrame转换为字典列表
                            for _, row in trade_log.iterrows():
                                trade_dict = {
                                    '股票代码': stock_code,
                                    '交易收益率(%)': row.get(return_field, 0),
                                    '买入日期': row.get('买入日期', ''),
                                    '卖出日期': row.get('卖出日期', ''),
                                    '持仓天数': row.get('持仓天数', 0),
                                }
                                all_trades.append(trade_dict)
                            continue
                        except Exception as e:
                            logger.debug(f"从DataFrame提取 {stock_code} 数据失败: {e}")
                
                # 兼容：从 trades (列表) 提取
                trades = result.get('trades', [])
                if isinstance(trades, list):
                    for trade in trades:
                        if isinstance(trade, dict):
                            # 查找收益率字段
                            return_value = None
                            for field in possible_return_fields:
                                if field in trade:
                                    return_value = trade[field]
                                    break
                            
                            if return_value is not None:
                                trade_dict = {
                                    '股票代码': trade.get('股票代码', stock_code),
                                    '交易收益率(%)': return_value,
                                    '买入日期': trade.get('买入日期', ''),
                                    '卖出日期': trade.get('卖出日期', ''),
                                    '持仓天数': trade.get('持仓天数', 0),
                                }
                                all_trades.append(trade_dict)
            
            return all_trades
        
        # 提取两个策略的交易数据
        strategy_a_data = self.strategy_results.get('策略A（优化前）', {})
        strategy_b_data = self.strategy_results.get('策略B（优化后）', {})
        
        trades_a = extract_trade_data_robust(strategy_a_data)
        trades_b = extract_trade_data_robust(strategy_b_data)
        
        # 【日志】输出提取统计
        logger.info(f"交易数据提取完成 - 策略A: {len(trades_a)}条, 策略B: {len(trades_b)}条")
        
        if len(trades_a) == 0 and len(trades_b) == 0:
            logger.warning("未能提取到任何交易数据，可能是数据格式问题")
            # 【调试】输出数据结构信息
            if strategy_a_data:
                sample_stock = list(strategy_a_data.keys())[0]
                sample_result = strategy_a_data[sample_stock]
                logger.debug(f"策略A样本数据结构 ({sample_stock}): {list(sample_result.keys()) if isinstance(sample_result, dict) else type(sample_result)}")
                if isinstance(sample_result, dict) and 'trade_log' in sample_result:
                    trade_log = sample_result['trade_log']
                    if isinstance(trade_log, pd.DataFrame):
                        logger.debug(f"  trade_log字段: {list(trade_log.columns)}")
        
        # 转换为DataFrame进行统计
        df_a = pd.DataFrame(trades_a) if trades_a else pd.DataFrame()
        df_b = pd.DataFrame(trades_b) if trades_b else pd.DataFrame()
        
        # 生成统计摘要
        summary = {
            '策略A统计': {
                '总交易次数': len(df_a),
                '盈利交易次数': len(df_a[df_a['交易收益率(%)'] > 0]) if not df_a.empty else 0,
                '亏损交易次数': len(df_a[df_a['交易收益率(%)'] < 0]) if not df_a.empty else 0,
                '胜率(%)': len(df_a[df_a['交易收益率(%)'] > 0]) / len(df_a) * 100 if len(df_a) > 0 else 0,
                '平均收益率(%)': df_a['交易收益率(%)'].mean() if not df_a.empty else 0,
                '最大单笔盈利(%)': df_a['交易收益率(%)'].max() if not df_a.empty else 0,
                '最大单笔亏损(%)': df_a['交易收益率(%)'].min() if not df_a.empty else 0,
            },
            '策略B统计': {
                '总交易次数': len(df_b),
                '盈利交易次数': len(df_b[df_b['交易收益率(%)'] > 0]) if not df_b.empty else 0,
                '亏损交易次数': len(df_b[df_b['交易收益率(%)'] < 0]) if not df_b.empty else 0,
                '胜率(%)': len(df_b[df_b['交易收益率(%)'] > 0]) / len(df_b) * 100 if len(df_b) > 0 else 0,
                '平均收益率(%)': df_b['交易收益率(%)'].mean() if not df_b.empty else 0,
                '最大单笔盈利(%)': df_b['交易收益率(%)'].max() if not df_b.empty else 0,
                '最大单笔亏损(%)': df_b['交易收益率(%)'].min() if not df_b.empty else 0,
            }
        }
        
        return summary


    def show_pnl_distribution(self):
        """显示盈亏分布图表"""
        if not hasattr(self, 'strategy_a_results') or not hasattr(self, 'strategy_b_results'):
            QMessageBox.warning(self, "图表生成失败", "请先运行策略对比分析")
            return
        
        if not self.strategy_a_results or not self.strategy_b_results:
            QMessageBox.warning(self, "图表生成失败", "没有可用的分析结果数据")
            return
        
        try:
            logger.info("用户手动生成盈亏分布图表...")
            self.comparison_analyzer.plot_pnl_distribution()
            logger.info("盈亏分布图表生成完成")
        except Exception as e:
            logger.error(f"生成盈亏分布图表失败: {e}")
            QMessageBox.critical(self, "图表生成失败", f"生成盈亏分布图表时出错:\n{str(e)}")
    
    def show_performance_diagnostics(self):
        """显示性能诊断信息"""
        if not PERFORMANCE_OPTIMIZATION_AVAILABLE:
            QMessageBox.information(self, "性能诊断", 
                "性能优化模块未加载，无法提供详细的性能诊断。\n"
                "当前运行在标准模式下。"
            )
            return
        
        try:
            # 获取当前系统状态
            if self.performance_optimizer:
                memory_monitor = self.performance_optimizer.memory_monitor
                current_memory = memory_monitor.get_memory_usage_mb()
                is_critical = memory_monitor.is_memory_critical()
                
                # 生成诊断报告
                diagnostics = []
                diagnostics.append(f"=== 性能状态诊断 ===\n")
                diagnostics.append(f"当前内存使用: {current_memory:.1f}MB")
                diagnostics.append(f"内存状态: {'⚠️ 紧张' if is_critical else '✅ 正常'}")
                diagnostics.append(f"回测缓存: {len(self.backtest_cache)} 条记录")
                diagnostics.append(f"数据缓存: {len(self.data_cache)} 只股票")
                
                # 性能建议
                suggestions = []
                
                if is_critical:
                    suggestions.append("• 内存使用过高，建议清理缓存")
                
                if len(self.backtest_cache) > 1000:
                    suggestions.append("• 回测缓存过多，建议定期清理")
                
                if len(self.data_cache) > 100:
                    suggestions.append("• 数据缓存较多，建议根据需要清理")
                
                if current_memory > 4000:
                    suggestions.append("• 考虑减少并发数以降低内存使用")
                
                if not suggestions:
                    suggestions.append("• 当前性能状态良好，无需特殊优化")
                
                # 历史性能数据
                if hasattr(self, 'performance_monitor') and self.performance_monitor:
                    performance_summary = self.performance_monitor.get_performance_summary()
                    diagnostics.append(f"\n=== 最近回测性能 ===")
                    diagnostics.append(f"平均处理速度: {performance_summary.get('avg_processing_speed', 0):.2f} 任务/秒")
                    diagnostics.append(f"总处理时间: {performance_summary.get('total_duration', 0):.2f} 秒")
                    diagnostics.append(f"最大内存使用: {performance_summary.get('max_memory_mb', 0):.1f}MB")
                
                # 组装完整报告
                full_report = "\n".join(diagnostics)
                full_report += f"\n\n=== 优化建议 ===\n"
                full_report += "\n".join(suggestions)
                
                # 创建性能诊断对话框
                dialog = QDialog(self)
                dialog.setWindowTitle("性能诊断报告")
                dialog.setModal(True)
                dialog.resize(500, 400)
                
                layout = QVBoxLayout(dialog)
                
                # 报告文本
                report_text = QTextEdit()
                report_text.setPlainText(full_report)
                report_text.setReadOnly(True)
                layout.addWidget(report_text)
                
                # 按钮布局
                button_layout = QHBoxLayout()
                
                # 清理缓存按钮
                clear_btn = QPushButton("清理缓存")
                clear_btn.clicked.connect(lambda: (self.clear_cache(), dialog.close()))
                button_layout.addWidget(clear_btn)
                
                # 强制垃圾回收按钮
                gc_btn = QPushButton("垃圾回收")
                gc_btn.clicked.connect(lambda: self._force_garbage_collection())
                button_layout.addWidget(gc_btn)
                
                # 关闭按钮
                close_btn = QPushButton("关闭")
                close_btn.clicked.connect(dialog.close)
                button_layout.addWidget(close_btn)
                
                layout.addLayout(button_layout)
                
                dialog.exec()
                
        except Exception as e:
            logger.error(f"生成性能诊断报告时出错: {e}")
            QMessageBox.warning(self, "诊断失败", f"生成性能诊断报告时出错:\n{str(e)}")
    
    def _force_garbage_collection(self):
        """强制执行垃圾回收"""
        try:
            if PERFORMANCE_OPTIMIZATION_AVAILABLE and self.performance_optimizer:
                memory_before = self.performance_optimizer.memory_monitor.get_memory_usage_mb()
                freed_memory = self.performance_optimizer.memory_monitor.force_garbage_collection()
                memory_after = self.performance_optimizer.memory_monitor.get_memory_usage_mb()
                
                QMessageBox.information(self, "垃圾回收完成", 
                    f"垃圾回收已完成！\n"
                    f"释放内存: {freed_memory:.1f}MB\n"
                    f"内存使用: {memory_before:.1f}MB → {memory_after:.1f}MB"
                )
            else:
                import gc
                gc.collect()
                QMessageBox.information(self, "垃圾回收完成", "已执行标准垃圾回收")
                
        except Exception as e:
            logger.error(f"执行垃圾回收时出错: {e}")
            QMessageBox.warning(self, "操作失败", f"执行垃圾回收时出错:\n{str(e)}")
    
    def update_cache_status(self):
        """更新缓存状态显示"""
        backtest_cache_size = len(self.backtest_cache)
        data_cache_size = len(self.data_cache)
        self.cache_status_label.setText(f"缓存状态：{backtest_cache_size} 条回测结果，{data_cache_size} 只股票数据")
        
        # 如果缓存过大，显示警告
        if backtest_cache_size > 1000:
            self.cache_status_label.setStyleSheet("color: orange;")
            self.cache_status_label.setText(f"缓存状态：{backtest_cache_size} 条回测结果，{data_cache_size} 只股票数据 (建议清理)")
        elif backtest_cache_size > 0 or data_cache_size > 0:
            self.cache_status_label.setStyleSheet("color: green;")
        else:
            self.cache_status_label.setStyleSheet("color: black;")


def _cached_backtest_task_wrapper(params):
    """独立的回测任务包装函数 - 解决pickle序列化问题"""
    try:
        cache_key = params.get('cache_key', '')
        stock_code = params.get('stock_code', 'unknown')
        
        # 性能优化：如果有预加载数据，直接使用
        if 'preloaded_data' in params:
            # 预加载数据已经在参数中，直接使用
            pass
        
        stock_code, result_or_error = _run_single_stock_backtest_task(params)
        return stock_code, result_or_error, cache_key
    except Exception as e:
        stock_code = params.get('stock_code', 'unknown')
        return stock_code, f"回测出错: {str(e)}", ''


def main():
    """主函数"""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # 创建并显示UI
    ui = SimpleStrategyComparisonUI()
    ui.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main() 