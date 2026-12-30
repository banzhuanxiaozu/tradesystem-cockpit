"""
指数轮动回测UI界面
基于Position大小进行指数轮动策略的图形界面

主要功能：
1. 指数选择界面（复用现有多指数回测的指数选择组件）
2. 轮动策略参数配置
3. 轮动回测执行和结果展示
4. 轮动交易明细分析
5. 轮动效果可视化图表
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import traceback
from typing import Dict, List, Tuple
from font_config import ensure_chinese_font

ensure_chinese_font()

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QLabel, 
    QLineEdit, QComboBox, QPushButton, QTextEdit, QGroupBox, QWidget, 
    QTableWidget, QTableWidgetItem, QMessageBox, QSplitter, QCheckBox,
    QListWidget, QProgressDialog, QFileDialog, QGridLayout, QSpinBox
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QColor, QFont

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

# 导入自定义模块
from index_rotation_backtest import IndexRotationBacktest
from multi_index_backtest_ui import NumericTableItem

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RotationBacktestThread(QThread):
    """轮动回测执行线程"""
    
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)
    
    def __init__(self, rotation_bt, selected_indices, start_date, end_date, initial_capital):
        super().__init__()
        self.rotation_bt = rotation_bt
        self.selected_indices = selected_indices
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
    
    def run(self):
        """执行轮动回测"""
        try:
            self.progress.emit("正在加载指数数据...")
            
            # 加载数据
            success = self.rotation_bt.load_index_data(self.selected_indices)
            if not success:
                self.error.emit("加载指数数据失败")
                return
            
            self.progress.emit(f"成功加载 {len(self.rotation_bt.indices_data)} 个指数数据")
            
            # 执行回测
            self.progress.emit("正在执行轮动回测...")
            result = self.rotation_bt.run_backtest(
                self.start_date, self.end_date, self.initial_capital
            )
            
            if result:
                self.progress.emit("轮动回测完成")
                self.finished.emit(result)
            else:
                self.error.emit("轮动回测执行失败")
                
        except Exception as e:
            error_msg = f"轮动回测执行出错: {str(e)}"
            logger.error(error_msg)
            self.error.emit(error_msg)

class IndexRotationUI(QMainWindow):
    """指数轮动回测UI主界面"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("指数轮动回测系统 - Position策略")
        self.setGeometry(100, 100, 1600, 1000)
        
        # 初始化核心组件
        self.rotation_bt = IndexRotationBacktest()
        self.all_indices = []
        self.available_indices = []  # 显示在表格中的指数
        self.selected_indices = []
        self.backtest_result = {}
        self.backtest_thread = None
        
        # 设置界面
        self.setup_ui()
        
        # 加载指数列表
        self.load_indices_list()
        
        logger.info("指数轮动回测界面初始化完成")
    
    def setup_ui(self):
        """设置用户界面"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局 - 三栏布局
        main_layout = QHBoxLayout(central_widget)
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(main_splitter)
        
        # 左侧面板 - 参数设置和指数选择
        left_panel = self.create_left_panel()
        main_splitter.addWidget(left_panel)
        
        # 中间面板 - 结果显示
        middle_panel = self.create_middle_panel()
        main_splitter.addWidget(middle_panel)
        
        # 右侧面板 - 图表显示
        right_panel = self.create_right_panel()
        main_splitter.addWidget(right_panel)
        
        # 设置面板比例
        main_splitter.setSizes([400, 600, 800])
    
    def create_left_panel(self):
        """创建左侧参数设置面板"""
        left_widget = QWidget()
        layout = QVBoxLayout(left_widget)
        
        # 轮动策略参数组
        strategy_group = QGroupBox("轮动策略参数")
        strategy_layout = QGridLayout()
        
        # 轮动频率
        strategy_layout.addWidget(QLabel("轮动频率:"), 0, 0)
        self.frequency_combo = QComboBox()
        self.frequency_combo.addItems(["daily", "weekly", "monthly"])
        self.frequency_combo.setCurrentText("daily")
        strategy_layout.addWidget(self.frequency_combo, 0, 1)
        
        # 最大持仓数量
        strategy_layout.addWidget(QLabel("最大持仓数量:"), 1, 0)
        self.max_positions_spin = QSpinBox()
        self.max_positions_spin.setRange(1, 10)
        self.max_positions_spin.setValue(2)
        strategy_layout.addWidget(self.max_positions_spin, 1, 1)
        
        # 资金分配方式
        strategy_layout.addWidget(QLabel("资金分配方式:"), 2, 0)
        self.allocation_combo = QComboBox()
        self.allocation_combo.addItems(["equal_weight", "position_weighted"])
        self.allocation_combo.setCurrentText("equal_weight")
        strategy_layout.addWidget(self.allocation_combo, 2, 1)
        
        # POSITION最小值
        strategy_layout.addWidget(QLabel("POSITION最小值:"), 3, 0)
        self.min_position_edit = QLineEdit("50")
        strategy_layout.addWidget(self.min_position_edit, 3, 1)
        
        # 手续费率
        strategy_layout.addWidget(QLabel("手续费率 (%):"), 4, 0)
        self.commission_edit = QLineEdit("0.02")
        strategy_layout.addWidget(self.commission_edit, 4, 1)
        
        # 单个持仓上限
        strategy_layout.addWidget(QLabel("单个持仓上限 (%):"), 5, 0)
        self.max_position_weight_edit = QLineEdit("100")
        strategy_layout.addWidget(self.max_position_weight_edit, 5, 1)
        
        strategy_group.setLayout(strategy_layout)
        layout.addWidget(strategy_group)
        
        # 回测参数组
        backtest_group = QGroupBox("回测参数")
        backtest_layout = QGridLayout()
        
        # 开始日期
        backtest_layout.addWidget(QLabel("开始日期:"), 0, 0)
        self.start_date_edit = QLineEdit("2019-01-01")
        backtest_layout.addWidget(self.start_date_edit, 0, 1)
        
        # 结束日期
        backtest_layout.addWidget(QLabel("结束日期:"), 1, 0)
        # 设置为最新日期（当前日期）
        from datetime import datetime
        current_date = datetime.now().strftime('%Y-%m-%d')
        self.end_date_edit = QLineEdit(current_date)
        backtest_layout.addWidget(self.end_date_edit, 1, 1)
        
        # 初始资金
        backtest_layout.addWidget(QLabel("初始资金:"), 2, 0)
        self.initial_capital_edit = QLineEdit("1000000")
        backtest_layout.addWidget(self.initial_capital_edit, 2, 1)
        
        backtest_group.setLayout(backtest_layout)
        layout.addWidget(backtest_group)
        
        # 指数选择组
        indices_group = QGroupBox("指数选择")
        indices_layout = QVBoxLayout()
        
        # 搜索框
        search_layout = QHBoxLayout()
        search_layout.addWidget(QLabel("搜索指数:"))
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("输入指数代码或名称进行过滤")
        self.search_edit.textChanged.connect(self.filter_indices)
        search_layout.addWidget(self.search_edit)
        indices_layout.addLayout(search_layout)
        
        # 指数选择表格（使用复选框）
        self.indices_table = QTableWidget()
        self.indices_table.setColumnCount(2)  # 复选框列和指数名称列
        self.indices_table.setHorizontalHeaderLabels(["选择", "指数名称"])
        self.indices_table.setRowCount(len(self.available_indices))
        
        # 填充表格并添加复选框
        for i, (code, name) in enumerate(self.available_indices):
            # 创建复选框
            checkbox = QCheckBox()
            checkbox.stateChanged.connect(self.update_selected_indices)  # 监听选择变化
            item_text = f"{code} - {name}"
            
            # 设置单元格内容
            self.indices_table.setCellWidget(i, 0, checkbox)
            self.indices_table.setItem(i, 1, QTableWidgetItem(item_text))
        
        # 设置表格属性
        self.indices_table.setColumnWidth(0, 50)  # 设置复选框列宽
        self.indices_table.setColumnWidth(1, 300)  # 设置名称列宽
        self.indices_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # 禁止编辑
        
        indices_layout.addWidget(QLabel("选择要进行轮动的指数:"))
        indices_layout.addWidget(self.indices_table)
        
        # 选择按钮
        buttons_layout = QHBoxLayout()
        self.select_all_btn = QPushButton("全选")
        self.select_all_btn.clicked.connect(self.select_all_indices)
        self.clear_selection_btn = QPushButton("取消全选")
        self.clear_selection_btn.clicked.connect(self.clear_selection)
        buttons_layout.addWidget(self.select_all_btn)
        buttons_layout.addWidget(self.clear_selection_btn)
        indices_layout.addLayout(buttons_layout)
        
        # 已选指数显示
        indices_layout.addWidget(QLabel("已选指数:"))
        self.selected_indices_text = QTextEdit()
        self.selected_indices_text.setMaximumHeight(80)
        self.selected_indices_text.setReadOnly(True)
        indices_layout.addWidget(self.selected_indices_text)
        
        indices_group.setLayout(indices_layout)
        layout.addWidget(indices_group)
        
        # 执行按钮
        self.run_backtest_btn = QPushButton("执行轮动回测")
        self.run_backtest_btn.clicked.connect(self.run_rotation_backtest)
        layout.addWidget(self.run_backtest_btn)
        
        return left_widget
    
    def create_middle_panel(self):
        """创建中间结果显示面板"""
        middle_widget = QWidget()
        layout = QVBoxLayout(middle_widget)
        
        # 结果汇总组
        summary_group = QGroupBox("回测结果汇总")
        summary_layout = QVBoxLayout()
        
        self.summary_text = QTextEdit()
        self.summary_text.setMaximumHeight(200)
        self.summary_text.setReadOnly(True)
        summary_layout.addWidget(self.summary_text)
        
        summary_group.setLayout(summary_layout)
        layout.addWidget(summary_group)
        
        # 轮动记录表格组
        rotation_group = QGroupBox("轮动记录明细")
        rotation_layout = QVBoxLayout()
        
        # 表格操作按钮
        table_buttons_layout = QHBoxLayout()
        self.export_rotation_btn = QPushButton("导出轮动记录")
        self.export_rotation_btn.clicked.connect(self.export_rotation_records)
        self.export_rotation_btn.setEnabled(False)
        table_buttons_layout.addWidget(self.export_rotation_btn)
        table_buttons_layout.addStretch()
        rotation_layout.addLayout(table_buttons_layout)
        
        # 轮动记录表格
        self.rotation_table = QTableWidget()
        self.rotation_table.setSortingEnabled(True)
        rotation_layout.addWidget(self.rotation_table)
        
        rotation_group.setLayout(rotation_layout)
        layout.addWidget(rotation_group)
        
        return middle_widget
    
    def create_right_panel(self):
        """创建右侧图表显示面板"""
        right_widget = QWidget()
        layout = QVBoxLayout(right_widget)
        
        # 图表组
        chart_group = QGroupBox("轮动效果图表")
        chart_layout = QVBoxLayout()
        
        # 创建matplotlib图表
        self.figure = Figure(figsize=(12, 8))
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, right_widget)
        
        chart_layout.addWidget(self.toolbar)
        chart_layout.addWidget(self.canvas)
        
        chart_group.setLayout(chart_layout)
        layout.addWidget(chart_group)
        
        return right_widget
    
    def load_indices_list(self):
        """加载指数列表"""
        try:
            # 直接从processed_data文件夹读取实际存在的文件
            self.all_indices = []
            if os.path.exists(self.rotation_bt.data_dir):
                files = os.listdir(self.rotation_bt.data_dir)
                csv_files = [f for f in files if f.endswith('_indicators.csv')]
                
                for file in csv_files:
                    # 解析文件名获取指数代码和名称
                    name_without_ext = file.replace('_indicators.csv', '')
                    if '-' in name_without_ext:
                        code, name = name_without_ext.split('-', 1)
                        self.all_indices.append((code, name))
                
                # 按代码排序
                self.all_indices.sort(key=lambda x: x[0])
                self.available_indices = self.all_indices.copy()  # 复制用于表格显示
            
            # 填充指数列表
            self.update_indices_table()
            
            # 设置默认选择的指数
            self.set_default_selected_indices()
            
            logger.info(f"成功加载 {len(self.all_indices)} 个指数")
            
        except Exception as e:
            logger.error(f"加载指数列表时出错: {str(e)}")
            QMessageBox.warning(self, "警告", f"加载指数列表失败: {str(e)}")
    
    def update_indices_table(self):
        """更新指数表格显示"""
        self.indices_table.setRowCount(len(self.available_indices))
        
        # 清空并重新填充表格
        for i, (code, name) in enumerate(self.available_indices):
            # 创建复选框
            checkbox = QCheckBox()
            checkbox.stateChanged.connect(self.update_selected_indices)  # 监听选择变化
            item_text = f"{code} - {name}"
            
            # 设置单元格内容
            self.indices_table.setCellWidget(i, 0, checkbox)
            self.indices_table.setItem(i, 1, QTableWidgetItem(item_text))
    
    def filter_indices(self):
        """根据搜索框内容过滤指数列表"""
        search_text = self.search_edit.text().lower()
        
        # 如果搜索框为空，显示所有指数
        if not search_text:
            for row in range(self.indices_table.rowCount()):
                self.indices_table.setRowHidden(row, False)
            return
        
        # 过滤显示包含搜索文本的指数
        for row in range(self.indices_table.rowCount()):
            item = self.indices_table.item(row, 1)
            if item:
                text = item.text().lower()
                # 如果指数代码或名称包含搜索文本，则显示该行
                self.indices_table.setRowHidden(row, search_text not in text)
    
    def update_selected_indices(self):
        """更新已选指数显示"""
        self.selected_indices = []
        
        # 遍历表格，查找选中的复选框
        for row in range(self.indices_table.rowCount()):
            checkbox = self.indices_table.cellWidget(row, 0)
            if isinstance(checkbox, QCheckBox) and checkbox.isChecked():
                item = self.indices_table.item(row, 1)
                if item and ' - ' in item.text():
                    code, name = item.text().split(' - ', 1)
                    self.selected_indices.append((code, name))
        
        # 更新显示
        display_text = f"已选择 {len(self.selected_indices)} 个指数:\n"
        display_text += "\n".join([f"{code}: {name}" for code, name in self.selected_indices])
        self.selected_indices_text.setPlainText(display_text)
    
    def select_all_indices(self):
        """全选指数"""
        for row in range(self.indices_table.rowCount()):
            checkbox = self.indices_table.cellWidget(row, 0)
            if isinstance(checkbox, QCheckBox):
                checkbox.setChecked(True)
    
    def clear_selection(self):
        """取消全选"""
        for row in range(self.indices_table.rowCount()):
            checkbox = self.indices_table.cellWidget(row, 0)
            if isinstance(checkbox, QCheckBox):
                checkbox.setChecked(False)
    
    def set_default_selected_indices(self):
        """设置默认选择的指数"""
        default_indices = ['000300', '932000', '399006', '980017']
        
        for row in range(self.indices_table.rowCount()):
            item = self.indices_table.item(row, 1)
            if item:
                item_text = item.text()
                # 提取指数代码
                if ' - ' in item_text:
                    code = item_text.split(' - ')[0]
                    if code in default_indices:
                        checkbox = self.indices_table.cellWidget(row, 0)
                        if isinstance(checkbox, QCheckBox):
                            checkbox.setChecked(True)
                            logger.info(f"默认选择指数: {code}")
    
    def run_rotation_backtest(self):
        """执行轮动回测"""
        try:
            # 验证输入
            if not self.selected_indices:
                QMessageBox.warning(self, "警告", "请至少选择一个指数")
                return
            
            if len(self.selected_indices) < 2:
                QMessageBox.warning(self, "警告", "轮动策略至少需要2个指数")
                return
            
            # 获取参数
            try:
                start_date = self.start_date_edit.text().strip()
                end_date = self.end_date_edit.text().strip()
                initial_capital = float(self.initial_capital_edit.text().strip())
                min_position = float(self.min_position_edit.text().strip())
                commission_rate = float(self.commission_edit.text().strip()) / 100
                max_position_weight = float(self.max_position_weight_edit.text().strip()) / 100
            except ValueError as e:
                QMessageBox.warning(self, "警告", f"参数格式错误: {str(e)}")
                return
            
            # 设置轮动参数
            self.rotation_bt.rotation_frequency = self.frequency_combo.currentText()
            self.rotation_bt.max_positions = self.max_positions_spin.value()
            self.rotation_bt.allocation_method = self.allocation_combo.currentText()
            self.rotation_bt.min_position_value = min_position
            self.rotation_bt.commission_rate = commission_rate
            self.rotation_bt.max_position_weight = max_position_weight
            
            # 禁用运行按钮
            self.run_backtest_btn.setEnabled(False)
            self.run_backtest_btn.setText("正在执行...")
            
            # 清空之前的结果
            self.summary_text.clear()
            self.rotation_table.setRowCount(0)
            self.figure.clear()
            self.canvas.draw()
            
            # 创建并启动回测线程
            self.backtest_thread = RotationBacktestThread(
                self.rotation_bt, self.selected_indices, start_date, end_date, initial_capital
            )
            self.backtest_thread.finished.connect(self.on_backtest_finished)
            self.backtest_thread.error.connect(self.on_backtest_error)
            self.backtest_thread.progress.connect(self.on_backtest_progress)
            self.backtest_thread.start()
            
        except Exception as e:
            logger.error(f"启动轮动回测时出错: {str(e)}")
            QMessageBox.critical(self, "错误", f"启动回测失败: {str(e)}")
            self.reset_run_button()
    
    def on_backtest_progress(self, message):
        """处理回测进度消息"""
        logger.info(message)
        # 可以在这里添加进度条显示
    
    def on_backtest_finished(self, result):
        """处理回测完成"""
        try:
            self.backtest_result = result
            
            # 显示结果汇总
            self.display_summary_results(result)
            
            # 显示轮动记录表格
            self.display_rotation_table(result)
            
            # 绘制图表
            self.plot_rotation_charts(result)
            
            # 启用导出按钮
            self.export_rotation_btn.setEnabled(True)
            
            logger.info("轮动回测结果显示完成")
            
        except Exception as e:
            logger.error(f"显示回测结果时出错: {str(e)}")
            QMessageBox.critical(self, "错误", f"显示结果失败: {str(e)}")
        
        finally:
            self.reset_run_button()
    
    def on_backtest_error(self, error_message):
        """处理回测错误"""
        logger.error(error_message)
        QMessageBox.critical(self, "回测错误", error_message)
        self.reset_run_button()
    
    def reset_run_button(self):
        """重置运行按钮状态"""
        self.run_backtest_btn.setEnabled(True)
        self.run_backtest_btn.setText("执行轮动回测")
    
    def display_summary_results(self, result):
        """显示结果汇总"""
        summary_text = f"""
=== 指数轮动策略回测结果 ===

基本信息:
• 轮动频率: {self.frequency_combo.currentText()}
• 最大持仓数量: {self.max_positions_spin.value()}
• 资金分配方式: {'等权重' if self.allocation_combo.currentText() == 'equal_weight' else 'Position加权'}
• 选择指数数量: {len(self.selected_indices)}

收益指标:
• 初始资金: {result['initial_capital']:,.0f} 元
• 最终价值: {result['final_value']:,.0f} 元
• 总收益率: {result['total_return']:.2%}
• 年化收益率: {result['annual_return']:.2%}

风险指标:
• 年化波动率: {result['volatility']:.2%}
• 夏普比率: {result['sharpe_ratio']:.3f}
• 最大回撤: {result['max_drawdown']:.2%}
• 胜率: {result['win_rate']:.2%}

交易统计:
• 交易天数: {result['trading_days']} 天
• 轮动次数: {result['rotation_count']} 次
• 总手续费: {result['total_commission']:,.0f} 元
• 手续费率: {result['commission_rate']:.3%}
        """
        
        self.summary_text.setPlainText(summary_text)
    
    def display_rotation_table(self, result):
        """显示轮动记录表格"""
        rotation_records = result.get('rotation_records', [])
        
        if not rotation_records:
            return
        
        # 设置表格列
        columns = ['调仓日期', '选中指数', 'Position分数', '买入交易', '卖出交易', '手续费']
        self.rotation_table.setColumnCount(len(columns))
        self.rotation_table.setHorizontalHeaderLabels(columns)
        self.rotation_table.setRowCount(len(rotation_records))
        
        # 填充数据
        for i, record in enumerate(rotation_records):
            date = record['date'].strftime('%Y-%m-%d')
            new_allocation = record['new_allocation']
            position_scores = record['position_scores']
            trade_details = record['trade_details']
            
            # 调仓日期
            self.rotation_table.setItem(i, 0, QTableWidgetItem(date))
            
            # 选中指数
            indices_text = ', '.join([f"{code}({weight:.1%})" for code, weight in new_allocation.items()])
            self.rotation_table.setItem(i, 1, QTableWidgetItem(indices_text))
            
            # Position分数范围
            if position_scores:
                score_range = f"{min(position_scores.values()):.1f}~{max(position_scores.values()):.1f}"
            else:
                score_range = "N/A"
            self.rotation_table.setItem(i, 2, QTableWidgetItem(score_range))
            
            # 买入交易数
            buy_count = len(trade_details['buy_trades'])
            self.rotation_table.setItem(i, 3, NumericTableItem(buy_count))
            
            # 卖出交易数
            sell_count = len(trade_details['sell_trades'])
            self.rotation_table.setItem(i, 4, NumericTableItem(sell_count))
            
            # 手续费
            commission = trade_details['total_commission']
            self.rotation_table.setItem(i, 5, NumericTableItem(commission, f"{commission:.0f}"))
        
        # 调整列宽
        self.rotation_table.resizeColumnsToContents()
    
    def plot_rotation_charts(self, result):
        """绘制轮动效果图表"""
        try:
            self.figure.clear()
            
            # 创建子图
            gs = self.figure.add_gridspec(3, 2, height_ratios=[2, 1, 1], hspace=0.3, wspace=0.3)
            
            # 1. 组合净值曲线
            ax1 = self.figure.add_subplot(gs[0, :])
            portfolio_history = pd.DataFrame(result['portfolio_history'])
            portfolio_history['date'] = pd.to_datetime(portfolio_history['date'])
            
            ax1.plot(portfolio_history['date'], portfolio_history['portfolio_value'], 
                    linewidth=2, label='轮动策略净值', color='blue')
            ax1.set_title('指数轮动策略净值曲线', fontsize=14, fontweight='bold')
            ax1.set_ylabel('组合价值')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # 净值曲线不再标记轮动点
            
            # 2. 资金分配热图
            ax2 = self.figure.add_subplot(gs[1, 0])
            self.plot_allocation_heatmap(ax2, result)
            
            # 3. 轮动频率统计
            ax3 = self.figure.add_subplot(gs[1, 1])
            self.plot_rotation_frequency(ax3, result)
            
            # 4. Position分数分布
            ax4 = self.figure.add_subplot(gs[2, 0])
            self.plot_position_scores(ax4, result)
            
            # 5. 收益贡献分析
            ax5 = self.figure.add_subplot(gs[2, 1])
            self.plot_return_contribution(ax5, result)
            
            self.canvas.draw()
            
        except Exception as e:
            logger.error(f"绘制图表时出错: {str(e)}")
    
    def plot_allocation_heatmap(self, ax, result):
        """绘制资金分配热图"""
        try:
            rotation_records = result.get('rotation_records', [])
            if not rotation_records:
                ax.text(0.5, 0.5, '无轮动记录', ha='center', va='center', transform=ax.transAxes)
                return
            
            # 收集所有出现过的指数
            all_indices = set()
            for record in rotation_records:
                all_indices.update(record['new_allocation'].keys())
            all_indices = sorted(list(all_indices))
            
            # 构建分配矩阵
            allocation_matrix = []
            dates = []
            
            for record in rotation_records:
                dates.append(record['date'].strftime('%Y-%m'))
                allocation = record['new_allocation']
                row = [allocation.get(index, 0) for index in all_indices]
                allocation_matrix.append(row)
            
            if allocation_matrix:
                allocation_matrix = np.array(allocation_matrix)
                im = ax.imshow(allocation_matrix.T, cmap='YlOrRd', aspect='auto')
                
                ax.set_yticks(range(len(all_indices)))
                ax.set_yticklabels(all_indices, fontsize=8)
                ax.set_xticks(range(len(dates)))
                ax.set_xticklabels(dates, rotation=45, fontsize=8)
                ax.set_title('资金分配热图', fontsize=10)
                
                # 添加颜色条
                self.figure.colorbar(im, ax=ax, shrink=0.6)
            
        except Exception as e:
            logger.error(f"绘制分配热图时出错: {str(e)}")
    
    def plot_rotation_frequency(self, ax, result):
        """绘制轮动频率统计"""
        try:
            rotation_records = result.get('rotation_records', [])
            if not rotation_records:
                ax.text(0.5, 0.5, '无轮动记录', ha='center', va='center', transform=ax.transAxes)
                return
            
            # 统计每个指数被选中的次数
            index_counts = {}
            for record in rotation_records:
                for index_code in record['new_allocation'].keys():
                    index_counts[index_code] = index_counts.get(index_code, 0) + 1
            
            if index_counts:
                indices = list(index_counts.keys())
                counts = list(index_counts.values())
                
                bars = ax.bar(range(len(indices)), counts, color='skyblue', alpha=0.7)
                ax.set_xticks(range(len(indices)))
                ax.set_xticklabels(indices, rotation=45, fontsize=8)
                ax.set_ylabel('选中次数')
                ax.set_title('指数轮动频率', fontsize=10)
                
                # 添加数值标签
                for bar, count in zip(bars, counts):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{count}', ha='center', va='bottom', fontsize=8)
            
        except Exception as e:
            logger.error(f"绘制轮动频率时出错: {str(e)}")
    
    def plot_position_scores(self, ax, result):
        """绘制Position分数分布"""
        try:
            rotation_records = result.get('rotation_records', [])
            if not rotation_records:
                ax.text(0.5, 0.5, '无Position数据', ha='center', va='center', transform=ax.transAxes)
                return
            
            # 收集所有Position分数
            all_scores = []
            for record in rotation_records:
                position_scores = record.get('position_scores', {})
                all_scores.extend(position_scores.values())
            
            if all_scores:
                ax.hist(all_scores, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
                ax.set_xlabel('Position分数')
                ax.set_ylabel('频数')
                ax.set_title('Position分数分布', fontsize=10)
                ax.grid(True, alpha=0.3)
            
        except Exception as e:
            logger.error(f"绘制Position分数分布时出错: {str(e)}")
    
    def plot_return_contribution(self, ax, result):
        """绘制收益贡献分析"""
        try:
            # 这里可以添加更复杂的收益分解分析
            # 暂时显示简单的收益统计
            total_return = result.get('total_return', 0)
            annual_return = result.get('annual_return', 0)
            
            categories = ['总收益率', '年化收益率']
            values = [total_return * 100, annual_return * 100]
            colors = ['green' if v >= 0 else 'red' for v in values]
            
            bars = ax.bar(categories, values, color=colors, alpha=0.7)
            ax.set_ylabel('收益率 (%)')
            ax.set_title('收益分析', fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # 添加数值标签
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.2f}%', ha='center', 
                       va='bottom' if height >= 0 else 'top', fontsize=9)
            
        except Exception as e:
            logger.error(f"绘制收益贡献时出错: {str(e)}")
    
    def export_rotation_records(self):
        """导出轮动记录"""
        try:
            if not self.backtest_result:
                QMessageBox.warning(self, "警告", "没有回测结果可以导出")
                return
            
            # 选择保存文件
            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出轮动记录", 
                f"轮动记录_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "CSV files (*.csv)"
            )
            
            if not file_path:
                return
            
            # 获取轮动汇总数据
            summary_df = self.rotation_bt.get_performance_summary()
            
            if not summary_df.empty:
                summary_df.to_csv(file_path, index=False, encoding='utf-8-sig')
                QMessageBox.information(self, "成功", f"轮动记录已导出到: {file_path}")
            else:
                QMessageBox.warning(self, "警告", "没有轮动记录数据")
                
        except Exception as e:
            logger.error(f"导出轮动记录时出错: {str(e)}")
            QMessageBox.critical(self, "错误", f"导出失败: {str(e)}")

def main():
    """主函数"""
    app = QApplication(sys.argv)
    
    ensure_chinese_font()
    
    window = IndexRotationUI()
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
