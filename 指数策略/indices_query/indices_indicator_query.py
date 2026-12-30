import os
import sys
import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
import traceback
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QLabel, 
    QLineEdit, QComboBox, QPushButton, QTableWidget, QTableWidgetItem, 
    QMessageBox, QDateEdit, QWidget, QCheckBox, QHeaderView, QFileDialog,
    QAbstractItemView
)
from PyQt6.QtCore import Qt, QDate, QSortFilterProxyModel, QAbstractTableModel, QModelIndex, QVariant
from PyQt6.QtGui import QColor, QBrush, QFont
from index_path_utils import resolve_data_dir, find_codebook_file

# 尝试导入单指数回测UI类和多指数回测UI类，用于重用功能
try:
    from backtest_ui import BacktestUI
    from multi_index_backtest_ui import MultiIndexBacktestUI
except ImportError:
    # 如果导入失败，则使用debug级别记录，避免控制台警告信息
    # print("警告：未能导入BacktestUI或MultiIndexBacktestUI类，某些功能可能不可用")
    pass  # 静默处理导入失败，避免不必要的警告信息

# 配置日志
logger = logging.getLogger("indices_query")
handler = logging.StreamHandler(sys.stdout)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)
logger.setLevel(logging.INFO)

class NumericTableItem(QTableWidgetItem):
    """自定义表格项，正确处理数值排序"""
    def __init__(self, value, text=None):
        super().__init__()
        if text is not None:
            self.setText(text)
        else:
            if isinstance(value, (int, float, np.number)):
                self.setText(f"{value:.2f}")
            else:
                self.setText(str(value))
        
        # 存储原始值用于排序
        if isinstance(value, (int, float, np.number)):
            # 对于数值类型，直接存储浮点数值
            self.setData(Qt.ItemDataRole.EditRole, float(value))
        else:
            # 非数值类型直接存储，不尝试提取数值
            self.setData(Qt.ItemDataRole.EditRole, value)
    
    def __lt__(self, other):
        """重写小于操作符，确保按照实际值比较"""
        if isinstance(other, QTableWidgetItem):
            my_value = self.data(Qt.ItemDataRole.EditRole)
            other_value = other.data(Qt.ItemDataRole.EditRole)
            
            # 如果两者都是数值类型，按照数值大小比较
            if isinstance(my_value, (int, float)) and isinstance(other_value, (int, float)):
                return float(my_value) < float(other_value)
            
            # 对于不一致的类型或非数值类型，使用字符串比较
            return str(my_value) < str(other_value)
        return super().__lt__(other)

class IndexIndicatorsQueryUI(QMainWindow):
    def __init__(self, data_dir="csi_data", parent_backtest_ui=None):
        # 设置异常钩子
        sys.excepthook = self._handle_exception
        
        super().__init__()
        
        # 保存回测UI的引用
        self.parent_backtest_ui = parent_backtest_ui
        
        # 初始化成员变量
        self.data_dir = resolve_data_dir(data_dir)
        
        # 创建单指数回测UI实例用于重用功能（如果可用）
        try:
            self.backtest_ui = BacktestUI(self.data_dir)
            # 获取可用指数列表
            self.available_indices = self.backtest_ui._get_available_indices()
            # 获取可用指标列表
            self.available_indicators = self.backtest_ui.available_indicators
            logger.info(f"从ETF代码.xlsx加载了 {len(self.available_indices)} 个指数")
            logger.info(f"可用指标数量: {len(self.available_indicators)}")
        except (NameError, AttributeError) as e:
            # 如果BacktestUI不可用，则使用备用方法
            logger.error(f"初始化BacktestUI失败: {str(e)}")
            self.available_indices = self._get_available_indices_backup()
            self.available_indicators = self._get_available_indicators_backup()
        
        # 存储查询结果
        self.query_results = []
        
        # 存储最后一次查询日期
        self.last_query_date = None
        
        # 当前选中的指标列表
        self.selected_indicators = []
        
        # 当前选中的行索引
        self.selected_rows = []
        
        # 初始化UI
        self.initUI()
        logger.info("指数指标查询界面初始化完成")
    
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
    
    def _get_available_indices_backup(self):
        """备用方法：获取可用指数列表"""
        try:
            # 尝试从ETF代码.xlsx读取
            etf_file = find_codebook_file("ETF代码.xlsx", self.data_dir)
            if etf_file and os.path.exists(etf_file):
                df = pd.read_excel(etf_file)
                # 假设文件有"代码"和"名称"列
                if "代码" in df.columns and "名称" in df.columns:
                    indices = [(str(code), name) for code, name in zip(df["代码"], df["名称"])]
                    return indices
            
            # 如果上面的方法失败，则扫描数据目录
            indices = []
            if not os.path.isdir(self.data_dir):
                logger.error("指数数据目录不存在，无法列举CSV文件: %s", self.data_dir)
                return indices
            for file in os.listdir(self.data_dir):
                if file.endswith(".csv"):
                    code = file.split(".")[0]
                    indices.append((code, f"指数{code}"))
            return indices
        except Exception as e:
            logger.error(f"获取可用指数失败: {str(e)}")
            return []
    
    def _get_available_indicators_backup(self):
        """备用方法：获取可用指标列表"""
        # 返回一些常用的技术指标
        return [
            "close", "open", "high", "low", "volume", 
            "ma5", "ma10", "ma20", "ma30", "ma60", "ma120", "ma250",
            "ema5", "ema10", "ema20", "ema30", "ema60",
            "rsi6", "rsi12", "rsi24", 
            "kdj_k", "kdj_d", "kdj_j",
            "macd", "macd_signal", "macd_hist",
            "boll_upper", "boll_middle", "boll_lower",
            "atr", "cci", "obv", "wr", "mfi"
        ]
    
    def initUI(self):
        """初始化指数指标查询UI"""
        self.setWindowTitle('指数指标查询系统')
        self.resize(1200, 800)
        
        # 创建主布局
        main_layout = QVBoxLayout()
        
        # 创建查询条件区域
        query_group = QWidget()
        query_layout = QHBoxLayout()
        query_group.setLayout(query_layout)
        
        # 日期选择
        date_layout = QHBoxLayout()
        date_label = QLabel("查询日期:")
        self.date_edit = QDateEdit()
        self.date_edit.setDisplayFormat("yyyy-MM-dd")
        self.date_edit.setDate(QDate.currentDate())  # 默认设置为当前日期
        self.date_edit.setCalendarPopup(True)  # 允许弹出日历选择
        
        date_layout.addWidget(date_label)
        date_layout.addWidget(self.date_edit)
        
        # 添加"前一交易日"按钮
        prev_day_btn = QPushButton("前一交易日")
        prev_day_btn.clicked.connect(self._select_prev_trading_day)
        date_layout.addWidget(prev_day_btn)
        
        # 添加"后一交易日"按钮
        next_day_btn = QPushButton("后一交易日")
        next_day_btn.clicked.connect(self._select_next_trading_day)
        date_layout.addWidget(next_day_btn)
        
        query_layout.addLayout(date_layout)
        
        # 指标选择
        indicator_layout = QHBoxLayout()
        indicator_label = QLabel("指标选择:")
        self.indicator_combo = QComboBox()
        self.indicator_combo.addItems(self.available_indicators)
        
        add_indicator_btn = QPushButton("添加指标")
        add_indicator_btn.clicked.connect(self._add_indicator)
        
        clear_indicators_btn = QPushButton("清空指标")
        clear_indicators_btn.clicked.connect(self._clear_indicators)
        
        indicator_layout.addWidget(indicator_label)
        indicator_layout.addWidget(self.indicator_combo)
        indicator_layout.addWidget(add_indicator_btn)
        indicator_layout.addWidget(clear_indicators_btn)
        
        query_layout.addLayout(indicator_layout)
        
        # 查询按钮
        query_btn = QPushButton("执行查询")
        query_btn.clicked.connect(self._run_query)
        query_layout.addWidget(query_btn)
        
        # 导出按钮
        export_btn = QPushButton("导出结果")
        export_btn.clicked.connect(self._export_results)
        query_layout.addWidget(export_btn)
        
        # 添加"发送到回测系统"按钮（仅当parent_backtest_ui存在时显示）
        if self.parent_backtest_ui is not None:
            send_to_backtest_btn = QPushButton("发送到回测系统")
            send_to_backtest_btn.clicked.connect(self._send_to_backtest)
            query_layout.addWidget(send_to_backtest_btn)
        
        main_layout.addWidget(query_group)
        
        # 已选指标显示区域
        selected_indicators_layout = QHBoxLayout()
        selected_indicators_label = QLabel("已选指标:")
        self.selected_indicators_label = QLabel("无")
        
        selected_indicators_layout.addWidget(selected_indicators_label)
        selected_indicators_layout.addWidget(self.selected_indicators_label)
        selected_indicators_layout.addStretch()
        
        main_layout.addLayout(selected_indicators_layout)
        
        # 结果表格
        self.results_table = QTableWidget()
        self.results_table.setSortingEnabled(True)  # 启用排序
        
        # 设置表格选择模式为多选
        self.results_table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        # 设置表格的行选择行为为选择整行
        self.results_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        
        # 设置表格占据较大空间
        main_layout.addWidget(self.results_table, 1)  # 添加拉伸因子1
        
        # 连接表格选择变更信号
        self.results_table.itemSelectionChanged.connect(self._on_table_selection_changed)
        
        # 设置主窗口控件
        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)
        
        # 初始化状态栏
        self.statusBar().showMessage("准备就绪，请选择日期和指标进行查询", 5000)
    
    def _select_prev_trading_day(self):
        """选择前一交易日"""
        current_date = self.date_edit.date().toPyDate()
        
        # 简单实现：向前减1天
        # 在实际使用中，应该检查是否为交易日
        prev_day = current_date - timedelta(days=1)
        
        # 更新日期选择器
        self.date_edit.setDate(QDate(prev_day.year, prev_day.month, prev_day.day))
        self.statusBar().showMessage(f"已选择日期: {prev_day.strftime('%Y-%m-%d')}", 3000)
    
    def _select_next_trading_day(self):
        """选择后一交易日"""
        current_date = self.date_edit.date().toPyDate()
        
        # 简单实现：向后加1天
        # 在实际使用中，应该检查是否为交易日
        next_day = current_date + timedelta(days=1)
        
        # 更新日期选择器
        self.date_edit.setDate(QDate(next_day.year, next_day.month, next_day.day))
        self.statusBar().showMessage(f"已选择日期: {next_day.strftime('%Y-%m-%d')}", 3000)
    
    def _add_indicator(self):
        """添加选中的指标到查询列表"""
        indicator = self.indicator_combo.currentText()
        
        # 检查指标是否已经添加
        if indicator in self.selected_indicators:
            self.statusBar().showMessage(f"指标 {indicator} 已在查询列表中", 3000)
            return
        
        # 添加指标到列表
        self.selected_indicators.append(indicator)
        
        # 更新显示
        self._update_selected_indicators_label()
        
        self.statusBar().showMessage(f"已添加指标: {indicator}", 3000)
    
    def _clear_indicators(self):
        """清空已选指标列表"""
        self.selected_indicators.clear()
        self._update_selected_indicators_label()
        self.statusBar().showMessage("已清空所有已选指标", 3000)
    
    def _update_selected_indicators_label(self):
        """更新已选指标显示标签"""
        if not self.selected_indicators:
            self.selected_indicators_label.setText("无")
        else:
            self.selected_indicators_label.setText(", ".join(self.selected_indicators))
    
    def _run_query(self):
        """执行指数指标查询"""
        try:
            # 检查是否选择了指标
            if not self.selected_indicators:
                QMessageBox.warning(self, "指标查询", "请至少选择一个指标进行查询")
                return
            
            # 获取查询日期
            query_date = self.date_edit.date().toPyDate()
            
            # 存储查询日期
            self.last_query_date = query_date
            
            # 更新状态栏显示查询进行中
            self.statusBar().showMessage(f"正在查询所有指数在 {query_date.strftime('%Y-%m-%d')} 的指标数据...", 0)
            QApplication.processEvents()  # 确保状态栏立即更新
            
            # 清空查询结果
            self.query_results = []
            
            # 遍历所有可用指数
            for index_code, index_name in self.available_indices:
                try:
                    # 记录原始指数代码和名称
                    logger.info(f"开始处理指数: 代码={index_code}, 名称={index_name}")
                    
                    # 加载指数数据
                    logger.info(f"加载指数 {index_code} - {index_name} 的数据")
                    
                    # 使用单指数回测UI的方法加载数据
                    index_data = self._load_index_data(index_code)
                    
                    if index_data is None or len(index_data) == 0:
                        logger.warning(f"指数 {index_code} 没有数据")
                        continue
                    
                    # 转换查询日期为Timestamp
                    query_timestamp = pd.Timestamp(query_date)
                    
                    # 查找最接近查询日期的数据
                    closest_date_idx = None
                    min_days_diff = float('inf')
                    
                    for i, date in enumerate(index_data['date']):
                        days_diff = abs((date - query_timestamp).days)
                        if days_diff < min_days_diff:
                            min_days_diff = days_diff
                            closest_date_idx = i
                    
                    # 如果找到了数据并且日期差距在可接受范围内（例如7天内）
                    if closest_date_idx is not None and min_days_diff <= 7:
                        closest_date = index_data.loc[closest_date_idx, 'date']
                        
                        # 计算所有选定的指标
                        # 检查哪些指标需要计算
                        missing_indicators = [ind for ind in self.selected_indicators 
                                            if ind not in index_data.columns]
                        
                        # 如果有缺失的指标，计算它们
                        if missing_indicators and hasattr(self, 'backtest_ui'):
                            try:
                                index_data = self.backtest_ui.calculator.calculate_indicators(
                                    index_data, missing_indicators
                                )
                                logger.info(f"已计算指数 {index_code} 的 {len(missing_indicators)} 个缺失指标")
                            except Exception as e:
                                logger.error(f"计算指标时出错: {str(e)}")
                        
                        # 构建结果字典
                        result = {
                            'index_code': index_code.strip(),  # 确保没有多余的空格
                            'index_name': index_name,
                            'query_date': query_date,
                            'actual_date': closest_date,
                            'date_diff': min_days_diff
                        }
                        
                        # 添加所有选定的指标值
                        for indicator in self.selected_indicators:
                            if indicator in index_data.columns:
                                result[indicator] = index_data.loc[closest_date_idx, indicator]
                            else:
                                result[indicator] = None  # 指标不可用
                        
                        # 添加到结果列表
                        self.query_results.append(result)
                        logger.info(f"成功查询到指数 {index_code} 的指标数据")
                    else:
                        logger.warning(f"指数 {index_code} 没有在查询日期附近的数据")
                
                except Exception as e:
                    logger.error(f"处理指数 {index_code} 时出错: {str(e)}")
            
            # 记录查询结果中的指数代码，用于调试
            if self.query_results:
                index_codes = [result['index_code'] for result in self.query_results]
                logger.info(f"查询结果中的指数代码: {index_codes}")
                
            # 更新结果表格
            self._update_results_table()
            
            # 更新状态栏显示查询结果
            if self.query_results:
                self.statusBar().showMessage(f"查询完成，成功查询到 {len(self.query_results)}/{len(self.available_indices)} 个指数的指标数据", 5000)
            else:
                self.statusBar().showMessage(f"查询完成，没有找到任何指数在查询日期 {query_date.strftime('%Y-%m-%d')} 附近的数据", 5000)
            
        except Exception as e:
            error_msg = f"执行查询时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            QMessageBox.critical(self, "查询错误", error_msg)
    
    def _load_index_data(self, index_code):
        """加载指数数据"""
        try:
            # 优先使用BacktestUI的方法加载数据
            if hasattr(self, 'backtest_ui'):
                # 设置当前指数
                self.backtest_ui.current_index = index_code
                
                # 获取索引在下拉列表中的位置
                index_in_combo = -1
                for i in range(self.backtest_ui.index_combo.count()):
                    text = self.backtest_ui.index_combo.itemText(i)
                    if text.startswith(f"{index_code} - "):
                        index_in_combo = i
                        break
                
                # 如果找到，设置下拉列表的值
                if index_in_combo >= 0:
                    self.backtest_ui.index_combo.setCurrentIndex(index_in_combo)
                
                # 加载数据
                self.backtest_ui._load_data()
                
                # 返回加载的数据
                return self.backtest_ui.data
            
            # 如果BacktestUI不可用，使用备用方法
            else:
                return self._load_index_data_backup(index_code)
        
        except Exception as e:
            logger.error(f"加载指数 {index_code} 数据时出错: {str(e)}")
            return None
    
    def _load_index_data_backup(self, index_code):
        """备用方法：直接从CSV文件加载指数数据"""
        try:
            # 构建CSV文件路径
            csv_path = os.path.join(self.data_dir, f"{index_code}.csv")
            
            # 检查文件是否存在
            if not os.path.exists(csv_path):
                logger.warning(f"找不到指数 {index_code} 的CSV文件: {csv_path}")
                return None
            
            # 读取CSV文件
            df = pd.read_csv(csv_path, encoding='utf-8-sig')
            
            # 确保日期列是日期类型
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            
            return df
        
        except Exception as e:
            logger.error(f"备用方法加载指数 {index_code} 数据时出错: {str(e)}")
            return None
    
    def _update_results_table(self):
        """更新结果表格"""
        try:
            if not self.query_results:
                self.results_table.setRowCount(0)
                self.results_table.setColumnCount(0)
                return
            
            # 禁用排序，避免在填充数据时触发排序
            self.results_table.setSortingEnabled(False)
            
            # 获取需要显示的列，添加一个勾选列
            columns = ['checkbox', 'index_code', 'index_name', 'actual_date', 'date_diff'] + self.selected_indicators
            
            # 设置表格列数
            self.results_table.setColumnCount(len(columns))
            
            # 设置表头
            headers = ['选择', '指数代码', '指数名称', '实际日期', '日期差(天)'] + self.selected_indicators
            self.results_table.setHorizontalHeaderLabels(headers)
            
            # 设置表格行数
            self.results_table.setRowCount(len(self.query_results))
            
            # 填充数据
            for row, result in enumerate(self.query_results):
                # 添加勾选框
                checkbox = QCheckBox()
                # 存储原始行索引到复选框的属性中，用于在排序后恢复
                checkbox.setProperty("original_row", row)
                self.results_table.setCellWidget(row, 0, checkbox)
                
                # 指数代码 - 保持字符串形式
                index_code = result['index_code']
                index_code_item = QTableWidgetItem(index_code)
                self.results_table.setItem(row, 1, index_code_item)
                
                # 指数名称
                index_name_item = QTableWidgetItem(result['index_name'])
                self.results_table.setItem(row, 2, index_name_item)
                
                # 实际日期
                date_str = result['actual_date'].strftime('%Y-%m-%d')
                date_item = QTableWidgetItem(date_str)
                self.results_table.setItem(row, 3, date_item)
                
                # 日期差
                date_diff_item = NumericTableItem(result['date_diff'], str(result['date_diff']))
                self.results_table.setItem(row, 4, date_diff_item)
                
                # 指标值 - 使用NumericTableItem确保正确的数值排序
                for col, indicator in enumerate(self.selected_indicators, 5):
                    value = result.get(indicator, None)
                    
                    if value is not None:
                        # 使用自定义表格项，确保正确排序
                        if isinstance(value, (int, float, np.number)):
                            numeric_value = float(value)
                            value_item = NumericTableItem(numeric_value, f"{numeric_value:.2f}")
                            
                            # 添加颜色：正值为红色，负值为绿色，零值为黑色
                            if value > 0:
                                value_item.setForeground(QColor('red'))
                            elif value < 0:
                                value_item.setForeground(QColor('green'))
                        else:
                            # 尝试将非数值类型转换为数值
                            try:
                                # 先尝试直接转换
                                numeric_value = float(value)
                                value_item = NumericTableItem(numeric_value, f"{numeric_value:.2f}")
                                
                                # 添加颜色
                                if numeric_value > 0:
                                    value_item.setForeground(QColor('red'))
                                elif numeric_value < 0:
                                    value_item.setForeground(QColor('green'))
                            except (ValueError, TypeError):
                                # 如果转换失败，则使用字符串表示
                                value_item = QTableWidgetItem(str(value))
                        
                        self.results_table.setItem(row, col, value_item)
                    else:
                        # 指标不可用
                        na_item = QTableWidgetItem("N/A")
                        self.results_table.setItem(row, col, na_item)
            
            # 设置勾选列宽度
            self.results_table.setColumnWidth(0, 50)
            
            # 自动调整其他列宽以适应内容
            for i in range(1, self.results_table.columnCount()):
                self.results_table.horizontalHeader().setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
            
            # 设置表格默认按指数代码列排序
            self.results_table.sortByColumn(1, Qt.SortOrder.AscendingOrder)
            
            # 设置自定义排序委托
            header = self.results_table.horizontalHeader()
            try:
                # 尝试断开之前的连接
                header.sectionClicked.disconnect(self._on_header_clicked)
            except TypeError:
                # 如果之前没有连接，会出现TypeError，可以忽略
                pass
            header.sectionClicked.connect(self._on_header_clicked)
            
            # 重新启用排序
            self.results_table.setSortingEnabled(True)
            
            # 更新状态栏
            self.statusBar().showMessage(f"查询完成，共找到 {len(self.query_results)} 个指数的数据", 5000)
            
            # 添加全选/取消全选按钮
            if not hasattr(self, 'selection_buttons_added'):
                selection_buttons_layout = QHBoxLayout()
                
                select_all_btn = QPushButton("全选")
                select_all_btn.clicked.connect(self._select_all_checkboxes)
                
                deselect_all_btn = QPushButton("全不选")
                deselect_all_btn.clicked.connect(self._deselect_all_checkboxes)
                
                # 添加"应用选择"按钮
                apply_selection_btn = QPushButton("应用选择")
                apply_selection_btn.clicked.connect(self._apply_selection)
                apply_selection_btn.setToolTip("将当前选中的行转换为勾选状态")
                
                selection_buttons_layout.addWidget(select_all_btn)
                selection_buttons_layout.addWidget(deselect_all_btn)
                selection_buttons_layout.addWidget(apply_selection_btn)
                
                # 在表格上方添加按钮
                widget_index = self.centralWidget().layout().indexOf(self.results_table)
                self.centralWidget().layout().insertLayout(widget_index, selection_buttons_layout)
                
                # 记录已添加按钮
                self.selection_buttons_added = True
            
        except Exception as e:
            logger.error(f"更新结果表格时出错: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "更新表格错误", f"更新结果表格时出错: {str(e)}")
    
    def _select_all_checkboxes(self):
        """全选所有行的复选框，同时选中所有行"""
        # 先选中表格中的所有行
        self.results_table.selectAll()
        
        # 然后勾选所有复选框
        for row in range(self.results_table.rowCount()):
            checkbox = self.results_table.cellWidget(row, 0)
            if isinstance(checkbox, QCheckBox):
                checkbox.setChecked(True)
        
        self.statusBar().showMessage(f"已全选 {self.results_table.rowCount()} 个指数", 3000)
    
    def _deselect_all_checkboxes(self):
        """取消选择所有行的复选框，同时取消选中所有行"""
        # 取消表格中所有行的选中状态
        self.results_table.clearSelection()
        
        # 取消勾选所有复选框
        for row in range(self.results_table.rowCount()):
            checkbox = self.results_table.cellWidget(row, 0)
            if isinstance(checkbox, QCheckBox):
                checkbox.setChecked(False)
        
        self.statusBar().showMessage("已取消选择所有指数", 3000)
    
    def _get_checked_rows(self):
        """获取所有被勾选的行的原始索引"""
        checked_original_rows = []
        for row in range(self.results_table.rowCount()):
            checkbox = self.results_table.cellWidget(row, 0)
            if isinstance(checkbox, QCheckBox) and checkbox.isChecked():
                # 获取存储在复选框属性中的原始行索引
                original_row = checkbox.property("original_row")
                if original_row is not None:
                    checked_original_rows.append(original_row)
                    # 在日志中记录当前视图行和原始行的对应关系，用于调试
                    logger.debug(f"选中了视图中的第 {row} 行，对应原始数据中的第 {original_row} 行")
        
        if checked_original_rows:
            logger.info(f"选中了 {len(checked_original_rows)} 个指数，原始行索引为: {checked_original_rows}")
        return checked_original_rows
    
    def _export_results(self):
        """导出查询结果到CSV文件"""
        try:
            if not self.query_results:
                QMessageBox.warning(self, "导出结果", "没有可导出的查询结果")
                return
            
            # 选择保存文件路径
            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出查询结果", "", "CSV文件 (*.csv);;所有文件 (*)"
            )
            
            if not file_path:
                return  # 用户取消
            
            # 构建结果DataFrame
            df = pd.DataFrame(self.query_results)
            
            # 重命名列
            column_mapping = {
                'index_code': '指数代码',
                'index_name': '指数名称',
                'query_date': '查询日期',
                'actual_date': '实际日期',
                'date_diff': '日期差(天)'
            }
            
            # 应用列重命名
            df = df.rename(columns=column_mapping)
            
            # 确保日期列格式化为字符串
            if '查询日期' in df.columns and isinstance(df['查询日期'].iloc[0], datetime):
                df['查询日期'] = df['查询日期'].dt.strftime('%Y-%m-%d')
            if '实际日期' in df.columns and isinstance(df['实际日期'].iloc[0], pd.Timestamp):
                df['实际日期'] = df['实际日期'].dt.strftime('%Y-%m-%d')
            
            # 保存到CSV
            df.to_csv(file_path, index=False, encoding='utf-8-sig')
            
            QMessageBox.information(self, "导出结果", f"查询结果已成功导出到:\n{file_path}")
            
        except Exception as e:
            logger.error(f"导出查询结果时出错: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "导出错误", f"导出结果时出错: {str(e)}")
    
    def _on_table_selection_changed(self):
        """处理表格选中行变化，只记录选中的行，不自动勾选"""
        try:
            # 获取选中的行索引
            self.selected_rows = sorted(set(item.row() for item in self.results_table.selectedItems()))
            
            # 更新状态栏
            if self.selected_rows:
                self.statusBar().showMessage(f"已选中 {len(self.selected_rows)} 个指数，请点击'应用选择'按钮确认勾选", 3000)
        except Exception as e:
            logger.error(f"处理表格选择变更时出错: {str(e)}", exc_info=True)
            
    def _apply_selection(self):
        """将当前表格中选中的行应用为勾选状态"""
        try:
            if not self.selected_rows:
                self.statusBar().showMessage("请先选择要勾选的指数行", 3000)
                return
                
            # 勾选所有选中的行
            for row in self.selected_rows:
                checkbox = self.results_table.cellWidget(row, 0)
                if isinstance(checkbox, QCheckBox):
                    checkbox.setChecked(True)
            
            self.statusBar().showMessage(f"已将 {len(self.selected_rows)} 个选中的指数应用为勾选状态", 3000)
        except Exception as e:
            logger.error(f"应用选择时出错: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "应用选择错误", f"应用选择时出错: {str(e)}")
    
    def _send_to_backtest(self):
        """发送选中的指数到回测系统"""
        try:
            # 确保回测系统引用有效
            if self.parent_backtest_ui is None:
                QMessageBox.warning(self, "发送到回测系统", "无法连接到回测系统")
                return
            
            # 检查是否有查询结果
            if not self.query_results:
                QMessageBox.warning(self, "发送到回测系统", "没有查询结果可发送")
                return
            
            # 获取勾选的行
            checked_indices = []
            debug_info = []  # 用于调试信息
            
            for row in range(self.results_table.rowCount()):
                checkbox = self.results_table.cellWidget(row, 0)
                if isinstance(checkbox, QCheckBox) and checkbox.isChecked():
                    # 从表格中直接获取代码，避免使用original_row间接查找
                    index_code_item = self.results_table.item(row, 1)
                    if index_code_item:
                        index_code = index_code_item.text().strip()
                        index_name_item = self.results_table.item(row, 2)
                        index_name = index_name_item.text() if index_name_item else "未知"
                        
                        # 调试信息
                        original_row = checkbox.property("original_row")
                        debug_info.append(f"视图行:{row}, 原始行:{original_row}, 代码:{index_code}")
                        
                        checked_indices.append((index_code, index_name))
            
            # 记录详细调试信息
            logger.info(f"选中行的详细信息: {debug_info}")
            
            # 如果没有勾选行，提示用户勾选或确认发送所有结果
            if not checked_indices:
                reply = QMessageBox.question(
                    self, 
                    "发送到回测系统", 
                    f"您没有勾选任何指数，是否发送所有 {len(self.query_results)} 个指数到回测系统？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No
                )
                
                if reply == QMessageBox.StandardButton.Yes:
                    # 使用所有查询结果
                    checked_indices = [(result['index_code'], result['index_name']) 
                                      for result in self.query_results]
                else:
                    return  # 用户取消
            
            # 获取指数代码列表
            indices_to_send = [code for code, _ in checked_indices]
            display_codes = [f"{code} ({name})" for code, name in checked_indices]
            
            if not indices_to_send:
                QMessageBox.warning(self, "发送到回测系统", "没有找到有效的指数代码可发送")
                return
                
            # 输出日志，便于调试
            logger.info(f"准备发送的指数代码: {indices_to_send}")
            
            # 发送指数列表到回测系统
            self.parent_backtest_ui.select_indices_from_query(indices_to_send)
            
            # 提示用户检查指数是否已勾选
            QMessageBox.information(
                self, 
                "发送到回测系统", 
                f"已发送 {len(indices_to_send)} 个指数到回测系统。\n\n请检查回测系统中\"指数选择\"区域，确认相应指数已被勾选。"
            )
            
            # 将回测系统窗口前置显示
            self.parent_backtest_ui.activateWindow()
            self.parent_backtest_ui.raise_()
            
        except Exception as e:
            error_msg = f"发送到回测系统时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            QMessageBox.critical(self, "发送错误", error_msg)
    
    def _on_header_clicked(self, logical_index):
        """处理表头点击事件，确保排序考虑正负号"""
        try:
            # 检查是否是指标列
            is_indicator_column = logical_index >= 5 and logical_index - 5 < len(self.selected_indicators)
            indicator_name = self.selected_indicators[logical_index - 5] if is_indicator_column else "非指标列"
            
            # 记录是否是指数代码列（索引为1）
            is_index_code_column = logical_index == 1
            
            # 获取当前排序顺序
            if self.results_table.horizontalHeader().sortIndicatorSection() == logical_index:
                # 如果点击的是当前排序列，则切换排序顺序
                order = self.results_table.horizontalHeader().sortIndicatorOrder()
                new_order = Qt.SortOrder.AscendingOrder if order == Qt.SortOrder.DescendingOrder else Qt.SortOrder.DescendingOrder
            else:
                # 第一次点击时使用降序
                new_order = Qt.SortOrder.DescendingOrder
            
            # 临时禁用排序
            self.results_table.setSortingEnabled(False)
            
            # 打印排序信息，便于调试
            print(f"正在对列 {logical_index} ({indicator_name}) 进行排序，顺序为：{'降序' if new_order == Qt.SortOrder.DescendingOrder else '升序'}")
            
            # 获取所有行的数据
            rows_data = []
            for row in range(self.results_table.rowCount()):
                item = self.results_table.item(row, logical_index)
                if item:
                    # 尝试直接获取EditRole数据，这应该是数值或字符串
                    value = item.data(Qt.ItemDataRole.EditRole)
                    
                    # 记录原始行索引和排序值
                    rows_data.append((row, value))
                    
                    # 只有在指标列且是前5行时才打印详细信息
                    if is_indicator_column and row < 5:
                        print(f"行 {row} 的排序值: {value}, 类型: {type(value)}")
            
            # 定义排序键函数
            def sort_key(item):
                row, val = item
                
                # 处理None值
                if val is None:
                    return (True, 0)  # None值放在最后
                
                # 对于指标列，尝试进行数值排序
                if is_indicator_column:
                    # 如果已经是数值类型，直接使用
                    if isinstance(val, (int, float)):
                        return (False, float(val))
                    
                    # 如果是字符串，尝试提取数值进行排序
                    if isinstance(val, str):
                        try:
                            # 提取数字部分
                            numeric_str = ''.join(c for c in val if c.isdigit() or c in '.-')
                            if numeric_str:
                                return (False, float(numeric_str))
                        except (ValueError, TypeError):
                            pass
                
                # 对于指数代码列，保持字符串排序
                # 对于其他列或无法提取数值的情况，使用字符串比较
                return (False, str(val))
            
            # 按照指定列排序
            if new_order == Qt.SortOrder.AscendingOrder:
                rows_data.sort(key=sort_key)
            else:
                rows_data.sort(key=sort_key, reverse=True)
            
            # 打印排序后的前几行顺序
            print("排序后的前5行顺序:")
            for i, (old_row, value) in enumerate(rows_data[:5]):
                print(f"新行 {i} <- 原行 {old_row} (值: {value})")
            
            # 重新排列表格行
            for new_row, (old_row, _) in enumerate(rows_data):
                # 交换行
                self._move_table_row(old_row, new_row)
            
            # 设置排序指示器
            self.results_table.horizontalHeader().setSortIndicator(logical_index, new_order)
            
            # 重新启用排序
            self.results_table.setSortingEnabled(True)
            
        except Exception as e:
            logger.error(f"处理表头点击事件时出错: {str(e)}", exc_info=True)
            print(f"排序错误: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def _move_table_row(self, source_row, target_row):
        """移动表格行从源行到目标行"""
        if source_row == target_row:
            return
            
        # 存储源行数据
        row_data = []
        source_original_row = None
        for col in range(self.results_table.columnCount()):
            if col == 0:  # 复选框列
                checkbox = self.results_table.cellWidget(source_row, col)
                if isinstance(checkbox, QCheckBox):
                    # 保存源行的original_row属性
                    source_original_row = checkbox.property("original_row")
                    row_data.append((col, None, checkbox.isChecked(), source_original_row))
                else:
                    row_data.append((col, None, False, None))
            else:
                item = self.results_table.item(source_row, col)
                if item:
                    row_data.append((col, item.clone(), None, None))
                else:
                    row_data.append((col, None, None, None))
        
        # 记录目标位置原来的original_row
        target_original_rows = {}
        
        # 从下到上移动
        if source_row > target_row:
            for row in range(source_row, target_row, -1):
                for col in range(self.results_table.columnCount()):
                    if col == 0:  # 复选框列
                        checkbox_above = self.results_table.cellWidget(row-1, col)
                        checkbox = self.results_table.cellWidget(row, col)
                        if isinstance(checkbox_above, QCheckBox) and isinstance(checkbox, QCheckBox):
                            # 保存original_row属性
                            original_row_above = checkbox_above.property("original_row")
                            # 设置新的勾选状态和original_row
                            checkbox.setChecked(checkbox_above.isChecked())
                            checkbox.setProperty("original_row", original_row_above)
                    else:
                        item_above = self.results_table.item(row-1, col)
                        if item_above:
                            self.results_table.setItem(row, col, item_above.clone())
                        else:
                            self.results_table.setItem(row, col, None)
        # 从上到下移动
        else:
            for row in range(source_row, target_row):
                for col in range(self.results_table.columnCount()):
                    if col == 0:  # 复选框列
                        checkbox_below = self.results_table.cellWidget(row+1, col)
                        checkbox = self.results_table.cellWidget(row, col)
                        if isinstance(checkbox_below, QCheckBox) and isinstance(checkbox, QCheckBox):
                            # 保存original_row属性
                            original_row_below = checkbox_below.property("original_row")
                            # 设置新的勾选状态和original_row
                            checkbox.setChecked(checkbox_below.isChecked())
                            checkbox.setProperty("original_row", original_row_below)
                    else:
                        item_below = self.results_table.item(row+1, col)
                        if item_below:
                            self.results_table.setItem(row, col, item_below.clone())
                        else:
                            self.results_table.setItem(row, col, None)
        
        # 恢复源行数据到目标行
        for col, item, checked, original_row in row_data:
            if col == 0:  # 复选框列
                checkbox = self.results_table.cellWidget(target_row, col)
                if isinstance(checkbox, QCheckBox):
                    checkbox.setChecked(checked)
                    # 恢复源行的original_row属性
                    if original_row is not None:
                        checkbox.setProperty("original_row", original_row)
                    else:
                        checkbox.setProperty("original_row", source_row)
            else:
                if item:
                    self.results_table.setItem(target_row, col, item)
                else:
                    self.results_table.setItem(target_row, col, None)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = IndexIndicatorsQueryUI()
    window.show()
    
    # 确保应用程序退出前正确清理资源
    app.aboutToQuit.connect(window.close)
    
    sys.exit(app.exec()) 
