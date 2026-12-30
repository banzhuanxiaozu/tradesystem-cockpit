import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, 
    QLineEdit, QComboBox, QPushButton, QTextEdit, QGroupBox, QWidget, QTableWidget, 
    QTableWidgetItem, QFileDialog, QMessageBox, QCalendarWidget, QDialog, 
    QSizePolicy, QCheckBox, QListWidget, QListWidgetItem, QProgressDialog,
    QFrame, QSplitter, QAbstractItemView, QHeaderView, QDateEdit, QSpinBox
)
from PyQt6.QtCore import QDate, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QAction
import glob

# 导入技术指标计算器
from technical_indicators import TechnicalIndicatorCalculator
from custom_indicators import register_custom_indicators
from index_path_utils import resolve_data_dir, find_codebook_file

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("indicator_viewer")

class IndicatorViewerUI(QMainWindow):
    def __init__(self, data_dir="指数策略/csi_data"):
        super().__init__()
        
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
        
        # 初始化数据相关变量
        self.current_data = None
        self.current_index = None
        self.current_index_name = None
        self.filtered_data = None
        
        # 初始化UI
        self.initUI()
        
        logger.info("指标查看器初始化完成")
        
    def _get_available_indices(self):
        """获取可用指数列表"""
        indices = []
        
        try:
            # 从ETF代码.xlsx读取指数列表
            etf_file = find_codebook_file("ETF代码.xlsx", self.data_dir)

            if etf_file and os.path.exists(etf_file):
                try:
                    etf_df = pd.read_excel(etf_file)
                    code_column = '指数代码'
                    name_column = etf_df.columns[1] if len(etf_df.columns) > 1 else '指数名称'
                    
                    self.index_name_mapping = dict(zip(etf_df[code_column].astype(str), etf_df[name_column].astype(str)))
                    
                    for code, name in self.index_name_mapping.items():
                        indices.append((code, name))
                        
                    logger.info(f"从ETF代码.xlsx加载了 {len(indices)} 个指数")
                except Exception as e:
                    logger.error(f"读取ETF代码.xlsx文件时出错: {e}")
                    self.index_name_mapping = {}
            else:
                logger.warning(
                    "ETF代码.xlsx文件不存在，从CSV文件读取。候选路径: %s",
                    etf_file or "未找到",
                )
                self.index_name_mapping = {}
                
                # 从CSV文件读取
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
            
        if index_code in self.index_name_mapping:
            return self.index_name_mapping[index_code]
        
        for code, name in self.available_indices:
            if code == index_code:
                return name
                
        return f"指数{index_code}"
    
    def initUI(self):
        """初始化UI"""
        self.setWindowTitle('指标查看器')
        self.resize(1400, 900)
        
        # 创建菜单栏
        self._create_menu_bar()
        
        # 创建主布局
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)
        
        # 创建控制面板
        control_panel = self._create_control_panel()
        main_layout.addWidget(control_panel)
        
        # 创建数据表格
        self.data_table = self._create_data_table()
        main_layout.addWidget(self.data_table)
        
        # 创建状态信息
        self.status_label = QLabel("准备就绪 - 请选择指数")
        main_layout.addWidget(self.status_label)
        
        self.statusBar().showMessage('指标查看器已启动')
        
    def _create_menu_bar(self):
        """创建菜单栏"""
        menubar = self.menuBar()
        
        # 文件菜单
        file_menu = menubar.addMenu('文件')
        
        # 导出数据
        export_action = QAction('导出数据...', self)
        export_action.triggered.connect(self._export_data)
        file_menu.addAction(export_action)
        
        file_menu.addSeparator()
        
        # 退出
        exit_action = QAction('退出', self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # 工具菜单
        tools_menu = menubar.addMenu('工具')
        
        # 重新计算指标
        recalc_action = QAction('重新计算指标', self)
        recalc_action.triggered.connect(self._recalculate_indicators)
        tools_menu.addAction(recalc_action)
        
        # 清空缓存
        clear_cache_action = QAction('清空数据缓存', self)
        clear_cache_action.triggered.connect(self._clear_cache)
        tools_menu.addAction(clear_cache_action)
        
    def _create_control_panel(self):
        """创建控制面板"""
        group = QGroupBox("数据控制")
        layout = QGridLayout()
        
        # 指数选择
        index_label = QLabel("选择指数:")
        self.index_combo = QComboBox()
        self.index_combo.setMinimumWidth(200)
        
        for index_code, index_name in self.available_indices:
            self.index_combo.addItem(f"{index_code} - {index_name}", index_code)
        
        # 日期范围选择
        date_start_label = QLabel("开始日期:")
        self.date_start = QDateEdit()
        self.date_start.setDate(QDate.currentDate().addYears(-1))
        self.date_start.setCalendarPopup(True)
        
        date_end_label = QLabel("结束日期:")
        self.date_end = QDateEdit()
        self.date_end.setDate(QDate.currentDate())
        self.date_end.setCalendarPopup(True)
        
        # 显示行数控制
        rows_label = QLabel("显示行数:")
        self.rows_spinbox = QSpinBox()
        self.rows_spinbox.setMinimum(10)
        self.rows_spinbox.setMaximum(10000)
        self.rows_spinbox.setValue(100)
        
        # 按钮
        self.load_button = QPushButton("加载数据")
        self.load_button.clicked.connect(self._load_data)
        self.load_button.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 8px;")
        
        self.refresh_button = QPushButton("刷新显示")
        self.refresh_button.clicked.connect(self._refresh_display)
        self.refresh_button.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold; padding: 8px;")
        
        # 布局
        layout.addWidget(index_label, 0, 0)
        layout.addWidget(self.index_combo, 0, 1)
        layout.addWidget(date_start_label, 0, 2)
        layout.addWidget(self.date_start, 0, 3)
        layout.addWidget(date_end_label, 0, 4)
        layout.addWidget(self.date_end, 0, 5)
        
        layout.addWidget(rows_label, 1, 0)
        layout.addWidget(self.rows_spinbox, 1, 1)
        layout.addWidget(self.load_button, 1, 2)
        layout.addWidget(self.refresh_button, 1, 3)
        
        group.setLayout(layout)
        return group
        
    def _create_data_table(self):
        """创建数据表格"""
        table = QTableWidget()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        table.setAlternatingRowColors(True)
        
        # 设置表格属性
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        table.verticalHeader().setDefaultSectionSize(25)
        
        return table
    
    def _load_data(self):
        """加载选中指数的数据"""
        try:
            # 获取选中的指数
            index_code = self.index_combo.currentData()
            if not index_code:
                QMessageBox.warning(self, "加载数据", "请选择一个有效的指数")
                return
            
            index_name = self.get_index_name(index_code)
            
            self.status_label.setText(f"正在加载 {index_code}({index_name}) 数据...")
            QApplication.processEvents()
            
            # 创建进度对话框
            progress = QProgressDialog("正在加载指标数据...", "取消", 0, 100, self)
            progress.setWindowTitle("加载进度")
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setValue(10)
            progress.show()
            
            # 优先从processed_data目录加载
            processed_file = os.path.join(self.processed_dir, f"{index_code}-{index_name}_indicators.csv")
            
            if os.path.exists(processed_file):
                # 加载已处理的数据
                encodings = ['utf-8-sig', 'gbk', 'gb2312', 'utf-8']
                for encoding in encodings:
                    try:
                        self.current_data = pd.read_csv(processed_file, encoding=encoding)
                        self.current_data['date'] = pd.to_datetime(self.current_data['date'])
                        break
                    except UnicodeDecodeError:
                        continue
                
                if self.current_data is None:
                    raise Exception("无法读取已处理的数据文件")
                    
                logger.info(f"从已处理文件加载数据: {len(self.current_data)} 条记录")
                
            else:
                # 从原始数据加载并计算指标
                file_patterns = [
                    f"{index_code}-{index_name}.csv",
                    f"{index_code}.csv",
                ]
                
                raw_data = None
                for pattern in file_patterns:
                    file_path = os.path.join(self.data_dir, pattern)
                    if os.path.exists(file_path):
                        encodings = ['utf-8-sig', 'gbk', 'gb2312', 'utf-8']
                        for encoding in encodings:
                            try:
                                raw_data = pd.read_csv(file_path, encoding=encoding)
                                break
                            except UnicodeDecodeError:
                                continue
                        if raw_data is not None:
                            break
                
                if raw_data is None:
                    raise Exception(f"找不到指数 {index_code} 的数据文件")
                
                progress.setValue(30)
                
                # 标准化列名
                column_mapping = {
                    '日期': 'date', '收盘': 'close', '开盘': 'open',
                    '最高': 'high', '最低': 'low', '成交量': 'volume', '成交额': 'amount'
                }
                raw_data = raw_data.rename(columns=column_mapping)
                raw_data['date'] = pd.to_datetime(raw_data['date'])
                
                progress.setValue(50)
                
                # 计算所有技术指标
                self.current_data = self.calculator.calculate_indicators(raw_data.copy())
                
                progress.setValue(80)
                
                # 保存处理结果
                try:
                    self.current_data.to_csv(processed_file, index=False, encoding='utf-8-sig')
                    logger.info(f"已保存处理结果到: {processed_file}")
                except Exception as e:
                    logger.warning(f"保存处理结果失败: {e}")
            
            progress.setValue(100)
            progress.close()
            
            # 设置当前指数信息
            self.current_index = index_code
            self.current_index_name = index_name
            
            # 显示数据
            self._display_data()
            
            self.status_label.setText(f"已加载 {index_code}({index_name}) 数据，共 {len(self.current_data)} 条记录")
            logger.info(f"成功加载指数 {index_code} 数据")
            
        except Exception as e:
            error_msg = f"加载数据时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            QMessageBox.critical(self, "加载错误", error_msg)
            self.status_label.setText("加载失败")
    
    def _display_data(self):
        """显示数据到表格"""
        if self.current_data is None or len(self.current_data) == 0:
            return
        
        try:
            # 获取日期范围 - 修复QDate转换问题
            start_qdate = self.date_start.date()
            end_qdate = self.date_end.date()
            
            # 转换为Python date对象
            import datetime
            start_date = datetime.date(start_qdate.year(), start_qdate.month(), start_qdate.day())
            end_date = datetime.date(end_qdate.year(), end_qdate.month(), end_qdate.day())
            
            # 筛选日期范围
            mask = (self.current_data['date'].dt.date >= start_date) & (self.current_data['date'].dt.date <= end_date)
            filtered_data = self.current_data[mask].copy()
            
            # 限制显示行数
            max_rows = self.rows_spinbox.value()
            if len(filtered_data) > max_rows:
                filtered_data = filtered_data.tail(max_rows)  # 显示最近的数据
            
            self.filtered_data = filtered_data
            
            # 按日期降序排列（最新的在上面）
            display_data = filtered_data.sort_values('date', ascending=False).reset_index(drop=True)
            
            # 设置表格大小
            self.data_table.setRowCount(len(display_data))
            self.data_table.setColumnCount(len(display_data.columns))
            
            # 设置列标题
            self.data_table.setHorizontalHeaderLabels(display_data.columns.tolist())
            
            # 填充数据
            for row in range(len(display_data)):
                for col in range(len(display_data.columns)):
                    value = display_data.iloc[row, col]
                    
                    if pd.isna(value):
                        item = QTableWidgetItem("NaN")
                        item.setForeground(QColor('gray'))
                    elif isinstance(value, (int, float)):
                        if display_data.columns[col] == 'date':
                            item = QTableWidgetItem(str(value))
                        else:
                            item = QTableWidgetItem(f"{value:.4f}")
                            
                            # 设置数值颜色
                            if value > 0:
                                item.setForeground(QColor('red'))
                            elif value < 0:
                                item.setForeground(QColor('green'))
                    elif isinstance(value, pd.Timestamp):
                        item = QTableWidgetItem(value.strftime('%Y-%m-%d'))
                    else:
                        item = QTableWidgetItem(str(value))
                    
                    self.data_table.setItem(row, col, item)
            
            # 调整列宽
            self.data_table.resizeColumnsToContents()
            
            # 设置日期列固定宽度
            if 'date' in display_data.columns:
                date_col_index = display_data.columns.get_loc('date')
                self.data_table.setColumnWidth(date_col_index, 100)
            
            logger.info(f"显示数据: {len(display_data)} 行 x {len(display_data.columns)} 列")
            
        except Exception as e:
            error_msg = f"显示数据时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            QMessageBox.warning(self, "显示错误", error_msg)
    
    def _refresh_display(self):
        """刷新显示"""
        if self.current_data is not None:
            self._display_data()
            self.status_label.setText(f"已刷新显示 - {self.current_index}({self.current_index_name})")
    
    def _export_data(self):
        """导出当前显示的数据"""
        if self.filtered_data is None or len(self.filtered_data) == 0:
            QMessageBox.warning(self, "导出数据", "没有可导出的数据")
            return
        
        try:
            # 选择保存文件
            filename, _ = QFileDialog.getSaveFileName(
                self, "导出数据", 
                f"indicators_{self.current_index}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                "Excel文件 (*.xlsx);;CSV文件 (*.csv)"
            )
            
            if filename:
                if filename.endswith('.xlsx'):
                    # 导出到Excel
                    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                        self.filtered_data.to_excel(writer, sheet_name='指标数据', index=False)
                        
                        # 添加统计信息
                        stats_data = []
                        for col in self.filtered_data.select_dtypes(include=[np.number]).columns:
                            if col != 'date':
                                col_data = self.filtered_data[col].dropna()
                                if len(col_data) > 0:
                                    stats_data.append({
                                        '指标名称': col,
                                        '有效数据量': len(col_data),
                                        'NaN数量': self.filtered_data[col].isna().sum(),
                                        '最小值': col_data.min(),
                                        '最大值': col_data.max(),
                                        '平均值': col_data.mean(),
                                        '标准差': col_data.std()
                                    })
                        
                        if stats_data:
                            stats_df = pd.DataFrame(stats_data)
                            stats_df.to_excel(writer, sheet_name='统计信息', index=False)
                else:
                    # 导出到CSV
                    self.filtered_data.to_csv(filename, index=False, encoding='utf-8-sig')
                
                QMessageBox.information(self, "导出成功", f"数据已导出到:\n{filename}")
                logger.info(f"数据导出完成: {filename}")
                
        except Exception as e:
            error_msg = f"导出数据时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            QMessageBox.critical(self, "导出错误", error_msg)
    
    def _recalculate_indicators(self):
        """重新计算指标"""
        if self.current_index is None:
            QMessageBox.warning(self, "重新计算", "请先选择并加载指数数据")
            return
        
        try:
            reply = QMessageBox.question(
                self, "重新计算", 
                f"确定要重新计算指数 {self.current_index} 的所有指标吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                # 删除已处理的文件
                processed_file = os.path.join(self.processed_dir, f"{self.current_index}-{self.current_index_name}_indicators.csv")
                if os.path.exists(processed_file):
                    os.remove(processed_file)
                
                # 重新加载数据
                self._load_data()
                
        except Exception as e:
            error_msg = f"重新计算指标时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            QMessageBox.critical(self, "计算错误", error_msg)
    
    def _clear_cache(self):
        """清空数据缓存"""
        try:
            reply = QMessageBox.question(
                self, "清空缓存", 
                "确定要清空所有已处理的指标数据缓存吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                # 删除processed_dir中的所有文件
                for file in os.listdir(self.processed_dir):
                    file_path = os.path.join(self.processed_dir, file)
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                
                QMessageBox.information(self, "清空完成", "所有缓存文件已清空")
                logger.info("数据缓存已清空")
                
        except Exception as e:
            error_msg = f"清空缓存时出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            QMessageBox.warning(self, "清空失败", error_msg)

def main():
    app = QApplication(sys.argv)
    
    # 设置应用程序信息
    app.setApplicationName("指标查看器")
    app.setApplicationVersion("1.0")
    
    # 创建主窗口
    window = IndicatorViewerUI()
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main() 
