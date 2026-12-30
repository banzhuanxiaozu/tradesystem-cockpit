import sys
import os
import csv
import pandas as pd
import logging
import numpy as np
import re
from datetime import datetime, date
from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QTableWidget, 
                             QTableWidgetItem, QHeaderView, QLabel, QAbstractItemView,
                             QPushButton, QHBoxLayout, QMessageBox, QProgressBar, QComboBox,
                             QLineEdit, QStyledItemDelegate, QDateEdit, QStyle)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QUrl, QDate, QTimer
from PyQt6.QtGui import QColor, QFont, QDesktopServices, QPalette
from ui_scaling import apply_screen_scaling

# --- Setup Logging ---
log_file_path = os.path.join(os.path.dirname(__file__), 'dashboard_debug.log')
# Basic config for logging to a file. It will overwrite the file each time.
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(threadName)s - %(message)s',
    filename=log_file_path,
    filemode='w' # 'w' to overwrite, 'a' to append
)
# Also log to console for immediate feedback during development
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logging.getLogger().addHandler(console_handler)


class CustomCellDelegate(QStyledItemDelegate):
    """
    A custom delegate to handle robust background coloring for standard cells,
    making it compatible with complex themes like qdarkstyle.
    """
    CUSTOM_BG_ROLE = Qt.ItemDataRole.UserRole + 1
    PARTIAL_BG_ROLE = Qt.ItemDataRole.UserRole + 2  # 新增：部分背景着色角色
    COLOR_MAP = {
        "gain": QColor("#FFCCCC"),
        "loss": QColor("#CCFFCC"),
        # 价格关注高亮颜色
        "attention_blue": QColor("#E3F2FD"),     # 浅蓝色 - 保证盈利价关注
        "attention_orange": QColor("#FFF3E0"),   # 浅橙色 - MA30止盈位关注
        "attention_red": QColor("#FFEBEE"),      # 浅红色 - 动量止损位关注
    }

    def paint(self, painter, option, index):
        # Let the default paint method handle the text and other standard elements
        super().paint(painter, option, index)

        # 检查是否有部分背景着色需求
        partial_bg_data = index.data(self.PARTIAL_BG_ROLE)
        if partial_bg_data:
            color_key, coverage_ratio = partial_bg_data
            self._paint_partial_background(painter, option, index, color_key, coverage_ratio)
            return

        color_key = index.data(self.CUSTOM_BG_ROLE)
        if color_key:
            bg_color = self.COLOR_MAP.get(color_key)
            if bg_color:
                # We need to draw our background under the text, so we do it after super().paint
                # and use composition to make it transparent.
                # A bit of a trick: redraw the background with our color, then let the original text be on top.
                painter.save()

                # If the item is selected, blend our color with the selection color for better visibility
                if option.state & QStyle.StateFlag.State_Selected:
                    selection_color = option.palette.color(QPalette.ColorRole.Highlight)
                    # Simple alpha blend: 60% our color, 40% selection color
                    final_color = QColor.fromRgbF(
                        bg_color.redF() * 0.6 + selection_color.redF() * 0.4,
                        bg_color.greenF() * 0.6 + selection_color.greenF() * 0.4,
                        bg_color.blueF() * 0.6 + selection_color.blueF() * 0.4,
                    )
                    painter.fillRect(option.rect, final_color)
                else:
                    painter.fillRect(option.rect, bg_color)
                
                # Redraw the text on top of our new background with center alignment
                text_rect = option.rect.adjusted(3, 1, -3, -1) # Small margin for text
                # Force center alignment for colored cells (盈亏% column)
                alignment = Qt.AlignmentFlag.AlignCenter
                painter.drawText(text_rect, int(alignment), index.data(Qt.ItemDataRole.DisplayRole))

                painter.restore()

    def _paint_partial_background(self, painter, option, index, color_key, coverage_ratio):
        """绘制部分背景颜色"""
        # 定义状态颜色映射 - 与主类保持一致
        status_colors = {
            "快筛中": QColor("#FFE135"),     # 更深的黄色
            "深度研究": QColor("#4A90E2"),   # 更深的蓝色
            "逻辑跟踪": QColor("#B266CC"),   # 更深的紫色
            "短期看图": QColor("#9B59B6"),   # 更深的紫罗兰色
            "已了结": QColor("#95A5A6"),     # 更深的灰色
        }
        
        # 策略阶段颜色映射 - 纯信号版本
        strategy_stage_colors = {
            "观察": QColor("#9E9E9E"),             # 灰色 - 观察状态
            "持仓等保证盈利": QColor("#3498DB"),    # 蓝色 - 等待保证盈利信号
            "已减仓等MA30清仓": QColor("#FF9800"),  # 橙色 - 减仓并跟踪MA30信号
            "止损": QColor("#E74C3C"),             # 红色 - 止损信号
        }
        
        bg_color = status_colors.get(color_key) or strategy_stage_colors.get(color_key)
        if not bg_color:
            return

        painter.save()

        # 计算需要着色的区域宽度
        total_width = option.rect.width()
        colored_width = int(total_width * coverage_ratio)
        
        # 创建部分着色的矩形区域（从左边开始）
        colored_rect = option.rect.adjusted(0, 0, -(total_width - colored_width), 0)

        # 如果项目被选中，混合选择颜色
        if option.state & QStyle.StateFlag.State_Selected:
            selection_color = option.palette.color(QPalette.ColorRole.Highlight)
            final_color = QColor.fromRgbF(
                bg_color.redF() * 0.6 + selection_color.redF() * 0.4,
                bg_color.greenF() * 0.6 + selection_color.greenF() * 0.4,
                bg_color.blueF() * 0.6 + selection_color.blueF() * 0.4,
            )
            painter.fillRect(colored_rect, final_color)
        else:
            painter.fillRect(colored_rect, bg_color)
        
        # 重新绘制文本，确保居中对齐
        text_rect = option.rect.adjusted(3, 1, -3, -1)
        alignment = Qt.AlignmentFlag.AlignCenter
        painter.drawText(text_rect, int(alignment), index.data(Qt.ItemDataRole.DisplayRole))

        painter.restore()


# 3. Custom Delegate for Date Editing
class DateDelegate(QStyledItemDelegate):
    """A delegate to provide a QDateEdit for date columns."""
    def createEditor(self, parent, option, index):
        # Create the editor widget
        date_editor = QDateEdit(parent)
        date_editor.setCalendarPopup(True)
        # Set a display format that is commonly used and unambiguous
        date_editor.setDisplayFormat("yyyy-MM-dd")
        return date_editor

    def setEditorData(self, editor, index):
        # Get the data from the table model (as string)
        date_str = index.model().data(index, Qt.ItemDataRole.EditRole)
        # Attempt to parse the string into a QDate
        # Use a list of possible formats
        formats_to_try = ["yyyy-MM-dd", "yyyy/MM/dd", "MM/dd/yyyy", "M/d/yyyy"]
        q_date = None
        for fmt in formats_to_try:
            parsed_date = QDate.fromString(date_str, fmt)
            if parsed_date.isValid():
                q_date = parsed_date
                break
        
        # If parsing was successful, set the date on the editor. Otherwise, use today's date.
        if q_date:
            editor.setDate(q_date)
        else:
            editor.setDate(QDate.currentDate())

    def setModelData(self, editor, model, index):
        # Get the QDate from the editor
        q_date = editor.date()
        # Format it as a string and save it back to the model
        model.setData(index, q_date.toString("yyyy-MM-dd"), Qt.ItemDataRole.EditRole)


class CenteredComboBox(QComboBox):
    """
    A custom QComboBox that has centered text, a hidden arrow,
    and opens its dropdown when clicked. It is not user-editable.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditable(True)
        # The line edit controls display and alignment, but should not be writable by the user.
        self.lineEdit().setReadOnly(True)
        self.lineEdit().setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Prevent the line edit from intercepting mouse events
        self.lineEdit().setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def mousePressEvent(self, event):
        """When the widget is clicked, show the dropdown popup."""
        if event.button() == Qt.MouseButton.LeftButton:
            self.showPopup()
        # Call the parent implementation to handle other aspects properly
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        """Handle keyboard navigation properly."""
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.showPopup()
        else:
            super().keyPressEvent(event)


class NumericTableWidgetItem(QTableWidgetItem):
    """A custom QTableWidgetItem for sorting numeric values correctly."""
    def __lt__(self, other):
        # Extracts the first floating point or integer number from the text
        self_num_match = re.search(r'[-+]?\d*\.\d+|\d+', self.text())
        other_num_match = re.search(r'[-+]?\d*\.\d+|\d+', other.text())

        # Get the float value if a number was found, otherwise None
        self_val = float(self_num_match.group()) if self_num_match else None
        other_val = float(other_num_match.group()) if other_num_match else None

        # Compare based on what was found
        if self_val is not None and other_val is not None:
            return self_val < other_val
        elif self_val is None and other_val is not None:
            # Treat non-numeric as smaller than numeric (puts them at the top when ascending)
            return True
        elif self_val is not None and other_val is None:
            # Treat numeric as larger than non-numeric (puts them at the bottom when ascending)
            return False
        else:
            # Fallback to standard string comparison if both are non-numeric
            return self.text().lower() < other.text().lower()


class LocalPriceFetchThread(QThread):
    """Worker thread to fetch stock prices from local .pkl files."""
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

class StockDataFetchThread(QThread):
    """Worker thread to fetch complete stock data including strategy info."""
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, codes, data_path):
        super().__init__()
        self.codes = codes
        self.data_path = data_path
        logging.info(f"Stock data fetch thread initialized for {len(codes)} codes.")

    def run(self):
        """获取完整的股票策略数据"""
        logging.info("Stock data fetch thread started.")
        stock_data = {}
        total = len(self.codes)
        if total == 0:
            self.progress.emit(100, "没有可刷新的代码")
            self.finished.emit(stock_data)
            return
            
        try:
            for i, code in enumerate(self.codes):
                try:
                    progress = int((i / total) * 100)
                    self.progress.emit(progress, f"处理 {code}...")
                    
                    clean_code = code.split('.')[0]
                    file_path = os.path.join(self.data_path, f"{clean_code}_daily.pkl")
                    
                    if os.path.exists(file_path):
                        df = pd.read_pickle(file_path)
                        if not df.empty:
                            # 初始化股票数据
                            data = {'code': code}
                            
                            # 1. 检查启动突破策略持有时间列
                            if '启动突破策略持有时间' in df.columns:
                                # 检查当前（最新）的持有时间值
                                current_holding_time = df['启动突破策略持有时间'].iloc[-1]
                                data['current_holding_time'] = current_holding_time
                                
                                if current_holding_time > 0:
                                    # 当前有持仓，查找最近的建仓记录
                                    holding_1_data = df[df['启动突破策略持有时间'] == 1]
                                    if not holding_1_data.empty:
                                        # 获取最新的持有时间=1记录
                                        latest_holding_idx = holding_1_data.index[-1]
                                        
                                        # 2. 反推建仓日期（基于索引转换为日期）
                                        try:
                                            # latest_holding_idx已经是一个Timestamp，直接使用
                                            build_date = latest_holding_idx
                                            data['build_date'] = build_date.strftime('%Y/%m/%d')
                                            logging.info(f"{code}: 找到建仓日期 {data['build_date']}")
                                        except Exception as idx_e:
                                            logging.warning(f"获取建仓日期失败: {idx_e}")
                                            data['build_date'] = datetime.now().strftime('%Y/%m/%d')
                                        
                                        # 3. 获取建仓日期的收盘价作为成本价
                                        close_col = self.find_close_column(df)
                                        if close_col:
                                            data['cost_price'] = df.loc[latest_holding_idx, close_col]
                                            data['current_price'] = df.iloc[-1][close_col]
                                        
                                        # 4. 计算策略价位
                                        strategy_levels = self.calculate_strategy_levels(df, latest_holding_idx)
                                        data.update(strategy_levels)
                                        
                                        # 5. 判断当前策略阶段
                                        data['strategy_stage'] = self.determine_strategy_stage(df, data)
                                        
                                        stock_data[code] = data
                                        logging.info(f"完整数据获取成功 {code}: 建仓={data.get('build_date')}, 成本={data.get('cost_price'):.2f}")
                                    else:
                                        logging.warning(f"{code}: 当前有持仓({current_holding_time})但未找到建仓记录")
                                else:
                                    # 当前持有时间=0，只返回持有时间信息，不设置建仓日期等
                                    stock_data[code] = data
                                    logging.info(f"{code}: 当前持有时间=0，返回基础数据")
                            else:
                                logging.warning(f"{code}: 数据文件中没有'启动突破策略持有时间'列")
                    else:
                        logging.warning(f"数据文件不存在: {file_path}")
                        
                except Exception as e:
                    logging.error(f"处理股票数据失败 {code}: {e}")
            
            logging.info(f"Stock data fetch finished. Found data for {len(stock_data)} codes.")
            self.progress.emit(100, "策略数据获取完成")
            self.finished.emit(stock_data)
            
        except Exception as e:
            logging.critical(f"股票数据获取线程发生严重错误: {e}", exc_info=True)
            self.error.emit(f"股票数据获取线程发生严重错误: {e}")
    
    def find_close_column(self, df):
        """查找收盘价列"""
        for col_name in ['close', 'Close', '收盘']:
            if col_name in df.columns:
                return col_name
        return None
    
    def calculate_strategy_levels(self, df, build_idx):
        """计算策略价位"""
        levels = {}
        try:
            close_col = self.find_close_column(df)
            if not close_col:
                return levels
                
            cost_price = df.loc[build_idx, close_col]
            current_price = df.iloc[-1][close_col]
            
            # 保证盈利价：成本价 * 1.08
            levels['profit_price'] = cost_price * 1.08
            
            # 动量止损位：成本价 * 0.92
            levels['momentum_stop'] = cost_price * 0.92
            
            # MA30止盈位：需要从数据中获取MA30
            if 'MA30' in df.columns:
                levels['ma30_stop'] = df.iloc[-1]['MA30']
            else:
                # 如果没有MA30列，用简单的移动平均计算
                if len(df) >= 30:
                    levels['ma30_stop'] = df[close_col].rolling(30).mean().iloc[-1]
                    
        except Exception as e:
            logging.warning(f"计算策略价位失败: {e}")
            
        return levels
    
    def determine_strategy_stage(self, df, data):
        """判断当前策略阶段"""
        try:
            current_price = data.get('current_price')
            cost_price = data.get('cost_price')
            profit_price = data.get('profit_price')
            momentum_stop = data.get('momentum_stop')
            
            if not all([current_price, cost_price, profit_price, momentum_stop]):
                return ""
            
            # 止损判断
            if current_price <= momentum_stop:
                return "止损"
            
            # 已减仓等MA30清仓判断
            if current_price >= profit_price:
                return "已减仓等MA30清仓"
            
            # 持仓等保证盈利
            return "持仓等保证盈利"
            
        except Exception as e:
            logging.warning(f"判断策略阶段失败: {e}")
            return ""


class TradingDashboardUI(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("交易仪表盘 (Trading Dashboard)")
        apply_screen_scaling(self, width_ratio=0.9, height_ratio=0.9, min_width=1360, min_height=820)
        self.headers = [
            "股票代码", "股票名称", "核心逻辑", "现有仓位", "交易模式", "研究状态", 
            "策略阶段", "保证盈利价", "动量止损位", "MA30止盈位", 
            "成本价", "当前价", "盈亏%", "个股预期回撤", "蓝图链接", "建仓日期", "持有时间", "已卖仓位"
        ]
        self.status_options = ["", "快筛中", "深度研究", "逻辑跟踪", "短期看图", "已了结"]
        self.filter_status_options = ["全部状态"] + self.status_options[1:] # For the filter dropdown
        self.trading_mode_options = ["", "日线动量", "日线MA10", "日线MA30", "日线MA50", "周线MA30", "绝对止损"]
        self.filter_trading_mode_options = ["全部模式"] + self.trading_mode_options[1:]
        # 策略阶段选项 - 纯信号版本
        self.strategy_stage_options = ["", "观察", "持仓等保证盈利", "已减仓等MA30清仓", "止损"]
        # 研究状态选项
        self.research_status_options = ["", "待研究", "研究中", "已完成", "暂缓"]
        # Define color maps for status and trading mode columns
        self.status_colors = {
            "快筛中": QColor("#FFE135"),     # 更深的黄色
            "深度研究": QColor("#4A90E2"),   # 更深的蓝色
            "逻辑跟踪": QColor("#B266CC"),   # 更深的紫色
            "短期看图": QColor("#9B59B6"),   # 更深的紫罗兰色
            "已了结": QColor("#95A5A6"),     # 更深的灰色
        }
        self.trading_mode_colors = {
            "日线动量": QColor("#27AE60"),    # 绿色 - 最短期
            "日线MA10": QColor("#2ECC71"),   # 浅绿色
            "日线MA30": QColor("#F39C12"),   # 橙色 - 中期
            "日线MA50": QColor("#E67E22"),   # 深橙色
            "周线MA30": QColor("#E74C3C"),   # 红色 - 长期
            "绝对止损": QColor("#C0392B"),   # 深红色 - 最严重
        }
        # 策略阶段颜色定义 - 纯信号版本
        self.strategy_stage_colors = {
            "观察": QColor("#9E9E9E"),             # 灰色 - 观察状态
            "持仓等保证盈利": QColor("#3498DB"),    # 蓝色 - 等待保证盈利信号
            "已减仓等MA30清仓": QColor("#FF9800"),  # 橙色 - 减仓并跟踪MA30信号
            "止损": QColor("#E74C3C"),             # 红色 - 止损信号
        }
        # Define which columns should be sorted numerically
        self.numeric_columns = ["现有仓位", "保证盈利价", "动量止损位", "MA30止盈位", "成本价", "当前价", "盈亏%", "个股预期回撤", "持有时间", "已卖仓位"]
        self.numeric_col_indices = [self.headers.index(col) for col in self.numeric_columns]
        # 定义数据文件路径
        self.data_file = os.path.join(os.path.dirname(__file__), 'dashboard_data.csv')
        self.stock_list_file = os.path.join(os.path.dirname(__file__), '..', '总量策略', 'data', '全部A股.xlsx')
        self.stock_df = self.load_stock_list()
        # 添加数据变化跟踪标志
        self.data_changed = False
        self.init_ui()
        self.load_data()
        
        # 初始化编辑模式为关闭状态
        self.set_tables_edit_mode(False)
        
        # 初始化自动刷新定时器
        self.auto_refresh_timer = QTimer()
        self.auto_refresh_timer.timeout.connect(self.auto_refresh_data)
        self.auto_refresh_enabled = False  # 默认关闭自动刷新
        
        # 初始化编辑模式变量
        self.edit_mode_enabled = False  # 默认关闭编辑模式

    def _create_centered_combo(self, items, current_text, row_idx):
        """Creates a CenteredComboBox instance and sets it up."""
        combo = CenteredComboBox()
        combo.addItems(items)

        # Only set current text if it's in the predefined items list
        # This prevents old format options from appearing
        if current_text and current_text in items:
            combo.setCurrentText(current_text)
        else:
            # If the current text is not in the list, default to empty
            combo.setCurrentText("")

        # Connect signal for dynamic coloring and data change tracking
        combo.currentTextChanged.connect(lambda text, r=row_idx: self.on_combo_changed(r))
        return combo

    def load_stock_list(self):
        """Loads the stock list from the excel file."""
        try:
            if os.path.exists(self.stock_list_file):
                # The stock code is in the first column, name in the second.
                df = pd.read_excel(self.stock_list_file, usecols=[0, 1], dtype=str)
                df.columns = ['code', 'name']
                # Ensure stock codes are 6 digits with leading zeros
                df['code'] = df['code'].str.zfill(6)
                return df
            else:
                QMessageBox.warning(self, "缺少文件", f"股票列表文件未找到:\n{self.stock_list_file}\n无法自动填充股票名称。")
                return None
        except Exception as e:
            QMessageBox.critical(self, "加载错误", f"加载股票列表文件时出错:\n{e}")
            return None

    def get_stock_name(self, code):
        """Finds the stock name for a given stock code."""
        if self.stock_df is None or self.stock_df.empty:
            return ""
        # Clean up code, remove suffixes like .SZ, .SH
        clean_code = code.split('.')[0].zfill(6)
        
        result = self.stock_df[self.stock_df['code'] == clean_code]
        if not result.empty:
            return result.iloc[0]['name']
        return ""

    def init_ui(self):
        layout = QVBoxLayout(self)

        # Title Label
        title_label = QLabel("交易仪表盘 (Trading Dashboard)")
        title_label.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        layout.addWidget(title_label)

        # Total Position Display
        self.total_position_label = QLabel("当前总仓位: 计算中...")
        self.total_position_label.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        self.total_position_label.setStyleSheet("QLabel { color: #2E7D32; padding: 5px; background-color: #E8F5E8; border: 1px solid #2E7D32; border-radius: 3px; }")
        layout.addWidget(self.total_position_label)

        # Max Drawdown Display
        self.max_drawdown_label = QLabel("最大回撤（全部止损）: 计算中...")
        self.max_drawdown_label.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        self.max_drawdown_label.setStyleSheet("QLabel { color: #E74C3C; padding: 5px; background-color: #FFEBEE; border: 1px solid #E74C3C; border-radius: 3px; }")
        layout.addWidget(self.max_drawdown_label)

        # 4. Filter Layout
        filter_layout = QHBoxLayout()
        filter_layout.addWidget(QLabel("按状态筛选:"))
        self.status_filter_combo = QComboBox()
        self.status_filter_combo.addItems(self.filter_status_options)
        self.status_filter_combo.currentTextChanged.connect(self.filter_table)
        filter_layout.addWidget(self.status_filter_combo)

        filter_layout.addWidget(QLabel("按模式筛选:"))
        self.trading_mode_filter_combo = QComboBox()
        self.trading_mode_filter_combo.addItems(self.filter_trading_mode_options)
        self.trading_mode_filter_combo.currentTextChanged.connect(self.filter_table)
        filter_layout.addWidget(self.trading_mode_filter_combo)

        filter_layout.addStretch() # Add a stretch to push buttons to the right
        layout.addLayout(filter_layout)

        # Button layout
        button_layout = QHBoxLayout()
        
        # 添加行按钮 - 使用下拉菜单支持多个表格
        from PyQt6.QtWidgets import QMenu
        self.add_row_button = QPushButton("添加行")
        # 默认点击添加到核心持仓
        self.add_row_button.clicked.connect(lambda: self.add_row_to_table(self.table_widget))
        
        # 添加下拉菜单选项
        add_row_menu = QMenu(self)
        add_row_menu.addAction("添加到核心持仓", lambda: self.add_row_to_table(self.table_widget))
        add_row_menu.addAction("添加到观察仓", lambda: self.add_row_to_table(self.watch_table_widget))
        add_row_menu.addAction("添加到非标准仓", lambda: self.add_row_to_table(self.nonstandard_table_widget))
        self.add_row_button.setMenu(add_row_menu)
        button_layout.addWidget(self.add_row_button)

        self.remove_row_button = QPushButton("删除选中行")
        self.remove_row_button.clicked.connect(self.remove_row)
        button_layout.addWidget(self.remove_row_button)

        self.save_button = QPushButton("保存更改")
        self.save_button.clicked.connect(self.save_data)
        button_layout.addWidget(self.save_button)
        
        # Add refresh button
        self.refresh_button = QPushButton("智能刷新")
        self.refresh_button.clicked.connect(self.start_price_refresh)
        button_layout.insertWidget(2, self.refresh_button) # Insert it before stretch
        
        # Add auto refresh toggle button
        self.auto_refresh_button = QPushButton("开启自动刷新")
        self.auto_refresh_button.clicked.connect(self.toggle_auto_refresh)
        button_layout.insertWidget(3, self.auto_refresh_button)
        
        # Add auto refresh interval combo
        self.auto_refresh_combo = QComboBox()
        self.auto_refresh_combo.addItems(["30秒", "1分钟", "2分钟", "5分钟", "10分钟"])
        self.auto_refresh_combo.setCurrentText("2分钟")
        button_layout.insertWidget(4, self.auto_refresh_combo)
        
        # Add edit mode toggle button
        self.edit_mode_button = QPushButton("开启编辑")
        self.edit_mode_button.clicked.connect(self.toggle_edit_mode)
        self.edit_mode_button.setStyleSheet("QPushButton { background-color: #E8F5E8; color: #388E3C; }")
        button_layout.insertWidget(5, self.edit_mode_button)
        
        layout.addLayout(button_layout)
        
        # Add a status bar/progress bar
        self.status_label = QLabel("准备就绪")
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        status_layout = QHBoxLayout()
        status_layout.addWidget(self.status_label)
        status_layout.addWidget(self.progress_bar)
        layout.addLayout(status_layout)


        # 核心持仓标题
        self.holding_label = QLabel("核心持仓")
        self.holding_label.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        self.holding_label.setStyleSheet("QLabel { color: #388E3C; padding: 5px; background-color: #E8F5E8; border: 1px solid #388E3C; border-radius: 3px; margin-bottom: 5px; }")
        layout.addWidget(self.holding_label)

        # 持仓表格 (保持原来的table_widget名称以兼容现有代码)
        self.table_widget = QTableWidget()
        self.table_widget.setColumnCount(len(self.headers))
        self.table_widget.setHorizontalHeaderLabels(self.headers)
        
        # 观察仓标题 - 添加上边距与持仓表格分开
        self.watch_label = QLabel("观察仓")
        self.watch_label.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        self.watch_label.setStyleSheet("QLabel { color: #2E86AB; padding: 5px; background-color: #E3F2FD; border: 1px solid #2E86AB; border-radius: 3px; margin-top: 15px; margin-bottom: 5px; }")
        
        # 观察仓表格
        self.watch_table_widget = QTableWidget()
        self.watch_table_widget.setColumnCount(len(self.headers))
        self.watch_table_widget.setHorizontalHeaderLabels(self.headers)
        
        # 非标准仓标题
        self.nonstandard_label = QLabel("非标准仓")
        self.nonstandard_label.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        self.nonstandard_label.setStyleSheet("QLabel { color: #F39C12; padding: 5px; background-color: #FEF9E7; border: 1px solid #F39C12; border-radius: 3px; margin-top: 15px; margin-bottom: 5px; }")
        
        # 非标准仓表格
        self.nonstandard_table_widget = QTableWidget()
        self.nonstandard_table_widget.setColumnCount(len(self.headers))
        self.nonstandard_table_widget.setHorizontalHeaderLabels(self.headers)
        
        # Use a custom delegate for robust cell coloring for all tables
        self.watch_table_widget.setItemDelegate(CustomCellDelegate(self.watch_table_widget))
        self.table_widget.setItemDelegate(CustomCellDelegate(self.table_widget))
        self.nonstandard_table_widget.setItemDelegate(CustomCellDelegate(self.nonstandard_table_widget))

        # Build a robust stylesheet for QComboBoxes to hide the arrow and handle coloring.
        combo_stylesheet = """
            QComboBox { 
                border: none; /* No border for a flat look */
                padding-left: 4px; /* A little padding for text */
            }
            /* This targets the button part of the combo box */
            QComboBox::drop-down {
                border: none;
                width: 0px; /* Hide the dropdown button */
            }
            /* This hides the actual arrow image */
            QComboBox::down-arrow {
                image: none;
                border: 0px;
                width: 0px;
            }
        """
        # 为交易模式列和策略阶段列添加颜色样式，研究状态列由delegate处理
        for text, color in self.trading_mode_colors.items():
            if text:
                # Use a custom property "cell_color_state" for styling
                combo_stylesheet += f'QComboBox[cell_color_state="{text}"] {{ background-color: {color.name()}; }}\n'
        
        # 为策略阶段列添加颜色样式
        for text, color in self.strategy_stage_colors.items():
            if text:
                combo_stylesheet += f'QComboBox[strategy_stage_color="{text}"] {{ background-color: {color.name()}; }}\n'
        
        # 将样式应用到所有表格
        self.watch_table_widget.setStyleSheet(combo_stylesheet)
        self.table_widget.setStyleSheet(combo_stylesheet)
        self.nonstandard_table_widget.setStyleSheet(combo_stylesheet)

        # 配置所有表格
        self.setup_table(self.watch_table_widget)
        self.setup_table(self.table_widget)
        self.setup_table(self.nonstandard_table_widget)
        
        # 将表格添加到布局
        layout.addWidget(self.table_widget)
        layout.addWidget(self.watch_label)
        layout.addWidget(self.watch_table_widget)
        layout.addWidget(self.nonstandard_label)
        layout.addWidget(self.nonstandard_table_widget)

    def setup_table(self, table):
        """配置表格的通用设置"""
        # Table settings
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        
        # Set specific column widths
        table.setColumnWidth(self.headers.index('股票代码'), 80)
        table.setColumnWidth(self.headers.index('股票名称'), 80)
        table.setColumnWidth(self.headers.index('核心逻辑'), 120)
        table.setColumnWidth(self.headers.index('现有仓位'), 70)
        table.setColumnWidth(self.headers.index('交易模式'), 80)
        table.setColumnWidth(self.headers.index('研究状态'), 80)
        table.setColumnWidth(self.headers.index('策略阶段'), 150)  # 更宽的策略阶段列
        table.setColumnWidth(self.headers.index('保证盈利价'), 85)
        table.setColumnWidth(self.headers.index('动量止损位'), 85)
        table.setColumnWidth(self.headers.index('MA30止盈位'), 85)
        table.setColumnWidth(self.headers.index('成本价'), 70)
        table.setColumnWidth(self.headers.index('当前价'), 70)
        table.setColumnWidth(self.headers.index('盈亏%'), 70)
        table.setColumnWidth(self.headers.index('个股预期回撤'), 90)
        table.setColumnWidth(self.headers.index('蓝图链接'), 80)
        table.setColumnWidth(self.headers.index('建仓日期'), 90)
        table.setColumnWidth(self.headers.index('持有时间'), 70)
        table.setColumnWidth(self.headers.index('已卖仓位'), 70)
        
        # Make the last section stretch to fill available space
        table.horizontalHeader().setStretchLastSection(True)
        table.verticalHeader().setVisible(False)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSortingEnabled(True)
        table.cellClicked.connect(self.on_cell_clicked)
        
        # Ensure table takes full width and is properly aligned
        table.setMinimumWidth(800)
        table.horizontalHeader().setStretchLastSection(True)
        
        # Connect item changed signal
        table.itemChanged.connect(self.on_item_changed)
        
        # Set custom delegate for the date column
        date_col_idx = self.headers.index('建仓日期')
        table.setItemDelegateForColumn(date_col_idx, DateDelegate(table))

    def move_row_to_watch_table(self, row, data):
        """将行从持仓表格移动到观察仓表格"""
        # 获取原始行的所有数据
        row_data = []
        for col in range(self.table_widget.columnCount()):
            item = self.table_widget.item(row, col)
            if item:
                row_data.append(item.text())
            else:
                # 检查是否是下拉框
                widget = self.table_widget.cellWidget(row, col)
                if isinstance(widget, QComboBox):
                    row_data.append(widget.currentText())
                else:
                    row_data.append("")
        
        # 在观察仓表格中添加新行
        watch_row = self.watch_table_widget.rowCount()
        self.watch_table_widget.insertRow(watch_row)
        
        # 复制数据到观察仓表格，并设置观察仓特有的属性
        for col, value in enumerate(row_data):
            if col == self.headers.index('现有仓位'):
                # 观察仓仓位设为1
                item = NumericTableWidgetItem("1")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.watch_table_widget.setItem(watch_row, col, item)
            elif col == self.headers.index('持有时间'):
                # 持有时间设为0天
                item = QTableWidgetItem("0天")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.watch_table_widget.setItem(watch_row, col, item)
            elif col == self.headers.index('建仓日期'):
                # 建仓日期设为空
                item = QTableWidgetItem("—")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.watch_table_widget.setItem(watch_row, col, item)
            elif col == self.headers.index('策略阶段'):
                # 策略阶段设为"观察"
                combo = self._create_centered_combo(self.strategy_stage_options, "观察", watch_row)
                self.watch_table_widget.setCellWidget(watch_row, col, combo)
            elif col in [self.headers.index('交易模式'), self.headers.index('研究状态')]:
                # 保持下拉框
                if col == self.headers.index('交易模式'):
                    combo = self._create_centered_combo(self.trading_mode_options, value, watch_row)
                else:
                    combo = self._create_centered_combo(self.research_status_options, value, watch_row)
                self.watch_table_widget.setCellWidget(watch_row, col, combo)
            else:
                # 其他列正常复制
                item = QTableWidgetItem(value)
                if col in [self.headers.index('成本价'), self.headers.index('当前价'), 
                          self.headers.index('保证盈利价'), self.headers.index('动量止损位'), 
                          self.headers.index('MA30止盈位'), self.headers.index('盈亏%'),
                          self.headers.index('个股预期回撤'), self.headers.index('已卖仓位')]:
                    if value and value != "—":
                        item = NumericTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.watch_table_widget.setItem(watch_row, col, item)
        
        # 从持仓表格中删除这一行
        self.table_widget.removeRow(row)
        
        # 更新标题中的个股数量
        self.update_table_titles()

    def update_table_titles(self):
        """更新核心持仓、观察仓和非标准仓标题中的个股数量"""
        holding_count = self.table_widget.rowCount()
        watch_count = self.watch_table_widget.rowCount()
        nonstandard_count = self.nonstandard_table_widget.rowCount()
        
        self.holding_label.setText(f"核心持仓 ({holding_count}只)")
        self.watch_label.setText(f"观察仓 ({watch_count}只)")
        self.nonstandard_label.setText(f"非标准仓 ({nonstandard_count}只)")

    def color_watch_table(self):
        """为观察仓表格着色"""
        logging.info("Starting color_watch_table.")
        
        try:
            for row in range(self.watch_table_widget.rowCount()):
                # 获取研究状态
                status_widget = self.watch_table_widget.cellWidget(row, self.headers.index('研究状态'))
                if status_widget and isinstance(status_widget, QComboBox):
                    status_text = status_widget.currentText()
                    if status_text in self.status_colors:
                        status_widget.setProperty("cell_color_state", status_text)
                        status_widget.setStyleSheet(self.watch_table_widget.styleSheet())  # 重新应用样式
                
                # 获取交易模式
                mode_widget = self.watch_table_widget.cellWidget(row, self.headers.index('交易模式'))
                if mode_widget and isinstance(mode_widget, QComboBox):
                    mode_text = mode_widget.currentText()
                    if mode_text in self.trading_mode_colors:
                        mode_widget.setProperty("cell_color_state", mode_text)
                        mode_widget.setStyleSheet(self.watch_table_widget.styleSheet())  # 重新应用样式
                
                # 获取策略阶段
                stage_widget = self.watch_table_widget.cellWidget(row, self.headers.index('策略阶段'))
                if stage_widget and isinstance(stage_widget, QComboBox):
                    stage_text = stage_widget.currentText()
                    if stage_text in self.strategy_stage_colors:
                        stage_widget.setProperty("strategy_stage_color", stage_text)
                        stage_widget.setStyleSheet(self.watch_table_widget.styleSheet())  # 重新应用样式
                        
        except Exception as e:
            logging.error(f"Error coloring watch table: {e}")
        
        logging.info("Finished color_watch_table.")

    def color_nonstandard_table(self):
        """为非标准仓表格着色"""
        logging.info("Starting color_nonstandard_table.")
        
        try:
            for row in range(self.nonstandard_table_widget.rowCount()):
                # 获取研究状态
                status_widget = self.nonstandard_table_widget.cellWidget(row, self.headers.index('研究状态'))
                if status_widget and isinstance(status_widget, QComboBox):
                    status_text = status_widget.currentText()
                    if status_text in self.status_colors:
                        status_widget.setProperty("cell_color_state", status_text)
                        status_widget.setStyleSheet(self.nonstandard_table_widget.styleSheet())  # 重新应用样式
                
                # 获取交易模式
                mode_widget = self.nonstandard_table_widget.cellWidget(row, self.headers.index('交易模式'))
                if mode_widget and isinstance(mode_widget, QComboBox):
                    mode_text = mode_widget.currentText()
                    if mode_text in self.trading_mode_colors:
                        mode_widget.setProperty("cell_color_state", mode_text)
                        mode_widget.setStyleSheet(self.nonstandard_table_widget.styleSheet())  # 重新应用样式
                
                # 获取策略阶段
                stage_widget = self.nonstandard_table_widget.cellWidget(row, self.headers.index('策略阶段'))
                if stage_widget and isinstance(stage_widget, QComboBox):
                    stage_text = stage_widget.currentText()
                    if stage_text in self.strategy_stage_colors:
                        stage_widget.setProperty("strategy_stage_color", stage_text)
                        stage_widget.setStyleSheet(self.nonstandard_table_widget.styleSheet())  # 重新应用样式
                        
        except Exception as e:
            logging.error(f"Error coloring nonstandard table: {e}")
        
        logging.info("Finished color_nonstandard_table.")

    def _update_nonstandard_table_holding_times(self):
        """更新非标准仓表格的持有时间"""
        try:
            date_col_idx = self.headers.index('建仓日期')
            
            for row in range(self.nonstandard_table_widget.rowCount()):
                date_item = self.nonstandard_table_widget.item(row, date_col_idx)
                if date_item and date_item.text() and date_item.text() not in ["", "—"]:
                    # 计算持有时间
                    date_str = date_item.text()
                    try:
                        build_date = datetime.strptime(date_str, "%Y/%m/%d")
                        today = datetime.now()
                        holding_days = (today - build_date).days
                        
                        # 更新持有时间
                        holding_time_item = self.nonstandard_table_widget.item(row, self.headers.index('持有时间'))
                        if not holding_time_item:
                            holding_time_item = QTableWidgetItem()
                            holding_time_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                            self.nonstandard_table_widget.setItem(row, self.headers.index('持有时间'), holding_time_item)
                        
                        holding_time_item.setText(f"{holding_days}天")
                        
                    except ValueError:
                        logging.warning(f"非标准仓第{row}行建仓日期格式错误: {date_str}")
                        
        except Exception as e:
            logging.error(f"更新非标准仓持有时间失败: {e}")

    def load_data(self):
        """Load data from CSV or use dummy data if not available."""
        logging.info("Loading data...")
        data = []
        if os.path.exists(self.data_file):
            try:
                # Use utf-8-sig to handle potential BOM from Excel
                with open(self.data_file, 'r', newline='', encoding='utf-8-sig') as f:
                    reader = csv.reader(f)
                    try:
                        header = next(reader) # Skip header row in the file
                    except StopIteration:
                        header = [] # Handle empty file
                    # 读取数据并过滤空行
                    raw_data = list(reader)
                    data = []
                    for row in raw_data:
                        # 过滤完全空白的行和只有股票代码的无效行
                        if row and len(row) > 1 and any(cell.strip() for cell in row[:3]):  # 检查前3个关键字段
                            data.append(row)
            except Exception as e:
                QMessageBox.critical(self, "加载错误", f"无法加载数据文件 '{os.path.basename(self.data_file)}':\n{e}\n将使用默认数据。")
                data = self.get_dummy_data()
        else:
            data = self.get_dummy_data()
        
        self.populate_table(data)
        logging.info("Data loading complete.")

    def get_dummy_data(self):
        """Returns the initial dummy data."""
        return [
            ["000408", "豪悦护理", "动量突破", "6%", "日线动量", "深度研究", "持仓等保证盈利", "41.20", "37.50", "38.80", "39.59", "40.46", "2.20%", "-0.36%", "", "2025/6/11", "3天", "0%"],
            ["603129", "春风动力", "AI概念", "3%", "日线MA30", "逻辑跟踪", "已减仓等MA30清仓", "230.00", "200.00", "215.20", "211.82", "220.50", "4.10%", "-0.07%", "", "2025/6/11", "3天", "3%"],
            ["002624", "完美世界", "反弹形态", "0%", "日线MA30", "已了结", "止损", "—", "—", "—", "13.08", "15.22", "16.36%", "0%", "", "2025/6/3", "9天", "6%"],
            ["600036", "招商银行", "技术突破", "6%", "周线MA30", "短期看图", "持仓等保证盈利", "46.50", "43.20", "44.20", "44.96", "45.18", "0.49%", "-0.17%", "", "2025/6/10", "4天", "0%"]
        ]

    def calculate_holding_days(self, start_date_str):
        """计算从建仓日期到今天的交易日数量"""
        if not start_date_str or start_date_str in ["", "—"]:
            return "—"
        
        try:
            # 尝试解析不同的日期格式
            for date_format in ["%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%m-%d-%Y"]:
                try:
                    start_date = datetime.strptime(start_date_str, date_format).date()
                    break
                except ValueError:
                    continue
            else:
                return "格式错误"
            
            today = date.today()
            
            # 使用pandas计算工作日数量（排除周末）
            business_days = pd.bdate_range(start=start_date, end=today)
            return f"{len(business_days)}天"
            
        except Exception as e:
            logging.warning(f"计算持有时间失败 '{start_date_str}': {e}")
            return "计算错误"

    def populate_table(self, data):
        """Populates the table widget with the given data."""
        self.table_widget.blockSignals(True) 
        self.watch_table_widget.blockSignals(True)
        self.nonstandard_table_widget.blockSignals(True)
        self.table_widget.setRowCount(0)
        self.watch_table_widget.setRowCount(0)
        self.nonstandard_table_widget.setRowCount(0)
        
        # 分离持仓数据、观察仓数据和非标准仓数据
        holding_data = []
        watch_data = []
        nonstandard_data = []
        
        holding_col_idx = self.headers.index('持有时间')
        strategy_stage_col_idx = self.headers.index('策略阶段')
        
        for row_data in data:
            # 确保行数据有足够的列
            if len(row_data) > max(holding_col_idx, strategy_stage_col_idx):
                holding_time = row_data[holding_col_idx]
                strategy_stage = row_data[strategy_stage_col_idx] if len(row_data) > strategy_stage_col_idx else ""
                
                # 判断数据归属
                if holding_time == "0" or holding_time == "0天":
                    watch_data.append(row_data)
                elif strategy_stage in ["观察", "持仓等保证盈利", "已减仓等MA30清仓", "止损"]:
                    # 标准策略阶段放入核心持仓
                    holding_data.append(row_data)
                else:
                    # 其他情况放入非标准仓（空策略阶段、自定义策略等）
                    nonstandard_data.append(row_data)
            else:
                # 默认加入非标准仓（数据不完整）
                nonstandard_data.append(row_data)
        
        # 设置表格行数
        self.table_widget.setRowCount(len(holding_data))
        self.watch_table_widget.setRowCount(len(watch_data))
        self.nonstandard_table_widget.setRowCount(len(nonstandard_data))
        
        status_col_idx = self.headers.index('研究状态')
        trading_mode_col_idx = self.headers.index('交易模式')
        strategy_stage_col_idx = self.headers.index('策略阶段')
        blueprint_col_idx = self.headers.index('蓝图链接')

        # 填充持仓表格
        self._fill_table_data(self.table_widget, holding_data, status_col_idx, trading_mode_col_idx, strategy_stage_col_idx, blueprint_col_idx)
        
        # 填充观察仓表格
        self._fill_table_data(self.watch_table_widget, watch_data, status_col_idx, trading_mode_col_idx, strategy_stage_col_idx, blueprint_col_idx)
        
        # 填充非标准仓表格
        self._fill_table_data(self.nonstandard_table_widget, nonstandard_data, status_col_idx, trading_mode_col_idx, strategy_stage_col_idx, blueprint_col_idx)
        
        self.table_widget.blockSignals(False)
        self.watch_table_widget.blockSignals(False)
        self.nonstandard_table_widget.blockSignals(False)
        
        # 调整行高并为所有行着色
        for i in range(self.table_widget.rowCount()):
            self.table_widget.setRowHeight(i, 40)
        for i in range(self.watch_table_widget.rowCount()):
            self.watch_table_widget.setRowHeight(i, 40)
        for i in range(self.nonstandard_table_widget.rowCount()):
            self.nonstandard_table_widget.setRowHeight(i, 40)
        
        self.color_all_rows()
        self.color_watch_table()
        self.color_nonstandard_table()
        
        # 更新标题中的个股数量
        self.update_table_titles()
        
        logging.debug("Table population complete.")
    
    def _fill_table_data(self, table_widget, data, status_col_idx, trading_mode_col_idx, strategy_stage_col_idx, blueprint_col_idx):
        """填充表格数据的辅助方法"""
        for row_idx, row_data in enumerate(data):
            # 兼容旧数据格式，自动升级到新的18列格式
            # 当前格式：股票代码, 股票名称, 核心逻辑, 现有仓位, 交易模式, 研究状态, 策略阶段, 保证盈利价, 动量止损位, MA30止盈位, 成本价, 当前价, 盈亏%, 个股预期回撤, 蓝图链接, 建仓日期, 持有时间, 已卖仓位
            
            # 检测并处理旧的19列格式（含"距离卖出点"和"止损影响"分开的列）
            if len(row_data) == 19:
                # 移除第11列（索引10）"下一步行动/关键价位"如果存在
                # 合并"距离卖出点"(13)和"止损影响"(14)为"个股预期回撤"
                if len(row_data) > 14:
                    row_data.pop(14)  # 移除"止损影响"
                    # "距离卖出点"保留作为"个股预期回撤"
            elif len(row_data) == 17:
                # 处理17列格式，添加个股预期回撤列
                row_data.insert(13, "")  # 在盈亏%后插入个股预期回撤
            
            if len(row_data) < 18:
                # 处理更早的格式，补齐到18列
                while len(row_data) < 18:
                    row_data.append("")

            # 自动填充股票名称（如果缺失）
            if len(row_data) > 1 and row_data[0] and not row_data[1]:
                 row_data[1] = self.get_stock_name(row_data[0])

            # 自动计算持有时间（如果缺失且有建仓日期）
            date_col_idx = self.headers.index('建仓日期')
            holding_col_idx = self.headers.index('持有时间')
            if len(row_data) > date_col_idx and len(row_data) > holding_col_idx:
                if row_data[date_col_idx] and not row_data[holding_col_idx]:
                    row_data[holding_col_idx] = self.calculate_holding_days(row_data[date_col_idx])

            for col_idx, cell_data in enumerate(row_data):
                if col_idx < table_widget.columnCount():
                    if col_idx == status_col_idx:
                        # 研究状态列使用下拉框
                        saved_status = str(cell_data)
                        combo = self._create_centered_combo(self.status_options, saved_status, row_idx)
                        table_widget.setCellWidget(row_idx, col_idx, combo)
                    elif col_idx == trading_mode_col_idx:
                        # 交易模式列使用下拉框
                        saved_mode = str(cell_data)
                        combo = self._create_centered_combo(self.trading_mode_options, saved_mode, row_idx)
                        table_widget.setCellWidget(row_idx, col_idx, combo)
                    elif col_idx == strategy_stage_col_idx:
                        # 策略阶段列使用下拉框
                        saved_stage = str(cell_data)
                        combo = self._create_centered_combo(self.strategy_stage_options, saved_stage, row_idx)
                        table_widget.setCellWidget(row_idx, col_idx, combo)
                    elif col_idx == blueprint_col_idx:
                        # 蓝图链接列特殊处理，添加超链接样式
                        if col_idx in self.numeric_col_indices:
                            item = NumericTableWidgetItem(str(cell_data))
                        else:
                            item = QTableWidgetItem(str(cell_data))
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        
                        # 如果有链接内容，设置超链接样式
                        if str(cell_data).strip():
                            item.setForeground(QColor("#0066CC"))  # 蓝色文字
                            font = item.font()
                            font.setUnderline(True)  # 下划线
                            item.setFont(font)
                            item.setToolTip("点击打开链接")
                        
                        table_widget.setItem(row_idx, col_idx, item)
                    else:
                        # 其他列使用标准项
                        if col_idx in self.numeric_col_indices:
                            item = NumericTableWidgetItem(str(cell_data))
                        else:
                            item = QTableWidgetItem(str(cell_data))
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        table_widget.setItem(row_idx, col_idx, item)
        

    def save_data(self):
        """Saves the current table data to the CSV file."""
        path = self.data_file
        try:
            data = []
            
            status_col_idx = self.headers.index('研究状态')
            trading_mode_col_idx = self.headers.index('交易模式')
            strategy_stage_col_idx = self.headers.index('策略阶段')
            
            # 收集持仓表格数据
            data.extend(self._collect_table_data(self.table_widget, status_col_idx, trading_mode_col_idx, strategy_stage_col_idx))
            
            # 收集观察仓表格数据
            data.extend(self._collect_table_data(self.watch_table_widget, status_col_idx, trading_mode_col_idx, strategy_stage_col_idx))
            
            # 收集非标准仓表格数据
            data.extend(self._collect_table_data(self.nonstandard_table_widget, status_col_idx, trading_mode_col_idx, strategy_stage_col_idx))

            with open(path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(self.headers) # Write header
                writer.writerows(data)
            
            # 保存成功后重置变化标志
            self.data_changed = False
            self.update_window_title()
            QMessageBox.information(self, "成功", f"数据已成功保存到\n{os.path.basename(path)}")
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"保存数据时出错: {e}")
    
    def _collect_table_data(self, table_widget, status_col_idx, trading_mode_col_idx, strategy_stage_col_idx):
        """从表格收集数据的辅助方法"""
        data = []
        row_count = table_widget.rowCount()
        col_count = table_widget.columnCount()
        
        for row in range(row_count):
            row_data = []
            for col in range(col_count):
                if col == status_col_idx or col == trading_mode_col_idx or col == strategy_stage_col_idx:
                    widget = table_widget.cellWidget(row, col)
                    if isinstance(widget, QComboBox):
                        cell_value = widget.currentText()
                    else: # Fallback for safety
                        item = table_widget.item(row, col)
                        cell_value = item.text() if item else ""
                else:
                    item = table_widget.item(row, col)
                    cell_value = item.text() if item else ""
                row_data.append(cell_value)
            data.append(row_data)
        
        return data

    def add_row_to_table(self, table_widget):
        """Adds a new empty row to the specified table."""
        table_widget.blockSignals(True)
        row_count = table_widget.rowCount()
        table_widget.insertRow(row_count)
        
        status_col_idx = self.headers.index('研究状态')
        trading_mode_col_idx = self.headers.index('交易模式')
        strategy_stage_col_idx = self.headers.index('策略阶段')
        blueprint_col_idx = self.headers.index('蓝图链接')

        for col_idx in range(table_widget.columnCount()):
            if col_idx == status_col_idx:
                combo = self._create_centered_combo(self.status_options, "", row_count)
                combo.setEnabled(self.edit_mode_enabled)  # 根据编辑模式设置启用状态
                table_widget.setCellWidget(row_count, col_idx, combo)
            elif col_idx == trading_mode_col_idx:
                combo = self._create_centered_combo(self.trading_mode_options, "", row_count)
                combo.setEnabled(self.edit_mode_enabled)  # 根据编辑模式设置启用状态
                table_widget.setCellWidget(row_count, col_idx, combo)
            elif col_idx == strategy_stage_col_idx:
                # 根据表格类型设置默认策略阶段
                default_stage = ""
                if table_widget == self.watch_table_widget:
                    default_stage = "观察"
                combo = self._create_centered_combo(self.strategy_stage_options, default_stage, row_count)
                combo.setEnabled(self.edit_mode_enabled)  # 根据编辑模式设置启用状态
                table_widget.setCellWidget(row_count, col_idx, combo)
            else:
                if col_idx in self.numeric_col_indices:
                    # 根据表格类型设置默认值
                    default_value = ""
                    if col_idx == self.headers.index('现有仓位'):
                        if table_widget == self.watch_table_widget:
                            default_value = "1"  # 观察仓默认1%
                    elif col_idx == self.headers.index('持有时间'):
                        if table_widget == self.watch_table_widget:
                            default_value = "0天"  # 观察仓默认0天
                    
                    item = NumericTableWidgetItem(default_value) # Create an empty numeric item
                else:
                    default_value = ""
                    if col_idx == self.headers.index('建仓日期'):
                        if table_widget == self.watch_table_widget:
                            default_value = "—"  # 观察仓没有建仓日期
                    
                    item = QTableWidgetItem(default_value) # Create an empty standard item
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter) # Center it
                
                # 为蓝图链接列设置提示
                if col_idx == blueprint_col_idx:
                    item.setToolTip("输入链接后点击可打开\n支持: 网址、本地文件路径、邮箱等")
                
                table_widget.setItem(row_count, col_idx, item) # Set it in the table

        table_widget.setRowHeight(row_count, 40)
        table_widget.blockSignals(False)
        
        # 更新标题中的个股数量
        self.update_table_titles()
        
        # 标记数据已变化
        self.mark_data_changed()

    def remove_row(self):
        """Removes the currently selected row(s)."""
        selected_rows = self.table_widget.selectionModel().selectedRows()
        if not selected_rows:
            QMessageBox.warning(self, "无选择", "请先选择要删除的行。")
            return
            
        # Sort rows in descending order to avoid index issues while deleting
        for index in sorted(selected_rows, key=lambda x: x.row(), reverse=True):
            self.table_widget.removeRow(index.row())
        
        # 更新标题中的个股数量
        self.update_table_titles()
        
        # 标记数据已变化
        self.mark_data_changed()

    def on_cell_clicked(self, row, column):
        """Handles clicks on a cell, e.g., to open a link."""
        # 2. Make "Blueprint Link" clickable
        if column == self.headers.index('蓝图链接'):
            item = self.table_widget.item(row, column)
            if item and item.text():
                path = item.text().strip()
                success = self.open_blueprint_link(path)
                if not success:
                    QMessageBox.warning(self, "打开失败", 
                                      f"无法打开链接或文件:\n{path}\n\n"
                                      f"支持的格式:\n"
                                      f"• 网络链接: https://example.com\n"
                                      f"• 本地文件: C:\\path\\to\\file.pdf\n"
                                      f"• 邮箱链接: mailto:user@example.com")
                logging.info(f"Attempted to open link: {path}")

    def open_blueprint_link(self, link_text):
        """
        智能打开蓝图链接，支持多种格式
        返回 True 表示成功，False 表示失败
        """
        if not link_text:
            return False
            
        link_text = link_text.strip()
        
        # 检查是否为网络URL
        if link_text.startswith(('http://', 'https://', 'ftp://', 'mailto:', 'tel:')):
            url = QUrl(link_text)
            return QDesktopServices.openUrl(url)
        
        # 检查是否为本地文件路径
        if os.path.exists(link_text):
            url = QUrl.fromLocalFile(link_text)
            return QDesktopServices.openUrl(url)
        
        # 尝试作为相对路径处理
        relative_path = os.path.join(os.path.dirname(__file__), link_text)
        if os.path.exists(relative_path):
            url = QUrl.fromLocalFile(relative_path)
            return QDesktopServices.openUrl(url)
        
        # 如果没有协议前缀，尝试添加 https://
        if not link_text.startswith(('http://', 'https://')) and '.' in link_text:
            https_url = f"https://{link_text}"
            url = QUrl(https_url)
            return QDesktopServices.openUrl(url)
        
        return False

    def filter_table(self):
        """4. Filter the table based on selected dropdown values."""
        status_filter = self.status_filter_combo.currentText()
        trading_mode_filter = self.trading_mode_filter_combo.currentText()
        
        status_col_idx = self.headers.index('研究状态')
        trading_mode_col_idx = self.headers.index('交易模式')

        for row in range(self.table_widget.rowCount()):
            # Check status filter
            status_widget = self.table_widget.cellWidget(row, status_col_idx)
            row_status = status_widget.currentText() if isinstance(status_widget, QComboBox) else ""
            status_match = (status_filter == "全部状态" or row_status == status_filter)

            # Check trading mode filter
            trading_mode_widget = self.table_widget.cellWidget(row, trading_mode_col_idx)
            row_trading_mode = trading_mode_widget.currentText() if isinstance(trading_mode_widget, QComboBox) else ""
            trading_mode_match = (trading_mode_filter == "全部模式" or row_trading_mode == trading_mode_filter)
            
            # Hide or show the row based on all filters
            self.table_widget.setRowHidden(row, not (status_match and trading_mode_match))

    def on_item_changed(self, item):
        """Handles changes to an item. Main point of recursion fix."""
        self.table_widget.blockSignals(True)
        
        try:
            row = item.row()
            col = item.column()
            logging.debug(f"Handling item change at ({row}, {col}). Signals blocked.")

            # 如果股票代码改变，更新股票名称
            if col == self.headers.index('股票代码'):
                code = item.text()
                self.update_stock_name(row, code)

            # 如果建仓日期改变，重新计算持有时间
            if col == self.headers.index('建仓日期'):
                date_str = item.text()
                self.update_holding_days(row, date_str)

            # 如果蓝图链接改变，更新样式
            if col == self.headers.index('蓝图链接'):
                self.update_blueprint_link_style(item)

            # 任何改变后，重新计算盈亏、策略价位并为行着色
            self.calculate_pnl(row)
            self.update_strategy_levels(row)  # 新增：更新策略关键价位
            self.color_row(row)
            
            # 如果仓位列发生变化，重新计算总仓位
            if col == self.headers.index('现有仓位'):
                self.calculate_total_position()
            
            # 标记数据已变化
            self.mark_data_changed()

        except Exception as e:
            logging.error(f"Error in on_item_changed: {e}", exc_info=True)
        finally:
            self.table_widget.blockSignals(False)
            logging.debug(f"Finished item change handling at ({row}, {col}). Signals unblocked.")

    def update_stock_name(self, row, code):
        """Updates the stock name cell based on the code."""
        if not code:
            name = ""
        else:
            name = self.get_stock_name(code)
        
        name_col = self.headers.index('股票名称')
        name_item = QTableWidgetItem(name)
        name_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table_widget.setItem(row, name_col, name_item)
        logging.info(f"Updated name for code '{code}' to '{name}' at row {row}.")

    def update_holding_days(self, row, date_str):
        """更新指定行的持有时间"""
        holding_days = self.calculate_holding_days(date_str)
        
        holding_col = self.headers.index('持有时间')
        holding_item = NumericTableWidgetItem(holding_days)
        holding_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table_widget.setItem(row, holding_col, holding_item)
        logging.info(f"Updated holding days for row {row} to '{holding_days}'.")

    def calculate_pnl(self, row):
        """Calculates and updates the PnL for a given row."""
        try:
            cost_item = self.table_widget.item(row, self.headers.index('成本价'))
            price_item = self.table_widget.item(row, self.headers.index('当前价'))
            position_item = self.table_widget.item(row, self.headers.index('现有仓位'))
            pnl_col_idx = self.headers.index('盈亏%')
            pnl_item = self.table_widget.item(row, pnl_col_idx)

            if not pnl_item:
                pnl_item = NumericTableWidgetItem()
                pnl_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table_widget.setItem(row, pnl_col_idx, pnl_item)

            if cost_item and price_item and cost_item.text() and price_item.text():
                cost_price = float(cost_item.text())
                current_price = float(price_item.text())
                
                if cost_price > 0:
                    pnl = ((current_price / cost_price) - 1) * 100
                    
                    # Check if position is negative (short position)
                    if position_item and position_item.text():
                        try:
                            position = float(position_item.text())
                            if position < 0:
                                pnl = pnl * -1  # Reverse PnL for short positions
                        except (ValueError, TypeError):
                            pass  # If position can't be parsed, use normal calculation
                    
                    pnl_item.setText(f"{pnl:.2f}%")
                    
                    # 计算距离卖出点和止损影响
                    self.calculate_exit_distance_and_impact(row, current_price)
                else:
                    pnl_item.setText("—")
            else:
                pnl_item.setText("—")
        except (ValueError, TypeError) as e:
            logging.warning(f"Could not calculate PnL for row {row} due to invalid data: {e}")
            pnl_item = self.table_widget.item(row, self.headers.index('盈亏%'))
            if pnl_item:
                pnl_item.setText("错误")

    def calculate_exit_distance_and_impact(self, row, current_price):
        """根据策略阶段计算对组合的总体影响"""
        try:
            # 获取策略阶段
            strategy_stage_col_idx = self.headers.index('策略阶段')
            strategy_widget = self.table_widget.cellWidget(row, strategy_stage_col_idx)
            
            if not isinstance(strategy_widget, QComboBox):
                return
                
            strategy_stage = strategy_widget.currentText()
            
            # 获取相关价格和仓位
            profit_item = self.table_widget.item(row, self.headers.index('保证盈利价'))
            momentum_item = self.table_widget.item(row, self.headers.index('动量止损位'))
            ma30_item = self.table_widget.item(row, self.headers.index('MA30止盈位'))
            position_item = self.table_widget.item(row, self.headers.index('现有仓位'))
            cost_item = self.table_widget.item(row, self.headers.index('成本价'))
            
            # 计算个股预期回撤
            impact_col_idx = self.headers.index('个股预期回撤')
            impact_item = self.table_widget.item(row, impact_col_idx)
            if not impact_item:
                impact_item = NumericTableWidgetItem()
                impact_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table_widget.setItem(row, impact_col_idx, impact_item)
            
            # 检查必要数据是否存在
            if not (position_item and position_item.text() and 
                   cost_item and cost_item.text() and cost_item.text() != "—"):
                impact_item.setText("—")
                return
            
            try:
                # 提取仓位百分比
                position_str = position_item.text().replace('%', '')
                position_pct = float(position_str) / 100
                cost_price = float(cost_item.text())
                
                portfolio_impact = 0.0
                
                # 根据策略阶段计算不同的个股预期回撤
                if strategy_stage == "持仓等保证盈利":
                    # 持仓阶段：如果跌到动量止损位的回撤
                    if momentum_item and momentum_item.text() and momentum_item.text() != "—":
                        stop_loss_price = float(momentum_item.text())
                        # 公式：现有仓位*(动量止损位-当前价)/当前价
                        drawdown_pct = (stop_loss_price - current_price) / current_price
                        portfolio_impact = position_pct * drawdown_pct * 100
                        
                elif strategy_stage == "已减仓等MA30清仓":
                    # 减仓阶段：如果跌到MA30*0.98清仓的回撤
                    if ma30_item and ma30_item.text() and ma30_item.text() != "—":
                        ma30_price = float(ma30_item.text())
                        ma30_exit_price = ma30_price * 0.98  # MA30的98%作为退出点
                        # 公式：3%*(MA30*0.98-当前价格)/当前价格
                        drawdown_pct = (ma30_exit_price - current_price) / current_price
                        portfolio_impact = position_pct * drawdown_pct * 100
                    else:
                        # 如果没有MA30价格，使用动量止损位
                        if momentum_item and momentum_item.text() and momentum_item.text() != "—":
                            stop_loss_price = float(momentum_item.text())
                            loss_pct = ((stop_loss_price / cost_price) - 1)
                            portfolio_impact = position_pct * loss_pct * 100
                            
                elif strategy_stage == "止损":
                    # 止损阶段：已经清仓，影响为0（因为已经执行了止损）
                    portfolio_impact = 0.0
                
                # 显示结果
                if abs(portfolio_impact) < 0.001:
                    impact_item.setText("0%")
                else:
                    impact_item.setText(f"{portfolio_impact:.2f}%")
                    
            except (ValueError, TypeError):
                impact_item.setText("—")
                
        except Exception as e:
            logging.warning(f"计算个股预期回撤失败 row {row}: {e}")

    def calculate_max_drawdown(self):
        """计算所有股票都执行对应策略时的最大回撤"""
        try:
            total_impact = 0.0
            valid_stocks = 0
            
            for row in range(self.table_widget.rowCount()):
                impact_item = self.table_widget.item(row, self.headers.index('个股预期回撤'))
                if impact_item and impact_item.text() and impact_item.text() not in ["—", "0%"]:
                    try:
                        impact_value = float(impact_item.text().replace('%', ''))
                        total_impact += impact_value
                        valid_stocks += 1
                    except (ValueError, TypeError):
                        continue
            
            if valid_stocks > 0:
                self.max_drawdown_label.setText(f"最大回撤（执行策略）: {total_impact:.2f}% ({valid_stocks}只股票)")
                
                # 根据回撤程度设置不同的颜色
                if total_impact <= -10:
                    color = "#C0392B"  # 深红色 - 高风险
                    bg_color = "#FADBD8"
                elif total_impact <= -5:
                    color = "#E74C3C"  # 红色 - 中等风险
                    bg_color = "#FFEBEE"
                elif total_impact < 0:
                    color = "#F39C12"  # 橙色 - 低风险
                    bg_color = "#FEF9E7"
                else:
                    color = "#27AE60"  # 绿色 - 盈利
                    bg_color = "#E8F5E8"
                
                self.max_drawdown_label.setStyleSheet(f"QLabel {{ color: {color}; padding: 5px; background-color: {bg_color}; border: 1px solid {color}; border-radius: 3px; }}")
            else:
                self.max_drawdown_label.setText("最大回撤（执行策略）: 无数据")
                
        except Exception as e:
            logging.warning(f"计算最大回撤失败: {e}")
            self.max_drawdown_label.setText("最大回撤（执行策略）: 计算错误")

    def calculate_total_position(self):
        """计算当前总仓位"""
        try:
            total_position = 0.0
            position_col_idx = self.headers.index('现有仓位')
            
            for row in range(self.table_widget.rowCount()):
                position_item = self.table_widget.item(row, position_col_idx)
                if position_item and position_item.text():
                    position_text = position_item.text().replace('%', '').strip()
                    if position_text and position_text != "—":
                        try:
                            position = float(position_text)
                            total_position += position
                        except ValueError:
                            continue
            
            # 更新总仓位显示
            self.total_position_label.setText(f"当前总仓位: {total_position:.1f}%")
            
            # 根据总仓位设置颜色
            if total_position > 90:
                color = "#C0392B"  # 深红色 - 满仓风险
                bg_color = "#FADBD8"
            elif total_position > 70:
                color = "#E74C3C"  # 红色 - 高仓位
                bg_color = "#FFEBEE"
            elif total_position > 50:
                color = "#F39C12"  # 橙色 - 中等仓位
                bg_color = "#FEF9E7"
            else:
                color = "#2E7D32"  # 绿色 - 轻仓
                bg_color = "#E8F5E8"
            
            self.total_position_label.setStyleSheet(f"QLabel {{ color: {color}; padding: 5px; background-color: {bg_color}; border: 1px solid {color}; border-radius: 3px; }}")
            
        except Exception as e:
            logging.warning(f"计算总仓位失败: {e}")
            self.total_position_label.setText("当前总仓位: 计算错误")

    def color_row(self, row):
        """Colors individual cells based on their column and value."""
        pnl_col_idx = self.headers.index('盈亏%')
        status_col_idx = self.headers.index('研究状态')
        trading_mode_col_idx = self.headers.index('交易模式')
        strategy_stage_col_idx = self.headers.index('策略阶段')

        for col in range(self.table_widget.columnCount()):
            if col == pnl_col_idx:
                item = self.table_widget.item(row, col)
                if item:
                    # Clear any previous color role
                    item.setData(CustomCellDelegate.CUSTOM_BG_ROLE, None)
                    item.setData(CustomCellDelegate.PARTIAL_BG_ROLE, None)
                    if item.text() and item.text() not in ["—", "错误"]:
                        try:
                            pnl_value = float(item.text().strip('%'))
                            if pnl_value > 0:
                                # Set a data role that the delegate can use to paint
                                item.setData(CustomCellDelegate.CUSTOM_BG_ROLE, "gain")
                            elif pnl_value < 0:
                                item.setData(CustomCellDelegate.CUSTOM_BG_ROLE, "loss")
                        except (ValueError, TypeError):
                            pass  # No color role will be set
            elif col == status_col_idx:
                # 为研究状态列设置部分背景着色
                widget = self.table_widget.cellWidget(row, col)
                if isinstance(widget, QComboBox):
                    text = widget.currentText()
                    # 清除QComboBox的样式属性（因为我们现在用delegate处理）
                    widget.setProperty("cell_color_state", "")
                    widget.style().unpolish(widget)
                    widget.style().polish(widget)
                    
                    # 为对应的隐藏item设置部分背景数据
                    # 首先确保有一个隐藏的item来承载数据
                    item = self.table_widget.item(row, col)
                    if not item:
                        item = QTableWidgetItem("")
                        item.setFlags(Qt.ItemFlag.NoItemFlags)  # 使其不可交互
                        self.table_widget.setItem(row, col, item)
                    
                    # 清除之前的着色数据
                    item.setData(CustomCellDelegate.CUSTOM_BG_ROLE, None)
                    item.setData(CustomCellDelegate.PARTIAL_BG_ROLE, None)
                    
                    # 根据状态设置不同的覆盖比例
                    if text == "快筛中":
                        item.setData(CustomCellDelegate.PARTIAL_BG_ROLE, (text, 1/3))
                    elif text == "深度研究":
                        item.setData(CustomCellDelegate.PARTIAL_BG_ROLE, (text, 2/3))
                    elif text in ["逻辑跟踪", "短期看图", "已了结"]:
                        item.setData(CustomCellDelegate.PARTIAL_BG_ROLE, (text, 1.0))
            elif col == trading_mode_col_idx:
                widget = self.table_widget.cellWidget(row, col)
                if isinstance(widget, QComboBox):
                    text = widget.currentText()
                    widget.setProperty("cell_color_state", text)
                    widget.style().unpolish(widget)
                    widget.style().polish(widget)
            elif col == strategy_stage_col_idx:
                # 为策略阶段列设置进度式颜色显示
                widget = self.table_widget.cellWidget(row, col)
                if isinstance(widget, QComboBox):
                    text = widget.currentText()
                    # 清除之前的样式属性
                    widget.setProperty("strategy_stage_color", "")
                    widget.style().unpolish(widget)
                    widget.style().polish(widget)
                    
                    # 为对应的隐藏item设置进度式背景数据
                    item = self.table_widget.item(row, col)
                    if not item:
                        item = QTableWidgetItem("")
                        item.setFlags(Qt.ItemFlag.NoItemFlags)
                        self.table_widget.setItem(row, col, item)
                    
                    # 清除之前的着色数据
                    item.setData(CustomCellDelegate.CUSTOM_BG_ROLE, None)
                    item.setData(CustomCellDelegate.PARTIAL_BG_ROLE, None)
                    
                    # 根据策略阶段设置不同的进度比例显示 - 纯信号版本
                    stage_progress = {
                        "持仓等保证盈利": 1/3,          # 33%进度 - 等待保证盈利信号
                        "已减仓等MA30清仓": 2/3,       # 67%进度 - 减仓跟踪信号  
                        "止损": 1.0,                   # 100%完成 - 止损信号
                    }
                    
                    if text in stage_progress:
                        item.setData(CustomCellDelegate.PARTIAL_BG_ROLE, (text, stage_progress[text]))
                    
                    # 设置策略阶段的CSS样式属性
                    widget.setProperty("strategy_stage_color", text)
                    widget.style().unpolish(widget)
                    widget.style().polish(widget)
            else:
                # 处理价格单元格的标红逻辑
                self.highlight_key_price_cells(row, col)
                
                # Reset background for all other cells by clearing the role (if not a key price cell)
                item = self.table_widget.item(row, col)
                if item and not self.is_key_price_cell(row, col):
                    item.setData(CustomCellDelegate.CUSTOM_BG_ROLE, None)
                    item.setData(CustomCellDelegate.PARTIAL_BG_ROLE, None)

    def color_all_rows(self):
        """Colors all cells in the table based on their respective logic."""
        logging.info("Starting color_all_rows.")
        self.table_widget.blockSignals(True)
        try:
            for row in range(self.table_widget.rowCount()):
                self.color_row(row)
            # 计算最大回撤和总仓位
            self.calculate_max_drawdown()
            self.calculate_total_position()
        finally:
            self.table_widget.blockSignals(False)
        logging.info("Finished color_all_rows.")

    def is_key_price_cell(self, row, col):
        """判断指定单元格是否是需要根据策略阶段标红的关键价格单元格"""
        # 获取当前策略阶段
        strategy_stage_col_idx = self.headers.index('策略阶段')
        strategy_widget = self.table_widget.cellWidget(row, strategy_stage_col_idx)
        
        if not isinstance(strategy_widget, QComboBox):
            return False
            
        strategy_stage = strategy_widget.currentText()
        
        # 根据策略阶段判断哪个价格列是关键的
        if strategy_stage == "持仓等保证盈利":
            # 关注保证盈利价
            return col == self.headers.index('保证盈利价')
        elif strategy_stage == "已减仓等MA30清仓":
            # 关注MA30止盈位
            return col == self.headers.index('MA30止盈位')
        elif strategy_stage == "止损":
            # 关注动量止损位
            return col == self.headers.index('动量止损位')
        
        return False

    def highlight_key_price_cells(self, row, col):
        """根据策略阶段高亮显示关键价格单元格"""
        if not self.is_key_price_cell(row, col):
            return
            
        item = self.table_widget.item(row, col)
        if not item:
            return
            
        # 获取当前策略阶段
        strategy_stage_col_idx = self.headers.index('策略阶段')
        strategy_widget = self.table_widget.cellWidget(row, strategy_stage_col_idx)
        
        if not isinstance(strategy_widget, QComboBox):
            return
            
        strategy_stage = strategy_widget.currentText()
        
        # 清除之前的着色
        item.setData(CustomCellDelegate.CUSTOM_BG_ROLE, None)
        item.setData(CustomCellDelegate.PARTIAL_BG_ROLE, None)
        
        # 根据策略阶段设置不同的标红样式
        if strategy_stage == "持仓等保证盈利":
            # 保证盈利价用蓝色高亮（提示关注）
            item.setData(CustomCellDelegate.CUSTOM_BG_ROLE, "attention_blue")
        elif strategy_stage == "已减仓等MA30清仓":
            # MA30止盈位用橙色高亮（警示关注）
            item.setData(CustomCellDelegate.CUSTOM_BG_ROLE, "attention_orange")
        elif strategy_stage == "止损":
            # 动量止损位用红色高亮（危险警示）
            item.setData(CustomCellDelegate.CUSTOM_BG_ROLE, "attention_red")
        
        logging.debug(f"高亮显示第{row}行的关键价格：{self.headers[col]} (策略阶段: {strategy_stage})")

    def start_price_refresh(self):
        """启动智能刷新：根据启动突破策略获取完整股票数据"""
        logging.info("Smart refresh process started.")
        codes = []
        for row in range(self.table_widget.rowCount()):
            item = self.table_widget.item(row, 0)
            if item and item.text():
                codes.append(item.text().strip())
        
        if not codes:
            QMessageBox.information(self, "智能刷新", "表格中没有股票代码可供刷新。")
            return

        processed_data_path = os.path.join(os.path.dirname(__file__), '..', '总量策略', 'data', 'processed')
        if not os.path.isdir(processed_data_path):
            logging.critical(f"Data directory not found: {processed_data_path}")
            QMessageBox.critical(self, "错误", f"数据目录不存在:\n{processed_data_path}")
            self.status_label.setText("错误：找不到数据目录")
            return

        self.refresh_button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.status_label.setText("智能刷新中...")

        # 使用新的智能数据获取线程
        self.stock_data_thread = StockDataFetchThread(codes, processed_data_path)
        self.stock_data_thread.progress.connect(self.update_progress)
        self.stock_data_thread.finished.connect(self.on_stock_data_fetched)
        self.stock_data_thread.error.connect(self.on_fetch_error)
        self.stock_data_thread.start()
        logging.info("Stock data fetch thread started.")

    def update_progress(self, value, message):
        """Updates the progress bar and status label."""
        self.progress_bar.setValue(value)
        self.status_label.setText(message)

    def on_prices_fetched(self, prices):
        """Slot to receive the fetched prices and update the table."""
        logging.info("Price fetch complete. Updating UI.")
        
        self.table_widget.blockSignals(True)
        try:
            price_col_idx = self.headers.index('当前价')
            code_col_idx = self.headers.index('股票代码')
            date_col_idx = self.headers.index('建仓日期')

            for row in range(self.table_widget.rowCount()):
                code_item = self.table_widget.item(row, code_col_idx)
                
                # Update price if available
                if code_item and code_item.text() in prices:
                    price = prices[code_item.text()]
                    
                    # Update current price
                    price_item = NumericTableWidgetItem(f"{price:.2f}")
                    price_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.table_widget.setItem(row, price_col_idx, price_item)
                    
                    logging.info(f"Updated price for row {row}, code {code_item.text()}: {price}")
                elif code_item and code_item.text():
                    logging.warning(f"No price data found for row {row}, code {code_item.text()}")
                
                # Always update these regardless of price availability
                # Recalculate PnL for the row. This will also update the cell.
                self.calculate_pnl(row)
                
                # Update strategy levels (profit guarantee price, momentum stop, MA30 stop)
                self.update_strategy_levels(row)
                
                # 更新建仓日期和持有时间
                date_item = self.table_widget.item(row, date_col_idx)
                if not date_item or not date_item.text():
                    # 如果建仓日期为空，自动设置为今天
                    today_str = datetime.now().strftime("%Y/%m/%d")
                    date_item = QTableWidgetItem(today_str)
                    date_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.table_widget.setItem(row, date_col_idx, date_item)
                    logging.info(f"自动设置第{row}行的建仓日期为今天: {today_str}")
                
                # 始终更新持有时间
                if date_item and date_item.text():
                    self.update_holding_days(row, date_item.text())
                
                # 根据策略阶段自动更新仓位
                strategy_stage_col_idx = self.headers.index('策略阶段')
                widget = self.table_widget.cellWidget(row, strategy_stage_col_idx)
                if isinstance(widget, QComboBox):
                    stage = widget.currentText()
                    if stage:  # 只在有策略阶段时更新
                        self.auto_update_position(row, stage)
            
            # 确保所有行的持有时间都得到更新
            self.update_all_holding_times()
            
            # Recolor all rows after all data is updated
            self.color_all_rows()
            
            # 刷新价格后标记数据已变化
            self.mark_data_changed()

        except Exception as e:
            logging.error(f"Error updating UI with prices: {e}", exc_info=True)
            QMessageBox.critical(self, "更新错误", f"使用获取的价格更新UI时出错: {e}")
        finally:
            self.table_widget.blockSignals(False)

        self.status_label.setText("刷新完成！")
        self.progress_bar.setVisible(False)
        self.refresh_button.setEnabled(True)
        self.save_button.setEnabled(True)
        logging.info("UI update finished.")

    def on_stock_data_fetched(self, stock_data):
        """接收完整的股票策略数据并更新表格"""
        logging.info("Stock data fetch complete. Updating UI with complete data.")
        
        self.table_widget.blockSignals(True)
        self.watch_table_widget.blockSignals(True)
        try:
            # 获取列索引
            code_col_idx = self.headers.index('股票代码')
            name_col_idx = self.headers.index('股票名称')
            cost_col_idx = self.headers.index('成本价')
            current_col_idx = self.headers.index('当前价')
            profit_col_idx = self.headers.index('保证盈利价')
            momentum_col_idx = self.headers.index('动量止损位')
            ma30_col_idx = self.headers.index('MA30止盈位')
            date_col_idx = self.headers.index('建仓日期')
            strategy_col_idx = self.headers.index('策略阶段')

            # 收集需要移动到观察仓的行
            rows_to_move_to_watch = []
            
            for row in range(self.table_widget.rowCount()):
                code_item = self.table_widget.item(row, code_col_idx)
                
                if code_item and code_item.text() in stock_data:
                    data = stock_data[code_item.text()]
                    logging.info(f"更新第{row}行的完整数据: {code_item.text()}")
                    
                    # 检查当前持有时间
                    current_holding_time = data.get('current_holding_time', 0)
                    
                    if current_holding_time == 0:
                        # 持有时间=0，检查是否为标准策略，只有标准策略才移动到观察仓
                        strategy_stage = data.get('strategy_stage', '')
                        if strategy_stage in ["观察", "持仓等保证盈利", "已减仓等MA30清仓", "止损"]:
                            # 标准策略：移动到观察仓
                            rows_to_move_to_watch.append((row, data))
                            logging.info(f"{code_item.text()}: 标记移动到观察仓（标准策略）")
                        else:
                            # 非标准策略：保留在当前位置，只更新持有时间
                            holding_time_item = self.table_widget.item(row, self.headers.index('持有时间'))
                            if holding_time_item:
                                holding_time_item.setText("0天")
                            logging.info(f"{code_item.text()}: 非标准策略，保留在非标准仓")
                        
                    else:
                        # 持有时间>0，正常更新所有数据
                        # 1. 更新建仓日期
                        if 'build_date' in data:
                            date_item = QTableWidgetItem(data['build_date'])
                            date_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                            self.table_widget.setItem(row, date_col_idx, date_item)
                            logging.info(f"设置建仓日期: {data['build_date']}")
                        
                        # 2. 更新成本价
                        if 'cost_price' in data:
                            cost_item = NumericTableWidgetItem(f"{data['cost_price']:.2f}")
                            cost_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                            self.table_widget.setItem(row, cost_col_idx, cost_item)
                            logging.info(f"设置成本价: {data['cost_price']:.2f}")
                        
                        # 3. 更新当前价
                        if 'current_price' in data:
                            current_item = NumericTableWidgetItem(f"{data['current_price']:.2f}")
                            current_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                            self.table_widget.setItem(row, current_col_idx, current_item)
                            logging.info(f"设置当前价: {data['current_price']:.2f}")
                        
                        # 4. 更新策略价位
                        if 'profit_price' in data:
                            profit_item = NumericTableWidgetItem(f"{data['profit_price']:.2f}")
                            profit_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                            self.table_widget.setItem(row, profit_col_idx, profit_item)
                        
                        if 'momentum_stop' in data and data['momentum_stop'] is not None:
                            momentum_item = NumericTableWidgetItem(f"{data['momentum_stop']:.2f}")
                            momentum_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                            self.table_widget.setItem(row, momentum_col_idx, momentum_item)
                        else:
                            # 如果没有动量止损数据，显示BUG
                            momentum_item = QTableWidgetItem("BUG")
                            momentum_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                            self.table_widget.setItem(row, momentum_col_idx, momentum_item)
                        
                        if 'ma30_stop' in data:
                            ma30_item = NumericTableWidgetItem(f"{data['ma30_stop']:.2f}")
                            ma30_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                            self.table_widget.setItem(row, ma30_col_idx, ma30_item)
                        
                        # 5. 设置策略阶段
                        if 'strategy_stage' in data and data['strategy_stage']:
                            strategy_widget = self.table_widget.cellWidget(row, strategy_col_idx)
                            if isinstance(strategy_widget, QComboBox):
                                strategy_widget.setCurrentText(data['strategy_stage'])
                                logging.info(f"设置策略阶段: {data['strategy_stage']}")
                        
                        # 7. 更新持有时间
                        if 'build_date' in data:
                            self.update_holding_days(row, data['build_date'])
                        
                        # 8. 根据策略阶段自动更新仓位
                        if 'strategy_stage' in data and data['strategy_stage']:
                            self.auto_update_position(row, data['strategy_stage'])
                        
                        # 9. 使用最新逻辑更新策略价位（确保获取最新动量止损数据）
                        self.update_strategy_levels(row)
                        
                        # 10. 计算盈亏和个股预期回撤
                        self.calculate_pnl(row)
                        self.calculate_exit_distance_and_impact(row, data.get('current_price', 0))
                    
                    # 6. 更新股票名称（无论持有时间是否为0都需要）
                    name_item = self.table_widget.item(row, name_col_idx)
                    if not name_item or not name_item.text():
                        stock_name = self.get_stock_name(code_item.text())
                        if stock_name:
                            name_item = QTableWidgetItem(stock_name)
                            name_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                            self.table_widget.setItem(row, name_col_idx, name_item)
                    
                elif code_item and code_item.text():
                    logging.warning(f"第{row}行股票 {code_item.text()} 未找到策略数据")
                    # 即使没有策略数据，也要更新持有时间
                    date_item = self.table_widget.item(row, date_col_idx)
                    if date_item and date_item.text() and date_item.text() not in ["", "—"]:
                        self.update_holding_days(row, date_item.text())
                        logging.info(f"更新第{row}行持有时间: {date_item.text()}")
            
            # 批量移动需要移动到观察仓的行（从后往前移动，避免索引变化）
            for row, data in reversed(rows_to_move_to_watch):
                self.move_row_to_watch_table(row, data)
            
            # 处理非标准仓表格的刷新（简单的持有时间更新）
            self._update_nonstandard_table_holding_times()
            
            # 确保所有行的持有时间都得到更新（包括没有股票代码的行）
            self.update_all_holding_times()
            
            # 重新着色和计算
            self.color_all_rows()
            self.color_watch_table()  # 为观察仓表格着色
            self.color_nonstandard_table()  # 为非标准仓表格着色
            self.calculate_max_drawdown()
            self.calculate_total_position()
            
            # 更新标题中的个股数量
            self.update_table_titles()
            self.mark_data_changed()
            
        except Exception as e:
            logging.error(f"Error updating UI with stock data: {e}", exc_info=True)
            QMessageBox.critical(self, "更新错误", f"使用股票数据更新UI时出错: {e}")
        finally:
            self.table_widget.blockSignals(False)
            self.watch_table_widget.blockSignals(False)

        self.status_label.setText("智能刷新完成！")
        self.progress_bar.setVisible(False)
        self.refresh_button.setEnabled(True)
        self.save_button.setEnabled(True)
        logging.info("Stock data UI update finished.")

    def on_fetch_error(self, error_message):
        """Slot to handle errors from the fetch thread."""
        logging.error(f"Fetch thread emitted an error: {error_message}")
        QMessageBox.critical(self, "刷新错误", error_message)
        self.status_label.setText("刷新失败！")
        self.progress_bar.setVisible(False)
        self.refresh_button.setEnabled(True)
        self.save_button.setEnabled(True)

    def mark_data_changed(self):
        """标记数据已变化并更新窗口标题"""
        if not self.data_changed:
            self.data_changed = True
            self.update_window_title()

    def update_window_title(self):
        """更新窗口标题以显示数据变化状态"""
        base_title = "交易仪表盘 (Trading Dashboard)"
        if self.data_changed:
            self.setWindowTitle(f"{base_title} - 未保存的更改*")
        else:
            self.setWindowTitle(base_title)

    def on_combo_changed(self, row):
        """处理下拉框变化事件"""
        # 检查是否是策略阶段列的变化
        strategy_stage_col_idx = self.headers.index('策略阶段')
        widget = self.table_widget.cellWidget(row, strategy_stage_col_idx)
        if isinstance(widget, QComboBox):
            stage = widget.currentText()
            self.auto_update_position(row, stage)
        
        # 更新持有时间（如果有建仓日期）
        date_col_idx = self.headers.index('建仓日期')
        date_item = self.table_widget.item(row, date_col_idx)
        if date_item and date_item.text():
            self.update_holding_days(row, date_item.text())
        
        self.color_row(row)
        self.mark_data_changed()
    
    def auto_update_position(self, row, strategy_stage):
        """根据策略阶段自动更新仓位"""
        position_col_idx = self.headers.index('现有仓位')
        sold_col_idx = self.headers.index('已卖仓位')
        
        # 获取当前仓位和已卖仓位
        position_item = self.table_widget.item(row, position_col_idx)
        sold_item = self.table_widget.item(row, sold_col_idx)
        
        current_position = 0
        sold_position = 0
        
        if position_item and position_item.text():
            try:
                current_position = float(position_item.text())
            except ValueError:
                pass
        
        if sold_item and sold_item.text():
            try:
                sold_position = float(sold_item.text())
            except ValueError:
                pass
        
        # 计算总仓位（当前+已卖）
        total_position = current_position + sold_position
        
        # 使用标准满仓大小（6%）
        # 如果现有总仓位 > 0，使用它作为基准；否则使用标准值6%
        standard_full_position = max(total_position, 6) if total_position > 0 else 6
        
        # 根据策略阶段计算新的仓位配置
        if strategy_stage == "已减仓等MA30清仓":
            # 减仓一半：3%现有，3%已卖
            new_position = 3  # 固定3%
            new_sold = 3      # 固定3%
        elif strategy_stage == "止损":
            # 清仓：0%现有，6%已卖
            new_position = 0
            new_sold = 6      # 固定6%
        else:
            # 持仓等保证盈利或其他状态：6%现有，0%已卖
            new_position = 6  # 固定6%
            new_sold = 0
        
        # 强制更新仓位（无论是否有变化，确保与策略阶段一致）
        # 更新现有仓位（以百分比显示）
        if not position_item:
            position_item = NumericTableWidgetItem(f"{new_position}%")
            position_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table_widget.setItem(row, position_col_idx, position_item)
        else:
            position_item.setText(f"{new_position}%")
        
        # 更新已卖仓位（以百分比显示）
        if not sold_item:
            sold_item = NumericTableWidgetItem(f"{new_sold}%")
            sold_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table_widget.setItem(row, sold_col_idx, sold_item)
        else:
            sold_item.setText(f"{new_sold}%")
        
        logging.info(f"根据策略阶段'{strategy_stage}'强制更新第{row}行仓位：现有{new_position}%，已卖{new_sold}%")

    def closeEvent(self, event):
        """Handle window close event to safely terminate the running thread and prompt for save."""
        logging.info("Close event triggered.")
        
        # 检查是否有未保存的更改
        if self.data_changed:
            reply = QMessageBox.question(
                self, 
                "未保存的更改", 
                "您有未保存的更改，是否要在关闭前保存？\n\n"
                "点击 '是' 保存并关闭\n"
                "点击 '否' 不保存直接关闭\n"
                "点击 '取消' 返回继续编辑",
                QMessageBox.StandardButton.Yes | 
                QMessageBox.StandardButton.No | 
                QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                # 用户选择保存
                self.save_data()
                # 检查保存是否成功（通过检查data_changed标志）
                if self.data_changed:
                    # 保存失败，取消关闭
                    event.ignore()
                    return
            elif reply == QMessageBox.StandardButton.Cancel:
                # 用户取消关闭
                event.ignore()
                return
            # 如果用户选择 No，则继续关闭流程
        
        # Clean up any running threads
        if hasattr(self, 'price_thread') and self.price_thread.isRunning():
            self.price_thread.quit()
            self.price_thread.wait() # Wait for thread to finish before closing
            logging.info("Price fetch thread terminated.")
        
        logging.info("Application closing.")
        super().closeEvent(event)

    def update_blueprint_link_style(self, item):
        """更新蓝图链接项的样式"""
        if item.text().strip():
            # 有链接内容时设置超链接样式
            item.setForeground(QColor("#0066CC"))  # 蓝色文字
            font = item.font()
            font.setUnderline(True)  # 下划线
            item.setFont(font)
            item.setToolTip("点击打开链接")
        else:
            # 无链接内容时恢复默认样式
            item.setForeground(QColor())  # 默认颜色
            font = item.font()
            font.setUnderline(False)  # 移除下划线
            item.setFont(font)
            item.setToolTip("输入链接后点击可打开\n支持: 网址、本地文件路径、邮箱等")

    def calculate_strategy_levels(self, cost_price, current_ma30, current_momentum_stop):
        """计算启动突破+MA30策略的关键价位"""
        try:
            if not cost_price or cost_price <= 0:
                return None, None, None
            
            # 保证盈利价格：卖出一半后，剩余持仓成本等于MA30*0.98
            # 公式：P_profit = 2 * P_cost - MA30*0.98
            profit_guarantee_price = 2 * cost_price - (current_ma30 * 0.98) if current_ma30 > 0 else None
            
            # 确保保证盈利价格不低于成本价
            if profit_guarantee_price and profit_guarantee_price < cost_price:
                profit_guarantee_price = cost_price
            
            # 突破动量止损位（BREAKTHROUGH_MOMENTUM_STOP，动态跟踪的止损位）
            # 如果无法获取真实数据，返回None（后续显示BUG）
            momentum_stop_price = current_momentum_stop if (current_momentum_stop is not None and current_momentum_stop > 0) else None
            
            # MA30止盈位（触发保证盈利后的跟踪止盈）
            ma30_stop_price = current_ma30 * 0.98 if current_ma30 > 0 else None
            
            return profit_guarantee_price, momentum_stop_price, ma30_stop_price
            
        except Exception as e:
            logging.error(f"计算策略价位失败: {e}")
            return None, None, None

    def determine_strategy_stage(self, current_price, cost_price, current_position, profit_guarantee_price, momentum_stop_price, ma30_stop_price):
        """基于价格技术信号自动判断策略阶段 - 纯信号版本"""
        try:
            if not current_price or not cost_price or current_price <= 0 or cost_price <= 0:
                return ""
            
            # 计算价格变化百分比（用于日志）
            price_change_pct = (current_price / cost_price - 1) * 100
            
            logging.debug(f"价格信号判断: 变化{price_change_pct:.2f}%, 当前价{current_price}, 成本价{cost_price}")
            logging.debug(f"保证盈利价{profit_guarantee_price}, 突破动量止损{momentum_stop_price}, MA30止盈{ma30_stop_price}")
            
            # 纯技术信号判断逻辑（不依赖持仓数量）
            # 1. 首先检查主要止损条件 - 跌破突破动量止损位
            if momentum_stop_price and current_price < momentum_stop_price:
                logging.debug(f"信号：跌破突破动量止损位 {momentum_stop_price:.2f}")
                return "止损"
            
            # 2. 检查是否达到保证盈利区域（建议减仓区域）
            if profit_guarantee_price and current_price >= profit_guarantee_price:
                # 在减仓区域内，检查是否跌破MA30止盈线
                if ma30_stop_price and current_price < ma30_stop_price:
                    logging.debug(f"信号：在减仓区域但跌破MA30止盈线 {ma30_stop_price:.2f}")
                    return "止损"  # 跌破MA30止盈线，清仓信号
                else:
                    logging.debug(f"信号：价格达到保证盈利区域，建议减仓并跟踪MA30")
                    return "已减仓等MA30清仓"
            
            # 3. 默认状态：等待保证盈利信号
            price_str = f"{profit_guarantee_price:.2f}" if profit_guarantee_price else "N/A"
            logging.debug(f"信号：持仓等待保证盈利价格 {price_str}")
            return "持仓等保证盈利"
                
        except (ValueError, TypeError) as e:
            logging.warning(f"判断策略阶段失败: {e}")
            return ""

    def load_stock_indicators(self, stock_code):
        """从股票数据文件中加载MA30、动量止损位和理论成本价等指标"""
        try:
            # 清理股票代码
            clean_code = stock_code.split('.')[0]
            data_path = os.path.join(os.path.dirname(__file__), '..', '总量策略', 'data', 'processed')
            file_path = os.path.join(data_path, f"{clean_code}_daily.pkl")
            
            if not os.path.exists(file_path):
                logging.warning(f"股票数据文件不存在: {file_path}")
                return None, None, None
            
            # 读取数据文件
            df = pd.read_pickle(file_path)
            if df.empty:
                logging.warning(f"股票数据文件为空: {file_path}")
                return None, None, None
            
            # 获取最新数据
            latest_data = df.iloc[-1]
            
            # 提取MA30指标
            ma30 = None
            for col_name in ['MA30', '30日均线', 'ma30']:
                if col_name in df.columns:
                    ma30 = latest_data[col_name]
                    break
            
            # 提取突破动量止损位（优先使用BREAKTHROUGH_MOMENTUM_STOP）
            momentum_stop = None
            if 'BREAKTHROUGH_MOMENTUM_STOP' in df.columns:
                momentum_stop = latest_data['BREAKTHROUGH_MOMENTUM_STOP']
            elif 'MOMENTUM_STOP' in df.columns:
                momentum_stop = latest_data['MOMENTUM_STOP']
            else:
                # 备选方案
                for col_name in ['momentum_stop', '动量止损']:
                    if col_name in df.columns:
                        momentum_stop = latest_data[col_name]
                        break
            
            # 计算理论成本价 - 寻找最近的启动突破策略持有时间=1买入点
            theoretical_cost = None
            try:
                if '启动突破策略持有时间' in df.columns:
                    # 寻找最近的启动突破策略持有时间=1的交易日（买入第一天）
                    holding_data = df[df['启动突破策略持有时间'] == 1]
                    if not holding_data.empty:
                        # 取最近的持有时间=1日期的收盘价作为理论成本价
                        latest_holding_idx = holding_data.index[-1]
                        cost_price_col = None
                        for col_name in ['收盘', 'close', 'Close']:
                            if col_name in df.columns:
                                cost_price_col = col_name
                                break
                        
                        if cost_price_col:
                            theoretical_cost = df.loc[latest_holding_idx, cost_price_col]
                            logging.debug(f"找到启动突破策略买入点: 日期索引{latest_holding_idx}, 理论成本价{theoretical_cost}")
                elif '策略持有时间' in df.columns:
                    # 备选方案1：使用普通策略持有时间
                    holding_data = df[df['策略持有时间'] == 1]
                    if not holding_data.empty:
                        latest_holding_idx = holding_data.index[-1]
                        cost_price_col = None
                        for col_name in ['收盘', 'close', 'Close']:
                            if col_name in df.columns:
                                cost_price_col = col_name
                                break
                        
                        if cost_price_col:
                            theoretical_cost = df.loc[latest_holding_idx, cost_price_col]
                            logging.debug(f"备选方案-策略买入点: 日期索引{latest_holding_idx}, 理论成本价{theoretical_cost}")
                elif 'BREAKTHROUGH_SIGNAL' in df.columns:
                    # 备选方案：使用突破信号
                    signal_data = df[df['BREAKTHROUGH_SIGNAL'] == 1]
                    if not signal_data.empty:
                        latest_signal_idx = signal_data.index[-1]
                        cost_price_col = None
                        for col_name in ['收盘', 'close', 'Close']:
                            if col_name in df.columns:
                                cost_price_col = col_name
                                break
                        
                        if cost_price_col:
                            theoretical_cost = df.loc[latest_signal_idx, cost_price_col]
                            logging.debug(f"备选方案-突破信号买入点: 日期索引{latest_signal_idx}, 成本价{theoretical_cost}")
            except Exception as e:
                logging.warning(f"计算理论成本价时出错: {e}")
            
            # 如果没有找到突破信号，使用当前价格作为成本价（保守估计）
            if theoretical_cost is None:
                for col_name in ['收盘', 'close', 'Close']:
                    if col_name in df.columns:
                        theoretical_cost = latest_data[col_name]
                        logging.debug(f"使用当前价格作为理论成本价: {theoretical_cost}")
                        break
            
            # 验证数据有效性
            if ma30 is not None and pd.notna(ma30) and ma30 > 0:
                ma30 = float(ma30)
            else:
                ma30 = None
            
            if momentum_stop is not None and pd.notna(momentum_stop) and momentum_stop > 0:
                momentum_stop = float(momentum_stop)
            else:
                momentum_stop = None
                
            if theoretical_cost is not None and pd.notna(theoretical_cost) and theoretical_cost > 0:
                theoretical_cost = float(theoretical_cost)
            else:
                theoretical_cost = None
            
            logging.debug(f"股票 {stock_code} 指标加载成功: MA30={ma30}, 突破动量止损={momentum_stop}, 理论成本={theoretical_cost}")
            return ma30, momentum_stop, theoretical_cost
            
        except Exception as e:
            logging.error(f"加载股票 {stock_code} 指标失败: {e}")
            return None, None, None

    def update_strategy_levels(self, row):
        """更新指定行的策略关键价位和阶段"""
        try:
            # 获取股票代码和当前价
            current_price_item = self.table_widget.item(row, self.headers.index('当前价'))
            code_item = self.table_widget.item(row, self.headers.index('股票代码'))
            
            logging.debug(f"Updating strategy levels for row {row}")
            logging.debug(f"Price item: {current_price_item.text() if current_price_item else 'None'}")
            logging.debug(f"Code item: {code_item.text() if code_item else 'None'}")
            
            if not code_item or not code_item.text():
                logging.warning(f"Row {row}: No stock code, skipping strategy level calculation")
                return
            
            stock_code = code_item.text()
            current_price = float(current_price_item.text()) if current_price_item and current_price_item.text() else None
            
            if not current_price:
                logging.warning(f"Row {row}: No current price, skipping strategy level calculation")
                return
            
            # 从真实数据文件中读取指标和理论成本价
            current_ma30, current_momentum_stop, theoretical_cost = self.load_stock_indicators(stock_code)
            
            # 使用理论成本价
            if theoretical_cost is None:
                # 如果无法计算理论成本价，使用当前价格作为保守估计
                theoretical_cost = current_price
                logging.debug(f"使用当前价格作为理论成本价: {theoretical_cost}")
            
            # 自动更新成本价字段显示理论成本价
            cost_item = self.table_widget.item(row, self.headers.index('成本价'))
            if not cost_item:
                cost_item = NumericTableWidgetItem()
                cost_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table_widget.setItem(row, self.headers.index('成本价'), cost_item)
            cost_item.setText(f"{theoretical_cost:.2f}")
            
            # 如果无法获取真实数据，使用估算值（仅MA30）
            if current_ma30 is None:
                current_ma30 = theoretical_cost * 0.95  # 临时估算
                logging.debug(f"使用MA30估算值: {current_ma30}")
            
            # 动量止损不使用估算值，如果无法加载则在后续显示BUG
            if current_momentum_stop is None:
                logging.warning(f"无法获取股票 {stock_code} 的突破动量止损数据")
            
            # 计算关键价位
            profit_price, momentum_stop, ma30_stop = self.calculate_strategy_levels(
                theoretical_cost, current_ma30, current_momentum_stop)
            
            # 更新保证盈利价格
            profit_item = self.table_widget.item(row, self.headers.index('保证盈利价'))
            if not profit_item:
                profit_item = NumericTableWidgetItem()
                profit_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table_widget.setItem(row, self.headers.index('保证盈利价'), profit_item)
            
            profit_item.setText(f"{profit_price:.2f}" if profit_price else "—")
            
            # 更新动量止损位
            momentum_item = self.table_widget.item(row, self.headers.index('动量止损位'))
            if not momentum_item:
                momentum_item = NumericTableWidgetItem()
                momentum_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table_widget.setItem(row, self.headers.index('动量止损位'), momentum_item)
            
            if momentum_stop is not None:
                momentum_item.setText(f"{momentum_stop:.2f}")
            else:
                momentum_item.setText("BUG")
            
            # 更新MA30止盈位
            ma30_item = self.table_widget.item(row, self.headers.index('MA30止盈位'))
            if not ma30_item:
                ma30_item = NumericTableWidgetItem()
                ma30_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table_widget.setItem(row, self.headers.index('MA30止盈位'), ma30_item)
            
            ma30_item.setText(f"{ma30_stop:.2f}" if ma30_stop else "—")
            
            # 判断并自动更新策略阶段（使用理论成本价）
            # 只在策略阶段为空时自动设置，否则保持用户设置的值
            stage_widget = self.table_widget.cellWidget(row, self.headers.index('策略阶段'))
            if isinstance(stage_widget, QComboBox):
                current_stage = stage_widget.currentText()
                if not current_stage:  # 只在策略阶段为空时自动判断
                    strategy_stage = self.determine_strategy_stage(
                        current_price, theoretical_cost, None, 
                        profit_price, momentum_stop, ma30_stop)
                    
                    if strategy_stage and strategy_stage in self.strategy_stage_options:
                        # 暂时阻塞信号避免递归调用
                        stage_widget.blockSignals(True)
                        stage_widget.setCurrentText(strategy_stage)
                        stage_widget.blockSignals(False)
                        logging.info(f"行 {row} 策略阶段自动设置为: {strategy_stage}")
                else:
                    # 如果已有策略阶段，基于技术指标给出建议但不自动更改
                    suggested_stage = self.determine_strategy_stage(
                        current_price, theoretical_cost, None, 
                        profit_price, momentum_stop, ma30_stop)
                    if suggested_stage and suggested_stage != current_stage:
                        logging.info(f"行 {row} 当前策略阶段: {current_stage}, 技术建议: {suggested_stage}")
            
        except (ValueError, TypeError) as e:
            logging.warning(f"更新策略价位失败 row {row}: {e}")
            # 设置错误标识
            for col_name in ['保证盈利价', 'MA30止盈位']:
                item = self.table_widget.item(row, self.headers.index(col_name))
                if item:
                    item.setText("错误")
            # 动量止损位显示BUG
            momentum_item = self.table_widget.item(row, self.headers.index('动量止损位'))
            if momentum_item:
                momentum_item.setText("BUG")

    def toggle_auto_refresh(self):
        """切换自动刷新功能"""
        if self.auto_refresh_enabled:
            # 关闭自动刷新
            self.auto_refresh_timer.stop()
            self.auto_refresh_enabled = False
            self.auto_refresh_button.setText("开启自动刷新")
            self.status_label.setText("自动刷新已关闭")
            logging.info("自动刷新已关闭")
        else:
            # 开启自动刷新
            interval_text = self.auto_refresh_combo.currentText()
            interval_ms = self.get_interval_milliseconds(interval_text)
            
            self.auto_refresh_timer.start(interval_ms)
            self.auto_refresh_enabled = True
            self.auto_refresh_button.setText("关闭自动刷新")
            self.status_label.setText(f"自动刷新已开启 ({interval_text})")
            logging.info(f"自动刷新已开启，间隔: {interval_text}")
    
    def toggle_edit_mode(self):
        """切换编辑模式功能"""
        if self.edit_mode_enabled:
            # 关闭编辑模式
            self.edit_mode_enabled = False
            self.edit_mode_button.setText("开启编辑")
            self.edit_mode_button.setStyleSheet("QPushButton { background-color: #E8F5E8; color: #388E3C; }")
            self.set_tables_edit_mode(False)
            self.status_label.setText("编辑模式已关闭")
            logging.info("编辑模式已关闭")
        else:
            # 开启编辑模式
            self.edit_mode_enabled = True
            self.edit_mode_button.setText("关闭编辑")
            self.edit_mode_button.setStyleSheet("QPushButton { background-color: #FFEBEE; color: #F44336; }")
            self.set_tables_edit_mode(True)
            self.status_label.setText("编辑模式已开启")
            logging.info("编辑模式已开启")
    
    def set_tables_edit_mode(self, enabled):
        """设置所有表格的编辑模式"""
        from PyQt6.QtWidgets import QAbstractItemView
        
        if enabled:
            # 开启编辑模式
            edit_triggers = (QAbstractItemView.EditTrigger.DoubleClicked |
                            QAbstractItemView.EditTrigger.EditKeyPressed |
                            QAbstractItemView.EditTrigger.AnyKeyPressed)
        else:
            # 关闭编辑模式
            edit_triggers = QAbstractItemView.EditTrigger.NoEditTriggers
        
        # 设置所有表格的编辑触发器
        self.table_widget.setEditTriggers(edit_triggers)
        self.watch_table_widget.setEditTriggers(edit_triggers)
        self.nonstandard_table_widget.setEditTriggers(edit_triggers)
        
        # 设置表格中所有QComboBox的启用状态
        self._set_combo_boxes_enabled(self.table_widget, enabled)
        self._set_combo_boxes_enabled(self.watch_table_widget, enabled)
        self._set_combo_boxes_enabled(self.nonstandard_table_widget, enabled)
        
        # 设置添加行和删除行按钮的可用性
        self.add_row_button.setEnabled(enabled)
        self.remove_row_button.setEnabled(enabled)
        self.save_button.setEnabled(enabled)
    
    def _set_combo_boxes_enabled(self, table_widget, enabled):
        """设置表格中所有QComboBox的启用状态"""
        for row in range(table_widget.rowCount()):
            for col in range(table_widget.columnCount()):
                widget = table_widget.cellWidget(row, col)
                if isinstance(widget, QComboBox):
                    widget.setEnabled(enabled)
    
    def get_interval_milliseconds(self, interval_text):
        """将间隔文本转换为毫秒"""
        interval_map = {
            "30秒": 30 * 1000,
            "1分钟": 60 * 1000,
            "2分钟": 2 * 60 * 1000,
            "5分钟": 5 * 60 * 1000,
            "10分钟": 10 * 60 * 1000
        }
        return interval_map.get(interval_text, 2 * 60 * 1000)  # 默认2分钟
    
    def auto_refresh_data(self):
        """自动刷新数据的方法"""
        try:
            # 首先更新持有时间
            self.update_all_holding_times()
            
            # 然后刷新价格数据（如果有股票代码）
            codes_to_refresh = []
            for row in range(self.table_widget.rowCount()):
                code_item = self.table_widget.item(row, self.headers.index('股票代码'))
                if code_item and code_item.text() and code_item.text() != "—":
                    codes_to_refresh.append(code_item.text())
            
            if codes_to_refresh:
                self.status_label.setText("自动刷新中...")
                self.start_price_refresh()  # 重用现有的价格刷新逻辑
            else:
                # 即使没有价格数据要刷新，也要更新最大回撤等计算
                self.calculate_max_drawdown()
                self.calculate_total_position()
                interval_text = self.auto_refresh_combo.currentText()
                self.status_label.setText(f"自动刷新完成 ({interval_text})")
                
        except Exception as e:
            logging.error(f"自动刷新失败: {e}")
            self.status_label.setText("自动刷新失败")
    
    def update_all_holding_times(self):
        """更新所有行的持有时间"""
        try:
            date_col_idx = self.headers.index('建仓日期')
            updated_count = 0
            
            for row in range(self.table_widget.rowCount()):
                date_item = self.table_widget.item(row, date_col_idx)
                if date_item and date_item.text() and date_item.text() not in ["", "—"]:
                    old_holding = self.table_widget.item(row, self.headers.index('持有时间'))
                    old_holding_text = old_holding.text() if old_holding else "无"
                    
                    self.update_holding_days(row, date_item.text())
                    
                    new_holding = self.table_widget.item(row, self.headers.index('持有时间'))
                    new_holding_text = new_holding.text() if new_holding else "无"
                    
                    if old_holding_text != new_holding_text:
                        logging.info(f"第{row}行持有时间更新: {old_holding_text} → {new_holding_text}")
                        updated_count += 1
                    
            logging.info(f"持有时间更新完成，共更新 {updated_count} 行")
                    
        except Exception as e:
            logging.warning(f"更新持有时间失败: {e}")


if __name__ == '__main__':
    app = QApplication(sys.argv)
    
    # Optional: Set a dark style for better appearance if available
    try:
        import qdarkstyle
        app.setStyleSheet(qdarkstyle.load_stylesheet_pyqt6())
    except ImportError:
        logging.info("qdarkstyle not found, using default style. "
                        "For a dark theme, run: pip install pyqtdarkstyle")

    # The main application widget for standalone testing
    main_window = TradingDashboardUI()
    main_window.show()
    
    sys.exit(app.exec()) 
