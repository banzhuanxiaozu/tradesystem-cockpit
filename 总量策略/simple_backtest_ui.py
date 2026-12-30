import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from ui_scaling import apply_screen_scaling
import datetime
import time
import logging
import logging.handlers
import traceback
from functools import partial
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, 
    QLabel, QLineEdit, QPushButton, QComboBox, QDateEdit, QTableWidget, 
    QTableWidgetItem, QCheckBox, QTabWidget, QMessageBox, QFileDialog, 
    QSpinBox, QDoubleSpinBox, QGridLayout, QGroupBox, QSplitter, QTextEdit,
    QStatusBar, QProgressDialog, QDialog, QHeaderView, QListWidget
)
from PyQt6.QtCore import Qt, QDate, QTimer, QSize, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QIcon, QAction
from font_config import ensure_chinese_font

# 配置日志
logger = logging.getLogger("simple_backtest")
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

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

# 导入技术指标类
from utils.technical_indicators import TechnicalIndicators

# 设置matplotlib支持中文显示
ensure_chinese_font()

# 自定义表格项，确保正确排序数值（包括正负数）
class NumericTableItem(QTableWidgetItem):
    """自定义表格项，正确处理数值排序"""
    def __init__(self, value, text=None, force_integer_display=False):
        super().__init__()
        display_text = text # 默认使用传入的 text

        # 如果没有传入 text 或者要求强制整数显示
        if text is None or (force_integer_display and isinstance(value, (float, np.number))):
            if isinstance(value, (int, float, np.number)):
                # 强制整数显示，或者值本身是整数
                if force_integer_display or isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
                    try:
                        display_text = str(int(round(value)))
                    except (ValueError, TypeError):
                         display_text = str(value) # Fallback if rounding/int fails
                else:
                    # 非整数值保留两位小数 (默认行为)
                    display_text = f"{value:.2f}"
            else:
                display_text = str(value)

        # 设置最终的显示文本
        if display_text is not None:
             self.setText(display_text)
        else:
             self.setText("") # Ensure text is set even if calculation fails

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

# Matplotlib画布类
class MatplotlibCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super(MatplotlibCanvas, self).__init__(self.fig)
        
        # 启用交互功能
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        
    def on_click(self, event):
        """点击图表时的回调函数"""
        if event.dblclick:  # 双击时弹出详细视图
            self.show_detailed_view()
    
    def show_detailed_view(self):
        """显示详细视图窗口"""
        # 创建新窗口
        detailed_window = QMainWindow()
        detailed_window.setWindowTitle("详细图表视图")
        detailed_window.resize(1000, 600)
        
        # 创建中央部件
        central_widget = QWidget()
        detailed_window.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # 创建新的图表画布
        detailed_canvas = FigureCanvas(Figure(figsize=(10, 8)))
        detailed_axes = detailed_canvas.figure.add_subplot(111)
        
        # 复制当前图表内容
        for line in self.axes.get_lines():
            detailed_axes.plot(line.get_xdata(), line.get_ydata(), 
                              color=line.get_color(), 
                              linestyle=line.get_linestyle(),
                              marker=line.get_marker(),
                              label=line.get_label())
        
        # 复制散点图
        for collection in self.axes.collections:
            if hasattr(collection, 'get_offsets'):
                offsets = collection.get_offsets()
                if len(offsets) > 0:
                    x = offsets[:, 0]
                    y = offsets[:, 1]
                    detailed_axes.scatter(x, y, 
                                         color=collection.get_facecolor()[0], 
                                         s=collection.get_sizes()[0] if hasattr(collection, 'get_sizes') and len(collection.get_sizes()) > 0 else 100,
                                         marker='o')  # 简化标记处理
        
        # 复制标题和标签
        title = self.axes.get_title()
        if "(双击查看详细)" in title:
            title = title.replace(" (双击查看详细)", "")
        detailed_axes.set_title(title)
        detailed_axes.set_xlabel(self.axes.get_xlabel())
        detailed_axes.set_ylabel(self.axes.get_ylabel())
        detailed_axes.legend()
        detailed_axes.grid(True)
        
        # 添加导航工具栏 - 只在详细视图中提供
        toolbar = NavigationToolbar(detailed_canvas, detailed_window)
        layout.addWidget(toolbar)
        layout.addWidget(detailed_canvas)
        
        # 添加说明标签
        help_label = QLabel("提示: 使用工具栏可以放大、缩小、平移查看图表细节")
        help_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(help_label)
        
        # 显示窗口
        detailed_window.show()
        
        # 保持窗口引用，防止被垃圾回收
        self._detailed_window = detailed_window

# 回测系统类
class BacktestSystem:
    def __init__(self):
        self.data_dir = os.path.join(BASE_DIR, "data")
        self.processed_dir = os.path.join(self.data_dir, "processed")
        self.stock_list = self._get_stock_list()
        self.exclude_bse = False  # 默认不排除北交所股票
        self.available_indicators = [
            "启动突破策略新高次数",  # 新增：新高次数指标 - 调整到第一位
            "收盘", "MA5", "MA20", "MA30", "MA60", "MA200", 
            "PDI", "MDI", "ADX", "STDBIAS", "BASICTREND", 
            "ADX_CHANGE", "MOMENTUM_UPPER", "MOMENTUM_STOP", 
            "BREAKTHROUGH_SIGNAL", "BREAKTHROUGH_MOMENTUM_STOP",
            "INDUSTRY_RANK", "NEW_HIGH_250", "HIGH_250_PULLBACK",
            "ATR", "趋势动量回踩", "启动突破信号", "首次突破信号", "二次突破信号", "AO", "PULLBACK_250",
            "TARGET_PRICE", "NEW_HIGH_200", "MA30_RATIO", "回踩MA30", # 添加新的回踩MA30相关指标
            "启动突破策略信号", "启动突破策略持有时间", "启动突破策略收益率",
            "启动突破策略减半信号", "启动突破策略清仓信号", "启动突破策略仓位状态"
        ]
        
    def _get_stock_list(self, exclude_bse=False):
        """获取可用的股票列表
        
        Args:
            exclude_bse: 是否排除北交所股票(以8或9开头的股票代码)
        """
        stock_files = [f.replace('_daily.pkl', '') for f in os.listdir(self.processed_dir) 
                      if f.endswith('_daily.pkl')]
        
        # 如果需要排除北交所股票
        if exclude_bse:
            stock_files = [stock for stock in stock_files 
                          if not (stock.startswith('8') or stock.startswith('9'))]
        
        return sorted(stock_files)
    
    def update_stock_list(self, exclude_bse=False):
        """更新股票列表
        
        Args:
            exclude_bse: 是否排除北交所股票
        """
        self.exclude_bse = exclude_bse
        self.stock_list = self._get_stock_list(exclude_bse)
    
    def _count_trading_days(self, start_date, end_date, data_index):
        """计算两个日期之间的交易日数量
        
        Args:
            start_date: 开始日期
            end_date: 结束日期
            data_index: 数据的索引，包含所有交易日日期
            
        Returns:
            两个日期之间的交易日数量
        """
        if start_date not in data_index or end_date not in data_index:
            # 如果日期不在索引中，回退到自然日计算
            return (end_date - start_date).days
        
        # 获取索引中的日期位置
        start_idx = data_index.get_loc(start_date)
        end_idx = data_index.get_loc(end_date)
        
        # 计算交易日数量（包含开始和结束日期）
        trading_days = end_idx - start_idx + 1
        
        return trading_days - 1  # 减1是因为不计算买入当天
    
    def load_stock_data(self, stock_code):
        """加载股票数据"""
        file_path = os.path.join(self.processed_dir, f"{stock_code}_daily.pkl")
        # print(f"尝试加载数据文件: {file_path}")  # 注释以提升性能
        
        if os.path.exists(file_path):
            try:
                data = pd.read_pickle(file_path)
                # print(f"成功加载数据，行数: {len(data)}")  # 注释以提升性能
                # print(f"数据列: {data.columns.tolist()}")  # 注释以提升性能
                # print(f"数据范围: {data.index.min()} 到 {data.index.max()}")  # 注释以提升性能
                
                # =============指标来源调试信息=============
                # print(f"\n【指标来源调试】股票 {stock_code} 数据加载分析:")
                # print(f"  [文件] 数据文件: {file_path}")
                # print(f"  [统计] 总列数: {len(data.columns)}")
                
                # 检查基础数据列
                basic_columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
                pkl_basic_indicators = []
                for col in basic_columns:
                    if col in data.columns:
                        pkl_basic_indicators.append(col)
                # print(f"  [PKL提取] 基础数据列: {pkl_basic_indicators}")
                
                # 检查技术指标列
                ma_indicators = [col for col in data.columns if col.startswith('MA') and col[2:].isdigit()]
                complex_indicators = [col for col in data.columns if any(keyword in col for keyword in 
                    ['突破', 'ADX', 'BREAKTHROUGH', 'MOMENTUM', 'AO', 'PULLBACK', 'TARGET'])]
                
                # if ma_indicators:
                #     print(f"  [PKL提取] MA指标: {ma_indicators}")
                # if complex_indicators:
                #     print(f"  [PKL提取] 复杂指标: {complex_indicators}")
                
                # 确保数据包含必要的列
                if '收盘' not in data.columns and '收盘价' not in data.columns:
                    # print("  [警告] 数据中没有'收盘'或'收盘价'列")
                    
                    # 尝试添加收盘价列
                    if 'close' in data.columns:
                        data['收盘'] = data['close']
                        # print("  [重计算] 已将'close'列重命名为'收盘'")
                    elif 'Close' in data.columns:
                        data['收盘'] = data['Close']
                        # print("  [重计算] 已将'Close'列重命名为'收盘'")
                
                # 添加基本技术指标
                calculated_indicators = []
                if 'MA5' not in data.columns and '收盘' in data.columns:
                    # print("  [重计算] 开始计算基本技术指标...")
                    data['MA5'] = data['收盘'].rolling(window=5).mean()
                    calculated_indicators.append('MA5')
                if 'MA20' not in data.columns and '收盘' in data.columns:
                    data['MA20'] = data['收盘'].rolling(window=20).mean()
                    calculated_indicators.append('MA20')
                if 'MA30' not in data.columns and '收盘' in data.columns:
                    data['MA30'] = data['收盘'].rolling(window=30).mean()
                    calculated_indicators.append('MA30')
                if 'MA60' not in data.columns and '收盘' in data.columns:
                    data['MA60'] = data['收盘'].rolling(window=60).mean()
                    calculated_indicators.append('MA60')
                if 'MA200' not in data.columns and '收盘' in data.columns:
                    data['MA200'] = data['收盘'].rolling(window=200).mean()
                    calculated_indicators.append('MA200')
                
                # if calculated_indicators:
                #     print(f"  [重计算] 新计算的基础MA指标: {calculated_indicators}")
                # else:
                #     print(f"  [已存在] 基础MA指标无需重新计算")
                # print("==========================================")
                
                return data
            except Exception as e:
                print(f"加载数据时出错: {e}")
                return None
        else:
            # print(f"数据文件不存在: {file_path}")  # 注释以提升性能
            return None
    
    def run_backtest(self, stock_code, start_date, end_date, 
                    buy_indicator1, buy_condition, buy_indicator2, buy_use_value, buy_value,
                    sell_conditions, sell_combine_method, # 修改卖出条件参数
                    initial_capital=100000, commission_rate=0.0003, slippage=0.002, stamp_duty_rate=0.001):
        """运行回测"""
        print("\n" + "="*50)
        print(f"开始回测 {stock_code}, 从 {start_date} 到 {end_date}")
        print(f"买入条件: {buy_indicator1} {buy_condition} {buy_indicator2 if not buy_use_value else buy_value}")
        # 打印所有卖出条件
        print(f"卖出条件组合方式: {sell_combine_method}")
        for i, cond in enumerate(sell_conditions):
             print(f"卖出条件{i+1}: {cond['indicator1']} {cond['condition']} {cond['indicator2'] if not cond['use_value'] else cond['value']}")
        print(f"交易成本设置: 手续费率={commission_rate}, 滑点={slippage}, 印花税率={stamp_duty_rate}")
        print("="*50)
        
        # 加载股票数据
        data = self.load_stock_data(stock_code)
        if data is None:
            print("无法加载股票数据")
            return None, None
        
        # 过滤日期范围
        try:
            # 确保日期索引
            if not isinstance(data.index, pd.DatetimeIndex):
                print("警告: 数据索引不是日期类型，尝试转换...")
                if '日期' in data.columns:
                    data['日期'] = pd.to_datetime(data['日期'])
                    data.set_index('日期', inplace=True)
                    print("已将'日期'列设置为索引")
                else:
                    print("无法找到日期列进行转换")
                    return None, None
            
            # 过滤日期范围
            data = data.loc[start_date:end_date]
            print(f"过滤后的数据行数: {len(data)}")
            
            if len(data) == 0:
                print("过滤后没有数据")
                return None, None
        except Exception as e:
            print(f"过滤日期范围时出错: {e}")
            return None, None
        
        # 确保收盘价列存在
        if '收盘' not in data.columns and '收盘价' in data.columns:
            data['收盘'] = data['收盘价']
            print("已将'收盘价'列重命名为'收盘'")
        elif '收盘' not in data.columns and '收盘价' not in data.columns:
            print("警告: 数据中没有'收盘'或'收盘价'列")
            print("可用列:", data.columns.tolist())
            return None, None
        
        # 检查指标是否存在
        for indicator in [buy_indicator1, buy_indicator2]:
            if indicator and indicator not in data.columns:
                print(f"警告: 指标 '{indicator}' 不在数据中")
                print("可用列:", data.columns.tolist())
                return None, None
        
        # 生成买入信号
        buy_signals = pd.Series(0, index=data.index)
        try:
            if buy_indicator1 in data.columns:
                if buy_use_value:  # 与数值比较
                    if buy_condition == "大于":
                        buy_signals = (data[buy_indicator1] > buy_value).astype(int)
                    elif buy_condition == "小于":
                        buy_signals = (data[buy_indicator1] < buy_value).astype(int)
                    elif buy_condition == "等于":
                        buy_signals = (data[buy_indicator1] == buy_value).astype(int)
                    elif buy_condition == "大于等于":
                        buy_signals = (data[buy_indicator1] >= buy_value).astype(int)
                    elif buy_condition == "小于等于":
                        buy_signals = (data[buy_indicator1] <= buy_value).astype(int)
                else:  # 与另一个指标比较
                    if buy_indicator2 in data.columns:
                        if buy_condition == "大于":
                            buy_signals = (data[buy_indicator1] > data[buy_indicator2]).astype(int)
                        elif buy_condition == "小于":
                            buy_signals = (data[buy_indicator1] < data[buy_indicator2]).astype(int)
                        elif buy_condition == "等于":
                            buy_signals = (data[buy_indicator1] == data[buy_indicator2]).astype(int)
                        elif buy_condition == "大于等于":
                            buy_signals = (data[buy_indicator1] >= data[buy_indicator2]).astype(int)
                        elif buy_condition == "小于等于":
                            buy_signals = (data[buy_indicator1] <= data[buy_indicator2]).astype(int)
        except Exception as e:
            print(f"生成买入信号时出错: {e}")
            return None, None
        
        # 生成卖出信号 (多条件 OR 逻辑)
        sell_signals_list = []
        try:
            for cond in sell_conditions:
                sell_indicator1 = cond['indicator1']
                sell_condition = cond['condition']
                sell_use_value = cond['use_value']
                sell_indicator2 = cond['indicator2']
                sell_value = cond['value']
                
                condition_signal = pd.Series(0, index=data.index)
                
                if sell_indicator1 in data.columns:
                    if sell_use_value:  # 与数值比较
                        if sell_condition == "大于":
                            condition_signal = (data[sell_indicator1] > sell_value).astype(int)
                        elif sell_condition == "小于":
                            condition_signal = (data[sell_indicator1] < sell_value).astype(int)
                        elif sell_condition == "等于":
                            condition_signal = (data[sell_indicator1] == sell_value).astype(int)
                        elif sell_condition == "大于等于":
                            condition_signal = (data[sell_indicator1] >= sell_value).astype(int)
                        elif sell_condition == "小于等于":
                            condition_signal = (data[sell_indicator1] <= sell_value).astype(int)
                    else:  # 与另一个指标比较
                        if sell_indicator2 in data.columns:
                            if sell_condition == "大于":
                                condition_signal = (data[sell_indicator1] > data[sell_indicator2]).astype(int)
                            elif sell_condition == "小于":
                                condition_signal = (data[sell_indicator1] < data[sell_indicator2]).astype(int)
                            elif sell_condition == "等于":
                                condition_signal = (data[sell_indicator1] == data[sell_indicator2]).astype(int)
                            elif sell_condition == "大于等于":
                                condition_signal = (data[sell_indicator1] >= data[sell_indicator2]).astype(int)
                            elif sell_condition == "小于等于":
                                condition_signal = (data[sell_indicator1] <= data[sell_indicator2]).astype(int)
                
                sell_signals_list.append(condition_signal)
            
            # 组合卖出信号 (默认OR)
            sell_signals = pd.Series(0, index=data.index)
            if sell_signals_list:
                sell_signals = sell_signals_list[0]
                for signal in sell_signals_list[1:]:
                    sell_signals |= signal
            
        except Exception as e:
            print(f"生成卖出信号时出错: {e}")
            return None, None
        
        # 优化信号 - 只在交叉点产生信号
        try:
            # 移除对未定义变量的引用，直接转换买入信号
            if buy_signals.sum() > 0:
                buy_signals = ((buy_signals.shift(1) == 0) & (buy_signals == 1)).astype(int)
                print(f"交叉买入信号总数: {buy_signals.sum()}")
        except Exception as e:
            print(f"转换买入信号时出错: {e}")
        
        # 打印买入信号的日期
        buy_dates = buy_signals[buy_signals == 1].index
        print(f"买入信号日期: {buy_dates[:5]}... (共{len(buy_dates)}个)")
        
        # 初始化回测结果
        positions = pd.Series(0, index=data.index)  # 持仓数量
        cash = pd.Series(initial_capital, index=data.index)  # 现金
        holdings = pd.Series(0.0, index=data.index)  # 持仓市值
        portfolio_value = pd.Series(initial_capital, index=data.index)  # 组合总价值
        
        # 记录实际执行的买入卖出信号
        executed_buy_signals = pd.Series(0, index=data.index)
        executed_sell_signals = pd.Series(0, index=data.index)
        
        # 回测逻辑
        try:
            current_position = 0  # 当前持仓数量
            
            for i, date in enumerate(data.index):
                if i == 0:
                    # 第一天，初始化
                    positions[date] = 0
                    cash[date] = initial_capital
                    holdings[date] = 0
                    portfolio_value[date] = initial_capital
                    continue
                
                # 获取前一天的数据
                prev_date = data.index[i-1]
                
                # 默认继承前一天的状态
                positions[date] = positions[prev_date]
                cash[date] = cash[prev_date]
                current_position = positions[prev_date]
                
                # 检查是否有买入或卖出信号
                has_buy_signal = buy_signals[date] == 1
                has_sell_signal = sell_signals[date] == 1
                
                if has_buy_signal:
                    print(f"日期 {date} 有买入信号，当前持仓: {current_position}")
                
                if has_sell_signal:
                    print(f"日期 {date} 有卖出信号，当前持仓: {current_position}")
                
                # 处理卖出信号
                if current_position > 0 and sell_signals[date] == 1:
                    # 卖出所有持仓
                    sell_price = data.loc[date, '收盘']  # 使用当天收盘价
                    sell_price_with_slippage = sell_price * (1 - slippage)  # 考虑滑点
                    sell_value_amount = current_position * sell_price_with_slippage
                    commission = sell_value_amount * commission_rate  # 手续费
                    stamp_duty = sell_value_amount * stamp_duty_rate  # 印花税
                    cash[date] = cash[prev_date] + sell_value_amount - commission - stamp_duty
                    current_position = 0
                    positions[date] = 0
                    executed_sell_signals[date] = 1
                    print(f"卖出信号执行: {date}, 价格: {sell_price}, 数量: {current_position}, 手续费: {commission:.2f}, 印花税: {stamp_duty:.2f}")
                
                # 处理买入信号
                elif current_position == 0 and buy_signals[date] == 1:
                    # 全仓买入
                    buy_price = data.loc[date, '收盘']  # 使用当天收盘价
                    buy_price_with_slippage = buy_price * (1 + slippage)  # 考虑滑点
                    
                    # 计算最大可买入股数，考虑手续费
                    # 解方程: shares * price * (1 + commission_rate) <= cash
                    # 即: shares <= cash / (price * (1 + commission_rate))
                    max_shares = int(cash[prev_date] / (buy_price_with_slippage * (1 + commission_rate)))
                    
                    print(f"尝试买入: 日期={date}, 价格={buy_price}, 可用资金={cash[prev_date]}, 最大股数={max_shares}")
                    
                    if max_shares > 0:
                        buy_value_amount = max_shares * buy_price_with_slippage
                        commission = buy_value_amount * commission_rate  # 手续费
                        total_cost = buy_value_amount + commission
                        print(f"买入成本: 股票={buy_value_amount}, 手续费={commission}, 总成本={total_cost}, 可用资金={cash[prev_date]}")
                        
                        if total_cost <= cash[prev_date]:
                            cash[date] = cash[prev_date] - total_cost
                            positions[date] = max_shares
                            current_position = max_shares
                            executed_buy_signals[date] = 1
                            print(f"买入信号执行: {date}, 价格: {buy_price}, 数量: {max_shares}")
                        else:
                            print(f"资金不足，无法买入: 需要 {total_cost}，可用 {cash[prev_date]}")
                    else:
                        print(f"无法买入，最大股数为0: 价格={buy_price_with_slippage}, 可用资金={cash[prev_date]}")
                
                # 更新持仓市值和组合价值
                holdings[date] = positions[date] * data.loc[date, '收盘']
                portfolio_value[date] = cash[date] + holdings[date]
        except Exception as e:
            print(f"回测过程中出错: {e}")
            import traceback
            traceback.print_exc()
            return None, None
        
        # 打印调试信息
        print(f"买入信号总数: {buy_signals.sum()}")
        print(f"卖出信号总数: {sell_signals.sum()}")
        print(f"实际执行买入信号总数: {executed_buy_signals.sum()}")
        print(f"实际执行卖出信号总数: {executed_sell_signals.sum()}")
        
        # 如果没有交易，返回None
        if executed_buy_signals.sum() == 0:
            print("警告: 没有执行任何买入信号")
            return None, None
        
        # 计算回测指标
        try:
            total_days = (data.index[-1] - data.index[0]).days
            total_years = total_days / 365.0
            
            # 总收益率
            total_return = (portfolio_value.iloc[-1] / initial_capital) - 1
            
            # 年化收益率
            annual_return = (1 + total_return) ** (1 / total_years) - 1 if total_years > 0 else 0
            
            # 最大回撤
            cumulative_max = portfolio_value.cummax()
            drawdown = (portfolio_value - cumulative_max) / cumulative_max
            max_drawdown = drawdown.min()
            
            # 调试信息
            print(f"最大回撤计算:")
            print(f"投资组合价值范围: {portfolio_value.min()} 到 {portfolio_value.max()}")
            print(f"历史最高点范围: {cumulative_max.min()} 到 {cumulative_max.max()}")
            print(f"回撤范围: {drawdown.min()} 到 {drawdown.max()}")
            print(f"最大回撤: {max_drawdown}")
            
            # 检查是否有异常值
            if max_drawdown < -1:
                print("警告: 最大回撤小于-100%!")
                problematic_dates = drawdown[drawdown < -1].index
                for date in problematic_dates:
                    print(f"异常回撤日期: {date}, 回撤值: {drawdown[date]}")
                    print(f"当日投资组合价值: {portfolio_value[date]}")
                    print(f"当日历史最高点: {cumulative_max[date]}")
            
            # 计算每日收益率
            daily_returns = portfolio_value.pct_change().fillna(0)
            
            # 夏普比率 (假设无风险利率为0)
            sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() != 0 else 0
            
            # 索提诺比率 (只考虑下行风险，假设无风险利率为0)
            downside_returns = daily_returns[daily_returns < 0]
            downside_deviation = downside_returns.std() if len(downside_returns) > 0 else 0
            sortino_ratio = daily_returns.mean() / downside_deviation * np.sqrt(252) if downside_deviation != 0 else 0
            
            # 交易次数
            num_trades = executed_buy_signals.sum()  # 买入次数
            
            # 胜率和盈亏比计算
            win_count = 0
            loss_count = 0
            total_profit = 0
            total_loss = 0
            
            # 找出所有买入点和卖出点
            buy_dates = executed_buy_signals[executed_buy_signals == 1].index
            sell_dates = executed_sell_signals[executed_sell_signals == 1].index
            
            # 确保买卖配对
            if len(buy_dates) > len(sell_dates):
                # 如果最后一次买入没有卖出，假设在最后一天卖出
                buy_dates = buy_dates[:len(sell_dates)]
            
            # 计算每笔交易的盈亏
            for i in range(len(buy_dates)):
                if i < len(sell_dates):
                    buy_price = data.loc[buy_dates[i], '收盘']
                    sell_price = data.loc[sell_dates[i], '收盘']

                    # --- 添加 NaN/Zero 检查 ---
                    if pd.isna(buy_price) or pd.isna(sell_price) or buy_price == 0:
                        print(f"警告: 跳过交易 {buy_dates[i].strftime('%Y-%m-%d')} -> {sell_dates[i].strftime('%Y-%m-%d')}，因为买入价({buy_price})或卖出价({sell_price})无效。")
                        continue # 跳过此无效交易
                    # --- 检查结束 ---

                    profit = (sell_price / buy_price) - 1

                    if profit > 0:
                        win_count += 1
                        total_profit += profit
                    else:
                        loss_count += 1
                        total_loss += abs(profit)
            
            # 计算胜率
            if win_count + loss_count > 0:
                win_rate = f"{win_count / (win_count + loss_count):.2%}"
            else:
                win_rate = "N/A"

            # --- 调试打印 ---
            print(f"调试: win_count={win_count}, loss_count={loss_count}, total_profit={total_profit}, total_loss={total_loss}")
            # --- 调试结束 ---

            # 计算平均盈利和平均亏损
            avg_profit = 0
            avg_loss = 0
            if win_count > 0:
                avg_profit = total_profit / win_count
            if loss_count > 0:
                avg_loss = total_loss / loss_count

            # 计算平均盈亏比
            if win_count > 0 and loss_count > 0 and avg_loss != 0:
                profit_loss_ratio = f"{(avg_profit / avg_loss):.2f}"
            else:
                profit_loss_ratio = "N/A"

        except Exception as e:
            print(f"计算回测指标时出错: {e}")
            import traceback
            traceback.print_exc()
            return None, None
        
        # 创建回测结果DataFrame
        try:
            results = pd.DataFrame({
                '日期': data.index,
                '收盘价': data['收盘'],
                '买入信号': executed_buy_signals,  # 使用实际执行的信号
                '卖出信号': executed_sell_signals,  # 使用实际执行的信号
                '持仓量': positions,
                '现金': cash,
                '组合价值': portfolio_value
            })
            
            # 统计指标
            stats = {
                '总收益率': f"{total_return:.2%}",
                '年化收益率': f"{annual_return:.2%}",
                '最大回撤': f"{abs(max_drawdown):.2%}",
                '夏普比率': f"{sharpe_ratio:.2f}",
                '索提诺比率': f"{sortino_ratio:.2f}",
                '交易次数': int(num_trades),
                '胜率': win_rate,
                '平均盈亏比': profit_loss_ratio
            }
            
            # 确保平均盈利和平均亏损不为NaN
            if win_count > 0:
                stats['平均盈利(%)'] = f"{avg_profit*100:.2f}"
            else:
                stats['平均盈利(%)'] = "0.00"
                
            if loss_count > 0:
                stats['平均亏损(%)'] = f"{avg_loss*100:.2f}"
            else:
                stats['平均亏损(%)'] = "0.00"

            print("回测完成，统计指标:")
            for key, value in stats.items():
                print(f"{key}: {value}")
            
            return results, stats
        except Exception as e:
            print(f"创建结果时出错: {e}")
            import traceback
            traceback.print_exc()
            return None, None

    def run_backtest_multi_condition(self, stock_code, start_date, end_date,
                                    buy_conditions, buy_combine_method,
                                    sell_conditions, sell_combine_method, # 修改卖出条件参数
                                    initial_capital=100000, commission_rate=0.0003, slippage=0.002, stamp_duty_rate=0.001):
        """运行多条件回测"""
        print("\n" + "="*50)
        print(f"开始多条件回测 {stock_code}, 从 {start_date} 到 {end_date}")
        # ... (打印参数的代码稍后添加) ...
        print(f"交易成本设置: 手续费率={commission_rate}, 滑点={slippage}, 印花税率={stamp_duty_rate}")
        print("="*50)

        # 加载股票数据 (同 run_backtest)
        data = self.load_stock_data(stock_code)
        if data is None:
            print("无法加载股票数据")
            return pd.DataFrame(), {}, pd.DataFrame()

        # 过滤日期范围 (同 run_backtest)
        try:
            if not isinstance(data.index, pd.DatetimeIndex):
                print("警告: 数据索引不是日期类型，尝试转换...")
                if '日期' in data.columns:
                    data['日期'] = pd.to_datetime(data['日期'])
                    data.set_index('日期', inplace=True)
                    print("已将'日期'列设置为索引")
                else:
                    print("无法找到日期列进行转换")
                    return pd.DataFrame(), {}, pd.DataFrame()

            data = data.loc[start_date:end_date]
            print(f"过滤后的数据行数: {len(data)}")

            if len(data) == 0:
                print("过滤后没有数据")
                return pd.DataFrame(), {}, pd.DataFrame()
        except Exception as e:
            print(f"过滤日期范围时出错: {e}")
            return pd.DataFrame(), {}, pd.DataFrame()

        # 确保收盘价列存在 (同 run_backtest)
        if '收盘' not in data.columns:
            # ... (省略检查 '收盘价', 'close', 'Close' 的逻辑) ...
            if '收盘价' in data.columns: data['收盘'] = data['收盘价']
            elif 'close' in data.columns: data['收盘'] = data['close']
            elif 'Close' in data.columns: data['收盘'] = data['Close']
            else:
                 print("警告: 数据中没有'收盘'或'收盘价'列")
                 return pd.DataFrame(), {}, pd.DataFrame()

        # 检查指标是否存在
        all_indicators = set()
        for cond in buy_conditions:
            all_indicators.add(cond['indicator1'])
            if not cond['use_value']: all_indicators.add(cond['indicator2'])
        for cond in sell_conditions:
            all_indicators.add(cond['indicator1'])
            if not cond['use_value']: all_indicators.add(cond['indicator2'])

        for indicator in all_indicators:
            if indicator and indicator not in data.columns:
                print(f"警告: 指标 '{indicator}' 不在数据中")
                print("可用列:", data.columns.tolist())
                return pd.DataFrame(), {}, pd.DataFrame()

        # --- 信号生成部分 (多条件逻辑) ---
        # 生成买入信号
        buy_signals_list = []
        try:
            for cond in buy_conditions:
                indicator1 = cond['indicator1']
                condition = cond['condition']
                use_value = cond['use_value']
                indicator2 = cond['indicator2']
                value = cond['value']
                condition_signal = pd.Series(False, index=data.index) # 使用布尔值
                if indicator1 in data.columns:
                    if use_value:
                        if condition == "大于": condition_signal = (data[indicator1] > value)
                        elif condition == "小于": condition_signal = (data[indicator1] < value)
                        elif condition == "等于": condition_signal = (data[indicator1] == value)
                        elif condition == "大于等于": condition_signal = (data[indicator1] >= value)
                        elif condition == "小于等于": condition_signal = (data[indicator1] <= value)
                    else:
                        if indicator2 in data.columns:
                            if condition == "大于": condition_signal = (data[indicator1] > data[indicator2])
                            elif condition == "小于": condition_signal = (data[indicator1] < data[indicator2])
                            elif condition == "等于": condition_signal = (data[indicator1] == data[indicator2])
                            elif condition == "大于等于": condition_signal = (data[indicator1] >= data[indicator2])
                            elif condition == "小于等于": condition_signal = (data[indicator1] <= data[indicator2])
                buy_signals_list.append(condition_signal)

            # 组合买入信号
            if not buy_signals_list:
                 buy_signals = pd.Series(0, index=data.index)
            else:
                combined_buy = buy_signals_list[0]
                # 根据 buy_combine_method 组合 (注意大小写和空格可能影响判断)
                if "AND" in buy_combine_method.upper():
                    for signal in buy_signals_list[1:]:
                        combined_buy &= signal
                elif "OR" in buy_combine_method.upper():
                    for signal in buy_signals_list[1:]:
                        combined_buy |= signal
                else: # 默认为 AND
                    for signal in buy_signals_list[1:]:
                        combined_buy &= signal
                buy_signals = combined_buy.astype(int) # 转回整数信号

        except Exception as e:
            print(f"生成买入信号时出错: {e}")
            return pd.DataFrame(), {}, pd.DataFrame()

        # 生成卖出信号
        sell_signals_list = []
        try:
            for cond in sell_conditions:
                indicator1 = cond['indicator1']
                condition = cond['condition']
                use_value = cond['use_value']
                indicator2 = cond['indicator2']
                value = cond['value']
                condition_signal = pd.Series(False, index=data.index) # 使用布尔值
                if indicator1 in data.columns:
                    if use_value:
                        if condition == "大于": condition_signal = (data[indicator1] > value)
                        elif condition == "小于": condition_signal = (data[indicator1] < value)
                        elif condition == "等于": condition_signal = (data[indicator1] == value)
                        elif condition == "大于等于": condition_signal = (data[indicator1] >= value)
                        elif condition == "小于等于": condition_signal = (data[indicator1] <= value)
                    else:
                        if indicator2 in data.columns:
                            if condition == "大于": condition_signal = (data[indicator1] > data[indicator2])
                            elif condition == "小于": condition_signal = (data[indicator1] < data[indicator2])
                            elif condition == "等于": condition_signal = (data[indicator1] == data[indicator2])
                            elif condition == "大于等于": condition_signal = (data[indicator1] >= data[indicator2])
                            elif condition == "小于等于": condition_signal = (data[indicator1] <= data[indicator2])
                sell_signals_list.append(condition_signal)

            # 组合卖出信号
            if not sell_signals_list:
                sell_signals = pd.Series(0, index=data.index)
            else:
                combined_sell = sell_signals_list[0]
                # 根据 sell_combine_method 组合
                if "AND" in sell_combine_method.upper():
                    for signal in sell_signals_list[1:]:
                        combined_sell &= signal
                elif "OR" in sell_combine_method.upper():
                    for signal in sell_signals_list[1:]:
                        combined_sell |= signal
                else: # 默认为 OR
                    for signal in sell_signals_list[1:]:
                        combined_sell |= signal
                sell_signals = combined_sell.astype(int) # 转回整数信号

        except Exception as e:
            print(f"生成卖出信号时出错: {e}")
            return pd.DataFrame(), {}, pd.DataFrame()
        # --- 信号生成结束 ---

        # 优化信号 - 只在交叉点产生信号 (同 run_backtest)
        try:
            if buy_signals.sum() > 0:
                buy_signals = ((buy_signals.shift(1) == 0) & (buy_signals == 1)).astype(int)
            # if sell_signals.sum() > 0: # 根据需要取消注释
            #     sell_signals = ((sell_signals.shift(1) == 0) & (sell_signals == 1)).astype(int)
        except Exception as e:
            print(f"转换信号时出错: {e}")
        # --- 信号生成结束 ---

        # 初始化回测结果 (同 run_backtest)
        positions = pd.Series(0, index=data.index)
        cash = pd.Series(initial_capital, index=data.index)
        holdings = pd.Series(0.0, index=data.index)
        portfolio_value = pd.Series(initial_capital, index=data.index)

        # 记录交易日志
        trades_log = []
        entry_price = 0
        entry_date = None
        # >> 新增：追踪交易内指标
        intra_trade_high_price = 0 # 记录买入后的最高价
        intra_trade_peak_value = 1.0 # 记录买入后基于买入价的价值峰值 (归一化)
        intra_trade_max_drawdown = 0.0 # 记录买入后的最大回撤 (负数或0)
        # << 新增结束

        # 记录实际执行的买入卖出信号
        executed_buy_signals = pd.Series(0, index=data.index)
        executed_sell_signals = pd.Series(0, index=data.index)

        # 回测逻辑 (同 run_backtest)
        try:
            current_position = 0
            for i, date in enumerate(data.index):
                if i == 0:
                    positions[date] = 0
                    cash[date] = initial_capital
                    holdings[date] = 0
                    portfolio_value[date] = initial_capital
                    continue

                prev_date = data.index[i-1]
                positions[date] = positions[prev_date]
                cash[date] = cash[prev_date]
                current_position = positions[prev_date]

                has_buy_signal = buy_signals[date] == 1
                has_sell_signal = sell_signals[date] == 1

                # 处理卖出信号 (同 run_backtest, 但包含交易日志记录)
                if current_position > 0 and has_sell_signal:
                    sell_price = data.loc[date, '收盘']
                    sell_price_with_slippage = sell_price * (1 - slippage)
                    sell_value_amount = current_position * sell_price_with_slippage
                    commission = sell_value_amount * commission_rate
                    stamp_duty = sell_value_amount * stamp_duty_rate
                    cash[date] = cash[prev_date] + sell_value_amount - commission - stamp_duty
                    current_position_before_sell = positions[prev_date]
                    current_position = 0
                    positions[date] = 0
                    executed_sell_signals[date] = 1
                    print(f"卖出信号执行: {date}, 价格: {sell_price}, 数量: {current_position_before_sell}, ...") # 简化打印

                    # --- 记录交易日志 ---
                    if entry_date is not None:
                        exit_price = sell_price
                        # 使用交易日计算持仓天数，而不是自然日
                        holding_period_trading_days = self._count_trading_days(entry_date, date, data.index)
                        trade_return = (exit_price / entry_price - 1) * 100 if entry_price != 0 else 0
                        # >> 新增：计算交易内指标
                        max_intra_trade_gain_pct = (intra_trade_high_price / entry_price - 1) * 100 if entry_price != 0 else 0
                        
                        # 修改回撤计算逻辑：确保亏损交易的回撤至少为亏损额
                        if trade_return < 0:
                            # 如果是亏损交易，回撤至少应等于亏损幅度
                            final_drawdown = (exit_price / entry_price - 1) if entry_price != 0 else 0
                            if intra_trade_max_drawdown == 0 or final_drawdown < intra_trade_max_drawdown:
                                # 如果没有记录回撤或最终亏损更严重，使用最终亏损作为回撤
                                intra_trade_max_drawdown = final_drawdown
                        
                        intra_trade_max_drawdown_pct = abs(intra_trade_max_drawdown) * 100 # 回撤是负数，取绝对值
                        # << 新增结束

                        trades_log.append({
                            '股票代码': stock_code,
                            '买入日期': entry_date,
                            '卖出日期': date,
                            '持仓天数': holding_period_trading_days,  # 使用交易日数量
                            '买入价格': entry_price,
                            '卖出价格': exit_price,
                            '交易收益率(%)': trade_return,
                            # >> 新增：添加交易内指标到日志
                            '最大浮盈(%)': max_intra_trade_gain_pct,
                            '交易回撤(%)': intra_trade_max_drawdown_pct
                            # << 新增结束
                        })
                        entry_date = None
                        # >> 新增：重置交易内追踪变量
                        intra_trade_high_price = 0
                        intra_trade_peak_value = 1.0
                        intra_trade_max_drawdown = 0.0
                        # << 新增结束
                    # --- 交易日志结束 ---

                # 处理买入信号 (同 run_backtest)
                elif current_position == 0 and has_buy_signal:
                    buy_price = data.loc[date, '收盘']
                    buy_price_with_slippage = buy_price * (1 + slippage)
                    max_shares = int(cash[prev_date] / (buy_price_with_slippage * (1 + commission_rate)))

                    if max_shares > 0:
                        buy_value_amount = max_shares * buy_price_with_slippage
                        commission = buy_value_amount * commission_rate
                        total_cost = buy_value_amount + commission

                        if total_cost <= cash[prev_date]:
                            cash[date] = cash[prev_date] - total_cost
                            positions[date] = max_shares
                            current_position = max_shares
                            executed_buy_signals[date] = 1
                            print(f"买入信号执行: {date}, 价格: {buy_price}, 数量: {max_shares}")
                            entry_price = buy_price
                            entry_date = date
                            # >> 新增：初始化交易内追踪变量
                            intra_trade_high_price = buy_price # 初始最高价为买入价
                            intra_trade_peak_value = 1.0 # 初始峰值为1
                            intra_trade_max_drawdown = 0.0 # 初始无回撤
                            # << 新增结束
                        # else: 资金不足
                    # else: 无法买入

                # >> 新增：如果持仓，更新交易内指标
                if current_position > 0 and entry_date is not None:
                    # 尝试获取最高价，如果不存在则用收盘价
                    current_high = data.loc[date, '最高'] if '最高' in data.columns else data.loc[date, '收盘']
                    current_close = data.loc[date, '收盘']

                    # 更新期间最高价
                    intra_trade_high_price = max(intra_trade_high_price, current_high)

                    # 更新期间价值峰值和最大回撤
                    if entry_price != 0:
                         current_value_normalized = current_close / entry_price
                         intra_trade_peak_value = max(intra_trade_peak_value, current_value_normalized)
                         current_intra_trade_drawdown = (current_value_normalized - intra_trade_peak_value) / intra_trade_peak_value if intra_trade_peak_value != 0 else 0
                         intra_trade_max_drawdown = min(intra_trade_max_drawdown, current_intra_trade_drawdown)
                # << 新增结束

                # 更新持仓市值和组合价值 (同 run_backtest)
                holdings[date] = positions[date] * data.loc[date, '收盘']
                portfolio_value[date] = cash[date] + holdings[date]

        except Exception as e:
            print(f"回测过程中出错: {e}")
            traceback.print_exc()
            return pd.DataFrame(), {}, pd.DataFrame()

        print(f"实际执行买入信号总数: {executed_buy_signals.sum()}")
        print(f"实际执行卖出信号总数: {executed_sell_signals.sum()}")

        if executed_buy_signals.sum() == 0:
            print("警告: 没有执行任何买入信号")
            return pd.DataFrame(index=data.index), {}, pd.DataFrame()

        # 计算回测指标 (同 run_backtest, 使用 trades_log 计算胜率等)
        try:
            total_days = (data.index[-1] - data.index[0]).days
            total_years = total_days / 365.0 if total_days > 0 else 0

            total_return = (portfolio_value.iloc[-1] / initial_capital) - 1
            annual_return = (1 + total_return) ** (1 / total_years) - 1 if total_years > 0 and total_return > -1 else 0

            # ... (省略最大回撤、夏普、索提诺计算) ...
            cumulative_max = portfolio_value.cummax()
            drawdown = (portfolio_value - cumulative_max) / cumulative_max
            drawdown.replace([np.inf, -np.inf], 0, inplace=True); drawdown.fillna(0, inplace=True)
            max_drawdown = drawdown.min()
            daily_returns = portfolio_value.pct_change().fillna(0)
            sharpe_ratio = daily_returns.mean()/daily_returns.std()*np.sqrt(252) if daily_returns.std()!=0 else 0
            downside_returns = daily_returns[daily_returns<0]
            downside_deviation = downside_returns.std() if not downside_returns.empty and downside_returns.std()!=0 else 0
            sortino_ratio = daily_returns.mean()/downside_deviation*np.sqrt(252) if downside_deviation!=0 else 0

            num_trades = executed_buy_signals.sum()

            # 使用交易日志计算胜率和盈亏比
            trade_log_df_temp = pd.DataFrame(trades_log)
            if not trade_log_df_temp.empty:
                 # ... (省略胜率、盈亏比计算逻辑，同 run_backtest) ...
                 win_count = (trade_log_df_temp['交易收益率(%)'] > 0).sum()
                 loss_count = (trade_log_df_temp['交易收益率(%)'] <= 0).sum()
                 if win_count+loss_count>0: win_rate = f"{win_count / (win_count+loss_count):.2%}"
                 else: win_rate = "N/A"
                 avg_profit_series = trade_log_df_temp[trade_log_df_temp['交易收益率(%)'] > 0]['交易收益率(%)']
                 avg_loss_series = trade_log_df_temp[trade_log_df_temp['交易收益率(%)'] <= 0]['交易收益率(%)']
                 avg_profit = avg_profit_series.mean() if not avg_profit_series.empty else 0
                 avg_loss = abs(avg_loss_series.mean()) if not avg_loss_series.empty else 0
                 if avg_loss!=0 and win_count>0 and loss_count>0: profit_loss_ratio = f"{(avg_profit / avg_loss):.2f}"
                 else: profit_loss_ratio = "N/A"
            else:
                win_rate = "N/A"; profit_loss_ratio = "N/A"; avg_profit = 0; avg_loss = 0; win_count = 0

        except Exception as e:
            print(f"计算回测指标时出错: {e}")
            traceback.print_exc()
            return pd.DataFrame(), {}, pd.DataFrame()

        # 创建回测结果DataFrame (同 run_backtest)
        try:
            results = pd.DataFrame({
                '日期': data.index, # 保留日期列
                '收盘价': data['收盘'],
                '买入信号': executed_buy_signals,
                '卖出信号': executed_sell_signals,
                '持仓量': positions,
                '现金': cash,
                '组合价值': portfolio_value
            })
            results.set_index('日期', inplace=True) # 设置日期为索引

            stats = {
                 # ... (同 run_backtest 的 stats 字典构建) ...
                '总收益率': f"{total_return:.2%}", '年化收益率': f"{annual_return:.2%}",
                '最大回撤': f"{abs(max_drawdown):.2%}",
                '夏普比率': f"{sharpe_ratio:.2f}" if np.isfinite(sharpe_ratio) else "N/A",
                '索提诺比率': f"{sortino_ratio:.2f}" if np.isfinite(sortino_ratio) else "N/A",
                '交易次数': int(num_trades), '胜率': win_rate, '平均盈亏比': profit_loss_ratio,
                '平均盈利(%)': f"{avg_profit:.2f}" if avg_profit!=0 else "0.00",
                '平均亏损(%)': f"{avg_loss:.2f}" if avg_loss!=0 else "0.00",
                '盈利次数': int(win_count) if 'win_count' in locals() else 0,
                '最大单笔收益(%)': f"{trade_log_df_temp['交易收益率(%)'].max():.2f}" if not trade_log_df_temp.empty else "0.00"
            }

            print("多条件回测完成，统计指标:")
            for key, value in stats.items():
                print(f"{key}: {value}")

            # 返回结果, 统计数据, 和交易日志
            trade_log_df = pd.DataFrame(trades_log) # 创建最终的交易日志DataFrame
            return results, stats, trade_log_df
        except Exception as e:
            print(f"创建结果时出错: {e}")
            traceback.print_exc()
            return pd.DataFrame(), {}, pd.DataFrame() # 返回空结果

# 回测UI类
class BacktestUI(QMainWindow):
    def __init__(self):
        # 设置异常钩子
        sys.excepthook = self._handle_exception
        
        super().__init__()
        
        self.backtest_system = BacktestSystem()
        self.results = None
        self.stats = None
        
        # 初始化UI
        self.init_ui()
        apply_screen_scaling(self, width_ratio=0.9, height_ratio=0.9, min_width=1360, min_height=860)
        logger.info("单股回测界面初始化完成")
    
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
    
    def init_ui(self):
        """初始化UI"""
        # 设置窗口标题和大小
        self.setWindowTitle("个股回测系统")
        
        # 创建主布局
        main_layout = QHBoxLayout()
        
        # 创建左侧面板（设置和控制）
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_panel.setLayout(left_layout)
        
        # 股票选择区域
        stock_selection_group = QGroupBox("股票选择")
        stock_selection_layout = QVBoxLayout()
        
        # 添加搜索框
        search_layout = QHBoxLayout()
        search_label = QLabel("输入股票代码:")
        self.stock_input = QLineEdit()
        self.stock_input.setPlaceholderText("输入股票代码，如：000001")
        
        search_layout.addWidget(search_label)
        search_layout.addWidget(self.stock_input)
        stock_selection_layout.addLayout(search_layout)
        
        # 添加股票列表按钮
        stock_list_button = QPushButton("查看可用股票")
        stock_list_button.clicked.connect(self.show_stock_list)
        stock_selection_layout.addWidget(stock_list_button)
        
        # 添加排除北交所股票的选项
        self.exclude_bse_checkbox = QCheckBox("排除北交所股票 (以8或9开头)")
        self.exclude_bse_checkbox.stateChanged.connect(self._on_exclude_bse_changed)
        stock_selection_layout.addWidget(self.exclude_bse_checkbox)
        
        # 日期范围
        date_range_layout = QGridLayout()
        
        date_range_layout.addWidget(QLabel("开始日期:"), 0, 0)
        self.start_date = QDateEdit()
        self.start_date.setCalendarPopup(True)
        self.start_date.setDate(QDate(2019, 1, 1))
        date_range_layout.addWidget(self.start_date, 0, 1)
        
        date_range_layout.addWidget(QLabel("结束日期:"), 1, 0)
        self.end_date = QDateEdit()
        self.end_date.setCalendarPopup(True)
        self.end_date.setDate(QDate.currentDate())
        date_range_layout.addWidget(self.end_date, 1, 1)
        
        stock_selection_layout.addLayout(date_range_layout)
        stock_selection_group.setLayout(stock_selection_layout)
        left_layout.addWidget(stock_selection_group)
        
        # 交易条件区域
        trading_cond_group = QGroupBox("交易条件")
        trading_cond_layout = QVBoxLayout()

        # 买入条件 - 使用 QListWidget
        trading_cond_layout.addWidget(QLabel("买入条件 (可多选删除):"))
        self.buy_conditions_list = QListWidget()
        self.buy_conditions_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection) # 允许多选
        # 更新默认买入条件
        self.buy_conditions_list.addItem("BREAKTHROUGH_SIGNAL 等于 1") 
        self.buy_conditions_list.addItem("收盘 大于 MA30")
        trading_cond_layout.addWidget(self.buy_conditions_list)

        # 条件添加/删除按钮 - 买入 (保持不变)
        buy_cond_buttons_layout = QHBoxLayout()
        add_buy_cond_btn = QPushButton("添加买入条件")
        add_buy_cond_btn.clicked.connect(lambda: self._add_condition_dialog("buy"))
        remove_buy_cond_btn = QPushButton("删除选中买入条件") 
        remove_buy_cond_btn.clicked.connect(self._remove_selected_buy_condition) 
        clear_buy_cond_btn = QPushButton("清空买入条件")
        clear_buy_cond_btn.clicked.connect(self.buy_conditions_list.clear) 

        buy_cond_buttons_layout.addWidget(add_buy_cond_btn)
        buy_cond_buttons_layout.addWidget(remove_buy_cond_btn) 
        buy_cond_buttons_layout.addWidget(clear_buy_cond_btn)
        trading_cond_layout.addLayout(buy_cond_buttons_layout)

        # 卖出条件 - 使用 QListWidget
        trading_cond_layout.addWidget(QLabel("卖出条件 (可多选删除，当前仅用第一个):"))
        self.sell_conditions_list = QListWidget()
        self.sell_conditions_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        # 添加默认卖出条件
        self.sell_conditions_list.addItem("收盘 小于 MA30")
        trading_cond_layout.addWidget(self.sell_conditions_list)

        # 条件添加/删除按钮 - 卖出
        sell_cond_buttons_layout = QHBoxLayout()
        add_sell_cond_btn = QPushButton("添加卖出条件") # 按钮文字改回添加
        add_sell_cond_btn.clicked.connect(lambda: self._add_condition_dialog("sell"))
        remove_sell_cond_btn = QPushButton("删除选中卖出条件") # 新增删除按钮
        remove_sell_cond_btn.clicked.connect(self._remove_selected_sell_condition) # 连接新方法
        clear_sell_cond_btn = QPushButton("清空卖出条件")
        clear_sell_cond_btn.clicked.connect(self.sell_conditions_list.clear) # 连接 clear 方法

        sell_cond_buttons_layout.addWidget(add_sell_cond_btn)
        sell_cond_buttons_layout.addWidget(remove_sell_cond_btn) # 添加删除按钮
        sell_cond_buttons_layout.addWidget(clear_sell_cond_btn)
        trading_cond_layout.addLayout(sell_cond_buttons_layout)

        trading_cond_group.setLayout(trading_cond_layout)
        left_layout.addWidget(trading_cond_group)
        
        # 其他参数
        params_group = QGroupBox("回测参数")
        params_layout = QGridLayout()
        
        # 初始资金
        params_layout.addWidget(QLabel("初始资金:"), 0, 0)
        self.initial_capital = QSpinBox()
        self.initial_capital.setRange(10000, 10000000)
        self.initial_capital.setSingleStep(10000)
        self.initial_capital.setValue(100000)
        params_layout.addWidget(self.initial_capital, 0, 1)
        
        # 手续费率
        params_layout.addWidget(QLabel("手续费率(%):"), 1, 0)
        self.commission_rate = QDoubleSpinBox()
        self.commission_rate.setRange(0, 0.5)
        self.commission_rate.setSingleStep(0.01)
        self.commission_rate.setDecimals(4)
        self.commission_rate.setValue(0.03)
        params_layout.addWidget(self.commission_rate, 1, 1)
        
        # 滑点
        params_layout.addWidget(QLabel("滑点(%):"), 2, 0)
        self.slippage = QDoubleSpinBox()
        self.slippage.setRange(0, 0.5)
        self.slippage.setSingleStep(0.01)
        self.slippage.setDecimals(4)
        self.slippage.setValue(0.2)
        params_layout.addWidget(self.slippage, 2, 1)
        
        # 印花税率
        params_layout.addWidget(QLabel("印花税率(%):"), 3, 0)
        self.stamp_duty_rate = QDoubleSpinBox()
        self.stamp_duty_rate.setRange(0, 0.5)
        self.stamp_duty_rate.setSingleStep(0.01)
        self.stamp_duty_rate.setDecimals(4)
        self.stamp_duty_rate.setValue(0.1)  # 默认0.1%
        params_layout.addWidget(self.stamp_duty_rate, 3, 1)
        
        params_group.setLayout(params_layout)
        left_layout.addWidget(params_group)
        
        # 按钮区域
        buttons_layout = QHBoxLayout()
        
        self.run_button = QPushButton("运行回测")
        self.run_button.clicked.connect(self.run_backtest)
        buttons_layout.addWidget(self.run_button)
        
        self.export_button = QPushButton("导出结果")
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        buttons_layout.addWidget(self.export_button)
        
        left_layout.addLayout(buttons_layout)
        
        # 设置左侧面板的最大宽度
        left_panel.setMaximumWidth(350)
        
        # ------ 创建中间面板（图表显示）------
        middle_panel = QWidget()
        middle_layout = QVBoxLayout()
        middle_panel.setLayout(middle_layout)
        
        # 回测结果统计指标
        stats_group = QGroupBox("统计指标")
        stats_grid = QGridLayout()
        
        # 使用两列显示统计指标，使布局更紧凑
        # 第一列
        stats_grid.addWidget(QLabel("总收益率:"), 0, 0)
        self.total_return_label = QLabel("--")
        stats_grid.addWidget(self.total_return_label, 0, 1)
        
        stats_grid.addWidget(QLabel("年化收益率:"), 1, 0)
        self.annual_return_label = QLabel("--")
        stats_grid.addWidget(self.annual_return_label, 1, 1)
        
        stats_grid.addWidget(QLabel("最大回撤:"), 2, 0)
        self.max_drawdown_label = QLabel("--")
        stats_grid.addWidget(self.max_drawdown_label, 2, 1)
        
        stats_grid.addWidget(QLabel("夏普比率:"), 3, 0)
        self.sharpe_ratio_label = QLabel("--")
        stats_grid.addWidget(self.sharpe_ratio_label, 3, 1)
        
        # 第二列
        stats_grid.addWidget(QLabel("索提诺比率:"), 0, 2)
        self.sortino_ratio_label = QLabel("--")
        stats_grid.addWidget(self.sortino_ratio_label, 0, 3)
        
        stats_grid.addWidget(QLabel("交易次数:"), 1, 2)
        self.num_trades_label = QLabel("--")
        stats_grid.addWidget(self.num_trades_label, 1, 3)
        
        stats_grid.addWidget(QLabel("胜率:"), 2, 2)
        self.win_rate_label = QLabel("--")
        stats_grid.addWidget(self.win_rate_label, 2, 3)
        
        stats_grid.addWidget(QLabel("平均盈亏比:"), 3, 2)
        self.profit_loss_ratio_label = QLabel("--")
        stats_grid.addWidget(self.profit_loss_ratio_label, 3, 3)
        
        # 添加平均盈利和平均亏损
        stats_grid.addWidget(QLabel("平均盈利(%):"), 4, 0)
        self.avg_profit_label = QLabel("--")
        stats_grid.addWidget(self.avg_profit_label, 4, 1)

        stats_grid.addWidget(QLabel("平均亏损(%):"), 4, 2)
        self.avg_loss_label = QLabel("--")
        stats_grid.addWidget(self.avg_loss_label, 4, 3)

        stats_group.setLayout(stats_grid)
        middle_layout.addWidget(stats_group)
        
        # 创建统一的图表面板
        chart_group = QGroupBox("回测图表")
        chart_layout = QVBoxLayout()

        # 创建一个包含两个子图的Figure
        # 使用 Figure 而不是 MatplotlibCanvas 初始化
        self.main_figure = Figure(figsize=(10, 7), dpi=100)
        # 创建第一个子图 (价格和信号)，留出空间给第二个子图
        self.ax_price = self.main_figure.add_subplot(2, 1, 1)
        # 创建第二个子图 (组合价值)，并共享第一个子图的x轴
        self.ax_portfolio = self.main_figure.add_subplot(2, 1, 2, sharex=self.ax_price)

        # 创建一个画布实例承载Figure
        self.main_canvas = FigureCanvas(self.main_figure)

        # 创建一个导航工具栏
        self.main_toolbar = NavigationToolbar(self.main_canvas, self)

        # 添加工具栏和画布到布局
        chart_layout.addWidget(self.main_toolbar)
        chart_layout.addWidget(self.main_canvas)

        chart_group.setLayout(chart_layout)
        middle_layout.addWidget(chart_group, 1)  # 图表占更多空间
        
        # ------ 创建右侧面板（交易明细）------
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        right_panel.setLayout(right_layout)
        
        # 交易明细表格
        trades_group = QGroupBox("交易明细")
        trades_layout = QVBoxLayout()
        
        self.trades_table = QTableWidget()
        self.trades_table.setColumnCount(7)  # 设置列数
        self.trades_table.setHorizontalHeaderLabels(["日期", "操作", "收益率(%)", "价格", "持仓量", "现金", "组合价值"])
        
        # 设置表格属性
        self.trades_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # 禁止编辑
        self.trades_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)  # 选择整行
        self.trades_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)  # 单选
        self.trades_table.setSortingEnabled(True)  # 启用排序
        
        # 设置表格列宽
        header = self.trades_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)  # 日期列
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)  # 操作列
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)  # 收益率列
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)  # 价格列
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)  # 持仓量列
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)  # 现金列
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)  # 组合价值列
        
        trades_layout.addWidget(self.trades_table)
        trades_group.setLayout(trades_layout)
        right_layout.addWidget(trades_group)
        
        # 设置右侧面板的宽度比例
        right_panel.setMinimumWidth(400)
        
        # 创建主布局，将三个面板添加到主窗口
        central_widget = QWidget()
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_splitter.addWidget(left_panel)
        main_splitter.addWidget(middle_panel)
        main_splitter.addWidget(right_panel)
        
        # 设置三个面板的宽度比例
        main_splitter.setSizes([350, 650, 400])
        
        main_layout.addWidget(main_splitter)
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)
        
        # 创建状态栏
        self.statusBar().showMessage("就绪")
    
    def stock_changed(self):
        """股票变更时更新日期范围"""
        stock_code = self.stock_input.text()
        stock_data = self.backtest_system.load_stock_data(stock_code)
        
        if stock_data is not None:
            min_date = stock_data.index.min().date()
            max_date = stock_data.index.max().date()
            
            self.start_date.setDate(QDate(min_date.year, min_date.month, min_date.day))
            self.end_date.setDate(QDate(max_date.year, max_date.month, max_date.day))
    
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
        indicator1_combo.addItems(self.backtest_system.available_indicators)
        form_layout.addWidget(indicator1_combo, 0, 1)
        
        # 条件类型
        form_layout.addWidget(QLabel("条件:"), 1, 0)
        condition_combo = QComboBox()
        condition_combo.addItems(["大于", "小于", "等于", "大于等于", "小于等于"])
        form_layout.addWidget(condition_combo, 1, 1)
        
        # 第二个指标或自定义值容器
        indicator2_container = QWidget()
        indicator2_container_layout = QVBoxLayout(indicator2_container)
        
        # 第二个指标或自定义值
        indicator2_layout = QHBoxLayout()
        indicator2_layout.addWidget(QLabel("指标2或数值:"))
        indicator2_combo = QComboBox()
        indicator2_combo.addItems(["[自定义数值]"] + self.backtest_system.available_indicators)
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
            # 对于特殊条件如"增加"和"减少"，可以隐藏第二个指标选择区域
            indicator2_container.setVisible(condition_text not in ["增加", "减少"])
        
        condition_combo.currentTextChanged.connect(update_indicator2_visibility)
        
        layout.addLayout(form_layout)
        layout.addWidget(indicator2_container)
        
        # 提示文本
        tips_label = QLabel("提示: 示例条件如 'MA5 大于 MA10' 或 'RSI14 小于 30'")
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
            condition_type,
            indicator1_combo.currentText(),
            condition_combo.currentText(),
            indicator2_combo.currentText(),
            custom_value_edit.text()
        ))
        
        dialog.exec()
    
    def _add_condition_confirmed(self, dialog, condition_type, indicator1, condition_type_text, indicator2_or_custom, custom_value):
        """确认添加条件"""
        # 对于"增加"和"减少"条件，不需要第二个指标
        if condition_type_text in ["增加", "减少"]:
            condition_str = f"{indicator1} {condition_type_text}"
        else:
            # 如果选择了自定义数值但没有输入，则提示错误
            if indicator2_or_custom == "[自定义数值]" and not custom_value:
                QMessageBox.warning(dialog, "添加条件", "请输入自定义数值")
                return
            
            # 构建条件字符串
            if indicator2_or_custom == "[自定义数值]":
                condition_str = f"{indicator1} {condition_type_text} {custom_value}"
            else:
                condition_str = f"{indicator1} {condition_type_text} {indicator2_or_custom}"
        
        # 添加到相应的条件列表
        if condition_type == "buy":
            self.buy_conditions_list.addItem(condition_str)
            condition_name = "买入"
        else: # sell
            self.sell_conditions_list.addItem(condition_str)
            condition_name = "卖出"
            
        dialog.accept()
        
        # 更新状态栏
        self.statusBar().showMessage(f"已添加{condition_name}条件: {condition_str}", 3000)

    def _remove_selected_buy_condition(self):
        """删除选中的买入条件"""
        selected_items = self.buy_conditions_list.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "提示", "请先在列表中选择要删除的买入条件。")
            return
        
        for item in selected_items:
            row = self.buy_conditions_list.row(item)
            self.buy_conditions_list.takeItem(row)
            
        self.statusBar().showMessage(f"已删除 {len(selected_items)} 个买入条件", 3000)

    def _remove_selected_sell_condition(self):
        """删除选中的卖出条件"""
        selected_items = self.sell_conditions_list.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "提示", "请先在列表中选择要删除的卖出条件。")
            return
        
        for item in selected_items:
            row = self.sell_conditions_list.row(item)
            self.sell_conditions_list.takeItem(row)
            
        self.statusBar().showMessage(f"已删除 {len(selected_items)} 个卖出条件", 3000)

    def run_backtest(self):
        """执行回测"""
        try:
            # 获取回测参数
            stock_code = self.stock_input.text().strip()
            if not stock_code:
                QMessageBox.warning(self, "错误", "请输入股票代码")
                return
            
            # 检查股票代码是否存在
            if stock_code not in self.backtest_system.stock_list:
                reply = QMessageBox.question(
                    self, 
                    "股票代码验证", 
                    f"股票代码 '{stock_code}' 不在可用列表中，是否继续？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, 
                    QMessageBox.StandardButton.No
                )
                if reply == QMessageBox.StandardButton.No:
                    return
            
            start_date = self.start_date.date().toString("yyyy-MM-dd")
            end_date = self.end_date.date().toString("yyyy-MM-dd")
            
            # 获取买入条件 (从 QListWidget)
            buy_condition_lines = []
            for i in range(self.buy_conditions_list.count()):
                item = self.buy_conditions_list.item(i)
                if item:
                    buy_condition_lines.append(item.text())
            
            # 获取卖出条件 (从 QListWidget)
            sell_condition_lines = []
            for i in range(self.sell_conditions_list.count()):
                item = self.sell_conditions_list.item(i)
                if item:
                    sell_condition_lines.append(item.text())
            
            # 检查条件是否为空
            if not buy_condition_lines:
                QMessageBox.warning(self, "错误", "请添加至少一个买入条件")
                return
            
            if not sell_condition_lines:
                QMessageBox.warning(self, "错误", "请添加至少一个卖出条件")
                return
            
            # 解析买入条件为多条件格式
            buy_conditions = []
            buy_combine_method = "AND (所有条件都满足)"  # 保持 AND 逻辑
            
            for line in buy_condition_lines:
                line = line.strip()
                if not line:
                    continue
                
                # 解析每行条件
                parts = line.split()
                if len(parts) < 3:
                    QMessageBox.warning(self, "错误", f"无效的买入条件: {line}\n格式应为: 指标1 条件 指标2/数值")
                    return
                
                indicator1 = parts[0]
                condition = parts[1]
                
                # 检查指标和条件是否有效
                if indicator1 not in self.backtest_system.available_indicators:
                    QMessageBox.warning(self, "错误", f"无效的指标1: {indicator1}")
                    return
                
                if condition not in ["大于", "小于", "等于", "大于等于", "小于等于"]:
                    QMessageBox.warning(self, "错误", f"无效的条件: {condition}")
                    return
                
                # 获取指标2或值
                remaining = ' '.join(parts[2:])
                
                # 判断是指标还是数值
                try:
                    value = float(remaining)
                    use_value = True
                    indicator2 = None
                except ValueError:
                    # 不是数值，视为指标2
                    if remaining in self.backtest_system.available_indicators:
                        use_value = False
                        indicator2 = remaining
                        value = None
                    else:
                        QMessageBox.warning(self, "错误", f"无效的指标2或数值: {remaining}")
                        return
                
                # 添加到买入条件列表
                buy_conditions.append({
                    'indicator1': indicator1,
                    'condition': condition,
                    'use_value': use_value,
                    'indicator2': indicator2,
                    'value': value
                })
            
            # 解析卖出条件为多条件格式
            sell_conditions = []
            sell_combine_method = "OR (任一条件满足)" # 固定为 OR 逻辑
            
            for line in sell_condition_lines:
                line = line.strip()
                if not line:
                    continue
                
                # 解析每行条件
                sell_parts = line.split()
                if len(sell_parts) < 3:
                    QMessageBox.warning(self, "错误", f"无效的卖出条件: {line}\n格式应为: 指标1 条件 指标2/数值")
                    return
                
                sell_indicator1 = sell_parts[0]
                sell_condition = sell_parts[1]
                
                # 检查指标和条件是否有效
                if sell_indicator1 not in self.backtest_system.available_indicators:
                    QMessageBox.warning(self, "错误", f"无效的卖出指标1: {sell_indicator1}")
                    return
                if sell_condition not in ["大于", "小于", "等于", "大于等于", "小于等于"]:
                    QMessageBox.warning(self, "错误", f"无效的卖出条件: {sell_condition}")
                    return
                
                # 获取卖出指标2或值
                sell_remaining = ' '.join(sell_parts[2:])
                try:
                    sell_value = float(sell_remaining)
                    sell_use_value = True
                    sell_indicator2 = None
                except ValueError:
                    if sell_remaining in self.backtest_system.available_indicators:
                        sell_use_value = False
                        sell_indicator2 = sell_remaining
                        sell_value = None
                    else:
                        QMessageBox.warning(self, "错误", f"无效的卖出指标2或数值: {sell_remaining}")
                        return
                        
                # 添加到卖出条件列表
                sell_conditions.append({
                    'indicator1': sell_indicator1,
                    'condition': sell_condition,
                    'use_value': sell_use_value,
                    'indicator2': sell_indicator2,
                    'value': sell_value
                })
            
            # 其他参数
            initial_capital = self.initial_capital.value()
            commission_rate = self.commission_rate.value() / 100  # 百分比转小数
            slippage = self.slippage.value() / 100  # 百分比转小数
            stamp_duty_rate = self.stamp_duty_rate.value() / 100  # 百分比转小数
            
            # 清除旧的结果数据
            self.results = None
            self.stats = None
            
            # 清除图表
            # self.main_canvas.axes.clear() # 这个会报错，因为axes是列表
            # self.main_canvas.draw()
            if hasattr(self, 'ax_price') and self.ax_price:
                self.ax_price.clear()
            if hasattr(self, 'ax_portfolio') and self.ax_portfolio:
                self.ax_portfolio.clear()
            self.main_canvas.draw() # 清除后重绘画布
            
            # 清除交易明细表格
            self.trades_table.setRowCount(0)
            
            # 重置统计指标
            self.total_return_label.setText("--")
            self.annual_return_label.setText("--")
            self.max_drawdown_label.setText("--")
            self.sharpe_ratio_label.setText("--")
            self.sortino_ratio_label.setText("--")
            self.num_trades_label.setText("--")
            self.win_rate_label.setText("--")
            self.profit_loss_ratio_label.setText("--")
            self.avg_profit_label.setText("--") # 重置平均盈利
            self.avg_loss_label.setText("--")   # 重置平均亏损

            # 禁用导出按钮
            self.export_button.setEnabled(False)
            
            # 显示进度对话框
            progress = QProgressDialog("正在执行回测...", "取消", 0, 100, self)
            progress.setWindowTitle("回测进度")
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setValue(0)
            progress.show()
            QApplication.processEvents()
            
            # 更新状态栏
            self.statusBar().showMessage(f"开始回测 {stock_code}...")
            
            # 执行回测 (传递解析后的多买入和多卖出条件)
            # 注意：run_backtest_multi_condition 现在可以处理单买入条件和多卖出条件
            self.results, self.stats = self.backtest_system.run_backtest_multi_condition(
                stock_code, start_date, end_date,
                buy_conditions, buy_combine_method,
                sell_conditions, sell_combine_method, # 传递卖出条件列表和组合方式
                initial_capital, commission_rate, slippage, stamp_duty_rate
            )
            
            # 关闭进度对话框
            progress.setValue(100)
            progress.close()
            
            if self.results is not None:
                # 更新统计指标
                self.update_stats()
                
                # 绘制图表
                self.plot_results(stock_code)
                
                # 更新交易明细
                self.update_trades_table()
                
                # 启用导出按钮
                self.export_button.setEnabled(True)
                
                # 更新状态栏
                self.statusBar().showMessage(f"回测完成: {stock_code}", 5000)
            else:
                QMessageBox.warning(self, "错误", f"无法加载股票 {stock_code} 的数据或回测失败")
                self.statusBar().showMessage("回测失败", 5000)
        except Exception as e:
            logger.error(f"回测过程中出错: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "错误", f"回测过程中出错: {str(e)}")
            self.statusBar().showMessage("回测出错", 5000)
    
    def plot_results(self, stock_code):
        """绘制回测结果图表"""
        if self.results is None:
            return
        
        # 清除旧图表
        # self.main_canvas.axes.clear() # 已移到 run_backtest
        if hasattr(self, 'ax_price') and self.ax_price:
            self.ax_price.clear()
        if hasattr(self, 'ax_portfolio') and self.ax_portfolio:
            self.ax_portfolio.clear()

        # 为结果添加索引列用于绘图
        self.results['交易日索引'] = range(len(self.results))
        
        # 设置更美观的风格
        plt.style.use('ggplot')
        
        # 获取两个图表的axes (从self获取)
        ax_price = self.ax_price
        ax_portfolio = self.ax_portfolio
        
        # ---- 绘制价格和信号图 (ax_price) ----
        # 绘制价格曲线 - 使用蓝色
        ax_price.plot(self.results['交易日索引'], self.results['收盘价'], 
                      label='收盘价', color='blue', linewidth=1.5)
        
        # 添加买入点 - 使用红色
        buy_points = self.results[self.results['买入信号'] == 1]
        if not buy_points.empty:
            ax_price.scatter(buy_points['交易日索引'], buy_points['收盘价'], 
                             color='red', marker='^', s=100, label='买入信号', zorder=5)
            
            # 在买入点添加持仓量标注
            for _, row in buy_points.iterrows():
                ax_price.annotate(
                    f"{int(row['持仓量'])}股", 
                    (row['交易日索引'], row['收盘价']),
                    xytext=(0, 15),
                    textcoords='offset points',
                    ha='center',
                    fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.3', fc='yellow', alpha=0.7, ec='orange'),
                    zorder=6
                )
        
        # 添加卖出点 - 使用绿色
        sell_points = self.results[self.results['卖出信号'] == 1]
        if not sell_points.empty:
            ax_price.scatter(sell_points['交易日索引'], sell_points['收盘价'], 
                             color='green', marker='v', s=100, label='卖出信号', zorder=5)
        
        # 设置价格图表属性
        ax_price.set_title(f'{stock_code} 价格与交易信号 / 组合价值 (双击图表可放大查看)') # 合并标题
        ax_price.set_ylabel('价格', color='blue')
        ax_price.tick_params(axis='y', labelcolor='blue')
        ax_price.grid(True, alpha=0.3)
        ax_price.legend(loc='upper left')
        # 隐藏价格图的X轴标签
        plt.setp(ax_price.get_xticklabels(), visible=False)
        
        # ---- 绘制组合价值图 (ax_portfolio) ----
        # 绘制投资组合价值曲线 - 使用红色
        ax_portfolio.plot(self.results['交易日索引'], self.results['组合价值'], 
                          label='组合价值', color='red', linewidth=1.5, linestyle='--')
        
        # 设置组合价值图表属性
        # ax_portfolio.set_title(f'{stock_code} 组合价值') # 标题合并到上方
        ax_portfolio.set_xlabel('交易日') # X轴标签放在这个图上
        ax_portfolio.set_ylabel('组合价值', color='red')
        ax_portfolio.tick_params(axis='y', labelcolor='red')
        ax_portfolio.grid(True, alpha=0.3)
        ax_portfolio.legend(loc='upper left')
        
        # ---- 设置共享的X轴刻度 ----
        trade_dates = self.results['日期'].tolist()
        n_dates = len(trade_dates)
        
        # 确定刻度间隔
        if n_dates <= 20:
            tick_interval = 1
        elif n_dates <= 60:
            tick_interval = 2
        elif n_dates <= 120:
            tick_interval = 4
        elif n_dates <= 250:
            tick_interval = 10
        else:
            tick_interval = 20
        
        tick_positions = list(range(0, n_dates, tick_interval))
        tick_labels = [trade_dates[i].strftime('%Y-%m-%d') for i in tick_positions]
        
        if n_dates-1 not in tick_positions:
            tick_positions.append(n_dates-1)
            tick_labels.append(trade_dates[-1].strftime('%Y-%m-%d'))
        
        # 应用刻度到底部图表 (ax_portfolio)
        # 应用刻度到两个图表
        ax_price.set_xticks(tick_positions)
        ax_price.set_xticklabels([]) # 不显示价格图的X轴标签
        ax_portfolio.set_xticks(tick_positions)
        ax_portfolio.set_xticklabels(tick_labels, rotation=45, ha='right')
        
        # 调整布局并绘制
        try:
            self.main_figure.tight_layout()
        except ValueError:
            pass # 忽略tight_layout在某些情况下的错误
        self.main_canvas.draw()
    
    def update_trades_table(self):
        """更新交易明细表格"""
        if self.results is None:
            return
        
        # 暂时禁用排序
        self.trades_table.setSortingEnabled(False)
        
        # 获取交易记录
        trade_details = self.results[(self.results['买入信号'] == 1) | (self.results['卖出信号'] == 1)]
        
        # 清空表格
        self.trades_table.setRowCount(0)
        
        # 用于跟踪买入价格的变量
        last_buy_price = None
        
        # 填充表格
        for i, (idx, row) in enumerate(trade_details.iterrows()):
            self.trades_table.insertRow(i)
            
            # 日期
            date_item = QTableWidgetItem(row['日期'].strftime('%Y-%m-%d'))
            self.trades_table.setItem(i, 0, date_item)
            
            # 操作
            operation = '买入' if row['买入信号'] == 1 else '卖出'
            operation_item = QTableWidgetItem(operation)
            # 设置文本颜色
            if operation == '买入':
                operation_item.setForeground(QColor('red'))
            else:
                operation_item.setForeground(QColor('green'))
            self.trades_table.setItem(i, 1, operation_item)
            
            # 收益率 - 第三列
            profit_value = 0
            if row['买入信号'] == 1:
                # 买入时记录价格
                last_buy_price = row['收盘价']
                profit_text = "--"
            elif row['卖出信号'] == 1 and last_buy_price is not None:
                # 卖出时计算收益率
                profit_value = ((row['收盘价'] / last_buy_price) - 1) * 100
                profit_text = f"{profit_value:.2f}"
            else:
                profit_text = "--"
            
            # 使用NumericTableItem而非QTableWidgetItem
            profit_item = NumericTableItem(profit_value, profit_text)
            
            if row['卖出信号'] == 1 and last_buy_price is not None:
                if profit_value > 0:
                    profit_item.setForeground(QColor('red'))
                else:
                    profit_item.setForeground(QColor('green'))
            
            self.trades_table.setItem(i, 2, profit_item)
            
            # 收盘价
            price_value = row['收盘价']
            price_item = NumericTableItem(price_value, f"{price_value:.2f}")
            self.trades_table.setItem(i, 3, price_item)
            
            # 持仓量
            position_value = int(row['持仓量'])
            position_item = NumericTableItem(position_value, f"{position_value}")
            self.trades_table.setItem(i, 4, position_item)
            
            # 现金
            cash_value = row['现金']
            cash_item = NumericTableItem(cash_value, f"{cash_value:.2f}")
            self.trades_table.setItem(i, 5, cash_item)
            
            # 组合价值
            portfolio_value = row['组合价值']
            value_item = NumericTableItem(portfolio_value, f"{portfolio_value:.2f}")
            self.trades_table.setItem(i, 6, value_item)
        
        # 重新启用排序
        self.trades_table.setSortingEnabled(True)
    
    def export_results(self):
        """导出回测结果"""
        if self.results is None:
            return
        
        stock_code = self.stock_input.text()
        file_name, _ = QFileDialog.getSaveFileName(
            self, "导出回测结果", f"{stock_code}_backtest_results.csv", "CSV文件 (*.csv)"
        )
        
        if file_name:
            try:
                # 导出结果为CSV文件
                self.results.to_csv(file_name, index=False)
                
                # 显示成功消息
                QMessageBox.information(self, "导出成功", f"回测结果已导出到 {file_name}")
                self.statusBar().showMessage(f"已导出结果到 {file_name}", 3000)
            except Exception as e:
                logger.error(f"导出结果时出错: {str(e)}", exc_info=True)
                QMessageBox.critical(self, "导出失败", f"导出结果时出错: {str(e)}")
                self.statusBar().showMessage("导出失败", 3000)

    def toggle_comparison(self, state, indicator2, value):
        """切换比较方式"""
        if state == Qt.CheckState.Checked:  # 使用数值
            indicator2.setVisible(False)
            value.setVisible(True)
        else:  # 使用指标比较
            indicator2.setVisible(True)
            value.setVisible(False)

    def toggle_sell_comparison(self, state):
        """切换卖出条件比较方式"""
        if state == Qt.CheckState.Checked:  # 使用数值
            self.sell_indicator2.setVisible(False)
            self.sell_value.setVisible(True)
        else:  # 使用指标比较
            self.sell_indicator2.setVisible(True)
            self.sell_value.setVisible(False)

    def show_stock_list(self):
        """显示可用股票列表"""
        stock_list = self.backtest_system.stock_list
        if not stock_list:
            QMessageBox.information(self, "股票列表", "没有可用的股票数据")
            return
        
        # 创建股票列表字符串
        stock_text = "可用股票代码:\n\n" + "\n".join(stock_list)
        
        # 显示消息框
        QMessageBox.information(self, "可用股票列表", stock_text)

    def add_buy_condition(self):
        """添加新的买入条件"""
        i = len(self.buy_conditions)
        
        # 创建新的条件组
        condition_group = QGroupBox(f"条件{i+1}")
        condition_layout = QFormLayout()
        condition_layout.setVerticalSpacing(5)
        
        # 条件启用复选框
        enable_checkbox = QCheckBox("启用")
        enable_checkbox.setChecked(True)
        condition_layout.addRow("", enable_checkbox)
        
        # 指标1
        indicator1 = QComboBox()
        indicator1.addItems(self.backtest_system.available_indicators)
        indicator1.setCurrentText("MA20")
        condition_layout.addRow("指标1:", indicator1)
        
        # 条件
        condition = QComboBox()
        condition.addItems(["大于", "小于", "等于", "大于等于", "小于等于"])
        condition.setCurrentText("大于")
        condition_layout.addRow("条件:", condition)
        
        # 使用数值复选框
        use_value = QCheckBox("使用数值")
        use_value.setChecked(False)
        condition_layout.addRow("", use_value)
        
        # 指标2
        indicator2 = QComboBox()
        indicator2.addItems(self.backtest_system.available_indicators)
        indicator2.setCurrentText("MA60")
        condition_layout.addRow("指标2:", indicator2)
        
        # 数值
        value = QDoubleSpinBox()
        value.setRange(-1000, 1000)
        value.setSingleStep(0.1)
        value.setValue(0)
        value.setVisible(False)
        condition_layout.addRow("数值:", value)
        
        # 连接信号
        use_value.stateChanged.connect(lambda state, ind2=indicator2, val=value: self.toggle_comparison(state, ind2, val))
        
        condition_group.setLayout(condition_layout)
        
        # 找到条件布局并添加新条件
        self.conditions_layout.addWidget(condition_group)
        
        # 保存控件引用
        self.buy_conditions.append({
            'enable': enable_checkbox,
            'indicator1': indicator1,
            'condition': condition,
            'use_value': use_value,
            'indicator2': indicator2,
            'value': value
        })
        
        # 更新状态栏
        self.statusBar().showMessage(f"已添加条件 {i+1}", 2000)

    def remove_buy_condition(self):
        """删除最后一个买入条件"""
        if len(self.buy_conditions) <= 1:
            QMessageBox.warning(self, "警告", "至少需要保留一个买入条件")
            return
        
        # 获取最后一个条件的引用
        last_condition = self.buy_conditions.pop()
        
        # 从布局中移除最后一个条件组
        last_widget = self.conditions_layout.itemAt(self.conditions_layout.count() - 1).widget()
        if last_widget:
            self.conditions_layout.removeWidget(last_widget)
            last_widget.deleteLater()
        
        # 更新状态栏
        self.statusBar().showMessage(f"已删除最后一个条件，当前共有 {len(self.buy_conditions)} 个条件", 2000)
    
    def _on_exclude_bse_changed(self, state):
        """处理排除北交所股票复选框状态改变"""
        try:
            exclude_bse = (state == 2)  # Qt.CheckState.Checked = 2
            
            # 更新BacktestSystem的股票列表
            self.backtest_system.update_stock_list(exclude_bse)
            
            # 显示状态消息
            if exclude_bse:
                bse_count = sum(1 for stock in self.backtest_system._get_stock_list(exclude_bse=False) 
                               if stock.startswith('8') or stock.startswith('9'))
                self.statusBar().showMessage(f"已排除 {bse_count} 只北交所股票，当前可选股票: {len(self.backtest_system.stock_list)} 只", 5000)
            else:
                self.statusBar().showMessage(f"已包含所有股票，当前可选股票: {len(self.backtest_system.stock_list)} 只", 3000)
            
        except Exception as e:
            print(f"[ERROR] 处理排除北交所股票选项时出错: {str(e)}")
            QMessageBox.warning(self, "错误", f"更新股票列表时出错: {str(e)}")

def main():
    try:
        # 创建应用程序
        app = QApplication(sys.argv)
        
        # 设置应用程序样式
        app.setStyle('Fusion')
        
        # 创建并显示主窗口
        window = BacktestUI()
        window.show()
        
        # 打印启动完成消息
        logger.info("回测系统界面已启动")
        
        # 运行应用程序主循环
        sys.exit(app.exec())
    except Exception as e:
        # 处理未捕获的异常
        error_msg = f"应用程序启动时发生错误: {str(e)}"
        logger.error(error_msg, exc_info=True)
        
        # 尝试显示错误消息对话框
        try:
            if QApplication.instance():
                QMessageBox.critical(None, "启动错误", error_msg)
        except:
            pass
        
        # 打印错误到控制台
        print(error_msg)
        traceback.print_exc()
        
        # 退出应用程序
        sys.exit(1)

if __name__ == "__main__":
    main() 
