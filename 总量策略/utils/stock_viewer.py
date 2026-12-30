import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from datetime import datetime, timedelta
from PyQt6 import QtWidgets, QtCore, QtGui
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
                             QComboBox, QDateEdit, QCheckBox, QGroupBox, QSplitter, QFrame, 
                             QApplication, QMessageBox, QLineEdit, QTableWidget, QTableWidgetItem,
                             QDialog, QDialogButtonBox, QHeaderView, QTextEdit, QFileDialog)
from PyQt6.QtCore import Qt, QDate
from PyQt6.QtGui import QColor, QFont, QFontDatabase

# 添加项目根目录到sys.path以便导入font_config
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from font_config import ensure_chinese_font, CHINESE_FONT_FALLBACKS

# 添加高DPI支持
if hasattr(QtCore.Qt.ApplicationAttribute, 'AA_EnableHighDpiScaling'):
    QApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_EnableHighDpiScaling, True)
if hasattr(QtCore.Qt.ApplicationAttribute, 'AA_UseHighDpiPixmaps'):
    QApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_UseHighDpiPixmaps, True)

# 尝试导入mplfinance，如果不成功则提供安装信息
try:
    import mplfinance as mpf
    HAS_MPLFINANCE = True
except ImportError:
    HAS_MPLFINANCE = False
    print("未找到mplfinance库，将使用基础绘图功能")
    print("可以通过以下命令安装mplfinance: pip install mplfinance")

# 确保中文显示正常
ensure_chinese_font()

class IndicatorListDialog(QDialog):
    """指标列表对话框"""
    
    def __init__(self, parent, stock_code, data):
        super().__init__(parent)
        self.stock_code = stock_code
        self.data = data
        self.setWindowTitle(f"股票 {stock_code} 的所有指标")
        self.setMinimumSize(1000, 600)
        
        self.setup_ui()
        self.populate_data()
        
    def setup_ui(self):
        """设置用户界面"""
        layout = QVBoxLayout(self)
        
        # 顶部搜索框
        search_layout = QHBoxLayout()
        search_label = QLabel("搜索指标:")
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("输入指标名称进行搜索...")
        self.search_edit.textChanged.connect(self.filter_table)
        
        search_layout.addWidget(search_label)
        search_layout.addWidget(self.search_edit)
        search_layout.addStretch()
        
        layout.addLayout(search_layout)
        
        # 创建表格
        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(['指标类别', '指标名称', '最新值', '前一日值', '变化'])
        
        # 设置表格属性
        self.table.setSortingEnabled(True)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        
        # 设置列宽
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)  # 指标类别
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)  # 指标名称
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)  # 最新值
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)  # 前一日值
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)  # 变化
        self.table.setColumnWidth(0, 120)
        
        layout.addWidget(self.table)
        
        # 底部按钮
        button_layout = QHBoxLayout()
        
        # 导出按钮
        self.export_btn = QPushButton("导出CSV")
        self.export_btn.clicked.connect(self.export_to_csv)
        button_layout.addWidget(self.export_btn)
        
        button_layout.addStretch()
        
        # 关闭按钮
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.close)
        button_layout.addWidget(close_btn)
        
        layout.addLayout(button_layout)
    
    def populate_data(self):
        """填充数据到表格"""
        indicators = self.collect_all_indicators()
        
        self.table.setRowCount(len(indicators))
        
        for row, (category, name, current_val, prev_val, change_val) in enumerate(indicators):
            # 指标类别
            category_item = QTableWidgetItem(category)
            self.table.setItem(row, 0, category_item)
            
            # 指标名称
            name_item = QTableWidgetItem(name)
            self.table.setItem(row, 1, name_item)
            
            # 最新值
            current_item = QTableWidgetItem(str(current_val))
            # 设置颜色
            if isinstance(change_val, (int, float)) and change_val != 0:
                if change_val > 0:
                    current_item.setBackground(QColor(255, 240, 240))  # 淡红色
                else:
                    current_item.setBackground(QColor(240, 255, 240))  # 淡绿色
            self.table.setItem(row, 2, current_item)
            
            # 前一日值
            prev_item = QTableWidgetItem(str(prev_val))
            self.table.setItem(row, 3, prev_item)
            
            # 变化
            change_item = QTableWidgetItem(str(change_val))
            if isinstance(change_val, (int, float)) and change_val != 0:
                if change_val > 0:
                    change_item.setForeground(QColor(255, 0, 0))  # 红色
                else:
                    change_item.setForeground(QColor(0, 128, 0))  # 绿色
            self.table.setItem(row, 4, change_item)
    
    def collect_all_indicators(self):
        """收集所有指标数据"""
        indicators = []
        latest_data = self.data.iloc[-1]  # 最新数据
        prev_data = self.data.iloc[-2] if len(self.data) > 1 else latest_data  # 前一日数据
        
        # 定义指标分类
        categories = {
            '基础数据': ['开盘', '最高', '最低', '收盘', '成交量', '成交额', '总市值', '流通市值', '涨跌额', '涨跌幅', '换手率'],
            
            '均线指标': ['MA5', 'MA6', 'MA7', 'MA10', 'MA14', 'MA20', 'MA30', 'MA34', 'MA50', 
                      'MA60', 'MA120', 'MA200', 'MA20下穿', 'MA30比', 'MA30趋势'],
            
            '技术指标': ['MACD', 'SIGNAL', 'HIST', 'RSI', 'ADX', 'DMP', 'DMN', 'ADX_CHANGE', 
                      'ATR', 'AO', 'AO短期信号', 'STDBIAS', 'BASICTREND', 'BB_MIDDLE', 
                      'BB_UPPER', 'BB_LOWER', 'PDI', 'MDI', 'MOMENTUM_UPPER', 'MOMENTUM_STOP',
                      'TR', 'OPEN_RETURN', 'FUTURE_MAX_GAIN', 'TREND_STATE', '20DAY_TREND', 
                      'PULLBACK_SIGNAL', '回踩MA30'],
            
            '成交量指标': ['VOL_MA5', 'VOL_MA20', 'AMOUNT_CHANGE', 'AMOUNT_CHANGE_MA5', 'AMOUNT_RANK',
                       '成交额MA5', '成交额MA5排位数', '成交额均值'],
            
            '突破策略指标': ['BREAKTHROUGH_SIGNAL', 'BREAKTHROUGH_MOMENTUM_STOP', 'BREAKTHROUGH_COUNT',
                        '首次突破信号', '二次突破信号', '三次突破信号', 'BREAKTHROUGH_MOMENTUM_STOP_TEST1'],
            
            '启动突破策略': ['启动突破策略信号', '启动突破策略持有时间', '启动突破策略收益率', '启动突破策略减半信号',
                         '启动突破策略清仓信号', '启动突破策略仓位状态', '启动突破策略新高代表'],
            
            '二次创新高策略': ['二次创新高_突破计数', '二次创新高_首次高点', '二次创新高_二次高点', 
                          '二次创新高_前高价格', '二次创新高_历史最高', '二次创新高_等待状态',
                          '二次创新高_买入信号', '二次创新高_计划价格', '二次创新高_实际价格',
                          '二次创新高_减半信号', '二次创新高_持有时间', '二次创新高_当前收益',
                          '二次创新高_清仓信号', '二次创新高_平仓信号', '二次创新高_仓位状态',
                          '二次创新高_新高代表']
        }
        
        # 遍历所有列
        for column in self.data.columns:
            category = '其他指标'  # 默认分类
            
            # 确定指标分类
            for cat_name, cat_indicators in categories.items():
                if column in cat_indicators:
                    category = cat_name
                    break
            
            # 如果没有找到分类，根据关键词进行分类
            if category == '其他指标':
                if any(keyword in column for keyword in ['NEW_HIGH', 'HIGH', 'PULLBACK']):
                    category = '高点回调指标'
                elif any(keyword in column for keyword in ['TARGET', 'AT', '33']):
                    category = '其他策略指标'
                elif any(keyword in column for keyword in ['NATURE', 'STOCK']):
                    category = '股票属性指标'
                elif any(keyword in column for keyword in ['BIG_TREND', 'TWO_BREAKOUTS', 'SECOND']):
                    category = '趋势策略指标'
            
            # 获取当前值和前一日值
            current_val = latest_data[column]
            prev_val = prev_data[column]
            
            # 格式化值
            current_formatted = self.format_indicator_value(column, current_val)
            prev_formatted = self.format_indicator_value(column, prev_val)
            
            # 计算变化
            change_val = self.calculate_change(column, current_val, prev_val)
            
            indicators.append((category, column, current_formatted, prev_formatted, change_val))
        
        # 按类别和指标名称排序
        indicators.sort(key=lambda x: (x[0], x[1]))
        
        return indicators
    
    def format_indicator_value(self, column_name, value):
        """格式化指标值"""
        if pd.isna(value):
            return "N/A"
        
        # 价格类指标（保留2位小数）
        price_indicators = ['开盘', '最高', '最低', '收盘', '涨跌额'] + [f'MA{i}' for i in [5, 6, 7, 10, 14, 20, 30, 34, 50, 60, 120, 200]]
        price_indicators.extend(['BB_MIDDLE', 'BB_UPPER', 'BB_LOWER', 'TARGET_PRICE', 'ATR', 
                               'BREAKTHROUGH_MOMENTUM_STOP', 'MOMENTUM_UPPER', 'MOMENTUM_STOP'])
        
        # 百分比类指标
        percentage_indicators = ['涨跌幅', 'RSI', 'MA30_RATIO', 'NATURE_RATIO']
        percentage_indicators.extend([col for col in ['启动突破策略收益率', '二次创新高_当前收益'] if col == column_name])
        
        # 成交量类指标（转换为万手）
        volume_indicators = ['成交量', 'VOL_MA5', 'VOL_MA20']
        
        # 成交额类指标（转换为亿元）
        amount_indicators = ['成交额', '成交额MA5', '成交额均值']
        
        # 市值类指标（转换为亿元）
        market_cap_indicators = ['总市值', '流通市值']

        # 评分类指标（回踩MA30等，保留两位小数）
        pullback_score_indicators = ['回踩MA30']
        
        # 信号类指标（显示为是/否或买入/卖出）
        signal_indicators = ['BREAKTHROUGH_SIGNAL', '首次突破信号', '二次突破信号', '三次突破信号',
                           '启动突破策略信号', '启动突破策略减半信号', '启动突破策略清仓信号',
                           'PULLBACK_SIGNAL', 'NEW_HIGH_250', 'NEW_HIGH_200']
        
        # 整数类指标
        integer_indicators = ['BASICTREND', 'TREND_STATE', '20DAY_TREND', 'BREAKTHROUGH_COUNT',
                            '启动突破策略持有时间', '启动突破策略仓位状态', 'ADX_CHANGE', 'AO短期信号']
        
        if column_name in price_indicators:
            return f"{value:.2f}"
        elif column_name in percentage_indicators:
            return f"{value:.2f}%"
        elif column_name in volume_indicators:
            return f"{value/10000:.2f}万"
        elif column_name in amount_indicators:
            return f"{value/100000000:.2f}亿"
        elif column_name in market_cap_indicators:
            return f"{value/100000000:.2f}亿"
        elif column_name in pullback_score_indicators:
            return f"{value:.2f}"
        elif column_name in signal_indicators:
            if value == 1:
                return "是"
            elif value == 0:
                return "否"
            else:
                return str(value)
        elif column_name in integer_indicators:
            return f"{int(value)}"
        else:
            # 默认格式化
            if isinstance(value, float):
                if abs(value) < 0.001:
                    return f"{value:.6f}"
                else:
                    return f"{value:.4f}"
            else:
                return str(value)
    
    def calculate_change(self, column_name, current_val, prev_val):
        """计算变化值"""
        try:
            if pd.isna(current_val) or pd.isna(prev_val):
                return "N/A"
            
            # 对于信号类指标，显示状态变化
            signal_indicators = ['BREAKTHROUGH_SIGNAL', '首次突破信号', '二次突破信号', '三次突破信号',
                               '启动突破策略信号', '启动突破策略减半信号', '启动突破策略清仓信号',
                               'PULLBACK_SIGNAL', 'NEW_HIGH_250', 'NEW_HIGH_200', 'BASICTREND', 'ADX_CHANGE']
            
            if column_name in signal_indicators:
                if current_val != prev_val:
                    return f"{int(prev_val)}→{int(current_val)}"
                else:
                    return "无变化"
            
            # 对于数值类指标，计算数值变化
            if isinstance(current_val, (int, float)) and isinstance(prev_val, (int, float)):
                change = current_val - prev_val
                if abs(change) < 0.0001:  # 变化很小时显示为0
                    return "0.00"
                else:
                    # 根据指标类型格式化变化值
                    if column_name in ['涨跌幅', 'RSI', 'MA30_RATIO', 'NATURE_RATIO']:
                        return f"{change:+.2f}%"
                    elif column_name in ['成交量', 'VOL_MA5', 'VOL_MA20']:
                        return f"{change/10000:+.2f}万"
                    elif column_name in ['成交额', '成交额MA5', '成交额均值']:
                        return f"{change/100000000:+.2f}亿"
                    else:
                        if abs(change) < 0.01:
                            return f"{change:+.4f}"
                        else:
                            return f"{change:+.2f}"
            else:
                return "N/A"
        except:
            return "N/A"
    
    def filter_table(self):
        """根据搜索框内容过滤表格"""
        search_text = self.search_edit.text().lower()
        
        for row in range(self.table.rowCount()):
            # 检查指标名称列
            name_item = self.table.item(row, 1)
            if name_item:
                should_show = search_text in name_item.text().lower()
                self.table.setRowHidden(row, not should_show)
    
    def export_to_csv(self):
        """导出数据到CSV文件"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出指标数据", 
            f"{self.stock_code}_indicators_{datetime.now().strftime('%Y%m%d')}.csv",
            "CSV文件 (*.csv)"
        )
        
        if file_path:
            try:
                # 收集表格数据
                data_rows = []
                headers = ['指标类别', '指标名称', '最新值', '前一日值', '变化']
                data_rows.append(headers)
                
                for row in range(self.table.rowCount()):
                    if not self.table.isRowHidden(row):  # 只导出可见行
                        row_data = []
                        for col in range(self.table.columnCount()):
                            item = self.table.item(row, col)
                            row_data.append(item.text() if item else "")
                        data_rows.append(row_data)
                
                # 写入CSV文件
                import csv
                with open(file_path, 'w', newline='', encoding='utf-8-sig') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerows(data_rows)
                
                QMessageBox.information(self, "导出成功", f"数据已成功导出到:\n{file_path}")
                
            except Exception as e:
                QMessageBox.critical(self, "导出失败", f"导出过程中出现错误:\n{str(e)}")

class StockViewer(QMainWindow):
    def __init__(self, data_path):
        super().__init__()
        self.data_path = data_path
        self.stock_code_to_name: dict[str, str] = {}
        self.stock_name_to_code: dict[str, str] = {}
        self._normalized_name_cache: dict[str, str] = {}
        self.stock_metadata_ready = self._load_stock_metadata()
        self.setWindowTitle("股票K线图查看器")
        self.resize(1200, 800)  # 恢复到适中的初始窗口尺寸
        
        # 设置应用字体
        try:
            font_families = set(QFontDatabase.families())
        except Exception:
            font_families = set()

        font_family = next(
            (name for name in CHINESE_FONT_FALLBACKS if name in font_families),
            None,
        )
        app_font = QFont(font_family if font_family else QFont().defaultFamily(), 12)
        QApplication.setFont(app_font)
        
        # 设置matplotlib的字体大小
        plt.rcParams['font.size'] = 12  # 增加全局字体大小
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['xtick.labelsize'] = 11
        plt.rcParams['ytick.labelsize'] = 11
        
        # 创建指标选择变量
        self.show_ma5 = False  # 关闭MA5显示
        self.show_ma20 = False  # 关闭MA20显示
        self.show_ma30 = True  # 启用MA30显示
        self.show_ma60 = False  # 关闭MA60显示
        self.show_ma30_pullback = True  # 默认显示回踩MA30信号
        self.show_adx = True  # 默认显示ADX指标
        self.show_ao = True  # 默认显示AO指标
        self.show_stdbias = False
        self.show_basictrend = False
        self.show_industry_rank = False
        self.show_breakthrough = True  # 默认开启突破动量止损指标
        self.show_breakthrough_markers = True  # 默认开启突破标记显示
        self.show_volume_amount = True  # 默认开启成交额显示
        self.show_startup_signals = True  # 默认显示启动突破策略信号
        
        # 设置默认日期范围（最近1年）
        self.default_end_date = QDate.currentDate()
        self.default_start_date = QDate.currentDate().addYears(-1)
        
        # 创建自定义K线图样式
        if HAS_MPLFINANCE:
            self.custom_style = mpf.make_mpf_style(
                marketcolors=mpf.make_marketcolors(
                    up='red',
                    down='green',
                    edge='inherit',
                    wick='inherit',
                    volume='inherit'
                ),
                gridcolor='#CCCCCC'
            )
        
        # 创建放大功能变量
        self.zoom_active = False
        self.zoom_rect = None
        self.zoom_start = None
        self.pan_active = False  # 新增平移功能变量
        self.pan_start = None
        
        # 十字线功能变量
        self.crosshair_enabled = True  # 默认启用十字线
        self.crosshair_vlines = {}  # 每个子图的垂直十字线
        self.crosshair_hlines = {}  # 每个子图的水平十字线
        self.crosshair_text = None  # 十字线数据显示文本
        self.last_crosshair_pos = None  # 上一次十字线像素位置
        self.last_crosshair_index = None  # 上一次显示的数据索引，用于减少重复渲染
        
        # 设置副图的最小高度（像素）
        self.subplot_min_height = 120
        
        # 创建中央部件
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        
        # 创建主布局
        self.main_layout = QVBoxLayout(self.central_widget)
        
        # 创建各部分界面
        self.create_input_frame()
        self.create_indicator_frame()
        self.create_chart_frame()
        
        # 设置默认日期
        self.start_date.setDate(self.default_start_date)
        self.end_date.setDate(self.default_end_date)

    def _load_stock_metadata(self) -> bool:
        """加载股票代码-名称映射，支持简称搜索。"""
        stock_list_file = self._locate_stock_list_file()
        if not stock_list_file:
            print("StockViewer: 未找到股票列表文件，仅支持通过股票代码查询。")
            return False

        try:
            if stock_list_file.endswith(".parquet"):
                df = pd.read_parquet(stock_list_file)
            elif stock_list_file.endswith((".pkl", ".pickle")):
                df = pd.read_pickle(stock_list_file)
            else:
                try:
                    df = pd.read_csv(stock_list_file)
                except UnicodeDecodeError:
                    df = pd.read_csv(stock_list_file, encoding="gbk")
        except Exception as exc:
            print(f"StockViewer: 加载股票列表失败 {stock_list_file}: {exc}")
            return False

        code_columns = [col for col in ["symbol", "stock_code", "代码", "股票代码", "ts_code", "code"] if col in df.columns]
        name_columns = [col for col in ["name", "股票简称", "股票名称", "stock_name", "sec_name"] if col in df.columns]
        if not code_columns or not name_columns:
            print("StockViewer: 股票列表缺少必要的代码或名称列。")
            return False

        loaded = 0
        for _, row in df.iterrows():
            raw_code = None
            for col in code_columns:
                value = row.get(col)
                if pd.isna(value):
                    continue
                text = str(value).strip()
                if text:
                    raw_code = text
                    break
            if not raw_code:
                continue

            normalized_code = self._normalize_stock_code(raw_code)
            if not normalized_code:
                continue

            raw_name = ""
            for col in name_columns:
                value = row.get(col)
                if pd.isna(value):
                    continue
                text = str(value).strip()
                if text:
                    raw_name = text
                    break

            normalized_name = self._normalize_stock_name(raw_name)
            self.stock_code_to_name[normalized_code] = raw_name or normalized_code
            if normalized_name:
                self._normalized_name_cache[normalized_code] = normalized_name
                alias_candidates = {normalized_name, normalized_name.replace("*", "")}
                stripped = normalized_name.replace("*", "")
                if stripped.startswith("st"):
                    alias_candidates.add(stripped[2:])
                if stripped.startswith("st") and stripped[2:].startswith("st"):
                    alias_candidates.add(stripped[4:])
                for alias in alias_candidates:
                    if alias:
                        self.stock_name_to_code.setdefault(alias, normalized_code)
            loaded += 1

        if loaded:
            print(f"StockViewer: 已加载 {loaded} 只股票的简称信息。")
        else:
            print("StockViewer: 股票列表为空，无法使用简称查询。")
        return loaded > 0

    def _locate_stock_list_file(self) -> str | None:
        """在常见路径中查找股票列表文件。"""
        project_root = os.path.dirname(os.path.dirname(self.data_path))
        candidate_dirs = [
            self.data_path,
            os.path.dirname(self.data_path),
            project_root,
            os.path.join(project_root, "data"),
            os.path.join(project_root, "data", "market_data"),
        ]
        filenames = [
            "stock_list.parquet",
            "stock_list.pkl",
            "stock_list.csv",
            "stock_basic.parquet",
            "stock_basic.csv",
        ]
        visited: set[str] = set()
        for directory in candidate_dirs:
            if not directory or directory in visited:
                continue
            visited.add(directory)
            for filename in filenames:
                candidate = os.path.join(directory, filename)
                if os.path.exists(candidate):
                    return candidate
        return None

    @staticmethod
    def _normalize_stock_code(raw_value: str) -> str | None:
        """提取股票代码中的 6 位数字部分。"""
        if not raw_value:
            return None
        text = str(raw_value).strip().upper()
        for suffix in (".SZ", ".SH", ".BJ"):
            if text.endswith(suffix):
                text = text[:-len(suffix)]
        for prefix in ("SZ", "SH", "BJ"):
            if text.startswith(prefix):
                text = text[len(prefix):]
        digits = "".join(ch for ch in text if ch.isdigit())
        if len(digits) == 6:
            return digits
        return None

    @staticmethod
    def _normalize_stock_name(raw_value: str) -> str:
        """标准化股票名称，移除空格并转小写。"""
        if not raw_value:
            return ""
        stripped = str(raw_value).strip()
        return "".join(ch.lower() for ch in stripped if not ch.isspace())

    def _find_codes_by_name(self, keyword: str) -> list[tuple[str, str]]:
        """根据简称或关键字寻找股票代码。"""
        normalized_query = self._normalize_stock_name(keyword)
        if not normalized_query or not self.stock_code_to_name:
            return []

        direct_code = self.stock_name_to_code.get(normalized_query)
        if direct_code:
            return [(direct_code, self.stock_code_to_name.get(direct_code, ""))]

        matches: list[tuple[str, str]] = []
        for code, normalized_name in self._normalized_name_cache.items():
            if normalized_query in normalized_name:
                matches.append((code, self.stock_code_to_name.get(code, "")))
        return matches
    
    def create_input_frame(self):
        """创建输入框架"""
        input_frame = QFrame()
        input_layout = QHBoxLayout(input_frame)
        
        # 股票代码输入
        code_label = QLabel("股票代码/简称:")
        self.stock_code_entry = QLineEdit()
        self.stock_code_entry.setPlaceholderText("如 000001 或 平安银行")
        self.stock_code_entry.setMaximumWidth(180)
        self.stock_code_entry.setClearButtonEnabled(True)
        self.stock_code_entry.returnPressed.connect(self.query_stock)
        self.stock_name_hint = QLabel("")
        self.stock_name_hint.setStyleSheet("color: #666666;")
        self.stock_name_hint.setMinimumWidth(120)
        
        # 日期选择
        start_date_label = QLabel("开始日期:")
        self.start_date = QDateEdit()
        self.start_date.setDisplayFormat("yyyy-MM-dd")
        self.start_date.setCalendarPopup(True)
        self.start_date.setMaximumWidth(120)
        
        end_date_label = QLabel("结束日期:")
        self.end_date = QDateEdit()
        self.end_date.setDisplayFormat("yyyy-MM-dd")
        self.end_date.setCalendarPopup(True)
        self.end_date.setMaximumWidth(120)
        
        # 频率选择
        freq_label = QLabel("频率:")
        self.freq_combo = QComboBox()
        self.freq_combo.addItems(["日线", "周线", "月线"])
        self.freq_combo.setMaximumWidth(80)
        
        # 查询按钮
        self.query_button = QPushButton("查询")
        self.query_button.clicked.connect(self.query_stock)
        
        # 添加到布局
        input_layout.addWidget(code_label)
        input_layout.addWidget(self.stock_code_entry)
        input_layout.addWidget(self.stock_name_hint)
        input_layout.addWidget(start_date_label)
        input_layout.addWidget(self.start_date)
        input_layout.addWidget(end_date_label)
        input_layout.addWidget(self.end_date)
        input_layout.addWidget(freq_label)
        input_layout.addWidget(self.freq_combo)
        input_layout.addWidget(self.query_button)
        input_layout.addStretch()
        
        # 确保input_frame不会过度扩展
        input_frame.setMaximumHeight(80)
        
        self.main_layout.addWidget(input_frame)
    
    def create_indicator_frame(self):
        """创建指标选择框架"""
        indicator_frame = QFrame()
        indicator_layout = QHBoxLayout(indicator_frame)
        
        # 均线指标
        ma_group = QGroupBox("均线")
        ma_layout = QHBoxLayout(ma_group)
        
        self.ma30_check = QCheckBox("MA30")
        self.ma30_check.setChecked(self.show_ma30)
        self.ma30_check.stateChanged.connect(self.on_indicator_changed)
        
        ma_layout.addWidget(self.ma30_check)
        
        # 技术指标
        tech_group = QGroupBox("技术指标")
        tech_layout = QHBoxLayout(tech_group)
        
        self.adx_check = QCheckBox("ADX")
        self.adx_check.setChecked(self.show_adx)
        self.adx_check.stateChanged.connect(self.on_indicator_changed)
        
        self.stdbias_check = QCheckBox("STDBIAS")
        self.stdbias_check.setChecked(self.show_stdbias)
        self.stdbias_check.stateChanged.connect(self.on_indicator_changed)
        
        self.basictrend_check = QCheckBox("基础趋势")
        self.basictrend_check.setChecked(self.show_basictrend)
        self.basictrend_check.stateChanged.connect(self.on_indicator_changed)
        
        self.industry_top10_check = QCheckBox("行业前十(背景)")
        self.industry_top10_check.setChecked(self.show_industry_rank)
        self.industry_top10_check.stateChanged.connect(self.on_indicator_changed)
        
        # 添加突破动量止损指标
        self.breakthrough_check = QCheckBox("突破动量止损")
        self.breakthrough_check.setChecked(self.show_breakthrough)
        self.breakthrough_check.stateChanged.connect(self.on_indicator_changed)
        
        # 添加突破标记
        self.breakthrough_markers_check = QCheckBox("突破标记")
        self.breakthrough_markers_check.setChecked(self.show_breakthrough_markers)
        self.breakthrough_markers_check.stateChanged.connect(self.on_indicator_changed)

        # 回踩MA30信号
        self.ma30_pullback_check = QCheckBox("回踩MA30")
        self.ma30_pullback_check.setChecked(self.show_ma30_pullback)
        self.ma30_pullback_check.stateChanged.connect(self.on_indicator_changed)

        # 添加成交额副图
        self.volume_amount_check = QCheckBox("成交额")
        self.volume_amount_check.setChecked(self.show_volume_amount)
        self.volume_amount_check.stateChanged.connect(self.on_indicator_changed)
        
        # 添加启动突破策略信号
        self.startup_signals_check = QCheckBox("启动突破策略信号")
        self.startup_signals_check.setChecked(self.show_startup_signals)
        self.startup_signals_check.stateChanged.connect(self.on_indicator_changed)
        
        self.ao_check = QCheckBox("AO")
        self.ao_check.setChecked(self.show_ao)
        self.ao_check.stateChanged.connect(self.on_indicator_changed)
        
        tech_layout.addWidget(self.adx_check)
        tech_layout.addWidget(self.ao_check)
        tech_layout.addWidget(self.volume_amount_check)
        tech_layout.addWidget(self.stdbias_check)
        tech_layout.addWidget(self.basictrend_check)
        tech_layout.addWidget(self.industry_top10_check)
        tech_layout.addWidget(self.breakthrough_check)
        tech_layout.addWidget(self.breakthrough_markers_check)
        tech_layout.addWidget(self.ma30_pullback_check)
        tech_layout.addWidget(self.startup_signals_check)
        
        # 添加到布局
        indicator_layout.addWidget(ma_group)
        indicator_layout.addWidget(tech_group)
        indicator_layout.addStretch()
        
        # 确保indicator_frame不会过度扩展
        indicator_frame.setMaximumHeight(100)
        
        self.main_layout.addWidget(indicator_frame)
    
    def create_chart_frame(self):
        """创建图表框架"""
        # 创建图表区域
        self.chart_frame = QWidget()
        chart_layout = QVBoxLayout(self.chart_frame)
        
        # 创建图表工具栏
        tools_frame = QFrame()
        tools_layout = QHBoxLayout(tools_frame)
        tools_layout.setContentsMargins(0, 0, 0, 5)
        
        # 放大按钮
        self.zoom_in_btn = QPushButton("放大")
        self.zoom_in_btn.setToolTip("点击后拖动鼠标可在图表上放大选定区域")
        self.zoom_in_btn.clicked.connect(self.activate_zoom_mode)
        self.zoom_in_btn.setCheckable(True)
        tools_layout.addWidget(self.zoom_in_btn)
        
        # 缩小按钮
        self.zoom_out_btn = QPushButton("缩小")
        self.zoom_out_btn.setToolTip("点击将图表缩小")
        self.zoom_out_btn.clicked.connect(self.zoom_out_chart)
        tools_layout.addWidget(self.zoom_out_btn)
        
        # 平移按钮
        self.pan_btn = QPushButton("平移")
        self.pan_btn.setToolTip("点击后拖动鼠标可平移图表")
        self.pan_btn.clicked.connect(self.activate_pan_mode)
        self.pan_btn.setCheckable(True)
        tools_layout.addWidget(self.pan_btn)
        
        # 复位按钮
        self.reset_btn = QPushButton("复位")
        self.reset_btn.setToolTip("重置图表到初始视图")
        self.reset_btn.clicked.connect(self.reset_chart)
        tools_layout.addWidget(self.reset_btn)
        
        # 十字线按钮
        self.crosshair_btn = QPushButton("十字线")
        self.crosshair_btn.setToolTip("切换十字线显示")
        self.crosshair_btn.setCheckable(True)
        self.crosshair_btn.setChecked(True)  # 默认启用
        self.crosshair_btn.clicked.connect(self.toggle_crosshair)
        tools_layout.addWidget(self.crosshair_btn)
        
        # 添加分隔线
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        tools_layout.addWidget(line)
        
        # 保存图表按钮
        self.save_btn = QPushButton("保存图表")
        self.save_btn.setToolTip("保存当前图表为图片")
        self.save_btn.clicked.connect(self.save_chart)
        tools_layout.addWidget(self.save_btn)
        
        # 查看所有指标按钮
        self.indicators_btn = QPushButton("查看所有指标")
        self.indicators_btn.setToolTip("显示当前股票的所有技术指标")
        self.indicators_btn.clicked.connect(self.show_indicator_list)
        tools_layout.addWidget(self.indicators_btn)
        
        tools_layout.addStretch()
        
        # 设置工具条固定高度
        tools_frame.setFixedHeight(40)
        chart_layout.addWidget(tools_frame)
        
        # 创建图表容器
        chart_container = QWidget()
        container_layout = QVBoxLayout(chart_container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        
        # 创建matplotlib图形
        self.figure = Figure(figsize=(12, 8), dpi=100, constrained_layout=True)  # 使用较小的初始大小并启用自适应布局
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, 
                                 QtWidgets.QSizePolicy.Policy.Expanding)
        container_layout.addWidget(self.canvas)
        
        chart_layout.addWidget(chart_container, 1)  # 设置为1让它能伸缩填充空间
        
        # 添加交互提示文字
        help_text = QLabel("交互提示: 左键拖动放大 | 中键拖动平移 | 右键单击复位 | 双击复位当前子图 | 鼠标悬停显示十字线")
        help_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        help_text.setStyleSheet("color: gray; font-size: 10pt;")
        chart_layout.addWidget(help_text)
        
        # 设置chart_frame的大小策略使其能够扩展填充主窗口
        self.chart_frame.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, 
                                      QtWidgets.QSizePolicy.Policy.Expanding)
        
        self.main_layout.addWidget(self.chart_frame, 1)  # 设置为1让它能伸缩填充空间
    
    def on_indicator_changed(self):
        """指标选择变化时的回调"""
        self.show_ma30 = self.ma30_check.isChecked()
        self.show_adx = self.adx_check.isChecked()
        self.show_ao = self.ao_check.isChecked()
        self.show_volume_amount = self.volume_amount_check.isChecked()
        self.show_stdbias = self.stdbias_check.isChecked()
        self.show_basictrend = self.basictrend_check.isChecked()
        self.show_industry_rank = self.industry_top10_check.isChecked()
        self.show_breakthrough = self.breakthrough_check.isChecked()
        self.show_breakthrough_markers = self.breakthrough_markers_check.isChecked()
        self.show_ma30_pullback = self.ma30_pullback_check.isChecked()
        self.show_startup_signals = self.startup_signals_check.isChecked()
        
        # 刷新图表
        stock_code = self.stock_code_entry.text().strip()
        if stock_code:
            self.query_stock()

    @staticmethod
    def _calculate_subplot_heights(num_subplots: int) -> list[float]:
        """Compute subplot height ratios keeping the main chart dominant."""
        if num_subplots <= 1:
            return [1.0]

        main_ratio = 5.0
        # Give auxiliary panels enough room without overwhelming the K-line panel.
        if num_subplots == 2:
            aux_ratio = 2.4
        elif num_subplots == 3:
            aux_ratio = 2.0
        else:
            aux_ratio = 1.6

        return [main_ratio] + [aux_ratio] * (num_subplots - 1)
    
    def query_stock(self):
        """查询股票数据并显示"""
        user_input = self.stock_code_entry.text().strip()
        if not user_input:
            QMessageBox.warning(self, "警告", "请输入股票代码或股票简称")
            return

        stock_code = self._normalize_stock_code(user_input)
        matched_name = None
        if stock_code:
            matched_name = self.stock_code_to_name.get(stock_code)
        else:
            matches = self._find_codes_by_name(user_input)
            if not matches:
                if self.stock_name_to_code:
                    QMessageBox.warning(self, "警告", f"未找到与“{user_input}”匹配的股票，请检查输入。")
                else:
                    QMessageBox.warning(self, "警告", "当前环境未加载股票简称列表，请直接输入6位股票代码。")
                self.stock_name_hint.setText("")
                return
            if len(matches) > 1:
                preview = "\n".join(f"{code} - {name or '未知名称'}" for code, name in matches[:5])
                if len(matches) > 5:
                    preview += "\n..."
                QMessageBox.information(
                    self,
                    "提示",
                    f"找到多只与“{user_input}”相似的股票，请输入更精确的简称或直接输入股票代码：\n{preview}",
                )
                self.stock_name_hint.setText("")
                return
            stock_code, matched_name = matches[0]

        self.stock_code_entry.setText(stock_code)
        if matched_name:
            self.stock_name_hint.setText(matched_name)
        else:
            self.stock_name_hint.setText("")
        
        # 获取日期范围
        start_date = self.start_date.date().toString("yyyy-MM-dd")
        end_date = self.end_date.date().toString("yyyy-MM-dd")
        freq = self.freq_combo.currentText()
        
        # 加载数据
        data = self.load_stock_data(stock_code, freq)
        if data is None:
            return
        
        # 过滤日期范围
        data = data.loc[start_date:end_date]
        if len(data) == 0:
            QMessageBox.warning(self, "警告", f"所选日期范围内没有股票 {stock_code} 的数据")
            return
        
        # 更新指标状态
        self.update_indicator_states()
        
        # 绘制数据
        self.plot_stock_data(stock_code, data)
    
    def load_stock_data(self, stock_code, freq='日线'):
        """加载股票数据"""
        try:
            # 根据频率选择数据文件路径
            if freq == '日线':
                data_file = os.path.join(self.data_path, 'processed', f'{stock_code}_daily.pkl')
            elif freq == '周线':
                data_file = os.path.join(self.data_path, 'weekly', f'{stock_code}_weekly.pkl')
            elif freq == '月线':
                data_file = os.path.join(self.data_path, 'monthly', f'{stock_code}_monthly.pkl')
            else:
                QMessageBox.warning(self, "警告", f"不支持的数据频率: {freq}")
                return None
            
            if not os.path.exists(data_file):
                QMessageBox.warning(self, "警告", f"未找到股票 {stock_code} 的{freq}数据")
                return None
            
            # 读取数据
            data = pd.read_pickle(data_file)
            
            # 确保索引是日期类型
            if not isinstance(data.index, pd.DatetimeIndex):
                data.index = pd.to_datetime(data.index)
            
            return data
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载数据失败: {str(e)}")
            return None
    
    def show_kline(self, stock_code, data):
        """显示K线图"""
        # 清除现有图形
        self.figure.clear()
        
        # 获取日期列表
        dates = data.index
        last_date = dates[-1]
        last_data = data.iloc[-1]
        
        # 设置子图布局
        # 计算需要的子图数量
        num_subplots = 1  # 主图
        if self.show_adx:
            num_subplots += 1
        if self.show_ao:
            num_subplots += 1
        if self.show_volume_amount:
            num_subplots += 1
        if self.show_stdbias:
            num_subplots += 1
        if self.show_basictrend:
            num_subplots += 1

        heights = self._calculate_subplot_heights(num_subplots)
        gs = self.figure.add_gridspec(num_subplots, 1, height_ratios=heights)
        
        # 设置x轴刻度
        num_ticks = 10
        tick_positions = np.linspace(0, len(dates)-1, num_ticks, dtype=int)
        tick_labels = [dates[pos].strftime('%Y-%m-%d') for pos in tick_positions]
        
        # 主图 - K线图
        ax1 = self.figure.add_subplot(gs[0])
        ax1.set_xticklabels([])  # 移除主图的x轴标签
        ax1.set_xticks([])      # 移除主图的x轴刻度线
        
        # 在左上角添加最新数据文本
        text_info = []
        text_info.append(f"日期: {last_date.strftime('%Y-%m-%d')}")
        text_info.append(f"开盘: {last_data['开盘']:.2f}")
        text_info.append(f"最高: {last_data['最高']:.2f}")
        text_info.append(f"最低: {last_data['最低']:.2f}")
        text_info.append(f"收盘: {last_data['收盘']:.2f}")
        text_info.append(f"成交量: {last_data['成交量']/10000:.2f}万")
        text_info.append(f"成交额: {last_data['成交额']/100000000:.2f}亿")
        
        # 添加均线数据
        if self.show_ma30 and 'MA30' in data.columns:
            text_info.append(f"MA30: {last_data['MA30']:.2f}")
        if self.show_ma30_pullback and '回踩MA30' in data.columns:
            pullback_val = last_data['回踩MA30']
            if pd.notna(pullback_val) and pullback_val > 0:
                text_info.append(f"回踩MA30: {pullback_val:.2f}")
        
        # 添加其他技术指标数据
        if self.show_adx and 'ADX' in data.columns:
            text_info.append(f"ADX: {last_data['ADX']:.2f}")
            if 'DMP' in data.columns: text_info.append(f"DMP: {last_data['DMP']:.2f}")
            if 'DMN' in data.columns: text_info.append(f"DMN: {last_data['DMN']:.2f}")
        if self.show_stdbias and 'STDBIAS' in data.columns:
            text_info.append(f"STDBIAS: {last_data['STDBIAS']:.2f}")
        if self.show_basictrend and 'BASICTREND' in data.columns:
            text_info.append(f"BASICTREND: {last_data['BASICTREND']:.0f}")
        if self.show_industry_rank and 'INDUSTRY_TOP10' in data.columns:
            text_info.append(f"行业前十: {last_data['INDUSTRY_TOP10']:.0f}")
        
        # 在左上角添加文本框
        text_content = '\n'.join(text_info)
        ax1.text(0.01, 0.99, text_content,
                 transform=ax1.transAxes,
                 verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                 fontsize=8)
        
        # 准备K线数据
        ohlc_data = data[['开盘', '最高', '最低', '收盘', '成交量']].copy()
        if HAS_MPLFINANCE:
            ohlc_data.columns = ['open', 'high', 'low', 'close', 'volume']
        
        # 如果数据点超过750个，只显示最近750个交易日的数据
        if len(ohlc_data) > 750:
            ohlc_data = ohlc_data.iloc[-750:]
            data = data.iloc[-750:]
        
        # 绘制K线图
        if HAS_MPLFINANCE:
            # 使用mplfinance绘制蜡烛图
            mpf.plot(ohlc_data, type='candle', style=self.custom_style, ax=ax1, warn_too_much_data=50000)
        else:
            # 没有mplfinance时，使用基础matplotlib绘制OHLC图表
            for i in range(len(data)):
                # 获取OHLC数据
                open_price = data['开盘'].iloc[i]
                high_price = data['最高'].iloc[i]
                low_price = data['最低'].iloc[i]
                close_price = data['收盘'].iloc[i]
                
                # 决定颜色（收盘价>开盘价为红色，否则为绿色）
                color = 'red' if close_price >= open_price else 'green'
                
                # 绘制K线实体
                ax1.plot([i, i], [low_price, high_price], color=color, linewidth=1)
                
                # 绘制开盘/收盘横线
                bar_width = 0.8
                if close_price >= open_price:
                    # 阳线
                    ax1.plot([i-bar_width/2, i+bar_width/2], [open_price, open_price], color=color, linewidth=1)
                    ax1.plot([i-bar_width/2, i+bar_width/2], [close_price, close_price], color=color, linewidth=1)
                    # 填充实体
                    ax1.fill_between([i-bar_width/2, i+bar_width/2], open_price, close_price, color=color)
                else:
                    # 阴线
                    ax1.plot([i-bar_width/2, i+bar_width/2], [open_price, open_price], color=color, linewidth=1)
                    ax1.plot([i-bar_width/2, i+bar_width/2], [close_price, close_price], color=color, linewidth=1)
                    # 填充实体
                    ax1.fill_between([i-bar_width/2, i+bar_width/2], open_price, close_price, color=color)
        
        # 绘制均线
        if self.show_ma30 and 'MA30' in data.columns:
            ax1.plot(range(len(data)), data['MA30'], label='MA30', linewidth=1, color='blue')
        
        # 在主图上添加突破动量止损折线图
        if self.show_breakthrough and 'BREAKTHROUGH_MOMENTUM_STOP' in data.columns:
            # 绘制突破动量止损线（这是一个价格水平）
            ax1.plot(range(len(data)), data['BREAKTHROUGH_MOMENTUM_STOP'], 
                     label='突破动量止损', 
                     color='purple', 
                     linestyle='--',
                     linewidth=1.5, 
                     zorder=5)
            
        
        # 在主图上显示突破标记（独立控制）
        if self.show_breakthrough_markers and 'BREAKTHROUGH_SIGNAL' in data.columns:
            for i in range(len(data)):
                try:
                    breakthrough_value = data['BREAKTHROUGH_SIGNAL'].iloc[i]
                    if not np.isnan(breakthrough_value) and breakthrough_value == 1:
                        # 在突破点显示红色三角标记
                        ax1.scatter(i, data['最高'].iloc[i], color='red', marker='^', s=50, zorder=6)
                except:
                    pass
        
        # 显示回踩MA30信号
        if self.show_ma30_pullback and '回踩MA30' in data.columns:
            pullback_series = data['回踩MA30'].fillna(0)
            pullback_indices = np.where(pullback_series.values > 0)[0]
            if pullback_indices.size > 0:
                for idx in pullback_indices:
                    price_marker = data['最低'].iloc[idx] * 0.99
                    ax1.text(idx, price_marker, 'B', color='red', fontsize=9, fontweight='bold',
                             ha='center', va='top', zorder=7)
        
        # 恢复其他指标副图的绘制
        current_indicator = 1

        # 添加ADX指标
        if self.show_adx and 'ADX' in data.columns:
            ax_adx = self.figure.add_subplot(gs[current_indicator])
            ax_adx.plot(range(len(data)), data['ADX'], label='ADX', color='orange')
            if 'DMP' in data.columns: ax_adx.plot(range(len(data)), data['DMP'], label='DMP', color='red')
            if 'DMN' in data.columns: ax_adx.plot(range(len(data)), data['DMN'], label='DMN', color='green')
            
            # 在ADX副图上添加拐头向下标记（ADX > 40且ADX_CHANGE从1变为0）
            if 'ADX_CHANGE' in data.columns:
                for i in range(1, len(data)):
                    try:
                        current_adx = data['ADX'].iloc[i]
                        prev_adx_change = data['ADX_CHANGE'].iloc[i-1]
                        current_adx_change = data['ADX_CHANGE'].iloc[i]
                        
                        # 检查ADX拐头向下的条件：ADX > 40且ADX_CHANGE从1变为0
                        if (not np.isnan(current_adx) and current_adx > 40 and
                            not np.isnan(prev_adx_change) and prev_adx_change == 1 and
                            not np.isnan(current_adx_change) and current_adx_change == 0):
                            # 在ADX副图中对应ADX值位置显示绿色向下箭头
                            ax_adx.scatter(i, current_adx, 
                                         color='green', marker='v', s=80, zorder=8)
                    except:
                        pass
            
            ax_adx.set_ylabel('ADX/DM')
            ax_adx.legend(loc='upper left')
            ax_adx.grid(True, linestyle='--', alpha=0.3)
            ax_adx.set_xticks(tick_positions)
            if current_indicator < num_subplots - 1:
                ax_adx.set_xticklabels([])
            else:
                ax_adx.set_xticklabels(tick_labels, rotation=45, ha='right')
            current_indicator += 1
        
        # 添加AO指标
        if self.show_ao and 'AO' in data.columns:
            ax_ao = self.figure.add_subplot(gs[current_indicator])
            
            # 计算AO指标的颜色（上升红色，下降绿色，满足特定条件紫色）
            ao_values = data['AO'].values
            colors = []
            
            for i in range(len(ao_values)):
                # 默认颜色逻辑
                if i == 0:
                    color = 'red'
                else:
                    color = 'red' if ao_values[i] >= ao_values[i-1] else 'green'
                
                # 检查特殊条件：近120个交易日最高值且AO/CLOSE>0.2
                # 注意：我们需要检查过去120个数据点（包括当前点）
                start_idx = max(0, i - 119)
                window_ao = ao_values[start_idx:i+1]
                
                if len(window_ao) > 0:
                    max_ao = np.max(window_ao)
                    # 如果当前值是近120日最高值且AO本身大于20则标记紫色
                    if ao_values[i] == max_ao and ao_values[i] > 20:
                        color = 'purple'
                
                colors.append(color)
            
            # 绘制AO柱状图
            ax_ao.bar(range(len(data)), data['AO'], color=colors, width=0.8, alpha=0.7)
            
            # 添加零轴线
            ax_ao.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=1)
            
            ax_ao.set_ylabel('AO')
            ax_ao.legend(['AO'], loc='upper left')
            ax_ao.grid(True, linestyle='--', alpha=0.3)
            ax_ao.set_xticks(tick_positions)
            if current_indicator < num_subplots - 1:
                ax_ao.set_xticklabels([])
            else:
                ax_ao.set_xticklabels(tick_labels, rotation=45, ha='right')
            current_indicator += 1
        
        # 添加成交额副图
        if self.show_volume_amount and '成交额' in data.columns:
            ax_volume = self.figure.add_subplot(gs[current_indicator])
            
            # 将成交额转换为亿元单位
            volume_amount = data['成交额'] / 100000000
            
            # 计算颜色（根据涨跌）
            colors = []
            for i in range(len(data)):
                if data['收盘'].iloc[i] >= data['开盘'].iloc[i]:
                    colors.append('red')  # 上涨用红色
                else:
                    colors.append('green')  # 下跌用绿色
            
            # 绘制成交额柱状图
            ax_volume.bar(range(len(data)), volume_amount, color=colors, width=0.8, alpha=0.7)
            
            ax_volume.set_ylabel('成交额(亿)')
            ax_volume.legend(['成交额'], loc='upper left')
            ax_volume.grid(True, linestyle='--', alpha=0.3)
            ax_volume.set_xticks(tick_positions)
            if current_indicator < num_subplots - 1:
                ax_volume.set_xticklabels([])
            else:
                ax_volume.set_xticklabels(tick_labels, rotation=45, ha='right')
            current_indicator += 1
        
        # 添加STDBIAS指标
        if self.show_stdbias and 'STDBIAS' in data.columns:
            ax_stdbias = self.figure.add_subplot(gs[current_indicator])
            ax_stdbias.plot(range(len(data)), data['STDBIAS'], label='STDBIAS', color='orange')
            ax_stdbias.set_ylabel('STDBIAS')
            ax_stdbias.legend(loc='upper left')
            ax_stdbias.grid(True, linestyle='--', alpha=0.3)
            ax_stdbias.set_xticks(tick_positions)
            if current_indicator < num_subplots - 1:
                ax_stdbias.set_xticklabels([])
            else:
                ax_stdbias.set_xticklabels(tick_labels, rotation=45, ha='right')
            current_indicator += 1
        
        # 添加BASICTREND指标
        if self.show_basictrend and 'BASICTREND' in data.columns:
            ax_basictrend = self.figure.add_subplot(gs[current_indicator])
            ax_basictrend.plot(range(len(data)), data['BASICTREND'], label='基础趋势', color='brown', drawstyle='steps-post')
            ax_basictrend.set_ylabel('基础趋势')
            ax_basictrend.set_yticks([0, 1])
            ax_basictrend.legend(loc='upper left')
            ax_basictrend.grid(True, linestyle='--', alpha=0.3)
            ax_basictrend.set_xticks(tick_positions)
            if current_indicator < num_subplots - 1:
                ax_basictrend.set_xticklabels([])
            else:
                ax_basictrend.set_xticklabels(tick_labels, rotation=45, ha='right')
            current_indicator += 1
        
        # 设置x轴刻度（只在最后一个子图上显示）
        ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
        
        # 设置标题
        self.figure.suptitle(f'股票: {display_label}', y=0.95)
        
        # 添加网格
        ax1.grid(True, linestyle='--', alpha=0.3)
        
        # 刷新图表
        self.canvas.draw_idle()
        
        # 添加放大功能
        def on_press(event):
            if event.button == 1:  # 左键点击
                self.zoom_active = True
                self.pan_active = False
                self.zoom_start = (event.xdata, event.ydata)
                if self.zoom_rect:
                    self.zoom_rect.remove()
                    self.zoom_rect = None
                self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.CrossCursor))
            elif event.button == 2:  # 中键拖动 - 平移
                self.pan_active = True
                self.zoom_active = False
                self.pan_start = (event.xdata, event.ydata)
                self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.OpenHandCursor))
        
        def on_motion(event):
            if event.inaxes:
                if self.zoom_active and self.zoom_start:
                    if self.zoom_rect:
                        self.zoom_rect.remove()
                    x0, y0 = self.zoom_start
                    x1, y1 = event.xdata, event.ydata
                    if None not in (x0, y0, x1, y1):
                        ax = event.inaxes
                        self.zoom_rect = ax.add_patch(plt.Rectangle(
                            (min(x0, x1), min(y0, y1)),
                            abs(x1 - x0), abs(y1 - y0),
                            fill=False, edgecolor='gray', linestyle='--'
                        ))
                        self.canvas.draw_idle()
                elif self.pan_active and self.pan_start:
                    x0, y0 = self.pan_start
                    x1, y1 = event.xdata, event.ydata
                    if None not in (x0, y0, x1, y1):
                        dx = x0 - x1
                        dy = y0 - y1
                        axes = self.figure.get_axes()
                        for ax in axes:
                            xlim = ax.get_xlim()
                            ylim = ax.get_ylim()
                            ax.set_xlim(xlim[0] + dx, xlim[1] + dx)
                            # 只平移当前交互的子图的y轴
                            if ax == event.inaxes:
                                ax.set_ylim(ylim[0] + dy, ylim[1] + dy)
                        self.canvas.draw_idle()
                        self.pan_start = (event.xdata, event.ydata)
        
        def on_release(event):
            if self.zoom_active and self.zoom_start:
                self.zoom_active = False
                x0, y0 = self.zoom_start
                x1, y1 = event.xdata, event.ydata
                if None not in (x0, y0, x1, y1) and event.inaxes:
                    axes = self.figure.get_axes()
                    x_min, x_max = min(x0, x1), max(x0, x1)
                    # 如果范围太小，添加一个缓冲区
                    if abs(x_max - x_min) < 0.1:
                        x_center = (x_min + x_max) / 2
                        x_min = x_center - 0.5
                        x_max = x_center + 0.5
                    
                    for ax in axes:
                        ax.set_xlim(x_min, x_max)
                        if ax == event.inaxes:
                            y_min, y_max = min(y0, y1), max(y0, y1)
                            if abs(y_max - y_min) < 0.1:
                                y_center = (y_min + y_max) / 2
                                y_min = y_center - 0.5
                                y_max = y_center + 0.5
                            ax.set_ylim(y_min, y_max)
                    
                    if self.zoom_rect:
                        self.zoom_rect.remove()
                        self.zoom_rect = None
                    self.canvas.draw_idle()
            
            # 平移模式结束
            self.pan_active = False
            
            # 恢复标准光标
            self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))
        
        def on_button_press(event):
            if event.button == 3:  # 右键点击 - 复位所有子图
                axes = self.figure.get_axes()
                for ax in axes:
                    ax.set_xlim(0, len(data)-1)
                    ax.autoscale(axis='y')
                self.canvas.draw_idle()
        
        def on_double_click(event):
            # 双击 - 复位当前子图
            if event.inaxes:
                event.inaxes.set_xlim(0, len(data)-1)
                event.inaxes.autoscale(axis='y')
                self.canvas.draw_idle()
        
        # 绑定事件
        self.canvas.mpl_connect('button_press_event', on_press)
        self.canvas.mpl_connect('motion_notify_event', on_motion)
        self.canvas.mpl_connect('button_release_event', on_release)
        self.canvas.mpl_connect('button_press_event', on_button_press)
        self.canvas.mpl_connect('button_press_event', lambda event: on_double_click(event) if event.dblclick else None)
    
    def update_indicator_states(self):
        """从UI元素更新指标状态"""
        self.show_ma30 = self.ma30_check.isChecked()
        self.show_adx = self.adx_check.isChecked()
        self.show_ao = self.ao_check.isChecked()
        self.show_volume_amount = self.volume_amount_check.isChecked()
        self.show_stdbias = self.stdbias_check.isChecked()
        self.show_basictrend = self.basictrend_check.isChecked()
        self.show_industry_rank = self.industry_top10_check.isChecked()
        self.show_breakthrough = self.breakthrough_check.isChecked()
        self.show_breakthrough_markers = self.breakthrough_markers_check.isChecked()
        self.show_ma30_pullback = self.ma30_pullback_check.isChecked()
        self.show_startup_signals = self.startup_signals_check.isChecked()
    
        
        # 添加放大功能
        def on_press(event):
            if event.button == 1:  # 左键点击
                self.zoom_active = True
                self.pan_active = False
                self.zoom_start = (event.xdata, event.ydata)
                if self.zoom_rect:
                    self.zoom_rect.remove()
                    self.zoom_rect = None
                self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.CrossCursor))
            elif event.button == 2:  # 中键拖动 - 平移
                self.pan_active = True
                self.zoom_active = False
                self.pan_start = (event.xdata, event.ydata)
                self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.OpenHandCursor))
        
        def on_motion(event):
            if event.inaxes:
                if self.zoom_active and self.zoom_start:
                    if self.zoom_rect:
                        self.zoom_rect.remove()
                    x0, y0 = self.zoom_start
                    x1, y1 = event.xdata, event.ydata
                    if None not in (x0, y0, x1, y1):
                        ax = event.inaxes
                        self.zoom_rect = ax.add_patch(plt.Rectangle(
                            (min(x0, x1), min(y0, y1)),
                            abs(x1 - x0), abs(y1 - y0),
                            fill=False, edgecolor='gray', linestyle='--'
                        ))
                        self.canvas.draw_idle()
                elif self.pan_active and self.pan_start:
                    x0, y0 = self.pan_start
                    x1, y1 = event.xdata, event.ydata
                    if None not in (x0, y0, x1, y1):
                        dx = x0 - x1
                        dy = y0 - y1
                        axes = self.figure.get_axes()
                        for ax in axes:
                            xlim = ax.get_xlim()
                            ylim = ax.get_ylim()
                            ax.set_xlim(xlim[0] + dx, xlim[1] + dx)
                            # 只平移当前交互的子图的y轴
                            if ax == event.inaxes:
                                ax.set_ylim(ylim[0] + dy, ylim[1] + dy)
                        self.canvas.draw_idle()
                        self.pan_start = (event.xdata, event.ydata)
        
        def on_release(event):
            if self.zoom_active and self.zoom_start:
                self.zoom_active = False
                x0, y0 = self.zoom_start
                x1, y1 = event.xdata, event.ydata
                if None not in (x0, y0, x1, y1) and event.inaxes:
                    axes = self.figure.get_axes()
                    x_min, x_max = min(x0, x1), max(x0, x1)
                    # 如果范围太小，添加一个缓冲区
                    if abs(x_max - x_min) < 0.1:
                        x_center = (x_min + x_max) / 2
                        x_min = x_center - 0.5
                        x_max = x_center + 0.5
                    
                    for ax in axes:
                        ax.set_xlim(x_min, x_max)
                        if ax == event.inaxes:
                            y_min, y_max = min(y0, y1), max(y0, y1)
                            if abs(y_max - y_min) < 0.1:
                                y_center = (y_min + y_max) / 2
                                y_min = y_center - 0.5
                                y_max = y_center + 0.5
                            ax.set_ylim(y_min, y_max)
                    
                    if self.zoom_rect:
                        self.zoom_rect.remove()
                        self.zoom_rect = None
                    self.canvas.draw_idle()
            
            # 平移模式结束
            self.pan_active = False
            
            # 恢复标准光标
            self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))
        
        def on_button_press(event):
            if event.button == 3:  # 右键点击 - 复位所有子图
                axes = self.figure.get_axes()
                for ax in axes:
                    ax.set_xlim(0, len(data)-1)
                    ax.autoscale(axis='y')
                self.canvas.draw_idle()
        
        def on_double_click(event):
            # 双击 - 复位当前子图
            if event.inaxes:
                event.inaxes.set_xlim(0, len(data)-1)
                event.inaxes.autoscale(axis='y')
                self.canvas.draw_idle()
        
        # 绑定事件
        self.canvas.mpl_connect('button_press_event', on_press)
        self.canvas.mpl_connect('motion_notify_event', on_motion)
        self.canvas.mpl_connect('button_release_event', on_release)
        self.canvas.mpl_connect('button_press_event', on_button_press)
        self.canvas.mpl_connect('button_press_event', lambda event: on_double_click(event) if event.dblclick else None)
    
    def update_indicator_states(self):
        """从UI元素更新指标状态"""
        self.show_ma30 = self.ma30_check.isChecked()
        self.show_adx = self.adx_check.isChecked()
        self.show_ao = self.ao_check.isChecked()
        self.show_volume_amount = self.volume_amount_check.isChecked()
        self.show_stdbias = self.stdbias_check.isChecked()
        self.show_basictrend = self.basictrend_check.isChecked()
        self.show_industry_rank = self.industry_top10_check.isChecked()
        self.show_breakthrough = self.breakthrough_check.isChecked()
        self.show_breakthrough_markers = self.breakthrough_markers_check.isChecked()
        self.show_ma30_pullback = self.ma30_pullback_check.isChecked()
        self.show_startup_signals = self.startup_signals_check.isChecked()
    
    def plot_stock_data(self, stock_code, data):
        """绘制股票数据"""
        if data is None or len(data) == 0:
            return
        
        # 保存当前股票数据以便重绘
        self.current_stock_code = stock_code
        
        # 如果数据点超过750个，只显示最近750个交易日的数据
        # 注意：必须在计算tick_positions之前截断数据，否则会导致坐标轴刻度和数据不匹配
        if len(data) > 750:
            data = data.iloc[-750:]
            
        self.current_stock_data = data.copy()
        
        # 清除旧图表
        self.figure.clear()
        self._reset_crosshair_artists()
        
        # 计算子图数量
        num_subplots = 1  # 主K线图
        if self.show_adx:
            num_subplots += 1
        if self.show_ao:
            num_subplots += 1
        if self.show_volume_amount:
            num_subplots += 1
        if self.show_stdbias:
            num_subplots += 1
        if self.show_basictrend:
            num_subplots += 1
        # 移除行业前十子图计数，因为它只显示在主图背景中
        
        heights = self._calculate_subplot_heights(num_subplots)
        gs = self.figure.add_gridspec(num_subplots, 1, height_ratios=heights)
        
        # 创建主图
        ax1 = self.figure.add_subplot(gs[0])
        
        # 设置x轴刻度范围
        x_range = range(len(data))
        
        # 计算x轴刻度位置
        # 如果数据点超过50个，只显示约10个刻度
        if len(data) > 50:
            step = len(data) // 10
            tick_positions = range(0, len(data), step)
        else:
            tick_positions = range(len(data))
        tick_labels = [data.index[i].strftime('%Y-%m-%d') for i in tick_positions]
        
        # 获取最新数据
        last_date = data.index[-1]
        last_data = data.iloc[-1]
        
        # 准备信息文本
        stock_display_name = self.stock_code_to_name.get(stock_code)
        if stock_display_name and stock_display_name != stock_code:
            display_label = f"{stock_code}（{stock_display_name}）"
        else:
            display_label = stock_code

        text_info = [f"股票: {display_label}"]
        text_info.append(f"日期: {last_date.strftime('%Y-%m-%d')}")
        text_info.append(f"开盘: {last_data['开盘']:.2f}")
        text_info.append(f"最高: {last_data['最高']:.2f}")
        text_info.append(f"最低: {last_data['最低']:.2f}")
        text_info.append(f"收盘: {last_data['收盘']:.2f}")
        text_info.append(f"成交量: {last_data['成交量']/10000:.2f}万")
        text_info.append(f"成交额: {last_data['成交额']/100000000:.2f}亿")
        
        # 添加均线数据
        if self.show_ma30 and 'MA30' in data.columns:
            text_info.append(f"MA30: {last_data['MA30']:.2f}")
        
        # 添加其他技术指标数据
        if self.show_adx and 'ADX' in data.columns:
            text_info.append(f"ADX: {last_data['ADX']:.2f}")
            if 'DMP' in data.columns: text_info.append(f"DMP: {last_data['DMP']:.2f}")
            if 'DMN' in data.columns: text_info.append(f"DMN: {last_data['DMN']:.2f}")
        if self.show_stdbias and 'STDBIAS' in data.columns:
            text_info.append(f"STDBIAS: {last_data['STDBIAS']:.2f}")
        if self.show_basictrend and 'BASICTREND' in data.columns:
            text_info.append(f"BASICTREND: {last_data['BASICTREND']:.0f}")
        if self.show_industry_rank and 'INDUSTRY_RANK' in data.columns:
            rank = last_data['INDUSTRY_RANK']
            if rank > 0:  # 只有当有排名时才显示
                text_info.append(f"行业排名: {int(rank)}")
        if self.show_breakthrough and 'BREAKTHROUGH_MOMENTUM_STOP' in data.columns:
            text_info.append(f"突破动量止损: {data['BREAKTHROUGH_MOMENTUM_STOP'].iloc[-1]:.2f}")
        if self.show_volume_amount and '成交额' in data.columns:
            text_info.append(f"成交额: {last_data['成交额']/100000000:.2f}亿")
        
        # 添加启动突破策略信号信息
        if self.show_startup_signals:
            if '启动突破策略仓位状态' in data.columns:
                position_status = last_data['启动突破策略仓位状态']
                if position_status == 100:
                    text_info.append("仓位状态: 满仓")
                elif position_status == 50:
                    text_info.append("仓位状态: 半仓")
                else:
                    text_info.append("仓位状态: 空仓")
            
            if '启动突破策略持有时间' in data.columns and last_data['启动突破策略持有时间'] > 0:
                text_info.append(f"持有时间: {int(last_data['启动突破策略持有时间'])}天")
            
            if '启动突破策略收益率' in data.columns and last_data['启动突破策略收益率'] != 0:
                return_rate = last_data['启动突破策略收益率']
                text_info.append(f"当前收益率: {return_rate:.2f}%")
        
        # 在左上角添加文本框
        text_content = '\n'.join(text_info)
        ax1.text(0.01, 0.99, text_content,
                  transform=ax1.transAxes,
                  verticalalignment='top',
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                  fontsize=8)
        
        # 在主图中绘制行业排名前10的背景
        if self.show_industry_rank and 'INDUSTRY_RANK' in data.columns:
            # 寻找行业排名前10的区域并绘制背景
            start_idx = None
            for i in range(len(data)):
                try:
                    value = data['INDUSTRY_RANK'].iloc[i]
                    # 检查是否是前10的行业
                    if pd.notna(value) and value <= 10 and start_idx is None:
                        start_idx = i
                    # 检查区域是否结束
                    elif (pd.isna(value) or value > 10) and start_idx is not None:
                        # 绘制整个区域的背景
                        ax1.axvspan(start_idx-0.5, i-0.5, color='#FFEDA0', alpha=0.3, zorder=-10)
                        start_idx = None
                except Exception as e:
                    print(f"绘制行业排名背景出错: {e}")
            
            # 处理最后一个区域（如果存在）
            if start_idx is not None:
                ax1.axvspan(start_idx-0.5, len(data)-0.5, color='#FFEDA0', alpha=0.3, zorder=-10)
        
        # 准备K线数据
        ohlc_data = data[['开盘', '最高', '最低', '收盘', '成交量']].copy()
        if HAS_MPLFINANCE:
            ohlc_data.columns = ['open', 'high', 'low', 'close', 'volume']
        
        # 绘制K线图
        if HAS_MPLFINANCE:
            # 使用mplfinance绘制蜡烛图
            mpf.plot(ohlc_data, type='candle', style=self.custom_style, ax=ax1, warn_too_much_data=50000)
        else:
            # 没有mplfinance时，使用基础matplotlib绘制OHLC图表
            for i in range(len(data)):
                # 获取OHLC数据
                open_price = data['开盘'].iloc[i]
                high_price = data['最高'].iloc[i]
                low_price = data['最低'].iloc[i]
                close_price = data['收盘'].iloc[i]
                
                # 决定颜色（收盘价>开盘价为红色，否则为绿色）
                color = 'red' if close_price >= open_price else 'green'
                
                # 绘制K线实体
                ax1.plot([i, i], [low_price, high_price], color=color, linewidth=1)
                
                # 绘制开盘/收盘横线
                bar_width = 0.8
                if close_price >= open_price:
                    # 阳线
                    ax1.plot([i-bar_width/2, i+bar_width/2], [open_price, open_price], color=color, linewidth=1)
                    ax1.plot([i-bar_width/2, i+bar_width/2], [close_price, close_price], color=color, linewidth=1)
                    # 填充实体
                    ax1.fill_between([i-bar_width/2, i+bar_width/2], open_price, close_price, color=color)
                else:
                    # 阴线
                    ax1.plot([i-bar_width/2, i+bar_width/2], [open_price, open_price], color=color, linewidth=1)
                    ax1.plot([i-bar_width/2, i+bar_width/2], [close_price, close_price], color=color, linewidth=1)
                    # 填充实体
                    ax1.fill_between([i-bar_width/2, i+bar_width/2], open_price, close_price, color=color)
        
        # 绘制均线
        if self.show_ma30 and 'MA30' in data.columns:
            ax1.plot(range(len(data)), data['MA30'], label='MA30', linewidth=1, color='blue')
        
        # 在主图上添加突破动量止损折线图
        if self.show_breakthrough and 'BREAKTHROUGH_MOMENTUM_STOP' in data.columns:
            # 绘制突破动量止损线（这是一个价格水平）
            ax1.plot(range(len(data)), data['BREAKTHROUGH_MOMENTUM_STOP'], 
                     label='突破动量止损', 
                     color='purple', 
                     linestyle='--',
                     linewidth=1.5, 
                     zorder=5)
        
        # 在主图上显示突破标记（独立控制）
        if self.show_breakthrough_markers and 'BREAKTHROUGH_SIGNAL' in data.columns:
            for i in range(len(data)):
                try:
                    breakthrough_value = data['BREAKTHROUGH_SIGNAL'].iloc[i]
                    if not np.isnan(breakthrough_value) and breakthrough_value == 1:
                        # 在突破点显示红色三角标记
                        ax1.scatter(i, data['最高'].iloc[i], color='red', marker='^', s=50, zorder=6)
                except:
                    pass

        # 显示回踩MA30信号
        if self.show_ma30_pullback and '回踩MA30' in data.columns:
            pullback_series = data['回踩MA30'].fillna(0)
            pullback_indices = np.where(pullback_series.values > 0)[0]
            if pullback_indices.size > 0:
                for idx in pullback_indices:
                    price_marker = data['最低'].iloc[idx] * 0.99
                    ax1.text(idx, price_marker, 'B', color='red', fontsize=9, fontweight='bold',
                             ha='center', va='top', zorder=7)
        
        # 添加启动突破策略信号显示
        if self.show_startup_signals:
            # 显示买入信号 - 红色向上三角形
            if '启动突破策略信号' in data.columns:
                for i in range(len(data)):
                    try:
                        buy_signal = data['启动突破策略信号'].iloc[i]
                        if not np.isnan(buy_signal) and buy_signal == 1:
                            ax1.scatter(i, data['最低'].iloc[i] * 0.98, color='red', marker='^', s=80, zorder=7)
                    except:
                        pass
            
            # 显示减半信号 - 橙色圆形
            if '启动突破策略减半信号' in data.columns:
                for i in range(len(data)):
                    try:
                        half_signal = data['启动突破策略减半信号'].iloc[i]
                        if not np.isnan(half_signal) and half_signal == 1:
                            ax1.scatter(i, data['收盘'].iloc[i], color='orange', marker='o', s=80, zorder=7)
                    except:
                        pass
            
            # 显示清仓信号 - 绿色向下三角形
            if '启动突破策略清仓信号' in data.columns:
                for i in range(len(data)):
                    try:
                        sell_signal = data['启动突破策略清仓信号'].iloc[i]
                        if not np.isnan(sell_signal) and sell_signal == 1:
                            ax1.scatter(i, data['最高'].iloc[i] * 1.02, color='green', marker='v', s=80, zorder=7)
                    except:
                        pass
        
        # 从这里开始绘制其他指标的副图，只保留一处代码
        current_indicator = 1
        
        # 添加ADX指标
        if self.show_adx and 'ADX' in data.columns:
            ax_adx = self.figure.add_subplot(gs[current_indicator], sharex=ax1)
            ax_adx.plot(range(len(data)), data['ADX'], label='ADX', color='orange')
            if 'DMP' in data.columns: ax_adx.plot(range(len(data)), data['DMP'], label='DMP', color='red')
            if 'DMN' in data.columns: ax_adx.plot(range(len(data)), data['DMN'], label='DMN', color='green')
            
            # 在ADX副图上添加拐头向下标记（ADX > 40且ADX_CHANGE从1变为0）
            if 'ADX_CHANGE' in data.columns:
                for i in range(1, len(data)):
                    try:
                        current_adx = data['ADX'].iloc[i]
                        prev_adx_change = data['ADX_CHANGE'].iloc[i-1]
                        current_adx_change = data['ADX_CHANGE'].iloc[i]
                        
                        # 检查ADX拐头向下的条件：ADX > 40且ADX_CHANGE从1变为0
                        if (not np.isnan(current_adx) and current_adx > 40 and
                            not np.isnan(prev_adx_change) and prev_adx_change == 1 and
                            not np.isnan(current_adx_change) and current_adx_change == 0):
                            # 在ADX副图中对应ADX值位置显示绿色向下箭头
                            ax_adx.scatter(i, current_adx, 
                                         color='green', marker='v', s=80, zorder=8)
                    except:
                        pass
            
            ax_adx.set_ylabel('ADX/DM')
            ax_adx.legend(loc='upper left')
            ax_adx.grid(True, linestyle='--', alpha=0.3)
            ax_adx.set_xticks(tick_positions)
            if current_indicator < num_subplots - 1:
                ax_adx.set_xticklabels([])
            else:
                ax_adx.set_xticklabels(tick_labels, rotation=45, ha='right')
            current_indicator += 1
        
        # 添加AO指标
        if self.show_ao and 'AO' in data.columns:
            ax_ao = self.figure.add_subplot(gs[current_indicator], sharex=ax1)
            
            # 计算AO指标的颜色（上升红色，下降绿色，满足特定条件紫色）
            ao_values = data['AO'].values
            colors = []
            
            for i in range(len(ao_values)):
                # 默认颜色逻辑
                if i == 0:
                    color = 'red'
                else:
                    color = 'red' if ao_values[i] >= ao_values[i-1] else 'green'
                
                # 检查特殊条件：近120个交易日最高值且AO/CLOSE>0.2
                start_idx = max(0, i - 119)
                window_ao = ao_values[start_idx:i+1]
                
                if len(window_ao) > 0:
                    max_ao = np.max(window_ao)
                    # 如果当前值是近120日最高值且AO本身大于20则标记紫色
                    if ao_values[i] == max_ao and ao_values[i] > 20:
                        color = 'purple'
                
                colors.append(color)
            
            # 绘制AO柱状图
            ax_ao.bar(range(len(data)), data['AO'], color=colors, width=0.8, alpha=0.7)
            
            # 添加零轴线
            ax_ao.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=1)
            
            ax_ao.set_ylabel('AO')
            ax_ao.legend(['AO'], loc='upper left')
            ax_ao.grid(True, linestyle='--', alpha=0.3)
            ax_ao.set_xticks(tick_positions)
            if current_indicator < num_subplots - 1:
                ax_ao.set_xticklabels([])
            else:
                ax_ao.set_xticklabels(tick_labels, rotation=45, ha='right')
            current_indicator += 1
        
        # 添加成交额副图
        if self.show_volume_amount and '成交额' in data.columns:
            ax_volume = self.figure.add_subplot(gs[current_indicator], sharex=ax1)
            
            # 将成交额转换为亿元单位
            volume_amount = data['成交额'] / 100000000
            
            # 计算颜色（根据涨跌）
            colors = []
            for i in range(len(data)):
                if data['收盘'].iloc[i] >= data['开盘'].iloc[i]:
                    colors.append('red')  # 上涨用红色
                else:
                    colors.append('green')  # 下跌用绿色
            
            # 绘制成交额柱状图
            ax_volume.bar(range(len(data)), volume_amount, color=colors, width=0.8, alpha=0.7)
            
            ax_volume.set_ylabel('成交额(亿)')
            ax_volume.legend(['成交额'], loc='upper left')
            ax_volume.grid(True, linestyle='--', alpha=0.3)
            ax_volume.set_xticks(tick_positions)
            if current_indicator < num_subplots - 1:
                ax_volume.set_xticklabels([])
            else:
                ax_volume.set_xticklabels(tick_labels, rotation=45, ha='right')
            current_indicator += 1
        
        # 添加STDBIAS指标
        if self.show_stdbias and 'STDBIAS' in data.columns:
            ax_stdbias = self.figure.add_subplot(gs[current_indicator], sharex=ax1)
            ax_stdbias.plot(range(len(data)), data['STDBIAS'], label='STDBIAS', color='orange')
            ax_stdbias.set_ylabel('STDBIAS')
            ax_stdbias.legend(loc='upper left')
            ax_stdbias.grid(True, linestyle='--', alpha=0.3)
            ax_stdbias.set_xticks(tick_positions)
            if current_indicator < num_subplots - 1:
                ax_stdbias.set_xticklabels([])
            else:
                ax_stdbias.set_xticklabels(tick_labels, rotation=45, ha='right')
            current_indicator += 1
        
        # 添加BASICTREND指标
        if self.show_basictrend and 'BASICTREND' in data.columns:
            ax_basictrend = self.figure.add_subplot(gs[current_indicator], sharex=ax1)
            ax_basictrend.plot(range(len(data)), data['BASICTREND'], label='基础趋势', color='brown', drawstyle='steps-post')
            ax_basictrend.set_ylabel('基础趋势')
            ax_basictrend.set_yticks([0, 1])
            ax_basictrend.legend(loc='upper left')
            ax_basictrend.grid(True, linestyle='--', alpha=0.3)
            ax_basictrend.set_xticks(tick_positions)
            if current_indicator < num_subplots - 1:
                ax_basictrend.set_xticklabels([])
            else:
                ax_basictrend.set_xticklabels(tick_labels, rotation=45, ha='right')
            current_indicator += 1
        
        # 设置x轴刻度
        ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
        
        # 设置标题
        self.figure.suptitle(f'股票代码: {stock_code}', y=0.95)
        
        # 添加网格
        ax1.grid(True, linestyle='--', alpha=0.3)
        
        # 图例已隐藏 - 不显示标签信息框
        # ax1.legend(loc='upper left')
        
        # 刷新图表
        self.canvas.draw_idle()
        
        # 设置图表交互事件
        self.setup_chart_events(data)

    def setup_chart_events(self, data):
        """设置图表事件处理"""
        def on_press(event):
            if event.inaxes:
                if event.button == 1:  # 左键拖动
                    if self.zoom_in_btn.isChecked():  # 放大模式
                        self.zoom_active = True
                        self.pan_active = False
                        self.zoom_start = (event.xdata, event.ydata)
                        if self.zoom_rect:
                            self.zoom_rect.remove()
                            self.zoom_rect = None
                    elif self.pan_btn.isChecked():  # 平移模式
                        self.pan_active = True
                        self.zoom_active = False
                        self.pan_start = (event.xdata, event.ydata)
                elif event.button == 2:  # 中键拖动 - 平移
                    self.pan_active = True
                    self.zoom_active = False
                    self.pan_start = (event.xdata, event.ydata)
                    self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.OpenHandCursor))

        def on_motion(event):
            if event.inaxes:
                # 十字线显示（只在非拖动状态下）
                if not self.zoom_active and not self.pan_active:
                    # 性能优化：检查位置是否有显著变化
                    pixel_pos = (
                        int(event.x) if event.x is not None else None,
                        int(event.y) if event.y is not None else None,
                    )
                    if self.last_crosshair_pos != pixel_pos:
                        if event.xdata is None or event.ydata is None:
                            self.clear_crosshair()
                        else:
                            self.draw_crosshair(event.xdata, event.ydata, event.inaxes)
                        self.canvas.draw_idle()
                        self.last_crosshair_pos = pixel_pos
                
                if self.zoom_active and self.zoom_start:
                    if self.zoom_rect:
                        self.zoom_rect.remove()
                    x0, y0 = self.zoom_start
                    x1, y1 = event.xdata, event.ydata
                    if None not in (x0, y0, x1, y1):
                        ax = event.inaxes
                        self.zoom_rect = ax.add_patch(plt.Rectangle(
                            (min(x0, x1), min(y0, y1)),
                            abs(x1 - x0), abs(y1 - y0),
                            fill=False, edgecolor='gray', linestyle='--'
                        ))
                        self.canvas.draw_idle()
                elif self.pan_active and self.pan_start:
                    x0, y0 = self.pan_start
                    x1, y1 = event.xdata, event.ydata
                    if None not in (x0, y0, x1, y1):
                        dx = x0 - x1
                        dy = y0 - y1
                        axes = self.figure.get_axes()
                        for ax in axes:
                            xlim = ax.get_xlim()
                            ylim = ax.get_ylim()
                            ax.set_xlim(xlim[0] + dx, xlim[1] + dx)
                            # 只平移当前交互的子图的y轴
                            if ax == event.inaxes:
                                ax.set_ylim(ylim[0] + dy, ylim[1] + dy)
                        self.canvas.draw_idle()
                        self.pan_start = (event.xdata, event.ydata)
            else:
                # 鼠标离开图表区域时清除十字线
                if self.last_crosshair_pos is not None:
                    self.clear_crosshair()
                    self.canvas.draw_idle()
                    self.last_crosshair_pos = None
        
        def on_release(event):
            if self.zoom_active and self.zoom_start:
                self.zoom_active = False
                x0, y0 = self.zoom_start
                x1, y1 = event.xdata, event.ydata
                if None not in (x0, y0, x1, y1) and event.inaxes:
                    axes = self.figure.get_axes()
                    x_min, x_max = min(x0, x1), max(x0, x1)
                    # 如果范围太小，添加一个缓冲区
                    if abs(x_max - x_min) < 0.1:
                        x_center = (x_min + x_max) / 2
                        x_min = x_center - 0.5
                        x_max = x_center + 0.5
                    
                    for ax in axes:
                        ax.set_xlim(x_min, x_max)
                        if ax == event.inaxes:
                            y_min, y_max = min(y0, y1), max(y0, y1)
                            if abs(y_max - y_min) < 0.1:
                                y_center = (y_min + y_max) / 2
                                y_min = y_center - 0.5
                                y_max = y_center + 0.5
                            ax.set_ylim(y_min, y_max)
                    
                    if self.zoom_rect:
                        self.zoom_rect.remove()
                        self.zoom_rect = None
                    self.canvas.draw_idle()
            
            # 平移模式结束
            self.pan_active = False
            
            # 恢复标准光标
            self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))
        
        def on_button_press(event):
            if event.button == 3:  # 右键点击 - 复位所有子图
                axes = self.figure.get_axes()
                for ax in axes:
                    ax.set_xlim(0, len(data)-1)
                    ax.autoscale(axis='y')
                self.canvas.draw_idle()
        
        def on_double_click(event):
            # 双击 - 复位当前子图
            if event.inaxes:
                event.inaxes.set_xlim(0, len(data)-1)
                event.inaxes.autoscale(axis='y')
                self.canvas.draw_idle()
        
        # 绑定事件
        self.canvas.mpl_disconnect('all')  # 断开所有旧的连接
        self.canvas.mpl_connect('button_press_event', on_press)
        self.canvas.mpl_connect('motion_notify_event', on_motion)
        self.canvas.mpl_connect('button_release_event', on_release)
        self.canvas.mpl_connect('button_press_event', on_button_press)
        self.canvas.mpl_connect('button_press_event', lambda event: on_double_click(event) if event.dblclick else None)
    
    def activate_zoom_mode(self):
        """激活放大模式"""
        # 重置其他按钮状态
        self.pan_btn.setChecked(False)
        
        # 如果当前没有图表数据，直接返回
        if not hasattr(self, 'current_stock_data') or self.current_stock_data is None:
            return
        
        # 设置鼠标光标为十字形
        self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.CrossCursor))
        
        # 如果用户再次点击放大按钮，则关闭放大模式
        if not self.zoom_in_btn.isChecked():
            self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))

    def activate_pan_mode(self):
        """激活平移模式"""
        # 重置其他按钮状态
        self.zoom_in_btn.setChecked(False)
        
        # 如果当前没有图表数据，直接返回
        if not hasattr(self, 'current_stock_data') or self.current_stock_data is None:
            return
        
        # 设置鼠标光标为手形
        self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.OpenHandCursor))
        
        # 如果用户再次点击平移按钮，则关闭平移模式
        if not self.pan_btn.isChecked():
            self.canvas.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))

    def zoom_out_chart(self):
        """缩小图表"""
        # 如果当前没有图表数据，直接返回
        if not hasattr(self, 'current_stock_data') or self.current_stock_data is None:
            return
        
        # 获取所有子图
        axes = self.figure.get_axes()
        
        # 对每个子图执行缩小操作
        for ax in axes:
            # 获取当前x轴范围
            xmin, xmax = ax.get_xlim()
            xrange = xmax - xmin
            
            # 扩大范围20%
            center = (xmin + xmax) / 2
            new_xmin = center - xrange * 0.6
            new_xmax = center + xrange * 0.6
            
            # 确保范围不超出数据
            new_xmin = max(0, new_xmin)
            new_xmax = min(len(self.current_stock_data)-1, new_xmax)
            
            # 设置新范围
            ax.set_xlim(new_xmin, new_xmax)
            
            # 同样处理y轴
            ymin, ymax = ax.get_ylim()
            yrange = ymax - ymin
            center = (ymin + ymax) / 2
            new_ymin = center - yrange * 0.6
            new_ymax = center + yrange * 0.6
            ax.set_ylim(new_ymin, new_ymax)
        
        # 更新图表
        self.canvas.draw_idle()

    def reset_chart(self):
        """复位图表"""
        # 如果当前没有图表数据，直接返回
        if not hasattr(self, 'current_stock_data') or self.current_stock_data is None:
            return
        
        # 获取所有子图
        axes = self.figure.get_axes()
        
        # 对每个子图执行复位操作
        for ax in axes:
            ax.set_xlim(0, len(self.current_stock_data)-1)
            ax.autoscale(axis='y')
        
        # 更新图表
        self.canvas.draw_idle()
    
    def _reset_crosshair_artists(self):
        """重置十字线绘制对象缓存"""
        self.crosshair_vlines.clear()
        self.crosshair_hlines.clear()
        self.crosshair_text = None
        self.last_crosshair_index = None
        self.last_crosshair_pos = None
    
    def toggle_crosshair(self):
        """切换十字线显示"""
        self.crosshair_enabled = self.crosshair_btn.isChecked()
        if not self.crosshair_enabled:
            # 关闭十字线时清除当前显示的十字线
            self.clear_crosshair()
            self.canvas.draw_idle()
    
    def draw_crosshair(self, x, y, inaxes=None):
        """绘制十字线"""
        if not self.crosshair_enabled or not hasattr(self, 'current_stock_data'):
            return
        
        if x is None or y is None or inaxes is None:
            self.clear_crosshair()
            return
            
        axes = self.figure.get_axes()
        if not axes:
            return
            
        try:
            # 在所有子图上更新垂直线
            for ax in axes:
                vline = self.crosshair_vlines.get(ax)
                if vline is None or vline.axes is not ax:
                    vline = ax.axvline(x, color='gray', linestyle='--', alpha=0.7, zorder=100)
                    self.crosshair_vlines[ax] = vline
                vline.set_xdata([x, x])
                xlim = ax.get_xlim()
                vline.set_visible(xlim[0] <= x <= xlim[1])
            
            # 隐藏非当前子图的水平线
            for ax, hline in list(self.crosshair_hlines.items()):
                if ax is not inaxes and hline.get_visible():
                    hline.set_visible(False)
            
            # 更新当前子图的水平线
            ylim = inaxes.get_ylim()
            hline = self.crosshair_hlines.get(inaxes)
            if hline is None or hline.axes is not inaxes:
                hline = inaxes.axhline(y, color='gray', linestyle='--', alpha=0.7, zorder=100)
                self.crosshair_hlines[inaxes] = hline
            hline.set_ydata([y, y])
            hline.set_visible(ylim[0] <= y <= ylim[1])
            
            # 显示十字线位置的数据
            self.show_crosshair_data(x, y, inaxes)
            
        except Exception as e:
            print(f"绘制十字线错误: {e}")
    
    def clear_crosshair(self):
        """清除十字线"""
        for line in self.crosshair_vlines.values():
            try:
                line.set_visible(False)
            except Exception:
                pass
        for line in self.crosshair_hlines.values():
            try:
                line.set_visible(False)
            except Exception:
                pass
        
        if self.crosshair_text:
            try:
                self.crosshair_text.set_visible(False)
            except Exception:
                pass
        self.last_crosshair_index = None
        self.last_crosshair_pos = None
    
    def show_crosshair_data(self, x, y, inaxes):
        """显示十字线位置的数据"""
        if not hasattr(self, 'current_stock_data') or self.current_stock_data is None:
            return
            
        try:
            data = self.current_stock_data
            x_int = int(round(x))
            
            # 检查x坐标是否在数据范围内
            if 0 <= x_int < len(data):
                date_str = data.index[x_int].strftime('%Y-%m-%d')
                row_data = data.iloc[x_int]
                
                # 仅在数据索引变化或文本不存在时重建文本内容
                if self.last_crosshair_index != x_int or self.crosshair_text is None:
                    info_lines = [
                        f"日期: {date_str}",
                        f"开盘: {row_data['开盘']:.2f}",
                        f"最高: {row_data['最高']:.2f}",
                        f"最低: {row_data['最低']:.2f}",
                        f"收盘: {row_data['收盘']:.2f}",
                        f"成交额: {row_data['成交额']/100000000:.2f}亿",
                    ]
                    
                    # 添加技术指标信息
                    if self.show_ma30 and 'MA30' in data.columns:
                        info_lines.append(f"MA30: {row_data['MA30']:.2f}")
                    if self.show_ma30_pullback and '回踩MA30' in data.columns:
                        pullback_val = row_data['回踩MA30']
                        if pd.notna(pullback_val):
                            info_lines.append(f"回踩MA30: {pullback_val:.2f}")
                    if self.show_adx and 'ADX' in data.columns:
                        info_lines.append(f"ADX: {row_data['ADX']:.2f}")
                    if self.show_ao and 'AO' in data.columns:
                        info_lines.append(f"AO: {row_data['AO']:.2f}")
                    if self.show_stdbias and 'STDBIAS' in data.columns:
                        info_lines.append(f"STDBIAS: {row_data['STDBIAS']:.2f}")
                        
                    info_text = '\n'.join(info_lines)
                    main_ax = self.figure.get_axes()[0]  # 主图
                    
                    if self.crosshair_text is None or self.crosshair_text.axes is not main_ax:
                        self.crosshair_text = main_ax.text(
                            0.99,
                            0.99,
                            info_text,
                            transform=main_ax.transAxes,
                            verticalalignment='top',
                            horizontalalignment='right',
                            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
                            fontsize=8,
                            zorder=101,
                        )
                    else:
                        self.crosshair_text.set_text(info_text)
                    
                    self.last_crosshair_index = x_int
                
                if self.crosshair_text:
                    self.crosshair_text.set_visible(True)
            else:
                if self.crosshair_text:
                    self.crosshair_text.set_visible(False)
                self.last_crosshair_index = None
                
        except Exception as e:
            print(f"显示十字线数据错误: {e}")

    def save_chart(self):
        """保存图表为图片"""
        # 如果当前没有图表数据，直接返回
        if not hasattr(self, 'current_stock_code') or self.current_stock_code is None:
            return
        
        # 获取保存路径
        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "保存图表", 
            f"{self.current_stock_code}_{datetime.now().strftime('%Y%m%d')}.png",
            "PNG文件 (*.png);;JPEG文件 (*.jpg);;PDF文件 (*.pdf)"
        )
        
        if file_path:
            # 保存图表
            self.figure.savefig(file_path, dpi=300, bbox_inches='tight')
            QMessageBox.information(self, "保存成功", f"图表已保存到: {file_path}")

    def show_indicator_list(self):
        """显示指标列表对话框"""
        # 检查是否有当前股票数据
        if not hasattr(self, 'current_stock_code') or not hasattr(self, 'current_stock_data'):
            QMessageBox.warning(self, "提示", "请先查询股票数据")
            return
        
        if self.current_stock_data is None or len(self.current_stock_data) == 0:
            QMessageBox.warning(self, "提示", "当前没有股票数据")
            return
        
        try:
            # 创建并显示指标列表对话框
            dialog = IndicatorListDialog(self, self.current_stock_code, self.current_stock_data)
            dialog.exec()
        except Exception as e:
            QMessageBox.critical(self, "错误", f"显示指标列表时出现错误:\n{str(e)}")

    def resizeEvent(self, event):
        """处理窗口大小变化事件"""
        super().resizeEvent(event)
        
        # 检查副图高度
        if hasattr(self, 'figure') and self.figure.get_axes():
            axes = self.figure.get_axes()
            if len(axes) > 1:
                # 获取每个子图的高度（像素）
                bbox = self.figure.get_window_extent().transformed(self.figure.dpi_scale_trans.inverted())
                fig_height = bbox.height * self.figure.dpi
                
                # 计算每个副图的近似高度
                subplot_height = fig_height / len(axes)
                
                # 如果副图高度小于最小值，可以调整图表大小
                if subplot_height < self.subplot_min_height:
                    QtCore.QTimer.singleShot(100, self.redraw_chart)
        
        # 当窗口大小变化时，重新绘制图表以适应新尺寸
        if hasattr(self, 'current_stock_data') and self.current_stock_data is not None:
            # 不立即重绘，而是通过计时器延迟执行，避免频繁重绘
            QtCore.QTimer.singleShot(100, self.redraw_chart)

    def redraw_chart(self):
        """重新绘制当前图表以适应窗口大小"""
        if hasattr(self, 'current_stock_code') and hasattr(self, 'current_stock_data'):
            # 保存当前图表的可见范围
            axes = self.figure.get_axes()
            if axes:
                xlims = [ax.get_xlim() for ax in axes]
                ylims = [ax.get_ylim() for ax in axes]
                
                # 重新绘制图表
                self.plot_stock_data(self.current_stock_code, self.current_stock_data)
                
                # 恢复原来的可见范围
                new_axes = self.figure.get_axes()
                for i, ax in enumerate(new_axes):
                    if i < len(xlims):
                        ax.set_xlim(xlims[i])
                        ax.set_ylim(ylims[i])
                self.canvas.draw_idle()

    def run(self):
        """运行应用"""
        self.show()

# 使用示例
if __name__ == "__main__":
    # 确保Qt正确处理高DPI
    os.environ["QT_AUTO_SCREEN_SCALE_FACTOR"] = "1"

    app = QApplication(sys.argv)

    # 设置全局字体大小比例
    font = app.font()
    font.setPointSize(10)  # 适中的默认字体大小
    app.setFont(font)

    # 尝试从配置文件获取数据路径，与 update_indicators.py 保持一致
    data_path = None
    try:
        # 假设 config.py 位于相对于 utils 目录的 ../config/
        # 需要将总量策略目录添加到 sys.path 才能正确导入
        current_script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(current_script_dir, '..')) # 获取总量策略目录
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from config.config import Config
        config = Config()
        # 检查是否有环境变量覆盖
        env_data_path = os.environ.get('DATA_PATH')
        if env_data_path:
             data_path = env_data_path
             print(f"使用环境变量中的数据路径: {data_path}")
        else:
             data_path = config.DATA_PATH
             print(f"使用配置文件中的数据路径: {data_path}")

    except ImportError:
        print("错误: 无法从 'config.config' 导入 Config 类。")
        print("请确保 config.py 存在于 '总量策略/config/' 目录下。")
        # 提供一个基于脚本位置的备用路径猜测
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # 猜测数据目录在 `总量策略` 目录的父目录下的 `data` 文件夹
        fallback_path = os.path.abspath(os.path.join(script_dir, '..', '..', 'data'))
        print(f"将尝试使用备用路径: {fallback_path}")
        data_path = fallback_path

    except Exception as e:
         print(f"加载配置时出错: {e}")
         # 备用路径
         script_dir = os.path.dirname(os.path.abspath(__file__))
         fallback_path = os.path.abspath(os.path.join(script_dir, '..', '..', 'data'))
         print(f"将尝试使用备用路径: {fallback_path}")
         data_path = fallback_path

    # 检查最终获取的路径是否存在
    if data_path is None or not os.path.exists(data_path):
         print(f"错误: 最终确定的数据路径 '{data_path}' 不存在或无法访问。")
         print("请检查环境变量 DATA_PATH 或 config.py 中的设置。")
         # 可以选择在这里退出或让 StockViewer 初始化失败
         sys.exit(1) # 退出程序，因为没有有效路径

    viewer = StockViewer(data_path)
    viewer.run()
    sys.exit(app.exec()) 
