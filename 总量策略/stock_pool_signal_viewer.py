import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import traceback
import concurrent.futures
from typing import Dict, List, Optional, Any
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from font_config import ensure_chinese_font

# 配置matplotlib中文字体
ensure_chinese_font(matplotlib)

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QComboBox, QPushButton, QTextEdit, QGroupBox, QWidget,
    QTableWidget, QTableWidgetItem, QMessageBox, QSplitter, QCheckBox,
    QListWidget, QListWidgetItem, QProgressDialog, QFileDialog, QGridLayout, 
    QDialog, QHeaderView, QTabWidget, QSpinBox, QDoubleSpinBox
)
from PyQt6.QtCore import Qt, pyqtSignal, QTimer, QThread, pyqtSlot
from PyQt6.QtGui import QColor

# Import from existing modules
try:
    from utils.technical_indicators import TechnicalIndicators
    from conditional_stock_selection_ui import BacktestSystem, ConditionalStockSelectionUI, logger
    technical_indicators_available = True
except ImportError:
    technical_indicators_available = False
    logging.warning("无法导入技术指标模块，部分功能可能不可用")


class StockPool:
    """股票池数据模型"""
    def __init__(self, name: str, stocks: List[str], description: str = ""):
        self.name = name
        self.stocks = stocks  # 股票代码列表
        self.description = description
        self.created_at = datetime.now()
        self.updated_at = datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'stocks': self.stocks,
            'description': self.description,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'StockPool':
        pool = cls(data['name'], data['stocks'], data.get('description', ''))
        pool.created_at = datetime.fromisoformat(data.get('created_at', datetime.now().isoformat()))
        pool.updated_at = datetime.fromisoformat(data.get('updated_at', datetime.now().isoformat()))
        return pool


class StockPoolManager:
    """股票池管理器"""
    def __init__(self, config_file: str = "stock_pools_config.json"):
        self.config_file = config_file
        self.pools: Dict[str, StockPool] = {}
        self.load_pools()
    
    def create_pool(self, name: str, stocks: List[str], description: str = "") -> bool:
        """创建新的股票池"""
        if name in self.pools:
            return False
        
        self.pools[name] = StockPool(name, stocks, description)
        self.save_pools()
        return True
    
    def update_pool(self, name: str, stocks: List[str], description: str = "") -> bool:
        """更新股票池"""
        if name not in self.pools:
            return False
        
        self.pools[name].stocks = stocks
        self.pools[name].description = description
        self.pools[name].updated_at = datetime.now()
        self.save_pools()
        return True
    
    def delete_pool(self, name: str) -> bool:
        """删除股票池"""
        if name not in self.pools:
            return False
        
        del self.pools[name]
        self.save_pools()
        return True
    
    def get_pool(self, name: str) -> Optional[StockPool]:
        """获取股票池"""
        return self.pools.get(name)
    
    def get_pool_names(self) -> List[str]:
        """获取所有股票池名称"""
        return list(self.pools.keys())
    
    def save_pools(self):
        """保存股票池配置到文件"""
        try:
            data = {name: pool.to_dict() for name, pool in self.pools.items()}
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存股票池配置失败: {e}")
    
    def load_pools(self):
        """从文件加载股票池配置"""
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                for name, pool_data in data.items():
                    self.pools[name] = StockPool.from_dict(pool_data)
        except Exception as e:
            logger.error(f"加载股票池配置失败: {e}")


class TimeSeriesChart(QWidget):
    """时序图组件"""
    def __init__(self):
        super().__init__()
        self.figure = Figure(figsize=(10, 6))
        self.canvas = FigureCanvas(self.figure)
        
        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)
        
        self.ax = self.figure.add_subplot(111)
        
        # 确保中文显示正常
        self.current_indicator = "BASICTREND"
        self.ax.set_title(f"{self.current_indicator}信号累计统计 (近500个交易日)", fontsize=12)
        self.ax.set_xlabel("日期", fontsize=10)
        self.ax.set_ylabel("信号数量", fontsize=10)
        self.ax.grid(True, alpha=0.3)
        
        # 初始显示
        self.ax.text(0.5, 0.5, "等待数据加载...", transform=self.ax.transAxes, 
                    ha='center', va='center', fontsize=14)
        self.canvas.draw()
        
    def update_chart(self, signal_stats: Dict[str, int], indicator_name: str = None):
        """更新时序图"""
        try:
            if indicator_name:
                self.current_indicator = indicator_name
            
            self.ax.clear()
            
            if not signal_stats:
                self.ax.text(0.5, 0.5, "暂无数据", transform=self.ax.transAxes, 
                            ha='center', va='center', fontsize=14)
                self.ax.set_title(f"{self.current_indicator}信号累计统计 (近500个交易日)", fontsize=12)
                self.ax.set_xlabel("日期", fontsize=10)
                self.ax.set_ylabel("信号为1的股票数量", fontsize=10)
                self.ax.grid(True, alpha=0.3)
                self.canvas.draw()
                return
            
            # 按日期排序数据
            sorted_items = sorted(signal_stats.items(), key=lambda x: x[0])
            dates = [item[0] for item in sorted_items]
            counts = [item[1] for item in sorted_items]
            
            if len(dates) == 0:
                self.ax.text(0.5, 0.5, "无有效数据", transform=self.ax.transAxes, 
                            ha='center', va='center', fontsize=14)
                self.canvas.draw()
                return
            
            # 转换日期字符串为datetime对象
            date_objects = []
            valid_counts = []
            for i, d in enumerate(dates):
                try:
                    date_obj = datetime.strptime(d, '%Y-%m-%d')
                    date_objects.append(date_obj)
                    valid_counts.append(counts[i])
                except ValueError:
                    continue  # 跳过无效日期
            
            if len(date_objects) == 0:
                self.ax.text(0.5, 0.5, "日期格式无效", transform=self.ax.transAxes, 
                            ha='center', va='center', fontsize=14)
                self.canvas.draw()
                return
            
            # 绘制图表 (移除数据点标记，只保留连线)
            self.ax.plot(date_objects, valid_counts, linewidth=2, color='blue')
            self.ax.set_title(f"{self.current_indicator}信号累计统计 (近500个交易日)", fontsize=12)
            self.ax.set_xlabel("日期", fontsize=10)
            self.ax.set_ylabel("信号为1的股票数量", fontsize=10)
            self.ax.grid(True, alpha=0.3)
            
            # 设置x轴日期格式 - 优化显示
            import matplotlib.dates as mdates
            
            # 根据数据点数量调整格式
            num_points = len(date_objects)
            if num_points > 200:
                # 数据点很多时，只显示月份，每月标记
                self.ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
                self.ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
            elif num_points > 100:
                # 数据点多时，显示月份，每月标记
                self.ax.xaxis.set_major_formatter(mdates.DateFormatter('%m月'))
                self.ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
            elif num_points > 30:
                # 中等数据量，显示月-日，每周标记
                self.ax.xaxis.set_major_formatter(mdates.DateFormatter('%m月%d日'))
                self.ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
            else:
                # 数据点少时，显示月-日
                self.ax.xaxis.set_major_formatter(mdates.DateFormatter('%m月%d日'))
                self.ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
            
            # 设置x轴标签旋转角度更小，更美观
            self.figure.autofmt_xdate(rotation=30)
            
            # 调整布局
            self.figure.tight_layout()
            self.canvas.draw()
            
        except Exception as e:
            # 如果绘图出错，显示错误信息
            self.ax.clear()
            self.ax.text(0.5, 0.5, f"绘图出错: {str(e)}", transform=self.ax.transAxes, 
                        ha='center', va='center', fontsize=12, color='red')
            self.canvas.draw()
            logger.error(f"更新图表时出错: {e}")
            import traceback
            traceback.print_exc()


class SignalDetectionWorker(QThread):
    """信号检测工作线程"""
    progress_updated = pyqtSignal(int)
    result_ready = pyqtSignal(str, dict)  # stock_code, signals
    finished = pyqtSignal()
    error_occurred = pyqtSignal(str)
    timeseries_data_ready = pyqtSignal(dict)  # 时序统计数据
    
    def __init__(self, backtest_system: BacktestSystem, stocks: List[str], target_date: str, fast_mode: bool = True, selected_indicator: str = 'BASICTREND'):
        super().__init__()
        self.backtest_system = backtest_system
        self.stocks = stocks
        self.target_date = target_date
        self.fast_mode = fast_mode
        self.selected_indicator = selected_indicator  # 新增：选择的指标
        self.results = {}
        self.timeseries_stats = {}
        self.stock_data_cache = {}  # 缓存股票数据
    
    def run(self):
        """执行信号检测"""
        try:
            # 预加载和缓存所有股票数据
            self.preload_stock_data()
            
            # 计算时序统计数据（使用缓存的数据）
            self.calculate_timeseries_stats()
            
            # 使用并发处理当日信号检测（使用缓存的数据）
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                # 提交所有任务
                future_to_stock = {
                    executor.submit(self.process_single_stock, stock_code): stock_code 
                    for stock_code in self.stocks
                }
                
                completed = 0
                total_stocks = len(self.stocks)
                
                # 处理完成的任务
                for future in concurrent.futures.as_completed(future_to_stock):
                    stock_code = future_to_stock[future]
                    try:
                        signals = future.result()
                        if signals:
                            self.result_ready.emit(stock_code, signals)
                    except Exception as e:
                        logger.error(f"处理股票 {stock_code} 时出错: {e}")
                    
                    completed += 1
                    progress = 70 + int(completed * 30 / total_stocks)  # 前70%用于数据加载和时序计算
                    self.progress_updated.emit(progress)
            
            # 发送时序统计数据
            self.timeseries_data_ready.emit(self.timeseries_stats)
            
            self.finished.emit()
            
        except Exception as e:
            self.error_occurred.emit(str(e))
    
    def preload_stock_data(self):
        """预加载所有股票数据并缓存"""
        total_stocks = len(self.stocks)
        for i, stock_code in enumerate(self.stocks):
            try:
                stock_data = self.backtest_system.load_stock_data(stock_code)
                if stock_data is not None and not stock_data.empty:
                    # 计算技术指标
                    if technical_indicators_available:
                        stock_data = TechnicalIndicators.calculate_all(stock_data)
                    
                    # 优化日期处理
                    if '日期' in stock_data.columns:
                        # 将日期列转换为Datetime索引
                        try:
                            stock_data['日期'] = pd.to_datetime(stock_data['日期'])
                            stock_data.set_index('日期', inplace=True)
                        except Exception as e:
                            logger.warning(f"转换日期索引失败 {stock_code}: {e}")
                    elif not isinstance(stock_data.index, pd.DatetimeIndex):
                        try:
                            stock_data.index = pd.to_datetime(stock_data.index)
                        except Exception as e:
                            logger.warning(f"转换索引为日期类型失败 {stock_code}: {e}")
                    
                    self.stock_data_cache[stock_code] = stock_data
                
                # 更新预加载进度
                if i % 5 == 0:  # 每5只股票更新一次进度
                    progress = int(i * 30 / total_stocks)  # 预加载厃30%进度
                    self.progress_updated.emit(progress)
                    
            except Exception as e:
                logger.warning(f"预加载股票数据失败 {stock_code}: {e}")
                continue
    
    def process_single_stock(self, stock_code: str) -> Optional[Dict[str, Any]]:
        """处理单只股票的信号检测（使用缓存数据）"""
        try:
            # 从缓存获取数据
            stock_data = self.stock_data_cache.get(stock_code)
            if stock_data is None or stock_data.empty:
                return None
            
            # 获取当日数据（使用日期索引）
            try:
                if isinstance(stock_data.index, pd.DatetimeIndex):
                    target_date_dt = pd.to_datetime(self.target_date)
                    target_data = stock_data.loc[target_date_dt:target_date_dt]
                else:
                    target_data = stock_data.loc[self.target_date:self.target_date]
            except Exception as e:
                target_data = pd.DataFrame()
            
            if target_data.empty:
                # 尝试获取最新数据
                target_data = stock_data.tail(1)
                if target_data.empty:
                    return None
            
            # 提取关键信号
            signals = self.extract_signals(target_data.iloc[-1], stock_data)
            return signals
            
        except Exception as e:
            logger.error(f"处理股票 {stock_code} 时出错: {e}")
            return None
    
    def calculate_timeseries_stats(self):
        """计算过去500个交易日的时序统计数据（优化版）"""
        try:
            # 计算足够的日期范围以包含500个交易日
            end_date = datetime.strptime(self.target_date, '%Y-%m-%d')
            start_date = end_date - timedelta(days=800)  # 取更多天数确保有足够的交易日
            
            # 生成工作日日期范围，跳过周末
            all_trading_days = pd.date_range(start=start_date, end=end_date, freq='B')  # 'B' = 工作日
            
            # 只取最近的500个交易日
            date_range = all_trading_days[-500:] if len(all_trading_days) > 500 else all_trading_days
            
            # 使用所有500个交易日进行完整分析
            selected_dates = date_range
            
            # 初始化所有日期的统计为0
            self.timeseries_stats = {}
            for date in selected_dates:
                date_str = date.strftime('%Y-%m-%d')
                self.timeseries_stats[date_str] = 0
            
            # 优化的算法：先循环股票，再向量化处理日期
            progress_step = 40 / len(self.stock_data_cache) if self.stock_data_cache else 1
            
            for i, (stock_code, stock_data) in enumerate(self.stock_data_cache.items()):
                try:
                    if self.selected_indicator not in stock_data.columns:
                        continue
                    
                    # 确保股票数据的索引是DatetimeIndex
                    if not isinstance(stock_data.index, pd.DatetimeIndex):
                        continue
                    
                    # 筛选指定日期范围内的数据
                    mask = stock_data.index.isin(selected_dates)
                    filtered_data = stock_data[mask]
                    
                    if not filtered_data.empty:
                        # 使用向量化操作统计指标=1的数据
                        indicator_signals = filtered_data[filtered_data[self.selected_indicator] == 1]
                        
                        # 将结果按日期统计
                        for date_idx in indicator_signals.index:
                            date_str = date_idx.strftime('%Y-%m-%d')
                            if date_str in self.timeseries_stats:  # 确保日期在选定范围内
                                self.timeseries_stats[date_str] += 1
                    
                    # 更新进度
                    progress = 30 + int((i + 1) * progress_step)
                    self.progress_updated.emit(progress)
                    
                except Exception as e:
                    logger.warning(f"处理股票 {stock_code} 时序数据时出错: {e}")
                    continue
            
            self.progress_updated.emit(70)
            logger.info(f"时序统计完成，共计算了 {len(self.timeseries_stats)} 个日期的数据")
            
        except Exception as e:
            logger.error(f"计算时序统计数据时出错: {e}")
            # 确保即使出错也有基本的数据结构
            self.timeseries_stats = {}
    
    def extract_signals(self, current_data: pd.Series, full_data: pd.DataFrame) -> Dict[str, Any]:
        """提取技术信号"""
        signals = {}
        
        try:
            # BASICTREND指标 - 直接显示具体数值
            if 'BASICTREND' in current_data:
                signals['BASICTREND'] = current_data['BASICTREND']
            
            # MA20向上指标 - 直接显示具体数值
            if 'MA20向上' in current_data:
                signals['MA20向上'] = current_data['MA20向上']
            
        except Exception as e:
            logger.error(f"提取信号时出错: {e}")
        
        return signals


class StockPoolEditDialog(QDialog):
    """股票池编辑对话框"""
    def __init__(self, pool: Optional[StockPool] = None, parent=None):
        super().__init__(parent)
        self.pool = pool
        self.setWindowTitle("编辑股票池" if pool else "创建股票池")
        self.setMinimumSize(600, 400)
        self.init_ui()
    
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        # 基本信息
        info_group = QGroupBox("基本信息")
        info_layout = QGridLayout(info_group)
        
        info_layout.addWidget(QLabel("股票池名称:"), 0, 0)
        self.name_edit = QLineEdit()
        info_layout.addWidget(self.name_edit, 0, 1)
        
        info_layout.addWidget(QLabel("描述:"), 1, 0)
        self.desc_edit = QLineEdit()
        info_layout.addWidget(self.desc_edit, 1, 1)
        
        layout.addWidget(info_group)
        
        # 股票列表
        stocks_group = QGroupBox("股票列表")
        stocks_layout = QVBoxLayout(stocks_group)
        
        # 输入区域
        input_layout = QHBoxLayout()
        input_layout.addWidget(QLabel("股票代码:"))
        self.stock_input = QLineEdit()
        self.stock_input.setPlaceholderText("输入股票代码，如 000001")
        input_layout.addWidget(self.stock_input)
        
        self.add_btn = QPushButton("添加")
        self.add_btn.clicked.connect(self.add_stock)
        input_layout.addWidget(self.add_btn)
        
        stocks_layout.addLayout(input_layout)
        
        # 批量输入
        batch_layout = QHBoxLayout()
        batch_layout.addWidget(QLabel("批量输入:"))
        self.batch_input = QTextEdit()
        self.batch_input.setMaximumHeight(80)
        self.batch_input.setPlaceholderText("每行一个股票代码，或用逗号分隔")
        batch_layout.addWidget(self.batch_input)
        
        self.batch_add_btn = QPushButton("批量添加")
        self.batch_add_btn.clicked.connect(self.batch_add_stocks)
        batch_layout.addWidget(self.batch_add_btn)
        
        stocks_layout.addLayout(batch_layout)
        
        # 股票列表显示
        self.stock_list = QListWidget()
        stocks_layout.addWidget(self.stock_list)
        
        # 删除按钮
        remove_layout = QHBoxLayout()
        self.remove_btn = QPushButton("删除选中")
        self.remove_btn.clicked.connect(self.remove_selected)
        remove_layout.addWidget(self.remove_btn)
        
        self.clear_btn = QPushButton("清空")
        self.clear_btn.clicked.connect(self.clear_all)
        remove_layout.addWidget(self.clear_btn)
        
        remove_layout.addStretch()
        stocks_layout.addLayout(remove_layout)
        
        layout.addWidget(stocks_group)
        
        # 按钮
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        
        self.save_btn = QPushButton("保存")
        self.save_btn.clicked.connect(self.accept)
        button_layout.addWidget(self.save_btn)
        
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(self.cancel_btn)
        
        layout.addLayout(button_layout)
        
        # 加载现有数据
        if self.pool:
            self.load_pool_data()
        
        # 连接回车键
        self.stock_input.returnPressed.connect(self.add_stock)
    
    def load_pool_data(self):
        """加载股票池数据"""
        self.name_edit.setText(self.pool.name)
        self.desc_edit.setText(self.pool.description)
        
        for stock in self.pool.stocks:
            self.stock_list.addItem(stock)
    
    def add_stock(self):
        """添加股票"""
        stock_code = self.stock_input.text().strip().upper()
        if stock_code:
            # 简单验证股票代码格式
            if len(stock_code) == 6 and stock_code.isdigit():
                # 检查是否已存在
                for i in range(self.stock_list.count()):
                    if self.stock_list.item(i).text() == stock_code:
                        QMessageBox.warning(self, "警告", f"股票代码 {stock_code} 已存在")
                        return
                
                self.stock_list.addItem(stock_code)
                self.stock_input.clear()
            else:
                QMessageBox.warning(self, "警告", "请输入有效的6位数字股票代码")
    
    def batch_add_stocks(self):
        """批量添加股票"""
        text = self.batch_input.toPlainText().strip()
        if not text:
            return
        
        # 解析股票代码
        stocks = []
        for line in text.split('\n'):
            line = line.strip()
            if ',' in line:
                # 逗号分隔
                stocks.extend([s.strip().upper() for s in line.split(',') if s.strip()])
            else:
                # 单个代码
                if line:
                    stocks.append(line.upper())
        
        # 验证并添加
        added_count = 0
        for stock_code in stocks:
            if len(stock_code) == 6 and stock_code.isdigit():
                # 检查是否已存在
                exists = False
                for i in range(self.stock_list.count()):
                    if self.stock_list.item(i).text() == stock_code:
                        exists = True
                        break
                
                if not exists:
                    self.stock_list.addItem(stock_code)
                    added_count += 1
        
        if added_count > 0:
            QMessageBox.information(self, "成功", f"已添加 {added_count} 只股票")
            self.batch_input.clear()
        else:
            QMessageBox.warning(self, "警告", "没有有效的股票代码被添加")
    
    def remove_selected(self):
        """删除选中的股票"""
        current_item = self.stock_list.currentItem()
        if current_item:
            self.stock_list.takeItem(self.stock_list.row(current_item))
    
    def clear_all(self):
        """清空所有股票"""
        reply = QMessageBox.question(self, "确认", "确定要清空所有股票吗？")
        if reply == QMessageBox.StandardButton.Yes:
            self.stock_list.clear()
    
    def get_pool_data(self) -> Optional[tuple]:
        """获取股票池数据"""
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "警告", "请输入股票池名称")
            return None
        
        stocks = []
        for i in range(self.stock_list.count()):
            stocks.append(self.stock_list.item(i).text())
        
        if not stocks:
            QMessageBox.warning(self, "警告", "请至少添加一只股票")
            return None
        
        description = self.desc_edit.text().strip()
        
        return name, stocks, description


class StockPoolSignalViewer(QMainWindow):
    """股票池信号查看器主界面"""
    
    def __init__(self, data_dir="data"):
        super().__init__()
        # 确保数据目录路径正确
        if not os.path.isabs(data_dir):
            # 如果是相对路径，基于当前脚本所在目录
            current_dir = os.path.dirname(os.path.abspath(__file__))
            self.data_dir = os.path.join(current_dir, data_dir)
        else:
            self.data_dir = data_dir
        
        # 初始化组件
        self.pool_manager = StockPoolManager()
        self.backtest_system = BacktestSystem(self.data_dir)
        self.worker_thread = None
        
        # 信号结果
        self.signal_results = {}
        
        self.init_ui()
        self.load_pool_list()
    
    def init_ui(self):
        """初始化用户界面"""
        self.setWindowTitle("股票池信号查看器")
        self.setGeometry(100, 100, 1400, 800)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        
        # 左侧面板
        left_panel = QWidget()
        left_panel.setMaximumWidth(350)
        left_layout = QVBoxLayout(left_panel)
        
        # 股票池管理
        pool_group = QGroupBox("股票池管理")
        pool_layout = QVBoxLayout(pool_group)
        
        # 股票池列表
        pool_layout.addWidget(QLabel("股票池列表:"))
        self.pool_list = QComboBox()
        self.pool_list.currentTextChanged.connect(self.on_pool_selected)
        pool_layout.addWidget(self.pool_list)
        
        # 股票池操作按钮
        pool_btn_layout = QHBoxLayout()
        
        self.new_pool_btn = QPushButton("新建")
        self.new_pool_btn.clicked.connect(self.create_new_pool)
        pool_btn_layout.addWidget(self.new_pool_btn)
        
        self.edit_pool_btn = QPushButton("编辑")
        self.edit_pool_btn.clicked.connect(self.edit_current_pool)
        pool_btn_layout.addWidget(self.edit_pool_btn)
        
        self.delete_pool_btn = QPushButton("删除")
        self.delete_pool_btn.clicked.connect(self.delete_current_pool)
        pool_btn_layout.addWidget(self.delete_pool_btn)
        
        pool_layout.addLayout(pool_btn_layout)
        
        # 股票池信息
        self.pool_info_label = QLabel("选择一个股票池查看详情")
        self.pool_info_label.setWordWrap(True)
        pool_layout.addWidget(self.pool_info_label)
        
        left_layout.addWidget(pool_group)
        
        # 检测参数
        param_group = QGroupBox("检测参数")
        param_layout = QGridLayout(param_group)
        
        param_layout.addWidget(QLabel("目标日期:"), 0, 0)
        self.date_edit = QLineEdit()
        self.date_edit.setText(datetime.now().strftime("%Y-%m-%d"))
        param_layout.addWidget(self.date_edit, 0, 1)
        
        param_layout.addWidget(QLabel("并发数:"), 1, 0)
        self.thread_count = QSpinBox()
        self.thread_count.setRange(1, 10)
        self.thread_count.setValue(8)
        param_layout.addWidget(self.thread_count, 1, 1)
        
        
        left_layout.addWidget(param_group)
        
        # 执行按钮
        self.run_btn = QPushButton("开始检测信号")
        self.run_btn.clicked.connect(self.start_signal_detection)
        self.run_btn.setStyleSheet("QPushButton { font-weight: bold; padding: 10px; }")
        left_layout.addWidget(self.run_btn)
        
        # 进度显示
        self.progress_label = QLabel("就绪")
        left_layout.addWidget(self.progress_label)
        
        left_layout.addStretch()
        
        main_layout.addWidget(left_panel)
        
        # 中间和右侧面板使用分割器
        right_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # 中间结果面板
        middle_panel = QWidget()
        middle_layout = QVBoxLayout(middle_panel)
        
        # 结果表格
        middle_layout.addWidget(QLabel("信号检测结果:"))
        
        self.result_table = QTableWidget()
        self.result_table.setAlternatingRowColors(True)
        self.result_table.setSortingEnabled(True)
        middle_layout.addWidget(self.result_table)
        
        # 导出按钮
        export_layout = QHBoxLayout()
        export_layout.addStretch()
        
        self.export_btn = QPushButton("导出结果")
        self.export_btn.clicked.connect(self.export_results)
        self.export_btn.setEnabled(False)
        export_layout.addWidget(self.export_btn)
        
        middle_layout.addLayout(export_layout)
        
        right_splitter.addWidget(middle_panel)
        
        # 右侧时序图面板
        chart_panel = QWidget()
        chart_layout = QVBoxLayout(chart_panel)
        
        # 添加指标选择控件
        indicator_selection_layout = QHBoxLayout()
        indicator_selection_layout.addWidget(QLabel("选择指标:"))
        self.indicator_combo = QComboBox()
        self.indicator_combo.addItems(['BASICTREND', 'MA20向上'])
        self.indicator_combo.currentTextChanged.connect(self.on_indicator_changed)
        indicator_selection_layout.addWidget(self.indicator_combo)
        indicator_selection_layout.addStretch()
        chart_layout.addLayout(indicator_selection_layout)
        
        # 时序统计标签和保存按钮
        chart_header_layout = QHBoxLayout()
        self.chart_title_label = QLabel("BASICTREND信号时序统计:")
        chart_header_layout.addWidget(self.chart_title_label)
        
        chart_header_layout.addStretch()
        
        # 保存图片按钮
        self.save_chart_btn = QPushButton("保存图片")
        self.save_chart_btn.setMaximumWidth(80)
        self.save_chart_btn.clicked.connect(self.save_chart_image)
        self.save_chart_btn.setToolTip("保存当前时序统计图为图片文件")
        chart_header_layout.addWidget(self.save_chart_btn)
        
        chart_layout.addLayout(chart_header_layout)
        
        self.timeseries_chart = TimeSeriesChart()
        chart_layout.addWidget(self.timeseries_chart)
        
        right_splitter.addWidget(chart_panel)
        
        # 设置分割器比例
        right_splitter.setSizes([400, 600])
        
        main_layout.addWidget(right_splitter)
    
    def load_pool_list(self):
        """加载股票池列表"""
        self.pool_list.clear()
        self.pool_list.addItem("请选择股票池")
        
        for pool_name in self.pool_manager.get_pool_names():
            self.pool_list.addItem(pool_name)
    
    def on_pool_selected(self, pool_name: str):
        """股票池选择事件"""
        if pool_name == "请选择股票池":
            self.pool_info_label.setText("选择一个股票池查看详情")
            return
        
        pool = self.pool_manager.get_pool(pool_name)
        if pool:
            info_text = f"股票池: {pool.name}\n"
            info_text += f"描述: {pool.description}\n"
            info_text += f"股票数量: {len(pool.stocks)}\n"
            info_text += f"创建时间: {pool.created_at.strftime('%Y-%m-%d %H:%M')}\n"
            info_text += f"更新时间: {pool.updated_at.strftime('%Y-%m-%d %H:%M')}\n\n"
            info_text += "股票列表:\n" + ", ".join(pool.stocks[:10])
            if len(pool.stocks) > 10:
                info_text += f"\n... 共{len(pool.stocks)}只股票"
            
            self.pool_info_label.setText(info_text)
    
    def create_new_pool(self):
        """创建新股票池"""
        dialog = StockPoolEditDialog(parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            result = dialog.get_pool_data()
            if result:
                name, stocks, description = result
                if self.pool_manager.create_pool(name, stocks, description):
                    QMessageBox.information(self, "成功", f"股票池 '{name}' 创建成功")
                    self.load_pool_list()
                    # 选择新创建的股票池
                    index = self.pool_list.findText(name)
                    if index >= 0:
                        self.pool_list.setCurrentIndex(index)
                else:
                    QMessageBox.warning(self, "错误", f"股票池 '{name}' 已存在")
    
    def edit_current_pool(self):
        """编辑当前股票池"""
        current_name = self.pool_list.currentText()
        if current_name == "请选择股票池":
            QMessageBox.warning(self, "警告", "请先选择一个股票池")
            return
        
        pool = self.pool_manager.get_pool(current_name)
        if not pool:
            return
        
        dialog = StockPoolEditDialog(pool, parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            result = dialog.get_pool_data()
            if result:
                name, stocks, description = result
                if name != current_name:
                    # 名称改变，需要删除旧的，创建新的
                    if name in self.pool_manager.pools:
                        QMessageBox.warning(self, "错误", f"股票池 '{name}' 已存在")
                        return
                    self.pool_manager.delete_pool(current_name)
                    self.pool_manager.create_pool(name, stocks, description)
                else:
                    # 更新现有股票池
                    self.pool_manager.update_pool(name, stocks, description)
                
                QMessageBox.information(self, "成功", f"股票池 '{name}' 更新成功")
                self.load_pool_list()
                # 选择更新后的股票池
                index = self.pool_list.findText(name)
                if index >= 0:
                    self.pool_list.setCurrentIndex(index)
    
    def delete_current_pool(self):
        """删除当前股票池"""
        current_name = self.pool_list.currentText()
        if current_name == "请选择股票池":
            QMessageBox.warning(self, "警告", "请先选择一个股票池")
            return
        
        reply = QMessageBox.question(
            self, "确认删除", 
            f"确定要删除股票池 '{current_name}' 吗？\n此操作不可撤销。"
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            if self.pool_manager.delete_pool(current_name):
                QMessageBox.information(self, "成功", f"股票池 '{current_name}' 已删除")
                self.load_pool_list()
            else:
                QMessageBox.warning(self, "错误", "删除失败")
    
    def start_signal_detection(self):
        """开始信号检测"""
        current_pool_name = self.pool_list.currentText()
        if current_pool_name == "请选择股票池":
            QMessageBox.warning(self, "警告", "请先选择一个股票池")
            return
        
        pool = self.pool_manager.get_pool(current_pool_name)
        if not pool or not pool.stocks:
            QMessageBox.warning(self, "警告", "股票池为空")
            return
        
        target_date = self.date_edit.text().strip()
        if not target_date:
            QMessageBox.warning(self, "警告", "请输入目标日期")
            return
        
        # 清空之前的结果
        self.signal_results.clear()
        self.result_table.setRowCount(0)
        self.export_btn.setEnabled(False)
        
        # 禁用按钮
        self.run_btn.setEnabled(False)
        self.run_btn.setText("检测中...")
        
        # 启动工作线程
        selected_indicator = self.indicator_combo.currentText()
        self.worker_thread = SignalDetectionWorker(
            self.backtest_system, pool.stocks, target_date, False, selected_indicator  # 始终使用完整模式
        )
        
        self.worker_thread.progress_updated.connect(self.update_progress)
        self.worker_thread.result_ready.connect(self.add_result)
        self.worker_thread.finished.connect(self.detection_finished)
        self.worker_thread.error_occurred.connect(self.detection_error)
        self.worker_thread.timeseries_data_ready.connect(self.update_timeseries_chart)
        
        self.worker_thread.start()
        
        self.progress_label.setText(f"正在检测 {len(pool.stocks)} 只股票的信号...")
    
    @pyqtSlot(int)
    def update_progress(self, progress):
        """更新进度"""
        self.progress_label.setText(f"进度: {progress}%")
    
    @pyqtSlot(str, dict)
    def add_result(self, stock_code, signals):
        """添加检测结果"""
        self.signal_results[stock_code] = signals
        self.update_result_table()
    
    @pyqtSlot()
    def detection_finished(self):
        """检测完成"""
        self.run_btn.setEnabled(True)
        self.run_btn.setText("开始检测信号")
        self.progress_label.setText(f"检测完成，共处理 {len(self.signal_results)} 只股票")
        self.export_btn.setEnabled(len(self.signal_results) > 0)
    
    @pyqtSlot(str)
    def detection_error(self, error_message):
        """检测错误"""
        self.run_btn.setEnabled(True)
        self.run_btn.setText("开始检测信号")
        self.progress_label.setText("检测出错")
        QMessageBox.critical(self, "错误", f"信号检测过程中出现错误：\n{error_message}")
    
    @pyqtSlot(dict)
    def update_timeseries_chart(self, timeseries_stats):
        """更新时序图"""
        selected_indicator = self.indicator_combo.currentText()
        self.timeseries_chart.update_chart(timeseries_stats, selected_indicator)
        # 更新标题标签
        self.chart_title_label.setText(f"{selected_indicator}信号时序统计:")
    
    def on_indicator_changed(self, indicator_name):
        """指标切换回调"""
        self.chart_title_label.setText(f"{indicator_name}信号时序统计:")
        # 如果有时序数据，重新处理当前数据
        if hasattr(self, 'worker_thread') and self.worker_thread and hasattr(self.worker_thread, 'timeseries_stats'):
            # 这里可以选择重新运行检测或者提示用户重新运行
            pass
    
    def update_result_table(self):
        """更新结果表格"""
        if not self.signal_results:
            return
        
        # 获取所有信号字段
        all_fields = set()
        for signals in self.signal_results.values():
            all_fields.update(signals.keys())
        
        # 排序字段
        field_order = ['BASICTREND', 'MA20向上']
        
        sorted_fields = []
        for field in field_order:
            if field in all_fields:
                sorted_fields.append(field)
                all_fields.remove(field)
        sorted_fields.extend(sorted(all_fields))
        
        # 设置表格
        self.result_table.setRowCount(len(self.signal_results))
        self.result_table.setColumnCount(len(sorted_fields) + 1)  # +1 for stock code
        
        headers = ['股票代码'] + sorted_fields
        self.result_table.setHorizontalHeaderLabels(headers)
        
        # 填充数据
        for row, (stock_code, signals) in enumerate(self.signal_results.items()):
            self.result_table.setItem(row, 0, QTableWidgetItem(stock_code))
            
            for col, field in enumerate(sorted_fields):
                value = signals.get(field, '')
                if isinstance(value, float):
                    if np.isnan(value):
                        text = '-'
                    else:
                        text = f"{value:.2f}"
                else:
                    text = str(value)
                
                item = QTableWidgetItem(text)
                
                # 根据信号类型设置颜色
                if field == 'BASICTREND':
                    try:
                        trend_val = float(text)
                        if trend_val == 1:
                            item.setBackground(QColor(200, 255, 200))  # 浅绿色
                        elif trend_val == -1:
                            item.setBackground(QColor(255, 200, 200))  # 浅红色
                        else:
                            item.setBackground(QColor(255, 255, 200))  # 浅黄色
                    except ValueError:
                        pass
                elif field == 'MA20向上':
                    try:
                        ma20_val = float(text)
                        if ma20_val == 1:
                            item.setBackground(QColor(220, 255, 220))  # 浅绿色
                        else:
                            item.setBackground(QColor(255, 220, 220))  # 浅红色
                    except ValueError:
                        pass
                
                self.result_table.setItem(row, col + 1, item)
        
        # 调整列宽
        self.result_table.resizeColumnsToContents()
    
    def export_results(self):
        """导出结果"""
        if not self.signal_results:
            QMessageBox.warning(self, "警告", "没有结果可导出")
            return
        
        filename, _ = QFileDialog.getSaveFileName(
            self, "导出结果", 
            f"股票池信号_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            "Excel文件 (*.xlsx)"
        )
        
        if filename:
            try:
                # 准备数据
                data = []
                for stock_code, signals in self.signal_results.items():
                    row = {'股票代码': stock_code}
                    row.update(signals)
                    data.append(row)
                
                df = pd.DataFrame(data)
                df.to_excel(filename, index=False)
                
                QMessageBox.information(self, "成功", f"结果已导出到：\n{filename}")
                
            except Exception as e:
                QMessageBox.critical(self, "错误", f"导出失败：\n{str(e)}")
    
    def save_chart_image(self):
        """保存时序统计图为图片"""
        try:
            # 检查是否有图表数据
            if not hasattr(self.timeseries_chart, 'figure') or not self.timeseries_chart.figure.axes:
                QMessageBox.warning(self, "警告", "没有图表可保存，请先运行信号检测")
                return
            
            # 检查图表是否有数据
            ax = self.timeseries_chart.figure.axes[0]
            if not ax.lines:
                QMessageBox.warning(self, "警告", "图表没有数据，请先运行信号检测")
                return
            
            # 获取当前选择的指标名称
            current_indicator = self.indicator_combo.currentText()
            current_date = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # 打开保存对话框
            default_filename = f"{current_indicator}信号时序统计_{current_date}.png"
            filename, _ = QFileDialog.getSaveFileName(
                self, "保存图片", 
                default_filename,
                "PNG图片 (*.png);;JPG图片 (*.jpg);;PDF文件 (*.pdf);;SVG矢量图 (*.svg)"
            )
            
            if filename:
                # 临时提高DPI以获得更好的图片质量
                original_dpi = self.timeseries_chart.figure.dpi
                self.timeseries_chart.figure.dpi = 300  # 高分辨率
                
                # 保存图片
                self.timeseries_chart.figure.savefig(
                    filename,
                    dpi=300,
                    bbox_inches='tight',  # 自动调整边界
                    facecolor='white',    # 背景为白色
                    edgecolor='none',     # 无边框
                    format=filename.split('.')[-1].lower()  # 根据扩展名确定格式
                )
                
                # 恢复原始DPI
                self.timeseries_chart.figure.dpi = original_dpi
                
                QMessageBox.information(self, "成功", f"图片已保存到：\n{filename}")
                
        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存图片失败：\n{str(e)}")


def main():
    app = QApplication(sys.argv)
    
    # 设置应用程序信息
    app.setApplicationName("股票池信号查看器")
    app.setApplicationVersion("1.0")
    
    try:
        viewer = StockPoolSignalViewer()
        viewer.show()
        sys.exit(app.exec())
    except Exception as e:
        logger.error(f"启动应用时出错: {e}")
        QMessageBox.critical(None, "启动错误", f"应用启动失败：\n{str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
