import os
import sys
import pandas as pd
from datetime import datetime
import time
from contextlib import suppress
from collections import OrderedDict
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                            QHBoxLayout, QListWidget, QLabel, QSplitter, 
                            QComboBox, QLineEdit, QListWidgetItem, QScrollArea,
                            QTableWidget, QTableWidgetItem, QHeaderView,
                            QDialog, QCheckBox, QPushButton, QGroupBox, QSizePolicy,
                            QRadioButton, QButtonGroup, QMessageBox)
from PyQt6.QtCore import Qt, QRect, QSettings, QTimer, QCoreApplication, QRunnable, QThreadPool, QObject, pyqtSignal, QDate
from PyQt6.QtGui import QColor, QScreen
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.dates as mdates
import numpy as np
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from font_config import ensure_chinese_font
from ui_scaling import apply_screen_scaling
# Use direct import for utils, assuming it's findable via sys.path modification
from utils.market_indicators import MarketIndicators
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar

# Custom FigureCanvas to forward unhandled wheel events to the parent QScrollArea
class ScrollForwardingCanvas(FigureCanvas):
    def wheelEvent(self, event):
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            # If Ctrl key is pressed, let Matplotlib handle the event (e.g., for zooming)
            super().wheelEvent(event)
        else:
            # If Ctrl key is NOT pressed, we want the parent QScrollArea to handle scrolling.
            # By ignoring the event here, it should propagate to the parent.
            event.ignore()

# 设置matplotlib的中文字体和基本样式
ensure_chinese_font()
plt.rcParams.update({
    'figure.facecolor': '#FFFBE6',  # 修改为淡黄色
    'axes.facecolor': '#FFFBE6',    # 修改为淡黄色
    'axes.grid': True,
    'grid.color': '#E0E0E0',        # 调整网格线颜色
    'axes.labelcolor': 'black',
    'xtick.color': 'black',
    'ytick.color': 'black',
    'font.size': 10,
    'lines.linewidth': 2,
    'savefig.dpi': 300,  # 提升保存图片的清晰度
})

# 轻量级缓存管理器，支持 LRU + TTL + 统计
class CacheManager:
    def __init__(self, name, max_size=512, ttl_seconds=None, enabled=True):
        self.name = name
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.enabled = enabled
        self._store = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _is_expired(self, ts):
        if self.ttl_seconds is None:
            return False
        return (time.time() - ts) > self.ttl_seconds

    def get(self, key):
        if not self.enabled:
            self.misses += 1
            return None
        if key not in self._store:
            self.misses += 1
            return None
        value, ts = self._store[key]
        if self._is_expired(ts):
            self._store.pop(key, None)
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return value

    def set(self, key, value):
        if not self.enabled:
            return
        now = time.time()
        self._store[key] = (value, now)
        self._store.move_to_end(key)
        self._evict_if_needed()

    def _evict_if_needed(self):
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def clear(self):
        self._store.clear()
        self.hits = 0
        self.misses = 0

    def set_enabled(self, enabled: bool):
        self.enabled = enabled

    def size(self):
        return len(self._store)

    def hit_rate(self):
        total = self.hits + self.misses
        return (self.hits / total * 100) if total else 0.0

    def stats(self):
        total = self.hits + self.misses
        return {
            'name': self.name,
            'size': len(self._store),
            'capacity': self.max_size,
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': (self.hits / total * 100) if total else 0.0
        }

# 自定义排序的QTableWidgetItem类
class SortableTableWidgetItem(QTableWidgetItem):
    """支持自定义排序的表格项基类"""
    def __init__(self, text, sort_key=None):
        super().__init__(text)
        self.sort_key = sort_key
    
    def __lt__(self, other):
        if hasattr(other, 'sort_key') and self.sort_key is not None and other.sort_key is not None:
            return self.sort_key < other.sort_key
        return super().__lt__(other)

class PercentageTableWidgetItem(SortableTableWidgetItem):
    """百分比格式的表格项，支持 12.3%、↑12.3%、↓12.3% 等格式"""
    def __init__(self, text):
        # 提取数值用于排序
        try:
            # 移除箭头和百分号，提取数值
            clean_text = text.replace('↑', '').replace('↓', '').replace('%', '')
            sort_value = float(clean_text)
        except (ValueError, AttributeError):
            sort_value = 0.0
        super().__init__(text, sort_value)

class AmountTableWidgetItem(SortableTableWidgetItem):
    """金额格式的表格项，支持 123.4亿 等格式"""
    def __init__(self, text):
        # 提取数值用于排序
        try:
            clean_text = text.replace('亿', '')
            sort_value = float(clean_text)
        except (ValueError, AttributeError):
            sort_value = 0.0
        super().__init__(text, sort_value)

class RankChangeTableWidgetItem(SortableTableWidgetItem):
    """排名变化格式的表格项，支持 +3、-2、新、0 等格式"""
    def __init__(self, text):
        # 转换为数值用于排序：新=1000（最大），正数为正，负数为负，0为0
        try:
            if text == '新':
                sort_value = 1000  # 新上榜排在最前
            elif text.startswith('+'):
                sort_value = int(text[1:])  # 正数提升
            elif text.startswith('-'):
                sort_value = -int(text[1:])  # 负数下降
            elif text == '0':
                sort_value = 0
            else:
                sort_value = int(text)
        except (ValueError, AttributeError):
            sort_value = -999  # 无效值排在最后
        super().__init__(text, sort_value)

class CodeNameTableWidgetItem(SortableTableWidgetItem):
    """代码名称格式的表格项，支持 🔥000001 - 平安银行 (15) 等格式"""
    def __init__(self, text):
        # 提取股票代码用于排序
        try:
            # 移除标记符号，提取代码部分
            clean_text = text.replace('🔥', '').replace('  ', '').strip()
            if ' - ' in clean_text:
                code_part = clean_text.split(' - ')[0].strip()
                sort_value = code_part
            else:
                sort_value = clean_text
        except (ValueError, AttributeError):
            sort_value = text
        super().__init__(text, sort_value)

class DurationTableWidgetItem(SortableTableWidgetItem):
    """持续天数格式的表格项，支持 15天、空字符串 等格式"""
    def __init__(self, text):
        # 提取天数用于排序
        try:
            if text and '天' in text:
                sort_value = int(text.replace('天', ''))
            else:
                sort_value = 0  # 空字符串为0天
        except (ValueError, AttributeError):
            sort_value = 0
        super().__init__(text, sort_value)

class NumericTableWidgetItem(SortableTableWidgetItem):
    """数值格式的表格项，支持纯数字或包含-的格式"""
    def __init__(self, text):
        # 提取数值用于排序
        try:
            if text == '-' or text == '':
                sort_value = -999  # 无效值排在最后
            else:
                sort_value = float(text)
        except (ValueError, AttributeError):
            sort_value = -999
        super().__init__(text, sort_value)

class MomentumTableWidgetItem(SortableTableWidgetItem):
    """动能格式的表格项，显示为亿元格式，支持数值排序"""
    def __init__(self, value):
        if value == 0 or value is None:
            super().__init__("", 0)
        else:
            # 转换为亿元
            value_yi = value / 100000000
            # 格式化显示
            if abs(value_yi) >= 10:
                text = f"{value_yi:.1f}亿"
            else:
                text = f"{value_yi:.2f}亿"
            # 使用原始值作为排序键
            super().__init__(text, value)

class IndustryChartWindow(QMainWindow):
    """行业单独图表窗口 - 参考Market Structure Viewer设计"""
    def __init__(self, industry_name, chart_type, chart_data, parent=None):
        super().__init__(parent)
        self.industry_name = industry_name
        self.chart_type = chart_type
        self.chart_data = chart_data
        
        # 保存父窗口引用
        self.parent_window = parent
        
        # 图表类型映射
        self.chart_titles = {
            0: "排名走势",
            1: "拥挤度走势(总/趋势)",
            2: "ADX趋势比例走势",
            3: "趋势流动性比例走势",
            4: "趋势个股数量走势",
            5: "5日动能走势",
            6: "自由流通分位(5年)",
            7: "趋势流动性(亿)"
        }
        
        title = f"{industry_name} - {self.chart_titles.get(chart_type, '图表')}（完整历史）"
        self.setWindowTitle(title)
        
        # 创建主窗口部件
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        
        # 创建新的Figure和Canvas
        self.figure = Figure(figsize=(12, 8), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setStyleSheet("""
            QToolBar { background: #f8f0d8; border: 1px solid #e2d8b0; }
            QToolButton {
                background: #f8f0d8;
                border: none;
                padding: 4px 6px;
                margin: 2px;
            }
            QToolButton:hover {
                background: #f0e8c8;
                border: 1px solid #d3c79c;
                border-radius: 3px;
            }
            QToolButton:pressed {
                background: #e8ddb4;
                border: 1px solid #cbb88c;
                border-radius: 3px;
            }
        """)
        
        # 十字线相关变量
        self.crosshair_enabled = True
        self.horizontal_line = None
        self.vertical_line = None  
        self.text_annotation = None
        self.ax = None
        
        # 添加到布局
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)
        
        # 绘制图表
        self.render_chart()
        
        # 连接鼠标事件
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('axes_leave_event', self.on_mouse_leave)
        
        # 设置窗口大小和位置
        self.resize(1200, 800)
        self.show()
    
    def render_chart(self):
        """渲染单个图表 - 参考Market Structure Viewer的render_chart方法"""
        try:
            # 验证数据完整性
            if not self.chart_data:
                print(f"图表数据为空 - 行业: {self.industry_name}, 类型: {self.chart_type}")
                self._show_no_data_message("暂无图表数据")
                return
                
            # 清除图形并设置背景
            self.figure.clear()
            self.figure.patch.set_facecolor('#FFFBE6')
            
            # 创建单个子图
            self.ax = self.figure.add_subplot(111)
            self.ax.set_facecolor('#FFFBE6')
            
            # 提取通用数据
            date_list = self.chart_data.get('date_list', [])
            if not date_list:
                self._show_no_data_message("暂无日期数据")
                return
                
            indices = np.arange(len(date_list))
            
            # 根据图表类型渲染对应图表
            chart_rendered = False
            if self.chart_type == 0:  # 排名走势
                ranks = self.chart_data.get('ranks', [])
                if ranks:
                    self._render_ranking_chart(self.ax, indices, ranks, date_list)
                    chart_rendered = True
                    
            elif self.chart_type == 1:  # 拥挤度走势
                crowding_values = self.chart_data.get('crowding_values', [])
                if crowding_values:
                    self._render_crowding_chart(self.ax, indices, crowding_values, date_list)
                    chart_rendered = True
                    
            elif self.chart_type == 2:  # ADX趋势比例走势
                adx_values = self.chart_data.get('adx_values', [])
                if adx_values:
                    self._render_adx_chart(self.ax, indices, adx_values, date_list)
                    chart_rendered = True
                    
            elif self.chart_type == 3:  # 趋势流动性比例走势
                trend_liquidity_values = self.chart_data.get('trend_liquidity_values', [])
                if trend_liquidity_values:
                    self._render_trend_liquidity_chart(self.ax, indices, trend_liquidity_values, date_list)
                    chart_rendered = True
            
            elif self.chart_type == 4:  # 趋势个股数量走势
                trend_counts = self.chart_data.get('trend_stock_counts', [])
                if trend_counts:
                    self._render_trend_stock_chart(self.ax, indices, trend_counts, date_list)
                    chart_rendered = True
            
            elif self.chart_type == 5:  # 5日动能走势
                momentum_values = self.chart_data.get('momentum_5d_values', [])
                if momentum_values:
                    self._render_momentum_chart(self.ax, indices, momentum_values, date_list)
                    chart_rendered = True

            elif self.chart_type == 6:  # 自由流通分位(5年)
                free_pctile_values = self.chart_data.get('free_mv_pctile_values', [])
                if free_pctile_values:
                    self._render_free_float_chart(self.ax, indices, free_pctile_values, date_list)
                    chart_rendered = True

            elif self.chart_type == 7:  # 趋势流动性金额走势
                trend_liquidity_amounts = self.chart_data.get('trend_liquidity_amount_values', [])
                if trend_liquidity_amounts:
                    self._render_trend_liquidity_amount_chart(self.ax, indices, trend_liquidity_amounts, date_list)
                    chart_rendered = True
            
            if not chart_rendered:
                chart_name = self.chart_titles.get(self.chart_type, "图表")
                self._show_no_data_message(f"暂无{chart_name}数据")
                return
                
            # 设置X轴标签
            self._set_x_labels(self.ax, indices, date_list)
            
            # 调整布局
            self.figure.tight_layout()
            
            # 使用draw_idle提升响应性
            self.canvas.draw_idle()
            
        except Exception as e:
            import traceback
            print(f"渲染行业图表时出错 - 行业: {self.industry_name}, 类型: {self.chart_type}")
            print(f"错误详情: {e}")
            print(traceback.format_exc())
            self._show_error_message(f"图表渲染失败: {str(e)}")
    
    def _show_no_data_message(self, message):
        """显示无数据信息"""
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)
        self.ax.set_facecolor('#FFFBE6')
        self.ax.text(0.5, 0.5, message, 
                   horizontalalignment='center', verticalalignment='center',
                   transform=self.ax.transAxes, color='gray', fontsize=16)
        self.ax.set_title(f'{self.industry_name} - {self.chart_titles.get(self.chart_type, "图表")}', 
                         pad=15, fontsize=14)
        self.canvas.draw_idle()
    
    def _show_error_message(self, message):
        """显示错误信息"""
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)
        self.ax.set_facecolor('#FFFBE6')
        self.ax.text(0.5, 0.5, message, 
                   horizontalalignment='center', verticalalignment='center',
                   transform=self.ax.transAxes, color='red', fontsize=14)
        self.ax.set_title(f'{self.industry_name} - {self.chart_titles.get(self.chart_type, "图表")}（错误）', 
                         pad=15, fontsize=14, color='red')
        self.canvas.draw_idle()
    
    def _render_ranking_chart(self, ax, indices, ranks, date_list):
        """绘制排名走势图表 - 参考Market Structure Viewer优化"""
        # 转换为numpy数组提高性能
        ranks_array = np.array(ranks)
        indices_array = np.array(indices)
        
        # 绘制主线条
        ax.plot(indices_array, ranks_array, color='#2E8B57', linewidth=2, alpha=0.8)
        
        # 设置标题和标签
        ax.set_ylabel('排名', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 排名走势', pad=15, fontsize=14, color='black')
        
        # Y轴反向（排名越小越靠上）
        ax.invert_yaxis()
        
        # 添加网格
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
        
        # 添加前10名分界线
        if len(ranks) > 0:
            ax.axhline(y=10.5, color='red', linestyle='--', alpha=0.5, linewidth=1)
            ax.text(indices[0], 10.5, 'TOP 10', color='red', alpha=0.8, 
                   verticalalignment='bottom', horizontalalignment='left', fontsize=10)
    
    def _render_crowding_chart(self, ax, indices, crowding_values, date_list):
        """绘制拥挤度走势图表 - 参考Market Structure Viewer优化"""
        # 绘制主线条（总口径）
        ax.plot(indices, crowding_values, color='#8B4513', linewidth=2, alpha=0.8, label="总口径")

        # 叠加趋势口径（industry_trend_crowding，旧口径）
        trend_crowding_values = self.chart_data.get('trend_crowding_values', []) if isinstance(self.chart_data, dict) else []
        if trend_crowding_values and len(trend_crowding_values) == len(indices):
            ax.plot(indices, trend_crowding_values, color='gray', linewidth=1.5, linestyle='--', alpha=0.85, label="趋势口径")
            ax.scatter(indices, trend_crowding_values, color='gray', s=18, zorder=4, alpha=0.55)
        
        # 设置标题和标签
        ax.set_ylabel('拥挤度(%)', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 拥挤度走势(总/趋势)', pad=15, fontsize=14, color='black')
        
        # 添加拥挤度参考线
        ax.axhline(y=50, color='gray', linestyle='--', alpha=0.4, linewidth=1)
        ax.axhline(y=90, color='orange', linestyle='--', alpha=0.4, linewidth=1)
        ax.axhline(y=98, color='red', linestyle='--', alpha=0.4, linewidth=1)
        
        # 添加参考线标签
        if len(crowding_values) > 0:
            ax.text(indices[-1], 50, '50%', color='gray', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=9)
            ax.text(indices[-1], 90, '90%', color='orange', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=9)
            ax.text(indices[-1], 98, '98%', color='red', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=9)
        
        # 添加网格
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
        if trend_crowding_values and len(trend_crowding_values) == len(indices):
            ax.legend(loc='upper left', fontsize=10, frameon=False)
    
    def _render_trend_liquidity_amount_chart(self, ax, indices, amount_values, date_list):
        """绘制趋势流动性金额走势图（亿元）"""
        amount_array = np.array(amount_values)
        ax.plot(indices, amount_array, color='#1E88E5', linewidth=2, 
               alpha=0.8, rasterized=True)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3, linewidth=1)

        if len(amount_array) > 0:
            last_idx = indices[-1]
            last_value = amount_array[-1]
            ax.scatter([last_idx], [last_value], color='#1E88E5', s=50, zorder=5,
                      edgecolors='white', linewidths=1, alpha=0.9)
            label_text = f'{last_value:.0f}亿' if abs(last_value) >= 100 else f'{last_value:.1f}亿'
            ax.annotate(label_text,
                        (last_idx, last_value),
                        xytext=(0, 10 if last_value >= 0 else -10),
                        textcoords='offset points',
                        ha='center',
                        va='bottom' if last_value >= 0 else 'top',
                        color='#1E88E5',
                        fontsize=9,
                        weight='bold')

        ax.set_ylabel('趋势流动性(亿)', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 趋势流动性(亿)', pad=10, fontsize=12, color='black')
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    
    def _render_adx_chart(self, ax, indices, adx_values, date_list):
        """绘制ADX趋势比例走势图表 - 参考Market Structure Viewer优化"""
        # 绘制主线条
        ax.plot(indices, adx_values, color='#4169E1', linewidth=2, alpha=0.8)
        
        # 设置标题和标签
        ax.set_ylabel('ADX趋势比例', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - ADX趋势比例走势', pad=15, fontsize=14, color='black')
        
        # 设置Y轴范围
        ax.set_ylim(0, 1)
        
        # 添加ADX比例参考线
        ax.axhline(y=0.4, color='gray', linestyle='--', alpha=0.4, linewidth=1)
        ax.axhline(y=0.6, color='orange', linestyle='--', alpha=0.4, linewidth=1)
        ax.axhline(y=0.8, color='red', linestyle='--', alpha=0.4, linewidth=1)
        
        # 添加参考线标签
        if len(adx_values) > 0:
            ax.text(indices[-1], 0.4, '0.4', color='gray', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=9)
            ax.text(indices[-1], 0.6, '0.6', color='orange', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=9)
            ax.text(indices[-1], 0.8, '0.8', color='red', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=9)
        
        # 添加网格
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    
    
    def _render_trend_liquidity_chart(self, ax, indices, trend_liquidity_values, date_list):
        """绘制趋势流动性比例走势图表 - 参考Market Structure Viewer优化"""
        # 绘制主线条
        ax.plot(indices, trend_liquidity_values, color='#006400', linewidth=2, 
               alpha=0.8, rasterized=True)
        
        # 设置标题和标签
        ax.set_ylabel('趋势流动性比例', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 趋势流动性比例走势', pad=15, fontsize=14, color='black')
        
        # 设置Y轴范围
        ax.set_ylim(0, 1)
        
        # 添加趋势流动性比例参考线
        ax.axhline(y=0.4, color='gray', linestyle='--', alpha=0.4, linewidth=1)
        ax.axhline(y=0.6, color='orange', linestyle='--', alpha=0.4, linewidth=1)
        ax.axhline(y=0.8, color='red', linestyle='--', alpha=0.4, linewidth=1)
        
        # 添加参考线标签
        if len(trend_liquidity_values) > 0:
            ax.text(indices[-1], 0.4, '0.4', color='gray', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=9)
            ax.text(indices[-1], 0.6, '0.6', color='orange', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=9)
            ax.text(indices[-1], 0.8, '0.8', color='red', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=9)
        
        # 添加最新数据点标记
        if len(trend_liquidity_values) > 0:
            last_idx = indices[-1]
            last_value = trend_liquidity_values[-1]
            
            # 根据值确定颜色
            if last_value >= 0.8:
                point_color = 'darkred'
            elif last_value >= 0.6:
                point_color = 'orange'
            elif last_value >= 0.4:
                point_color = 'green'
            else:
                point_color = 'gray'
            
            # 添加最新数据点
            ax.scatter([last_idx], [last_value], color=point_color, s=60, zorder=5,
                      edgecolors='white', linewidths=1, alpha=0.9)
            
            # 添加数值标签
            ax.annotate(f'{last_value:.3f}', 
                       (last_idx, last_value),
                       xytext=(0, 15), 
                       textcoords='offset points',
                       ha='center',
                       color=point_color,
                       fontsize=10,
                       weight='bold' if last_value >= 0.6 else 'normal',
                       bbox=dict(boxstyle="round,pad=0.3", 
                               facecolor='white', 
                               edgecolor=point_color,
                               alpha=0.8))
        
        # 添加网格
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    
    def _render_trend_liquidity_amount_chart(self, ax, indices, amount_values, date_list):
        """绘制趋势流动性金额走势图（亿元）"""
        amount_array = np.array(amount_values)
        ax.plot(indices, amount_array, color='#1E88E5', linewidth=2, alpha=0.85, rasterized=True)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3, linewidth=1)

        if len(amount_array) > 0:
            last_idx = indices[-1]
            last_val = amount_array[-1]
            ax.scatter([last_idx], [last_val], color='#1E88E5', s=60, zorder=5,
                      edgecolors='white', linewidths=1, alpha=0.9)
            display_val = f'{last_val:.0f}亿' if abs(last_val) >= 100 else f'{last_val:.1f}亿'
            ax.annotate(display_val,
                       (last_idx, last_val),
                       xytext=(0, 12 if last_val >= 0 else -12),
                       textcoords='offset points',
                       ha='center',
                       va='bottom' if last_val >= 0 else 'top',
                       color='#1E88E5',
                       fontsize=10,
                       weight='bold')

        ax.set_ylabel('趋势流动性(亿)', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 趋势流动性(亿)', pad=15, fontsize=14, color='black')
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    
    def _render_trend_stock_chart(self, ax, indices, trend_counts, date_list):
        """绘制趋势个股数量走势"""
        trend_counts_int = []
        for value in trend_counts:
            try:
                trend_counts_int.append(int(value))
            except (TypeError, ValueError):
                trend_counts_int.append(0)
        ax.plot(indices, trend_counts_int, color='#1565C0', linewidth=2, alpha=0.85)

        total_stocks = 0
        if hasattr(self.parent_window, 'industry_total_stock_counts'):
            total_stocks = self.parent_window.industry_total_stock_counts.get(self.industry_name, 0)

        if len(trend_counts_int) > 0:
            last_idx = indices[-1]
            last_trend = trend_counts_int[-1]
            if total_stocks:
                label_text = f'{last_trend}/{total_stocks}'
            else:
                label_text = f'{last_trend}'
            ax.annotate(label_text,
                        (last_idx, last_trend),
                        xytext=(0, 15 if last_trend >= 0 else -15),
                        textcoords='offset points',
                        ha='center',
                        va='bottom' if last_trend >= 0 else 'top',
                        color='#0D47A1',
                        fontsize=10,
                        weight='bold' if last_trend > 0 else 'normal')

        ax.set_ylabel('趋势个股(支)', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 趋势个股数量走势', pad=15, fontsize=14, color='black')
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')

    def _render_momentum_chart(self, ax, indices, momentum_values, date_list):
        """绘制5日动能走势图（亿元）"""
        momentum_array = np.array(momentum_values, dtype=float)
        momentum_yi = momentum_array / 100000000  # 转换为亿元

        ax.plot(indices, momentum_yi, color='#800080', linewidth=2, alpha=0.85, rasterized=True)
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.6, linewidth=1)
        ax.fill_between(indices, momentum_yi, 0, where=(momentum_yi >= 0), color='red', alpha=0.18, interpolate=True, rasterized=True)
        ax.fill_between(indices, momentum_yi, 0, where=(momentum_yi < 0), color='green', alpha=0.18, interpolate=True, rasterized=True)

        ax.set_ylabel('动能(亿)', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 5日动能走势', pad=15, fontsize=14, color='black')
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')

        if len(momentum_yi) > 0:
            last_idx = indices[-1]
            last_val = momentum_yi[-1]
            point_color = 'darkred' if last_val >= 0 else 'darkgreen'
            ax.scatter([last_idx], [last_val], color=point_color, s=55, zorder=5,
                       edgecolors='white', linewidths=1, alpha=0.9)
            ax.annotate(
                f'{last_val:.1f}',
                (last_idx, last_val),
                xytext=(0, 12 if last_val >= 0 else -12),
                textcoords='offset points',
                ha='center',
                va='bottom' if last_val >= 0 else 'top',
                color=point_color,
                fontsize=10,
                weight='bold',
            )

    def _render_free_float_chart(self, ax, indices, pctile_values, date_list):
        """绘制自由流通市值5年分位走势（百分比）"""
        pctile_array = np.array(pctile_values, dtype=float)
        ax.plot(indices, pctile_array, color='#43A047', linewidth=2, alpha=0.85, label='5年分位(%)')

        ax.set_ylabel('自由流通分位(%)', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 自由流通分位(5年)', pad=15, fontsize=14, color='black')
        ax.set_ylim(0, 100)
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')

        finite_vals = pctile_array[np.isfinite(pctile_array)]
        if finite_vals.size > 0:
            last_idx = indices[-1]
            last_pct = pctile_array[-1]
            if np.isfinite(last_pct):
                ax.scatter([last_idx], [last_pct], color='#43A047', s=55, zorder=5,
                           edgecolors='white', linewidths=1, alpha=0.9)
                ax.annotate(
                    f'{last_pct:.1f}%',
                    (last_idx, last_pct),
                    xytext=(0, 12),
                    textcoords='offset points',
                    ha='center',
                    color='#43A047',
                    fontsize=10,
                    weight='bold',
                )
            ax.legend(loc='upper right', fontsize=10, framealpha=0.8)
    
    def _set_x_labels(self, ax, indices, date_list):
        """设置X轴标签 - 参考Market Structure Viewer优化"""
        # 动态计算标签间隔
        if len(indices) <= 10:
            step = 1
        elif len(indices) <= 30:
            step = 2
        else:
            step = max(1, len(indices) // 15)
        
        tick_indices = indices[::step]
        
        # 确保包含最后一个点
        if len(tick_indices) > 0 and tick_indices[-1] != indices[-1]:
            tick_indices = np.append(tick_indices, indices[-1])
        
        # 处理日期格式化
        tick_labels = []
        for i in tick_indices:
            date_item = date_list[i]
            if isinstance(date_item, str):
                try:
                    from datetime import datetime
                    date_obj = datetime.strptime(date_item, '%Y-%m-%d')
                    tick_labels.append(date_obj.strftime('%m-%d'))
                except ValueError:
                    tick_labels.append(str(date_item)[-5:] if len(str(date_item)) > 5 else str(date_item))
            else:
                # datetime对象
                tick_labels.append(date_item.strftime('%m-%d'))
        
        ax.set_xticks(tick_indices)
        ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=10)
    
    def on_mouse_move(self, event):
        """鼠标移动事件处理 - 参考Market Structure Viewer优化"""
        # 检查toolbar是否处于活动模式（缩放/平移）
        if hasattr(self, 'toolbar') and self.toolbar.mode:
            return
            
        if not self.crosshair_enabled or not event.inaxes or event.inaxes != self.ax:
            return
        
        # 更新十字线
        self._update_crosshair(event)
    
    def on_mouse_leave(self, event):
        """鼠标离开事件处理 - 隐藏十字线"""
        try:
            self._remove_crosshair()
            self.canvas.draw_idle()
        except Exception:
            pass  # 静默处理异常
    
    def _remove_crosshair(self):
        """移除十字线和注释"""
        if self.horizontal_line:
            self.horizontal_line.remove()
            self.horizontal_line = None
        if self.vertical_line:
            self.vertical_line.remove()
            self.vertical_line = None
        if self.text_annotation:
            self.text_annotation.remove()
            self.text_annotation = None
    
    def _update_crosshair(self, event):
        """更新十字线 - 参考Market Structure Viewer优化"""
        if not event.inaxes:
            return
        
        try:
            ax = event.inaxes
            x, y = event.xdata, event.ydata
            
            # 移除之前的十字线
            self._remove_crosshair()
            
            # 绘制新的十字线
            self.horizontal_line = ax.axhline(y=y, color='red', linestyle='-', 
                                            alpha=0.6, linewidth=1, zorder=10)
            self.vertical_line = ax.axvline(x=x, color='red', linestyle='-', 
                                          alpha=0.6, linewidth=1, zorder=10)
            
            # 获取数据信息
            date_str, data_value, data_type = self._get_data_at_position(x)
            
            # 创建注释文本
            text = self._format_annotation_text(date_str, data_value, data_type)
            
            # 智能确定文本位置
            text_x, text_y, ha, va = self._calculate_text_position(ax, x, y)
            
            # 添加文本注释
            self.text_annotation = ax.text(text_x, text_y, text, 
                                          bbox=dict(boxstyle="round,pad=0.3", 
                                                  facecolor="white", 
                                                  edgecolor="gray", 
                                                  alpha=0.9),
                                          ha=ha, va=va, fontsize=10)
            
            # 重绘画布
            self.canvas.draw_idle()
            
        except Exception as e:
            pass  # 静默处理异常
    
    def _get_data_at_position(self, x):
        """获取指定位置的数据"""
        date_str = ""
        data_value = None
        data_type = ""
        
        # 获取索引
        idx = int(round(x))
        date_list = self.chart_data.get('date_list', [])
        
        # 获取日期
        if self.date_strings and 0 <= idx < len(self.date_strings):
            date_str = self.date_strings[idx]
        elif date_list and 0 <= idx < len(date_list):
            date_item = date_list[idx]
            if isinstance(date_item, str):
                date_str = date_item
            else:
                date_str = date_item.strftime('%Y-%m-%d')
        
        # 根据图表类型获取对应的数据值
        if self.chart_type == 0:  # 排名走势
            data_type = "排名"
            ranks = self.chart_data.get('ranks', [])
            if ranks and 0 <= idx < len(ranks):
                data_value = ranks[idx]
                
        elif self.chart_type == 1:  # 拥挤度走势
            data_type = "拥挤度(%)"
            crowding_values = self.chart_data.get('crowding_values', [])
            if crowding_values and 0 <= idx < len(crowding_values):
                data_value = crowding_values[idx]
                
        elif self.chart_type == 2:  # ADX趋势比例走势
            data_type = "ADX趋势比例"
            adx_values = self.chart_data.get('adx_values', [])
            if adx_values and 0 <= idx < len(adx_values):
                data_value = adx_values[idx]
                
        elif self.chart_type == 3:  # 趋势流动性比例走势
            data_type = "趋势流动性比例"
            trend_liquidity_values = self.chart_data.get('trend_liquidity_values', [])
            if trend_liquidity_values and 0 <= idx < len(trend_liquidity_values):
                data_value = trend_liquidity_values[idx]
        
        elif self.chart_type == 4:  # 趋势个股数量走势
            data_type = "趋势个股(支)"
            trend_counts = self.chart_data.get('trend_stock_counts', [])
            if trend_counts and 0 <= idx < len(trend_counts):
                try:
                    data_value = int(trend_counts[idx])
                except (TypeError, ValueError):
                    data_value = trend_counts[idx]

        elif self.chart_type == 6:  # 自由流通分位
            data_type = "自由流通分位(5年)"
            pctiles = self.chart_data.get('free_mv_pctile_values', [])
            if pctiles and 0 <= idx < len(pctiles):
                data_value = pctiles[idx]
        elif self.chart_type == 7:  # 趋势流动性(亿)
            data_type = "趋势流动性(亿)"
            amount_values = self.chart_data.get('trend_liquidity_amount_values', [])
            if amount_values and 0 <= idx < len(amount_values):
                data_value = amount_values[idx]
        
        return date_str, data_value, data_type
    
    def _format_annotation_text(self, date_str, data_value, data_type):
        """格式化注释文本"""
        if data_value is not None and date_str:
            if self.chart_type in (2, 3):  # ADX和趋势流动性比例用3位小数
                return f"日期: {date_str}\n{data_type}: {data_value:.3f}"
            elif self.chart_type == 1:  # 拥挤度用1位小数
                return f"日期: {date_str}\n{data_type}: {data_value:.1f}%"
            elif self.chart_type == 6:  # 分位
                return f"日期: {date_str}\n{data_type}: {data_value:.2f}%"
            elif self.chart_type == 7:  # 趋势流动性金额
                return f"日期: {date_str}\n{data_type}: {data_value:.1f}亿"
            else:  # 排名使用整数
                if isinstance(data_value, (int, float)) and data_value == int(data_value):
                    return f"日期: {date_str}\n{data_type}: {int(data_value)}"
                else:
                    return f"日期: {date_str}\n{data_type}: {data_value:.1f}"
        else:
            return f"无数据"
    
    def _calculate_text_position(self, ax, x, y):
        """计算文本位置"""
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        
        x_range = xlim[1] - xlim[0]
        y_range = ylim[1] - ylim[0]
        
        # 水平位置
        if x > (xlim[0] + xlim[1]) / 2:
            text_x = x - x_range * 0.02
            ha = 'right'
        else:
            text_x = x + x_range * 0.02
            ha = 'left'
        
        # 垂直位置
        if y > (ylim[0] + ylim[1]) / 2:
            text_y = y - y_range * 0.02
            va = 'top'
        else:
            text_y = y + y_range * 0.02
            va = 'bottom'
        
        return text_x, text_y, ha, va

class MultiChartWindow(QMainWindow):
    """多图联动放大窗口 - 参考单图优化设计"""
    def __init__(self, industry_name, chart_data, parent=None):
        super().__init__(parent)
        self.industry_name = industry_name
        self.chart_data = chart_data
        self.available_charts = [
            {"key": "ranks", "label": "排名走势", "renderer": self._render_ranking_chart},
            {"key": "crowding_values", "label": "拥挤度走势(总/趋势)", "renderer": self._render_crowding_chart},
            {"key": "adx_values", "label": "ADX趋势比例", "renderer": self._render_adx_chart},
            {"key": "trend_liquidity_values", "label": "趋势流动性比例", "renderer": self._render_trend_liquidity_chart},
            {"key": "trend_liquidity_amount_values", "label": "趋势流动性(亿)", "renderer": self._render_trend_liquidity_amount_chart},
            {"key": "trend_stock_counts", "label": "趋势个股数量", "renderer": self._render_trend_stock_chart},
            {"key": "momentum_5d_values", "label": "5日动能", "renderer": self._render_momentum_chart},
            {"key": "free_mv_pctile_values", "label": "自由流通分位(5年)", "renderer": self._render_free_float_chart},
        ]
        self.chart_checkboxes = {}
        self.selected_charts = [cfg["key"] for cfg in self.available_charts]
        self.active_charts = []
        self.active_axes = []
        self.primary_ax = None
        self.selected_start_index = None
        self.selected_end_index = None
        
        # 保存父窗口引用
        self.parent_window = parent
        self.date_strings = [self._format_date_item(d) for d in self.chart_data.get('date_list', [])]
        self.date_to_index = {date: idx for idx, date in enumerate(self.date_strings)}
        if self.date_strings:
            self.selected_start_index = 0
            self.selected_end_index = len(self.date_strings) - 1
        self.selected_range_lines = []
        
        title = f"{industry_name} - 联动放大（完整历史）"
        self.setWindowTitle(title)
        
        # 创建主窗口部件
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)

        # 顶部控制区：自定义联动图选择 + 日期跳转
        control_widget = QWidget()
        control_layout = QHBoxLayout(control_widget)
        control_layout.setContentsMargins(4, 0, 4, 0)
        control_layout.setSpacing(8)
        control_widget.setStyleSheet("""
            QWidget { background: #f8f0d8; }
            QComboBox, QLineEdit {
                background: #fff9e6;
                border: 1px solid #d8c79c;
                padding: 2px 6px;
                border-radius: 3px;
            }
            QLabel { background: transparent; }
        """)

        control_layout.addWidget(QLabel("联动图:"))
        for cfg in self.available_charts:
            cb = QCheckBox(cfg["label"])
            cb.setChecked(True)
            cb.stateChanged.connect(self.on_chart_selection_changed)
            self.chart_checkboxes[cfg["key"]] = cb
            control_layout.addWidget(cb)

        control_layout.addStretch()
        control_layout.addWidget(QLabel("显示区间:"))
        self.start_date_combo = QComboBox()
        self.start_date_combo.setEditable(True)
        self.start_date_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.start_date_combo.setMinimumWidth(120)

        self.end_date_combo = QComboBox()
        self.end_date_combo.setEditable(True)
        self.end_date_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.end_date_combo.setMinimumWidth(120)

        for date_str in self.date_strings:
            self.start_date_combo.addItem(date_str)
            self.end_date_combo.addItem(date_str)

        if self.date_strings:
            self.start_date_combo.setCurrentIndex(0)
            self.end_date_combo.setCurrentIndex(len(self.date_strings) - 1)

        apply_range_btn = QPushButton("应用")
        apply_range_btn.setFixedWidth(56)
        apply_range_btn.clicked.connect(self.on_apply_range_clicked)

        control_layout.addWidget(self.start_date_combo)
        control_layout.addWidget(QLabel("~"))
        control_layout.addWidget(self.end_date_combo)
        control_layout.addWidget(apply_range_btn)

        layout.addWidget(control_widget)
        
        # 创建新的Figure和Canvas
        self.figure = Figure(figsize=(14, 12), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setStyleSheet("""
            QToolBar { background: #f8f0d8; border: 1px solid #e2d8b0; }
            QToolButton {
                background: #f8f0d8;
                border: none;
                padding: 4px 6px;
                margin: 2px;
            }
            QToolButton:hover {
                background: #f0e8c8;
                border: 1px solid #d3c79c;
                border-radius: 3px;
            }
            QToolButton:pressed {
                background: #e8ddb4;
                border: 1px solid #cbb88c;
                border-radius: 3px;
            }
        """)
        
        # 十字线相关变量
        self.crosshair_enabled = True
        self.vertical_lines = []  # 存储所有子图的垂直线
        self.text_annotations = []  # 存储所有子图的文本标注
        
        # Y轴自动调节相关变量（简化版）
        self.last_xlim = None
        self.y_adjust_enabled = True
        
        # 添加到布局
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)
        
        # 绘制图表
        self.render_charts()
        
        # 连接事件
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('axes_leave_event', self.on_mouse_leave)
        self.canvas.mpl_connect('button_release_event', self.on_view_changed)
        
        # 设置窗口大小和位置
        self.resize(1400, 1000)
        self.show()
    
    def render_charts(self):
        """渲染勾选后的联动图表"""
        try:
            # 验证数据完整性
            if not self.chart_data:
                self._show_no_data_message("暂无图表数据")
                return

            previous_xlim = self.primary_ax.get_xlim() if self.primary_ax else None
            self._remove_crosshairs()
            self._clear_range_lines()

            # 清除图形并设置背景
            self.figure.clear()
            self.figure.patch.set_facecolor('#FFFBE6')

            # 提取通用数据
            date_list = self.chart_data.get('date_list', [])
            if not date_list:
                self._show_no_data_message("暂无日期数据")
                return

            indices = np.arange(len(date_list))
            selected_configs = self._get_selected_chart_configs()
            if not selected_configs:
                self._show_no_data_message("请至少选择一个图表")
                return

            grid_spec = self.figure.add_gridspec(len(selected_configs), 1, hspace=0.25)
            axes = []
            for i, cfg in enumerate(selected_configs):
                share_ax = axes[0] if axes else None
                ax = self.figure.add_subplot(grid_spec[i, 0], sharex=share_ax)
                ax.set_facecolor('#FFFBE6')
                axes.append(ax)

            self.ax1 = self.ax2 = self.ax3 = self.ax4 = self.ax5 = self.ax6 = self.ax7 = self.ax8 = None
            self.active_axes = axes
            self.active_charts = selected_configs
            self.primary_ax = axes[0] if axes else None

            self._render_all_subcharts(axes, selected_configs, indices, date_list)

            # 设置X轴标签（只在最后一个子图显示）
            self._set_x_labels(axes[-1], indices, date_list)

            # 隐藏除了最后一个子图外的X轴标签
            for ax in axes[:-1]:
                ax.tick_params(labelbottom=False)

            # 调整布局
            self.figure.subplots_adjust(left=0.1, right=0.95, top=0.95, bottom=0.08, hspace=0.25)

            # 保持之前的视图范围（如果有），否则应用日期区间
            if previous_xlim and self.primary_ax:
                try:
                    self.primary_ax.set_xlim(previous_xlim)
                except Exception:
                    pass
            else:
                self._apply_selected_range_limits()

            self._redraw_selected_range_lines()
            self._auto_adjust_y_axes(force=True)
            self.canvas.draw_idle()

        except Exception as e:
            import traceback
            self._show_error_message(f"图表渲染失败: {str(e)}")
    
    def _show_no_data_message(self, message):
        """显示无数据信息"""
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor('#FFFBE6')
        ax.text(0.5, 0.5, message, 
               horizontalalignment='center', verticalalignment='center',
               transform=ax.transAxes, color='gray', fontsize=16)
        ax.set_title(f'{self.industry_name} - 联动放大', 
                     pad=15, fontsize=14)
        self.canvas.draw_idle()
    
    def _show_error_message(self, message):
        """显示错误信息"""
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor('#FFFBE6')
        ax.text(0.5, 0.5, message, 
               horizontalalignment='center', verticalalignment='center',
               transform=ax.transAxes, color='red', fontsize=14)
        ax.set_title(f'{self.industry_name} - 联动放大（错误）', 
                     pad=15, fontsize=14, color='red')
        self.canvas.draw_idle()

    def _get_selected_chart_configs(self):
        """获取当前选择需要联动展示的图表配置"""
        if self.selected_charts:
            keys = set(self.selected_charts)
            configs = [cfg for cfg in self.available_charts if cfg["key"] in keys]
        else:
            configs = list(self.available_charts)

        if not configs and self.available_charts:
            configs = [self.available_charts[0]]
        return configs

    def on_chart_selection_changed(self, state):
        """用户勾选/取消联动子图时重新渲染"""
        if not self.chart_checkboxes:
            return

        selected_keys = [key for key, cb in self.chart_checkboxes.items() if cb.isChecked()]
        if not selected_keys:
            print("至少选择一个图表进行联动放大")
            fallback_key = self.selected_charts[0] if self.selected_charts else self.available_charts[0]["key"]
            cb = self.chart_checkboxes.get(fallback_key)
            if cb:
                cb.blockSignals(True)
                cb.setChecked(True)
                cb.blockSignals(False)
            selected_keys = [fallback_key]

        self.selected_charts = selected_keys
        self.render_charts()

    def _clear_range_lines(self):
        """移除日期区间定位线"""
        for line in getattr(self, 'selected_range_lines', []):
            try:
                line.remove()
            except Exception:
                pass
        self.selected_range_lines = []

    def _redraw_selected_range_lines(self):
        """根据当前选择的日期区间重新绘制定位线"""
        self._clear_range_lines()
        if self.selected_start_index is None or self.selected_end_index is None or not self.active_axes:
            return
        for ax in self.active_axes:
            start_line = ax.axvline(
                x=self.selected_start_index,
                color='#1976D2',
                linestyle='--',
                alpha=0.65,
                linewidth=1.2,
                zorder=9
            )
            end_line = ax.axvline(
                x=self.selected_end_index,
                color='#1976D2',
                linestyle='--',
                alpha=0.65,
                linewidth=1.2,
                zorder=9
            )
            self.selected_range_lines.extend([start_line, end_line])

    def _format_date_item(self, date_item):
        """统一日期展示格式"""
        if isinstance(date_item, str):
            return date_item
        try:
            return date_item.strftime('%Y-%m-%d')
        except Exception:
            return str(date_item)

    def on_apply_range_clicked(self):
        """应用用户选择的日期区间"""
        start_text = self.start_date_combo.currentText().strip()
        end_text = self.end_date_combo.currentText().strip()
        self._update_selected_range(start_text, end_text)
        self._apply_selected_range_limits()
        self._redraw_selected_range_lines()
        self._auto_adjust_y_axes(force=True)
        self.canvas.draw_idle()

    def _update_selected_range(self, start_date_str, end_date_str):
        """记录并校验选中的日期区间"""
        if not start_date_str or not end_date_str:
            return
        start_idx = self.date_to_index.get(start_date_str)
        end_idx = self.date_to_index.get(end_date_str)
        if start_idx is None or end_idx is None:
            print(f"日期区间无效: {start_date_str} ~ {end_date_str}")
            return
        if start_idx > end_idx:
            start_idx, end_idx = end_idx, start_idx
            self.start_date_combo.blockSignals(True)
            self.end_date_combo.blockSignals(True)
            self.start_date_combo.setCurrentText(self.date_strings[start_idx])
            self.end_date_combo.setCurrentText(self.date_strings[end_idx])
            self.start_date_combo.blockSignals(False)
            self.end_date_combo.blockSignals(False)
        self.selected_start_index = start_idx
        self.selected_end_index = end_idx

    def _apply_selected_range_limits(self):
        """根据选择的时间段调整X轴显示范围"""
        if not self.primary_ax or self.selected_start_index is None or self.selected_end_index is None:
            return
        left = self.selected_start_index
        right = self.selected_end_index
        if left == right:
            left = max(0, left - 5)
            right = min(len(self.date_strings) - 1, right + 5)
        self.primary_ax.set_xlim(left, right)
        self.last_xlim = None

    def _auto_adjust_y_axes(self, force=False):
        """根据当前可见范围自动调整所有子图Y轴"""
        if not self.y_adjust_enabled or not self.primary_ax or not self.active_axes:
            return
        try:
            current_xlim = self.primary_ax.get_xlim()

            if not force and self.last_xlim is not None:
                xlim_range = self.last_xlim[1] - self.last_xlim[0]
                threshold = xlim_range * 0.05
                if (abs(current_xlim[0] - self.last_xlim[0]) <= threshold and
                        abs(current_xlim[1] - self.last_xlim[1]) <= threshold):
                    return

            self.last_xlim = current_xlim
            for cfg, ax in zip(self.active_charts, self.active_axes):
                self._adjust_y_axis_for_visible_data(ax, cfg["key"], current_xlim)
        except Exception:
            pass
    
    def _render_all_subcharts(self, axes, selected_configs, indices, date_list):
        """渲染所有被选择的子图"""
        for cfg, ax in zip(selected_configs, axes):
            data = self.chart_data.get(cfg["key"], [])
            if data:
                cfg["renderer"](ax, indices, data, date_list)
            else:
                self._render_empty_chart(ax, f"暂无{cfg['label']}数据", cfg["label"])
    
    def _render_empty_chart(self, ax, message, title):
        """渲染空图表"""
        ax.text(0.5, 0.5, message, 
               horizontalalignment='center', verticalalignment='center',
               transform=ax.transAxes, color='gray', fontsize=12)
        ax.set_title(f'{self.industry_name} - {title}', pad=10, fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    def _render_ranking_chart(self, ax, indices, ranks, date_list):
        """绘制排名走势图 - 参考单图优化"""
        # 转换为numpy数组提高性能
        ranks_array = np.array(ranks)
        indices_array = np.array(indices)
        
        # 绘制主线条（与单图保持一致的颜色）
        ax.plot(indices_array, ranks_array, color='#2E8B57', linewidth=2, alpha=0.8)
        
        # 设置标题和标签
        ax.set_ylabel('排名', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 排名走势', pad=10, fontsize=12, color='black')
        
        # Y轴反向（排名越小越靠上）
        ax.invert_yaxis()
        
        # 添加网格
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
        
        # 添加前10名分界线
        if len(ranks) > 0:
            ax.axhline(y=10.5, color='red', linestyle='--', alpha=0.5, linewidth=1)
            ax.text(indices[0], 10.5, 'TOP 10', color='red', alpha=0.8, 
                   verticalalignment='bottom', horizontalalignment='left', fontsize=9)
    def _render_crowding_chart(self, ax, indices, crowding_values, date_list):
        """绘制拥挤度走势图 - 参考单图优化"""
        # 绘制主线条（总口径）
        ax.plot(indices, crowding_values, color='#8B4513', linewidth=2, alpha=0.8, label="总口径")

        trend_crowding_values = self.chart_data.get('trend_crowding_values', []) if isinstance(self.chart_data, dict) else []
        if trend_crowding_values and len(trend_crowding_values) == len(indices):
            ax.plot(indices, trend_crowding_values, color='gray', linewidth=1.5, linestyle='--', alpha=0.85, label="趋势口径")
            ax.scatter(indices, trend_crowding_values, color='gray', s=16, zorder=4, alpha=0.55)
        
        # 设置标题和标签
        ax.set_ylabel('拥挤度(%)', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 拥挤度走势(总/趋势)', pad=10, fontsize=12, color='black')
        
        # 添加拥挤度参考线
        ax.axhline(y=50, color='gray', linestyle='--', alpha=0.4, linewidth=1)
        ax.axhline(y=90, color='orange', linestyle='--', alpha=0.4, linewidth=1)
        ax.axhline(y=98, color='red', linestyle='--', alpha=0.4, linewidth=1)
        
        # 添加参考线标签
        if len(crowding_values) > 0:
            ax.text(indices[-1], 50, '50%', color='gray', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=8)
            ax.text(indices[-1], 90, '90%', color='orange', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=8)
            ax.text(indices[-1], 98, '98%', color='red', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=8)
        
        # 添加网格
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
        if trend_crowding_values and len(trend_crowding_values) == len(indices):
            ax.legend(loc='upper left', fontsize=9, frameon=False)

    def _render_trend_liquidity_amount_chart(self, ax, indices, amount_values, date_list):
        """绘制趋势流动性金额走势图（亿元）"""
        amount_array = np.array(amount_values)
        ax.plot(indices, amount_array, color='#1E88E5', linewidth=2, alpha=0.85, rasterized=True)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3, linewidth=1)

        if len(amount_array) > 0:
            last_idx = indices[-1]
            last_val = amount_array[-1]
            ax.scatter([last_idx], [last_val], color='#1E88E5', s=60, zorder=5,
                      edgecolors='white', linewidths=1, alpha=0.9)
            display_val = f'{last_val:.0f}亿' if abs(last_val) >= 100 else f'{last_val:.1f}亿'
            ax.annotate(display_val,
                       (last_idx, last_val),
                       xytext=(0, 12 if last_val >= 0 else -12),
                       textcoords='offset points',
                       ha='center',
                       va='bottom' if last_val >= 0 else 'top',
                       color='#1E88E5',
                       fontsize=10,
                       weight='bold')
        
        # 添加网格
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    
    def _render_trend_stock_chart(self, ax, indices, trend_counts, date_list):
        """绘制趋势个股数量走势图"""
        try:
            trend_counts_int = []
            for value in trend_counts:
                try:
                    trend_counts_int.append(int(value))
                except (TypeError, ValueError):
                    trend_counts_int.append(0)
            ax.plot(indices, trend_counts_int, color='#1565C0', linewidth=2, alpha=0.8)

            total_stocks = 0
            if hasattr(self, 'parent_window') and self.parent_window is not None:
                total_stocks = getattr(self.parent_window, 'industry_total_stock_counts', {}).get(self.industry_name, 0)
            elif hasattr(self, 'industry_total_stock_counts'):
                total_stocks = self.industry_total_stock_counts.get(self.industry_name, 0)

            if len(trend_counts_int) > 0:
                last_idx = indices[-1]
                last_trend = trend_counts_int[-1]
                if total_stocks:
                    label_text = f'{last_trend}/{total_stocks}'
                else:
                    label_text = f'{last_trend}'
                ax.annotate(label_text,
                            (last_idx, last_trend),
                            xytext=(0, 10 if last_trend >= 0 else -10),
                            textcoords='offset points',
                            ha='center',
                            va='bottom' if last_trend >= 0 else 'top',
                            color='#0D47A1',
                            fontsize=9,
                            weight='bold' if last_trend > 0 else 'normal')
        except Exception:
            ax.text(0.5, 0.5, '趋势个股数据错误',
                    horizontalalignment='center', verticalalignment='center',
                    transform=ax.transAxes, color='gray')

        ax.set_ylabel('趋势个股(支)', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 趋势个股数量走势', pad=10, fontsize=12, color='black')
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    
    def _render_trend_liquidity_chart(self, ax, indices, trend_liquidity_values, date_list):
        """绘制趋势流动性比例走势图 - 参考单图优化"""
        # 绘制主线条（与单图保持一致的颜色）
        ax.plot(indices, trend_liquidity_values, color='#006400', linewidth=2, 
               alpha=0.8, rasterized=True)
        
        # 设置标题和标签
        ax.set_ylabel('趋势流动性比例', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 趋势流动性比例走势', pad=10, fontsize=12, color='black')
        
        # 设置Y轴范围
        ax.set_ylim(0, 1)
        
        # 添加趋势流动性比例参考线
        ax.axhline(y=0.4, color='gray', linestyle='--', alpha=0.4, linewidth=1)
        ax.axhline(y=0.6, color='orange', linestyle='--', alpha=0.4, linewidth=1)
        ax.axhline(y=0.8, color='red', linestyle='--', alpha=0.4, linewidth=1)
        
        # 添加参考线标签
        if len(trend_liquidity_values) > 0:
            ax.text(indices[-1], 0.4, '0.4', color='gray', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=8)
            ax.text(indices[-1], 0.6, '0.6', color='orange', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=8)
            ax.text(indices[-1], 0.8, '0.8', color='red', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=8)
        
        # 添加最新数据点标记
        if len(trend_liquidity_values) > 0:
            last_idx = indices[-1]
            last_value = trend_liquidity_values[-1]
            
            # 根据值确定颜色
            if last_value >= 0.8:
                point_color = 'darkred'
            elif last_value >= 0.6:
                point_color = 'orange'
            elif last_value >= 0.4:
                point_color = 'green'
            else:
                point_color = 'gray'
            
            # 添加最新数据点
            ax.scatter([last_idx], [last_value], color=point_color, s=50, zorder=5,
                      edgecolors='white', linewidths=1, alpha=0.9)
            
            # 添加数值标签（简化版，避免重叠）
            ax.annotate(f'{last_value:.3f}', 
                       (last_idx, last_value),
                       xytext=(0, 10), 
                       textcoords='offset points',
                       ha='center',
                       color=point_color,
                       fontsize=9,
                       weight='bold' if last_value >= 0.6 else 'normal',
                       bbox=dict(boxstyle="round,pad=0.2", 
                               facecolor='white', 
                               edgecolor=point_color,
                               alpha=0.8))
        
        # 添加网格
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    
    def _render_momentum_chart(self, ax, indices, momentum_values, date_list):
        """绘制5日动能走势图 - 性能优化版本，参考趋势流动性比例走势"""
        # 转换为numpy数组并转换为亿元单位
        momentum_array = np.array(momentum_values)
        momentum_yi = momentum_array / 100000000  # 转换为亿元
        
        # 绘制动能曲线（添加光栅化提升性能）
        ax.plot(indices, momentum_yi, color='#800080', linewidth=2, alpha=0.8, rasterized=True)
        
        # 添加零线
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.7, linewidth=1)
        
        # 优化填充正负区域（光栅化+合并操作）
        ax.fill_between(indices, momentum_yi, 0, 
                        where=(momentum_yi >= 0), color='red', alpha=0.2, 
                        interpolate=True, rasterized=True)
        ax.fill_between(indices, momentum_yi, 0,
                        where=(momentum_yi < 0), color='green', alpha=0.2, 
                        interpolate=True, rasterized=True)
        
        # 计算动态参考线（基于数据范围）
        if len(momentum_yi) > 0:
            max_val = max(momentum_yi)
            min_val = min(momentum_yi)
            
            # 添加动态参考线（类似趋势流动性的参考线系统）
            if max_val > 50:
                ax.axhline(y=50, color='gray', linestyle='--', alpha=0.4, linewidth=1)
                ax.text(indices[-1], 50, '50', color='gray', alpha=0.8,
                       verticalalignment='center', horizontalalignment='right', fontsize=8)
            if max_val > 100:
                ax.axhline(y=100, color='orange', linestyle='--', alpha=0.4, linewidth=1)
                ax.text(indices[-1], 100, '100', color='orange', alpha=0.8,
                       verticalalignment='center', horizontalalignment='right', fontsize=8)
            if max_val > 200:
                ax.axhline(y=200, color='red', linestyle='--', alpha=0.4, linewidth=1)
                ax.text(indices[-1], 200, '200', color='red', alpha=0.8,
                       verticalalignment='center', horizontalalignment='right', fontsize=8)
        
        # 设置标题和标签
        ax.set_ylabel('动能(亿)', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 5日动能走势', pad=10, fontsize=12, color='black')
        
        # 添加最新数据点标记（简化版）
        if len(momentum_yi) > 0:
            last_idx = indices[-1]
            last_value = momentum_yi[-1]
            
            # 根据正负值确定颜色
            point_color = 'darkred' if last_value >= 0 else 'darkgreen'
            
            # 添加最新数据点
            ax.scatter([last_idx], [last_value], color=point_color, s=50, zorder=5,
                      edgecolors='white', linewidths=1, alpha=0.9)
            
            # 简化数值标签（移除复杂的bbox）
            ax.annotate(f'{last_value:.1f}', 
                       (last_idx, last_value),
                       xytext=(0, 10 if last_value >= 0 else -10), 
                       textcoords='offset points',
                       ha='center',
                       va='bottom' if last_value >= 0 else 'top',
                       color=point_color,
                       fontsize=9,
                       weight='bold')
        
        # 添加网格
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    
    def _render_free_float_chart(self, ax, indices, pctile_values, date_list):
        """绘制自由流通市值5年分位走势（百分比）"""
        pctile_array = np.array(pctile_values) if pctile_values else np.array([])

        if pctile_array.size > 0:
            ax.plot(indices, pctile_array, color='#43A047', linewidth=1.8, linestyle='-', alpha=0.9, label='5年分位(%)')

        ax.set_ylabel('分位(%)', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 自由流通分位(5年)', pad=10, fontsize=12, color='black')
        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')

        if pctile_array.size > 0:
            last_idx = indices[-1]
            last_pct = pctile_array[-1]
            ax.scatter([last_idx], [last_pct], color='#43A047', s=45, zorder=5, edgecolors='white', linewidths=1)
            ax.annotate(f'{last_pct:.1f}%', (last_idx, last_pct),
                        xytext=(0, 10), textcoords='offset points', ha='center',
                        color='#43A047', fontsize=9, weight='bold')
            ax.legend(loc='upper right', fontsize=9, framealpha=0.8)
    
    def _render_free_float_chart(self, ax, indices, pctile_values, date_list):
        """绘制自由流通市值5年分位走势（百分比）"""
        pctile_array = np.array(pctile_values) if pctile_values else np.array([])

        if pctile_array.size > 0:
            ax.plot(indices, pctile_array, color='#43A047', linewidth=1.8, linestyle='-', alpha=0.9, label='5年分位(%)')

        ax.set_ylabel('5年分位(%)', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - 自由流通分位(5年)', pad=10, fontsize=12, color='black')
        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')

        # 最新值标记
        if pctile_array.size > 0:
            last_idx = indices[-1]
            last_pct = pctile_array[-1]
            ax.scatter([last_idx], [last_pct], color='#43A047', s=45, zorder=5, edgecolors='white', linewidths=1)
            ax.annotate(f'{last_pct:.1f}%', (last_idx, last_pct),
                        xytext=(0, 10), textcoords='offset points', ha='center',
                        color='#43A047', fontsize=9, weight='bold')

        if pctile_array.size > 0:
            ax.legend(loc='upper right', fontsize=9, framealpha=0.8)

    def _render_adx_chart(self, ax, indices, adx_values, date_list):
        """绘制ADX趋势比例走势图表 - 参考单图优化"""
        # 绘制主线条（与单图保持一致的颜色）
        ax.plot(indices, adx_values, color='#4169E1', linewidth=2, alpha=0.8)
        
        # 设置标题和标签
        ax.set_ylabel('ADX趋势比例', fontsize=12, color='black')
        ax.set_title(f'{self.industry_name} - ADX趋势比例走势', pad=10, fontsize=12, color='black')
        
        # 设置Y轴范围
        ax.set_ylim(0, 1)
        
        # 添加ADX比例参考线
        ax.axhline(y=0.4, color='gray', linestyle='--', alpha=0.4, linewidth=1)
        ax.axhline(y=0.6, color='orange', linestyle='--', alpha=0.4, linewidth=1)
        ax.axhline(y=0.8, color='red', linestyle='--', alpha=0.4, linewidth=1)
        
        # 添加参考线标签
        if len(adx_values) > 0:
            ax.text(indices[-1], 0.4, '0.4', color='gray', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=8)
            ax.text(indices[-1], 0.6, '0.6', color='orange', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=8)
            ax.text(indices[-1], 0.8, '0.8', color='red', alpha=0.8, 
                   verticalalignment='center', horizontalalignment='right', fontsize=8)
        
        # 添加网格
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    
    def _set_x_labels(self, ax, indices, date_list):
        """设置X轴标签 - 参考单图优化"""
        # 动态计算标签间隔
        if len(indices) <= 10:
            step = 1
        elif len(indices) <= 30:
            step = 2
        else:
            step = max(1, len(indices) // 15)
        
        tick_indices = indices[::step]
        
        # 确保包含最后一个点
        if len(tick_indices) > 0 and tick_indices[-1] != indices[-1]:
            tick_indices = np.append(tick_indices, indices[-1])
        
        # 处理日期格式化
        tick_labels = []
        for i in tick_indices:
            date_item = date_list[i]
            if isinstance(date_item, str):
                try:
                    from datetime import datetime
                    date_obj = datetime.strptime(date_item, '%Y-%m-%d')
                    tick_labels.append(date_obj.strftime('%m-%d'))
                except ValueError:
                    tick_labels.append(str(date_item)[-5:] if len(str(date_item)) > 5 else str(date_item))
            else:
                # datetime对象
                tick_labels.append(date_item.strftime('%m-%d'))
        
        ax.set_xticks(tick_indices)
        ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=9)
    
    def on_view_changed(self, event):
        """视图变化时触发Y轴自动调整 - 简化优化版"""
        self._auto_adjust_y_axes()
    
    def _adjust_y_axis_for_visible_data(self, ax, data_type, xlim):
        """根据可见数据范围调整Y轴 - 优化版"""
        try:
            data = self.chart_data.get(data_type, [])
            if not data:
                return
            
            # 获取可见范围内的数据索引
            start_idx = max(0, int(xlim[0]))
            end_idx = min(len(data), int(xlim[1]) + 1)
            
            if start_idx >= end_idx:
                return
                
            visible_data = data[start_idx:end_idx]
            if not visible_data:
                return
                
            min_val = min(visible_data)
            max_val = max(visible_data)
            
            # 为不同类型的图表设置不同的Y轴调整策略
            if data_type == 'ranks':
                # 排名图：倒序，给最小值(最好排名)留余量
                margin = max(1, (max_val - min_val) * 0.1)
                ax.set_ylim(max_val + margin, min_val - margin)
                
            elif data_type == 'adx_values' or data_type == 'trend_liquidity_values':
                # ADX和趋势流动性图：0-1范围内动态调整
                margin = max(0.05, (max_val - min_val) * 0.15)
                new_min = max(0, min_val - margin)
                new_max = min(1, max_val + margin)
                ax.set_ylim(new_min, new_max)
                
            elif data_type == 'trend_stock_counts':
                margin = max(1, (max_val - min_val) * 0.2)
                new_min = max(0, min_val - margin)
                new_max = max_val + margin
                ax.set_ylim(new_min, new_max)
                
            elif data_type == 'trend_liquidity_amount_values':
                margin = (max_val - min_val) * 0.2 if max_val != min_val else max(1, abs(max_val) * 0.1)
                new_min = min_val - margin
                new_max = max_val + margin
                if min_val > 0:
                    new_min = min(new_min, 0)
                if max_val < 0:
                    new_max = max(new_max, 0)
                ax.set_ylim(new_min, new_max)
                
            elif data_type == 'momentum_5d_values':
                # 5日动能图：转换为亿元单位并自动调整范围
                visible_data_yi = [v / 100000000 for v in visible_data]
                min_yi = min(visible_data_yi)
                max_yi = max(visible_data_yi)
                margin = (max_yi - min_yi) * 0.1 if max_yi != min_yi else max(1, abs(max_yi) * 0.1)
                
                # 确保零线可见
                new_min = min_yi - margin
                new_max = max_yi + margin
                if min_yi > 0:
                    new_min = min(new_min, 0)
                if max_yi < 0:
                    new_max = max(new_max, 0)
                    
                ax.set_ylim(new_min, new_max)
            
            elif data_type == 'free_mv_pctile_values':
                margin = (max_val - min_val) * 0.15 if max_val != min_val else 5
                new_min = max(0, min_val - margin)
                new_max = max_val + margin
                ax.set_ylim(new_min, new_max)
                
            else:
                # 拥挤度等其他图表：上下留15%余量
                margin = (max_val - min_val) * 0.15 if max_val != min_val else 5
                ax.set_ylim(min_val - margin, max_val + margin)
                
        except Exception:
            pass  # 静默处理异常
    
    def on_mouse_move(self, event):
        """鼠标移动事件 - 参考单图优化"""
        # 检查toolbar是否处于活动模式（缩放/平移）
        if hasattr(self, 'toolbar') and self.toolbar.mode:
            return
            
        if not self.crosshair_enabled or not event.inaxes:
            return
        
        # 更新十字线
        self._update_crosshairs(event)
    
    def on_mouse_leave(self, event):
        """鼠标离开事件处理 - 隐藏十字线"""
        try:
            self._remove_crosshairs()
            self.canvas.draw_idle()
        except Exception:
            pass  # 静默处理异常
    
    def _remove_crosshairs(self):
        """移除所有十字线和注释"""
        # 移除垂直线
        for line in self.vertical_lines:
            try:
                line.remove()
            except:
                pass
        self.vertical_lines.clear()
        
        # 移除文本标注
        for annotation in self.text_annotations:
            try:
                annotation.remove()
            except:
                pass
        self.text_annotations.clear()
    
    def _update_crosshairs(self, event):
        """更新联动十字线 - 参考单图优化"""
        if not event.inaxes or not self.active_axes:
            return
        
        try:
            # 移除之前的十字线
            self._remove_crosshairs()
            
            # 获取鼠标位置的X坐标
            x_pos = event.xdata
            if x_pos is None:
                return
            
            # 获取数据信息
            date_str, data_values = self._get_multi_data_at_position(x_pos)
            
            # 在所有子图上绘制垂直线和标注
            for ax, cfg in zip(self.active_axes, self.active_charts):
                if ax is None:
                    continue
                
                # 绘制垂直线（使用实线，与单图保持一致）
                vline = ax.axvline(x=x_pos, color='red', linestyle='-', 
                                  alpha=0.6, linewidth=1, zorder=10)
                self.vertical_lines.append(vline)
                
                # 添加文本标注
                value = data_values.get(cfg["key"])
                if value is not None:
                    text = self._format_multi_annotation_text(date_str, value, cfg["label"], cfg["key"])
                    
                    # 智能确定文本位置
                    y_value = value if isinstance(value, (int, float)) else 0
                    text_x, text_y, ha, va = self._calculate_multi_text_position(ax, x_pos, y_value)
                    
                    # 添加文本注释
                    annotation = ax.text(text_x, text_y, text, 
                                        bbox=dict(boxstyle="round,pad=0.3", 
                                                facecolor="white", 
                                                edgecolor="gray", 
                                                alpha=0.9),
                                        ha=ha, va=va, fontsize=9)
                    self.text_annotations.append(annotation)
            
            # 重绘画布
            self.canvas.draw_idle()
            
        except Exception:
            pass  # 静默处理异常
    
    def _get_multi_data_at_position(self, x):
        """获取指定位置各子图的数据"""
        date_str = ""
        data_values = {}
        
        # 获取索引
        idx = int(round(x))
        date_list = self.chart_data.get('date_list', [])
        
        # 获取日期
        if date_list and 0 <= idx < len(date_list):
            date_item = date_list[idx]
            if isinstance(date_item, str):
                date_str = date_item
            else:
                date_str = date_item.strftime('%Y-%m-%d')
        
        # 获取各图表数据
        for cfg in self.active_charts:
            data = self.chart_data.get(cfg["key"], [])
            if data and 0 <= idx < len(data):
                data_values[cfg["key"]] = data[idx]
            else:
                data_values[cfg["key"]] = None

        return date_str, data_values
    
    def _format_multi_annotation_text(self, date_str, data_value, data_type, chart_type):
        """格式化多图标注文本"""
        if data_value is not None and date_str:
            if chart_type in ('adx_values', 'trend_liquidity_values'):  
                return f"日期: {date_str}\n{data_type}: {data_value:.3f}"
            elif chart_type == 'trend_liquidity_amount_values':
                return f"日期: {date_str}\n{data_type}: {data_value:.1f}亿"
            elif chart_type == 'crowding_values':  
                return f"日期: {date_str}\n{data_type}: {data_value:.1f}%"
            elif chart_type == 'momentum_5d_values':
                # 转换为亿元单位显示
                value_yi = data_value / 100000000
                return f"日期: {date_str}\n{data_type}: {value_yi:.1f}亿"
            elif chart_type == 'free_mv_pctile_values':
                return f"日期: {date_str}\n{data_type}: {data_value:.2f}%"
            else:  # 排名
                if isinstance(data_value, (int, float)) and data_value == int(data_value):
                    return f"日期: {date_str}\n{data_type}: {int(data_value)}"
                else:
                    return f"日期: {date_str}\n{data_type}: {data_value:.1f}"
        else:
            return f"无数据"
    
    def _calculate_multi_text_position(self, ax, x, y):
        """计算多图文本位置"""
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        
        x_range = xlim[1] - xlim[0]
        y_range = ylim[1] - ylim[0]
        
        # 水平位置
        if x > (xlim[0] + xlim[1]) / 2:
            text_x = x - x_range * 0.02
            ha = 'right'
        else:
            text_x = x + x_range * 0.02
            ha = 'left'
        
        # 垂直位置
        if y > (ylim[0] + ylim[1]) / 2:
            text_y = y - y_range * 0.02
            va = 'top'
        else:
            text_y = y + y_range * 0.02
            va = 'bottom'
        
        return text_x, text_y, ha, va


class WorkerSignalEmitter(QObject):
    data_loaded = pyqtSignal(dict)

class StockLoader(QRunnable):
    """多线程股票数据加载器"""
    def __init__(self, stock_files, processed_dir, signal_emitter):
        super().__init__()
        self.stock_files = stock_files
        self.processed_dir = processed_dir
        self.stock_data = {}
        self.signal_emitter = signal_emitter

    def run(self):
        for stock_code, stock_name, stock_file_path in self.stock_files:
            try:
                if os.path.exists(stock_file_path):
                    data = pd.read_pickle(stock_file_path)
                    self.stock_data[stock_code] = data
            except Exception as e:
                print(f"[StockLoader] 加载股票 {stock_code} 数据失败: {e}")
        self.signal_emitter.data_loaded.emit(self.stock_data)

class IndustryStockViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.setWindowTitle("行业个股查看器")
        apply_screen_scaling(self, width_ratio=0.9, height_ratio=0.9, min_width=1400, min_height=900)
        
        # 初始化线程池
        self.thread_pool = QThreadPool()
        print(f"多线程池最大线程数: {self.thread_pool.maxThreadCount()}")
        
        # 初始化数据属性
        self.market_structure_df = None
        self.industry_stocks_df = None
        self.adx_data = None
        self.trend_liquidity_data = None
        self.trend_liquidity_amount_data = None
        self.momentum_data = None
        self.momentum_data_dict = None
        
        # 当前选择的行业及当前图表类型（用于第四列联动/放大）
        self.current_selected_industry = None
        self.active_chart_type = 0   # 与下拉框保持一致的默认值
        self.history_axes = {}       # 记录第三列各子图与图表类型的映射
        self._table_last_user_sort = {}  # 记录用户触发的表格排序 (避免刷新时行移动导致重复/残留)
        
        # 联动放大数据缓存
        self.multi_chart_cache = {}
        
        # === 数据缓存机制 ===
        self.max_cache_size = 2000   # 最大缓存股票数量（更大容量以减少清理频次）
        self.cache_enabled = True    # 缓存开关
        self.stock_cache_ttl = 24 * 3600  # 24小时
        self.industry_cache_size = 500
        self.industry_cache_ttl = 6 * 3600  # 6小时
        self.history_cache_size = 300
        self.history_cache_ttl = 12 * 3600  # 12小时

        self.stock_data_cache = CacheManager(
            name="stock",
            max_size=self.max_cache_size,
            ttl_seconds=self.stock_cache_ttl,
            enabled=self.cache_enabled
        )
        self.industry_cache = CacheManager(
            name="industry",
            max_size=self.industry_cache_size,
            ttl_seconds=self.industry_cache_ttl,
            enabled=self.cache_enabled
        )
        self.history_ranking_cache = CacheManager(
            name="history",
            max_size=self.history_cache_size,
            ttl_seconds=self.history_cache_ttl,
            enabled=self.cache_enabled
        )
        self.cache_hit_count = 0    # 缓存命中计数
        self.cache_miss_count = 0   # 缓存未命中计数
        
        # 新增分层缓存配置
        self.hot_industry_cache_size = 10   # 热门行业缓存数量（优化：减少预加载压力）
        self.adx_cache = {}                 # ADX数据缓存
        self.trend_liquidity_cache = {}     # 趋势流动性数据缓存
        self.momentum_5d_cache = {}         # 5日动能数据缓存
        self.industry_breakthrough_cache = {}  # 行业突破个股数量缓存 {date: {industry: count}}
        self.industry_stock_map = {}        # 行业 -> [(code, name, file_path)]
        self.date_to_index = {}             # 日期字符串 -> DataFrame索引
        self.date_str_to_ts = {}            # 日期字符串 -> Timestamp
        self.previous_trading_day_map = {}  # 日期字符串 -> 上一个交易日字符串
        self.sorted_date_strings = []       # 升序日期列表
        self.sorted_date_strings_desc = []  # 降序日期列表，用于UI
        self.sorted_date_timestamps = []    # 升序日期对应的Timestamp
        
        # 市场结构相关数据
        self.trend_stock_count = None               # 趋势个股数量时间序列
        self.startup_breakthrough_count = None      # 启动突破个股数量时间序列
        self.industry_total_stock_counts = {}       # 每个行业的成分股总数
        self.current_stock_info = []                # 当前表格中的个股数据
        self.open_stock_viewers = []                # 已打开的个股K线窗口引用

        # 异步加载组件
        self.async_loading_enabled = False  # 异步加载开关（优化：关闭以减少复杂度）
        self.loading_queue = []             # 加载队列
        self.current_loading_task = None    # 当前加载任务
        
        # 创建异步加载定时器
        from PyQt6.QtCore import QTimer
        self.async_timer = QTimer()
        self.async_timer.timeout.connect(self._process_async_queue)
        self.async_timer.setSingleShot(False)
        
        # 渲染优化组件
        self.render_optimization_enabled = False   # 渲染优化开关（优化：关闭以减少复杂度）
        self.pending_render_requests = set()       # 待渲染请求
        self.last_render_time = 0                  # 上次渲染时间
        self.render_throttle_ms = 30               # 渲染节流间隔(ms) (优化响应性)
        
        # 创建延迟渲染定时器
        self.render_timer = QTimer()
        self.render_timer.timeout.connect(self._process_pending_renders)
        self.render_timer.setSingleShot(True)
        
        # 获取程序所在目录
        if getattr(sys, 'frozen', False):
            # 如果是打包后的exe
            base_dir = os.path.dirname(sys.executable)
        else:
            # 如果是python脚本
            base_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 设置数据目录
        self.data_dir = os.path.join(base_dir, "data")
        self.processed_dir = os.path.join(self.data_dir, "processed")
        
        # 创建市场指标计算器实例
        self.market_indicators = MarketIndicators(self.data_dir)
        
        # 初始化设置
        self.settings = QSettings('IndustryStockViewer', 'WindowState')
        
        # 获取屏幕尺寸
        screen = QApplication.primaryScreen().geometry()
        screen_width = screen.width()
        screen_height = screen.height()
        
        # 设置窗口大小
        self.window_width = min(1800, screen_width - 50)  # 留出一些边距
        self.window_height = min(800, screen_height - 100)  # 留出任务栏等空间
        
        # 计算窗口位置使其居中
        x = (screen_width - self.window_width) // 2
        y = (screen_height - self.window_height) // 2
        
        # 设置窗口几何属性（位置和大小）
        self.setGeometry(x, y, self.window_width, self.window_height)
        
        # 设置整体背景色为淡黄色
        self.setStyleSheet("""
            QMainWindow, QWidget, QTableWidget, QListWidget, QHeaderView::section {
                background-color: #FFFBE6;
            }
            QTableWidget {
                gridline-color: #E0E0E0;
                border: 1px solid #E0E0E0;
            }
            QHeaderView::section {
                border: 1px solid #E0E0E0;
            }
            QListWidget {
                border: 1px solid #E0E0E0;
            }
            QComboBox, QLineEdit {
                background-color: #FFFBE6;
                border: 1px solid #E0E0E0;
                padding: 2px;
            }
            QLabel {
                background-color: transparent;
            }
        """)
        
        # 创建UI组件
        self.create_ui_components()
        
        # 先连接信号和槽，确保在设置数据时信号能正常工作
        self.connect_signals()

        # 加载数据（此时信号已连接，设置当前行会自动触发更新）
        self._initial_date_pending = False
        self.load_data()
        
        # 延迟恢复窗口状态，确保窗口完全初始化
        QTimer.singleShot(100, self.restore_window_state)
        
        # 初始化时隐藏canvas，避免在后台标签页时显示重叠
        QTimer.singleShot(200, self.initial_canvas_setup)
        
        # 设置缓存管理快捷键
        self.setup_cache_shortcuts()
    
    def create_ui_components(self):
        """创建UI组件"""
        # 创建主窗口部件
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        
        # 创建水平布局作为主布局
        main_layout = QHBoxLayout(main_widget)
        
        # 创建主分割器
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # 创建三列
        second_column = self.create_second_column()
        third_column = self.create_third_column()
        fourth_column = self.create_fourth_column()
        
        # 将列添加到分割器
        main_splitter.addWidget(second_column)
        main_splitter.addWidget(third_column)
        main_splitter.addWidget(fourth_column)
        
        # 设置分割器的初始比例：第一列扩大1/7，空间从第二列来
        total_width = self.window_width - 50
        main_splitter.setSizes([total_width * 6 // 21, total_width * 8 // 21, total_width * 7 // 21])
        
        # 将主分割器添加到主布局
        main_layout.addWidget(main_splitter)
    
    def create_second_column(self):
        """创建日期选择和行业排名列"""
        second_column = QWidget()
        second_column_layout = QVBoxLayout(second_column)
        
        # 创建垂直分割器来控制三个区域的比例
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        # 日期选择区域（上半部分，减小高度）
        date_widget = QWidget()
        date_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        date_layout = QVBoxLayout(date_widget)
        date_layout.setContentsMargins(0, 0, 0, 0)
        date_layout.setSpacing(6)
        
        # 添加日期筛选控件
        date_filter_widget = QWidget()
        date_filter_layout = QVBoxLayout(date_filter_widget)
        date_filter_layout.setContentsMargins(0, 0, 0, 0)
        date_filter_layout.setSpacing(6)
        
        # 日期搜索（保留）
        search_widget = QWidget()
        search_layout = QHBoxLayout(search_widget)
        search_layout.setContentsMargins(0, 0, 0, 0)
        search_layout.setSpacing(6)
        search_label = QLabel("搜索:")
        search_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        search_layout.addWidget(search_label)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("输入日期 (如: 2024-01)")
        self.search_edit.setFixedHeight(26)
        search_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        search_widget.setMaximumHeight(32)
        search_layout.addWidget(self.search_edit)
        date_filter_layout.addWidget(search_widget)
        date_filter_layout.addStretch()
        
        date_layout.addWidget(date_filter_widget)
        
        # 创建日期列表
        self.date_list = QListWidget()
        # 设置日期列表的最大高度，进一步限制其占用空间
        self.date_list.setMaximumHeight(200)
        self.date_list.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        date_layout.addWidget(self.date_list)
        
        # 限制整体高度以避免剩余空白
        date_widget.setMaximumHeight(search_widget.maximumHeight() + self.date_list.maximumHeight() + 20)
        
        # 将日期选择区域添加到分割器
        splitter.addWidget(date_widget)
        
        # 行业排名区域（下半部分）
        industry_widget = QWidget()
        industry_layout = QVBoxLayout(industry_widget)
        
        # 添加标题和导出按钮的水平布局
        industry_header = QWidget()
        industry_header_layout = QHBoxLayout(industry_header)
        industry_header_layout.setContentsMargins(0, 0, 0, 0)
        
        industry_label = QLabel("行业排名")
        industry_header_layout.addWidget(industry_label)
        
        # 添加导出按钮
        export_btn = QPushButton("导出CSV")
        export_btn.setFixedWidth(80)
        export_btn.clicked.connect(self.export_industry_ranking)
        industry_header_layout.addWidget(export_btn)
        industry_header_layout.addStretch()
        
        industry_layout.addWidget(industry_header)
        
        # 添加日期显示标签
        self.industry_date_label = QLabel("")
        self.industry_date_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.industry_date_label.setStyleSheet("color: #666666; font-weight: bold; font-size: 12px; margin-bottom: 5px;")
        industry_layout.addWidget(self.industry_date_label)

        
        # 创建行业表格
        self.industry_table = QTableWidget()
        # 12列：行业名称、成交额、突破数、持续天数、趋势个股、排名变化、拥挤度、自由流通分位(5年)、起始日期、Top10起始、ADX趋势比例、5日动能
        self.industry_table.setColumnCount(12)
        self.industry_table.setHorizontalHeaderLabels(['行业名称', '成交额', '突破数', '持续天数', '趋势个股', '排名变化', '拥挤度', '自由流通分位(5年)', '起始日期', 'Top10起始', 'ADX趋势', '5日动能'])
        self.industry_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # 设置为只读
        
        # 设置滚动条策略，确保滚动条正常显示
        self.industry_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.industry_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        
        # 设置大小策略
        self.industry_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        
        # 设置表格样式
        font = QApplication.font()
        self.industry_table.setFont(font)  # 使用与个股列表相同的字体
        
        # 设置列宽
        header = self.industry_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(8, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(9, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(10, QHeaderView.ResizeMode.Fixed)
        
        self.industry_table.setColumnWidth(0, 108)   # 行业名称列宽
        self.industry_table.setColumnWidth(1, 70)    # 成交额列宽
        self.industry_table.setColumnWidth(2, 60)    # 突破数列宽
        self.industry_table.setColumnWidth(3, 60)    # 持续天数列宽
        self.industry_table.setColumnWidth(4, 70)    # 趋势个股列宽
        self.industry_table.setColumnWidth(5, 60)    # 排名变化列宽
        self.industry_table.setColumnWidth(6, 60)    # 拥挤度列宽
        self.industry_table.setColumnWidth(7, 95)    # 自由流通分位列宽
        self.industry_table.setColumnWidth(8, 80)    # 起始日期列宽
        self.industry_table.setColumnWidth(9, 75)    # Top10起始列宽
        self.industry_table.setColumnWidth(10, 70)   # ADX趋势比例列宽
        self.industry_table.setColumnWidth(11, 80)   # 5日动能列宽
        
        # 启用排序功能
        self.industry_table.setSortingEnabled(True)
        
        industry_layout.addWidget(self.industry_table)
        
        # 将行业排名区域添加到分割器
        splitter.addWidget(industry_widget)
        
        # 新增市场结构行业筛选区域（底部）
        market_structure_widget = QWidget()
        market_structure_layout = QVBoxLayout(market_structure_widget)
        
        # 添加标题
        market_structure_header = QWidget()
        market_structure_header_layout = QHBoxLayout(market_structure_header)
        market_structure_header_layout.setContentsMargins(0, 0, 0, 0)
        
        market_structure_title = QLabel("市场结构前20筛选")
        market_structure_title.setStyleSheet("font-weight: bold; color: #2E7D32; font-size: 12px;")
        market_structure_header_layout.addWidget(market_structure_title)
        
        market_structure_header_layout.addStretch()
        market_structure_layout.addWidget(market_structure_header)
        
        # 创建市场结构行业表格
        self.market_structure_table = QTableWidget()
        self.market_structure_table.setColumnCount(4)
        self.market_structure_table.setHorizontalHeaderLabels(["行业名称", "成交额(亿)", "今日排名", "排名变化"])
        self.market_structure_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # 设置为只读
        
        # 设置滚动条策略，确保滚动条正常显示
        self.market_structure_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.market_structure_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        
        # 设置大小策略
        self.market_structure_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        
        # 设置表格样式（与原有industry_table保持一致）
        font = QApplication.font()
        self.market_structure_table.setFont(font)  # 使用与个股列表相同的字体
        
        # 设置表格列宽
        header = self.market_structure_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)    # 行业名称列固定
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)    # 成交额列固定
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)    # 今日排名列固定
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)    # 排名变化列固定
        
        self.market_structure_table.setColumnWidth(0, 108)  # 行业名称列宽
        self.market_structure_table.setColumnWidth(1, 70)   # 成交额列宽
        self.market_structure_table.setColumnWidth(2, 60)   # 今日排名列宽
        self.market_structure_table.setColumnWidth(3, 60)   # 排名变化列宽
        
        # 启用排序功能
        self.market_structure_table.setSortingEnabled(True)
        
        market_structure_layout.addWidget(self.market_structure_table)
        
        # 将市场结构筛选区域添加到分割器
        splitter.addWidget(market_structure_widget)
        
        # 设置分割器的比例：日期选择区域增加60%
        splitter.setSizes([256, 400, 300])
        
        # 将分割器添加到第二列布局
        second_column_layout.addWidget(splitter)
        
        return second_column
    
    def create_third_column(self):
        """创建个股列表列"""
        third_column = QWidget()
        third_column_layout = QVBoxLayout(third_column)
        
        # 个股列表
        self.stock_label = QLabel("个股列表")
        
        # 创建个股表格
        self.stock_table = QTableWidget()
        self.stock_table.setColumnCount(10)  # 增加5日动能列：从9列改为10列
        self.stock_table.setHorizontalHeaderLabels(['代码-名称', '成交额排名', 'ADX', '60日最大涨幅', '成交额', 'MA5分位', '环比', 'BIAS', '行业排名', '5日动能'])
        self.stock_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # 设置为只读
        
        # 设置表格样式
        font = QApplication.font()
        font.setFamily("Courier New")
        self.stock_table.setFont(font)
        
        # 设置列宽
        header = self.stock_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(8, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(9, QHeaderView.ResizeMode.Fixed)
        
        self.stock_table.setColumnWidth(0, 220)  # 代码名称列宽，增大便于显示括号数据
        self.stock_table.setColumnWidth(1, 72)   # 成交额排名列宽 (缩小1/5: 90 -> 72)
        self.stock_table.setColumnWidth(2, 36)   # ADX列宽 (减少2/3: 108 -> 36)
        self.stock_table.setColumnWidth(3, 85)   # 60日最大涨幅列宽
        self.stock_table.setColumnWidth(4, 70)   # 成交额列宽
        self.stock_table.setColumnWidth(5, 65)   # MA5分位列宽
        self.stock_table.setColumnWidth(6, 60)   # 环比列宽
        self.stock_table.setColumnWidth(7, 55)   # BIAS列宽
        self.stock_table.setColumnWidth(8, 60)   # 行业排名列宽
        self.stock_table.setColumnWidth(9, 80)   # 5日动能列宽
        
        # 启用排序功能
        self.stock_table.setSortingEnabled(True)
        stock_vertical_header = self.stock_table.verticalHeader()
        stock_vertical_header.setSectionsClickable(True)
        stock_vertical_header.sectionDoubleClicked.connect(self.on_stock_row_header_double_clicked)
        self.stock_table.itemDoubleClicked.connect(self.on_stock_table_item_double_clicked)
        
        third_column_layout.addWidget(self.stock_label)
        third_column_layout.addWidget(self.stock_table)
        
        return third_column
    
    def create_fourth_column(self):
        """创建走势排名列"""
        fourth_column = QWidget()
        fourth_column_layout = QVBoxLayout(fourth_column)
        fourth_column_layout.setContentsMargins(0, 0, 0, 0)
        fourth_column_layout.setSpacing(6)
        
        # 保存布局和组件引用
        self.fourth_column = fourth_column
        self.fourth_column_layout = fourth_column_layout
        
        # 历史排名图表标签
        self.history_label = QLabel("历史排名走势（近30天）")
        self.history_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.history_label.setFixedHeight(26)
        self.history_label.setContentsMargins(4, 0, 4, 0)
        self.history_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        fourth_column_layout.addWidget(self.history_label)
        
        # 创建图表控制区域
        chart_control_widget = QWidget()
        chart_control_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        chart_control_widget.setFixedHeight(36)
        control_layout = QHBoxLayout(chart_control_widget)
        control_layout.setContentsMargins(4, 0, 4, 0)
        control_layout.setSpacing(8)
        
        # 图表选择下拉框
        chart_select_label = QLabel("选择图表:")
        control_layout.addWidget(chart_select_label)
        
        self.chart_combo = QComboBox()
        self.chart_combo.addItem("排名走势", 0)
        self.chart_combo.addItem("拥挤度走势(总/趋势)", 1)
        self.chart_combo.addItem("ADX趋势比例", 2) 
        self.chart_combo.addItem("趋势流动性比例", 3)
        self.chart_combo.addItem("行业趋势流动性", 7)
        self.chart_combo.addItem("趋势个股数量", 4)
        self.chart_combo.addItem("5日动能", 5)
        self.chart_combo.addItem("自由流通分位(5年)", 6)
        self.chart_combo.setFixedWidth(135)
        control_layout.addWidget(self.chart_combo)
        self.active_chart_type = self.chart_combo.currentData()
        
        # 添加间距
        control_layout.addStretch()
        
        # 放大图表按钮
        zoom_btn = QPushButton("放大图表")
        zoom_btn.setFixedWidth(80)
        zoom_btn.clicked.connect(self.zoom_industry_chart)
        control_layout.addWidget(zoom_btn)
        
        # 联动放大按钮
        multi_zoom_btn = QPushButton("联动放大")
        multi_zoom_btn.setFixedWidth(100)
        multi_zoom_btn.clicked.connect(self.zoom_all_charts)
        control_layout.addWidget(multi_zoom_btn)
        
        fourth_column_layout.addWidget(chart_control_widget)
        
        # 创建matplotlib图表，完全按照市场结构查看器的格式
        self.figure = Figure(figsize=(8, 8))
        self.canvas = ScrollForwardingCanvas(self.figure)
        self.canvas.mpl_connect('button_press_event', self.on_history_chart_clicked)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        fourth_column_layout.addWidget(self.canvas, 1)
        fourth_column_layout.setStretch(0, 0)  # label
        fourth_column_layout.setStretch(1, 0)  # control bar
        fourth_column_layout.setStretch(2, 1)  # canvas dominates
        
        return fourth_column
    
    def connect_signals(self):
        """连接信号和槽"""
        self.date_list.currentItemChanged.connect(self.on_date_selected)
        self.search_edit.textChanged.connect(self.on_search_changed)
        self.industry_table.itemClicked.connect(self.on_industry_clicked)
        # 连接行业表格的双击事件
        self.industry_table.cellDoubleClicked.connect(self.on_industry_date_double_clicked)
        # 连接市场结构表格的点击事件
        self.market_structure_table.itemClicked.connect(self.on_market_structure_clicked)
        self.stock_table.itemClicked.connect(self.on_stock_table_clicked)
        self.chart_combo.currentIndexChanged.connect(self.on_chart_type_changed)
        # 记录用户排序状态：若在排序状态下逐行 setItem，会导致行移动从而出现“重复/残留行”
        with suppress(Exception):
            self.industry_table.horizontalHeader().sortIndicatorChanged.connect(
                lambda col, order: self._on_table_sort_changed("industry_table", col, order)
            )
        with suppress(Exception):
            self.market_structure_table.horizontalHeader().sortIndicatorChanged.connect(
                lambda col, order: self._on_table_sort_changed("market_structure_table", col, order)
            )
        with suppress(Exception):
            self.stock_table.horizontalHeader().sortIndicatorChanged.connect(
                lambda col, order: self._on_table_sort_changed("stock_table", col, order)
            )

    def _on_table_sort_changed(self, table_key: str, column: int, order) -> None:
        """记录用户最近一次排序列与方向，用于刷新后恢复排序。"""
        self._table_last_user_sort[table_key] = (column, order)

    def _begin_table_batch_update(self, table: QTableWidget, table_key: str):
        """刷新 QTableWidget 时禁用排序，避免排序导致行移动产生脏数据。"""
        sorting_enabled = table.isSortingEnabled()
        sort_state = self._table_last_user_sort.get(table_key)
        table.blockSignals(True)
        table.setUpdatesEnabled(False)
        table.setSortingEnabled(False)
        return sorting_enabled, sort_state

    def _end_table_batch_update(self, table: QTableWidget, sorting_enabled: bool, sort_state):
        """结束批量刷新并按需恢复用户排序。"""
        table.setSortingEnabled(sorting_enabled)
        table.setUpdatesEnabled(True)
        table.blockSignals(False)
        if sorting_enabled and sort_state:
            col, order = sort_state
            table.sortItems(col, order)

    def _get_trend_industry_count(self, date_str):
        """获取指定日期的趋势行业数量"""
        try:
            if self.market_structure_df is None:
                return 0
            
            row = self.market_structure_df[self.market_structure_df['date'] == date_str]
            if row.empty:
                return 0

            row_data = row.iloc[0]
            industry_amounts = row_data.get('industry_amounts', {})
            industry_durations = row_data.get('industry_durations', {})

            if not isinstance(industry_amounts, dict) or not isinstance(industry_durations, dict):
                return 0

            count = 0
            for industry, amount in industry_amounts.items():
                duration = industry_durations.get(industry, 0)
                amount_in_billions = amount / 100000000
                if amount_in_billions >= 100 and duration > 0:
                    count += 1
            return count
        except Exception:
            return 0

    def init_date_filters(self):
        """初始化日期筛选器"""
        try:
            if not self.sorted_date_strings_desc:
                return
            
            # 更新日期列表
            self.date_list.clear()
            for date_str in self.sorted_date_strings_desc:
                industry_count = self._get_trend_industry_count(date_str)
                item_text = f"{date_str}  [趋势行业: {industry_count}个]"
                self.date_list.addItem(item_text)
            
        
        except Exception as e:
            import traceback
            print(f"初始化日期选择器时出错: {e}")
            print(traceback.format_exc())
    
    def populate_date_list(self, search_text=None):
        """填充日期列表"""
        if not self.sorted_date_strings_desc:
            return

        if search_text:
            dates = [d for d in self.sorted_date_strings_desc if search_text in d]
        else:
            dates = self.sorted_date_strings_desc

        self.date_list.clear()
        for date_str in dates:
            industry_count = self._get_trend_industry_count(date_str)
            item_text = f"{date_str}  [趋势行业: {industry_count}个]"
            self.date_list.addItem(item_text)
    
    def on_search_changed(self, text):
        """搜索框文本变化时的处理"""
        self.populate_date_list(search_text=text)
    
    def on_chart_type_changed(self, index):
        """同步下拉框选择的图表类型"""
        if not hasattr(self, 'chart_combo'):
            return
        chart_type = self.chart_combo.itemData(index)
        if chart_type is not None:
            self.active_chart_type = chart_type
    
    def on_history_chart_clicked(self, event):
        """在第三列多子图上点击时更新当前图表类型"""
        if event is None or not getattr(event, 'inaxes', None):
            return
        if not self.history_axes:
            return
        for chart_type, axis in self.history_axes.items():
            if axis == event.inaxes:
                self.active_chart_type = chart_type
                if hasattr(self, 'chart_combo'):
                    combo_index = self.chart_combo.findData(chart_type)
                    if combo_index != -1 and combo_index != self.chart_combo.currentIndex():
                        self.chart_combo.blockSignals(True)
                        self.chart_combo.setCurrentIndex(combo_index)
                        self.chart_combo.blockSignals(False)
                break
        
    def update_market_structure_table(self, current_date):
        """更新市场结构行业筛选表格"""
        try:
            if self.market_structure_df is None:
                return
                
            # 获取当前日期和前一日期的数据
            # 提取纯日期部分（去除可能的额外信息）
            date_only = current_date.split()[0] if current_date else current_date
            current_index = self.date_to_index.get(date_only)
            if current_index is None:
                return
                
            # 获取当前日期数据
            current_row = self.market_structure_df.iloc[current_index]
            current_industry_amounts = current_row['industry_amounts']
            
            # 获取前一个交易日数据
            prev_industry_amounts = {}
            if current_index is not None and current_index > 0:
                prev_row = self.market_structure_df.iloc[current_index - 1]
                prev_industry_amounts = prev_row['industry_amounts']
            
            # 计算当前排名
            current_sorted = sorted(current_industry_amounts.items(), key=lambda x: x[1], reverse=True)
            current_ranks = {industry: rank + 1 for rank, (industry, amount) in enumerate(current_sorted)}
            
            # 计算前一日排名
            prev_ranks = {}
            if prev_industry_amounts:
                prev_sorted = sorted(prev_industry_amounts.items(), key=lambda x: x[1], reverse=True)
                prev_ranks = {industry: rank + 1 for rank, (industry, amount) in enumerate(prev_sorted)}
            
            # 筛选条件：市场结构前20且排名有正向变化的行业
            filtered_industries = []
            
            for rank, (industry, amount) in enumerate(current_sorted[:20], 1):  # 前20名
                amount_yi = amount / 100000000  # 转换为亿
                
                prev_rank = prev_ranks.get(industry, 999)  # 如果前一日没有该行业，设为999
                current_rank = rank
                
                # 计算排名变化
                if prev_rank != 999:
                    if current_rank < prev_rank:
                        rank_change = f"+{prev_rank - current_rank}"  # 正数表示提升
                        # 只添加排名有正向变化的行业
                        filtered_industries.append({
                            'industry': industry,
                            'amount': amount_yi,
                            'current_rank': current_rank,
                            'rank_change': rank_change
                        })
                    # 不显示排名下降或无变化的行业
                else:
                    # 新上榜也算正向变化
                    rank_change = "新"
                    filtered_industries.append({
                        'industry': industry,
                        'amount': amount_yi,
                        'current_rank': current_rank,
                        'rank_change': rank_change
                    })
            
            # 按当前排名正序排列（1,2,3...）
            filtered_industries.sort(key=lambda x: x['current_rank'])
            
            # 更新表格（避免排序状态下逐行 setItem 导致行移动/残留）
            ms_sorting_enabled, ms_sort_state = self._begin_table_batch_update(self.market_structure_table, "market_structure_table")
            try:
                self.market_structure_table.clearContents()
                self.market_structure_table.setRowCount(len(filtered_industries))
                
                for row_idx, industry_data in enumerate(filtered_industries):
                    # 行业名称
                    self.market_structure_table.setItem(row_idx, 0, SortableTableWidgetItem(industry_data['industry']))
                    
                    # 成交额（亿）
                    amount_item = NumericTableWidgetItem(f"{industry_data['amount']:.1f}")
                    amount_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.market_structure_table.setItem(row_idx, 1, amount_item)
                    
                    # 今日排名
                    rank_item = NumericTableWidgetItem(str(industry_data['current_rank']))
                    rank_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.market_structure_table.setItem(row_idx, 2, rank_item)
                    
                    # 排名变化
                    change_item = RankChangeTableWidgetItem(industry_data['rank_change'])
                    change_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    # 设置颜色：提升为绿色，下降为红色，无变化为黑色，新上榜根据排名设置颜色
                    rank_change = industry_data['rank_change']
                    current_rank = industry_data['current_rank']
                    
                    if rank_change.startswith('+'):
                        change_item.setForeground(QColor('#2E7D32'))  # 绿色（提升）
                    elif rank_change.startswith('-'):
                        change_item.setForeground(QColor('#D32F2F'))  # 红色（下降）
                    elif rank_change == '新':
                        # 新上榜：前10为橙色，前20为蓝色
                        if current_rank <= 10:
                            change_item.setForeground(QColor('#FF9800'))  # 橙色（新进前10）
                        elif current_rank <= 20:
                            change_item.setForeground(QColor('#1976D2'))  # 蓝色（新进前20）
                        else:
                            change_item.setForeground(QColor('#1976D2'))  # 蓝色（其他新上榜）
                    else:
                        change_item.setForeground(QColor('#000000'))  # 黑色（无变化）
                    self.market_structure_table.setItem(row_idx, 3, change_item)
                
                # 调整表格行高
                for i in range(len(filtered_industries)):
                    self.market_structure_table.setRowHeight(i, 25)
                
                # 强制刷新表格布局和滚动条
                self.market_structure_table.resizeRowsToContents()
                self.market_structure_table.viewport().update()
                self.market_structure_table.updateGeometry()
            finally:
                self._end_table_batch_update(self.market_structure_table, ms_sorting_enabled, ms_sort_state)
                
        except Exception as e:
            import traceback
            print(f"更新市场结构表格时出错: {e}")
            print(traceback.format_exc())
    
    
    def cache_stock_data(self, stock_code, data):
        """缓存股票数据（优化的分层缓存策略）"""
        if not self.cache_enabled:
            return
        self.stock_data_cache.set(stock_code, data)
    
    def get_cached_stock_data(self, stock_code):
        """获取缓存的股票数据（优化版）"""
        if not self.cache_enabled:
            return None
            
        cached = self.stock_data_cache.get(stock_code)
        if cached is not None:
            self.cache_hit_count += 1
            return cached
        
        self.cache_miss_count += 1
        return None
    
    def get_cached_industry_data(self, industry_name, date):
        """获取缓存的行业数据"""
        if not self.cache_enabled:
            return None
            
        cached = self.industry_cache.get((industry_name, date))
        if cached is not None:
            self.cache_hit_count += 1
            if isinstance(cached, dict):
                return cached.get('data', [])
            return cached
        self.cache_miss_count += 1
        return None
    
    def get_previous_trading_day(self, current_date):
        """获取前一个交易日"""
        if not current_date:
            return None
        date_only = current_date.split()[0]
        return self.previous_trading_day_map.get(date_only)
    
    def cache_industry_data(self, industry_name, date, data):
        """缓存行业数据"""
        if not self.cache_enabled:
            return
            
        # 使用字典格式存储，明确标记是否为空
        if data is None:
            return
        elif not data:
            value = {'empty': True, 'data': []}
        else:
            value = {'empty': False, 'data': data}

        self.industry_cache.set((industry_name, date), value)
    
    def get_industry_breakthrough_count(self, industry_name, current_date):
        """获取指定行业在指定日期的突破（标红）个股数量"""
        try:
            if not industry_name or not current_date:
                return 0
            
            date_cache = None
            if self.cache_enabled:
                date_cache = self.industry_breakthrough_cache.setdefault(current_date, {})
                if industry_name in date_cache:
                    return date_cache[industry_name]
            
            breakthrough_count = None
            
            cached_industry_data = self.get_cached_industry_data(industry_name, current_date)
            if cached_industry_data is not None:
                breakthrough_count = sum(
                    1
                    for stock in cached_industry_data
                    if stock.get('startup_signal', 0)
                    and pd.notna(stock.get('startup_signal', 0))
                    and stock.get('startup_signal', 0) > 0
                )
            
            if breakthrough_count is None:
                breakthrough_count = self._compute_breakthrough_count_direct(industry_name, current_date)
            
            if self.cache_enabled:
                date_cache = self.industry_breakthrough_cache.setdefault(current_date, {})
                date_cache[industry_name] = breakthrough_count
            return breakthrough_count
        
        except Exception as e:
            print(f"计算行业突破数量出错 ({industry_name}, {current_date}): {e}")
            return 0

    def _compute_breakthrough_count_direct(self, industry_name, current_date):
        """直接遍历个股数据计算突破数量（当行业缓存不存在时调用）"""
        if self.industry_stocks_df is None or self.industry_stocks_df.empty:
            return 0
        
        if not self.processed_dir or not os.path.exists(self.processed_dir):
            return 0
        
        try:
            industry_stocks = self.industry_stocks_df[self.industry_stocks_df['行业'] == industry_name]
        except Exception:
            return 0
        
        if industry_stocks.empty:
            return 0
        
        breakthrough_count = 0
        
        for _, row in industry_stocks.iterrows():
            try:
                stock_code = str(row.get('代码', '')).strip()
                if not stock_code:
                    continue
                
                stock_data = self.get_cached_stock_data(stock_code)
                if stock_data is None:
                    stock_file = os.path.join(self.processed_dir, f"{stock_code}_daily.pkl")
                    if not os.path.exists(stock_file):
                        continue
                    stock_data = pd.read_pickle(stock_file)
                    self.cache_stock_data(stock_code, stock_data)
                
                if stock_data is None or stock_data.empty:
                    continue
                
                if current_date not in stock_data.index:
                    continue
                
                current_row = stock_data.loc[current_date]
                signal_value = current_row.get('启动突破信号', 0)
                
                if pd.notna(signal_value) and signal_value > 0:
                    breakthrough_count += 1
            
            except Exception:
                continue
        
        return breakthrough_count
    
    def get_cached_history_ranking(self, industry_name, end_date):
        """获取缓存的历史排名数据"""
        if not self.cache_enabled:
            return None
            
        cached = self.history_ranking_cache.get((industry_name, end_date))
        if cached is not None:
            self.cache_hit_count += 1
            return cached
        self.cache_miss_count += 1
        return None
    
    def cache_history_ranking(self, industry_name, end_date, chart_data):
        """缓存历史排名数据"""
        if not self.cache_enabled:
            return
        if chart_data is None:
            return
        self.history_ranking_cache.set((industry_name, end_date), chart_data)
    
    def get_cached_adx_data(self):
        """获取缓存的ADX数据"""
        if not self.cache_enabled or 'adx_data' not in self.adx_cache:
            return None
        
        cache_item = self.adx_cache['adx_data']
        # 检查缓存是否过期（24小时）
        import time
        if time.time() - cache_item['timestamp'] > 86400:  # 24小时
            del self.adx_cache['adx_data']
            return None
            
        return cache_item['data']
    
    def cache_adx_data(self, data):
        """缓存ADX数据"""
        if not self.cache_enabled:
            return
            
        import time
        self.adx_cache['adx_data'] = {
            'data': data,
            'timestamp': time.time()
        }
        
    def get_cached_trend_liquidity_data(self):
        """获取缓存的趋势流动性数据"""
        if not self.cache_enabled or 'trend_liquidity_data' not in self.trend_liquidity_cache:
            return None
        
        cache_item = self.trend_liquidity_cache['trend_liquidity_data']
        # 检查缓存是否过期（24小时）
        import time
        if time.time() - cache_item['timestamp'] > 86400:  # 24小时
            del self.trend_liquidity_cache['trend_liquidity_data']
            return None
            
        return cache_item['data']
    
    def cache_trend_liquidity_data(self, data):
        """缓存趋势流动性数据"""
        if not self.cache_enabled:
            return
            
        import time
        self.trend_liquidity_cache['trend_liquidity_data'] = {
            'data': data,
            'timestamp': time.time()
        }
    
    def get_cached_momentum_5d_data(self):
        """获取缓存的5日动能数据"""
        if not self.cache_enabled or 'momentum_5d_data' not in self.momentum_5d_cache:
            return None
        
        cache_item = self.momentum_5d_cache['momentum_5d_data']
        # 检查缓存是否过期（24小时）
        import time
        if time.time() - cache_item['timestamp'] > 86400:  # 24小时
            del self.momentum_5d_cache['momentum_5d_data']
            return None
            
        return cache_item['data']
    
    def cache_momentum_5d_data(self, data):
        """缓存5日动能数据"""
        if not self.cache_enabled:
            return
            
        import time
        self.momentum_5d_cache['momentum_5d_data'] = {
            'data': data,
            'timestamp': time.time()
        }
    
    def clear_cache(self):
        """清空缓存"""
        self.stock_data_cache.clear()
        self.industry_cache.clear()
        self.history_ranking_cache.clear()
        self.adx_cache.clear()                    # 清空ADX缓存
        self.trend_liquidity_cache.clear()       # 清空趋势流动性缓存
        self.momentum_5d_cache.clear()           # 清空5日动能缓存
        self.multi_chart_cache.clear()           # 清空多图表缓存
        self.trend_liquidity_data = None
        self.trend_liquidity_amount_data = None
        self.cache_hit_count = 0
        self.cache_miss_count = 0
        print("[CACHE] 所有缓存已清空")
    
    def print_cache_stats(self):
        """打印缓存统计信息（优化版）"""
        total_requests = self.cache_hit_count + self.cache_miss_count
        hit_rate = (self.cache_hit_count / total_requests * 100) if total_requests > 0 else 0
        stock_stats = self.stock_data_cache.stats()
        industry_stats = self.industry_cache.stats()
        history_stats = self.history_ranking_cache.stats()
        
        print(f"[CACHE] 缓存统计: 命中率 {hit_rate:.1f}% ({self.cache_hit_count}/{total_requests})")
        print(f"  股票数据缓存: {stock_stats['size']} / {stock_stats['capacity']} (命中率 {stock_stats['hit_rate']:.1f}%)")
        print(f"  行业数据缓存: {industry_stats['size']} / {industry_stats['capacity']} (命中率 {industry_stats['hit_rate']:.1f}%)")
        print(f"  历史排名缓存: {history_stats['size']} / {history_stats['capacity']} (命中率 {history_stats['hit_rate']:.1f}%)")
        print(f"  ADX数据缓存: {'已缓存' if 'adx_data' in self.adx_cache else '未缓存'}")
        print(f"  趋势流动性缓存: {'已缓存' if 'trend_liquidity_data' in self.trend_liquidity_cache else '未缓存'}")
        print(f"  多图表缓存: {len(self.multi_chart_cache)} 个")

    def _prepare_market_structure_metadata(self):
        """为市场结构数据构建日期索引和辅助映射"""
        if self.market_structure_df is None or self.market_structure_df.empty:
            self.all_dates = []
            self.date_to_index = {}
            self.date_str_to_ts = {}
            self.previous_trading_day_map = {}
            self.sorted_date_strings = []
            self.sorted_date_strings_desc = []
            self.sorted_date_timestamps = []
            return

        df = self.market_structure_df.copy()
        df['_date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['_date']).sort_values('_date').reset_index(drop=True)
        df['date'] = df['_date'].dt.strftime('%Y-%m-%d')
        self.market_structure_df = df

        self.sorted_date_strings = df['date'].tolist()
        self.sorted_date_timestamps = df['_date'].tolist()
        self.sorted_date_strings_desc = list(reversed(self.sorted_date_strings))
        self.all_dates = list(self.sorted_date_strings_desc)
        self.date_to_index = {date_str: idx for idx, date_str in enumerate(self.sorted_date_strings)}
        self.date_str_to_ts = {
            date_str: self.sorted_date_timestamps[idx]
            for idx, date_str in enumerate(self.sorted_date_strings)
        }

        prev_map = {}
        prev_date = None
        for date_str in self.sorted_date_strings:
            if prev_date:
                prev_map[date_str] = prev_date
            prev_date = date_str
        self.previous_trading_day_map = prev_map

    def _build_industry_stock_map(self):
        """构建行业到成分股的映射，减少重复DataFrame筛选"""
        self.industry_stock_map = {}
        if self.industry_stocks_df is None or self.industry_stocks_df.empty:
            return

        for row in self.industry_stocks_df.itertuples():
            industry_name = str(getattr(row, '行业', '')).strip()
            code = str(getattr(row, '代码', '')).strip()
            name = str(getattr(row, '名称', '')).strip()
            if not industry_name or not code or not name:
                continue
            stock_file = os.path.join(self.processed_dir, f"{code}_daily.pkl")
            self.industry_stock_map.setdefault(industry_name, []).append((code, name, stock_file))

        if not self.industry_total_stock_counts:
            self.industry_total_stock_counts = {
                industry: len(entries) for industry, entries in self.industry_stock_map.items()
            }

    def _get_market_structure_row(self, date_str):
        """根据日期快速获取市场结构行"""
        idx = self.date_to_index.get(date_str)
        if idx is None or self.market_structure_df is None:
            return None
        return self.market_structure_df.iloc[idx]

    def _get_recent_date_strings(self, current_date, limit):
        """获取指定日期向前的若干交易日（按时间正序）"""
        if not current_date or current_date not in self.date_to_index:
            return []
        idx = self.date_to_index[current_date]
        start_idx = max(0, idx - limit + 1)
        return self.sorted_date_strings[start_idx:idx + 1]

    def _ensure_adx_data(self):
        """按需加载ADX数据"""
        if self.adx_data is not None:
            return self.adx_data
        try:
            start = time.time()
            adx_df = self.market_indicators.load_adx_industry_trend_ratio(use_latest=True)
            if adx_df is None or adx_df.empty:
                adx_df = pd.DataFrame()
            self.adx_data = adx_df
            self.cache_adx_data(adx_df)
            print(f"[LAZY] ADX数据加载完成，用时 {time.time() - start:.2f}s")
        except Exception as exc:
            print(f"加载ADX数据失败: {exc}")
            self.adx_data = pd.DataFrame()
        return self.adx_data

    def _ensure_trend_liquidity_data(self):
        """按需加载趋势流动性比例数据"""
        if (
            isinstance(self.trend_liquidity_data, dict)
            and self.trend_liquidity_data
            and isinstance(self.trend_liquidity_amount_data, dict)
        ):
            return self.trend_liquidity_data
        
        cached_data = self.get_cached_trend_liquidity_data()
        if cached_data is not None:
            if isinstance(cached_data, dict) and 'ratio' in cached_data and 'amount' in cached_data:
                self.trend_liquidity_data = cached_data.get('ratio', {})
                self.trend_liquidity_amount_data = cached_data.get('amount', {})
            else:
                self.trend_liquidity_data = cached_data
                if self.trend_liquidity_amount_data is None:
                    self.trend_liquidity_amount_data = {}
            return self.trend_liquidity_data
        try:
            start = time.time()
            trend_df = self.market_indicators.load_industry_trend_liquidity_ratio()
            ratio_dict = {}
            amount_dict = {}
            if trend_df is not None and not trend_df.empty:
                trend_df = trend_df.copy()
                trend_df['date'] = pd.to_datetime(trend_df['date'], errors='coerce').dt.strftime('%Y-%m-%d')
                has_amount = 'trend_amount' in trend_df.columns
                for date_str, group in trend_df.groupby('date'):
                    ratio_dict[date_str] = dict(zip(group['industry'], group['trend_liquidity_ratio']))
                    if has_amount:
                        amount_dict[date_str] = dict(zip(group['industry'], group['trend_amount']))
            self.trend_liquidity_data = ratio_dict
            self.trend_liquidity_amount_data = amount_dict
            self.cache_trend_liquidity_data({'ratio': ratio_dict, 'amount': amount_dict})
            print(f"[LAZY] 趋势流动性数据加载完成，用时 {time.time() - start:.2f}s")
        except Exception as exc:
            print(f"加载趋势流动性比例数据失败: {exc}")
            self.trend_liquidity_data = {}
            self.trend_liquidity_amount_data = {}
        return self.trend_liquidity_data

    def _ensure_momentum_data_dict(self):
        """按需加载行业5日动能数据（字典格式）"""
        if isinstance(self.momentum_data_dict, dict) and self.momentum_data_dict:
            return self.momentum_data_dict
        try:
            start = time.time()
            momentum_df = self.market_indicators.load_industry_momentum_5d(use_latest=True)
            momentum_dict = {}
            if momentum_df is not None and not momentum_df.empty:
                temp_df = momentum_df.copy()
                temp_df['date'] = pd.to_datetime(temp_df['date'], errors='coerce').dt.strftime('%Y-%m-%d')
                for date_str, group in temp_df.groupby('date'):
                    momentum_dict[date_str] = dict(zip(group['industry'], group['momentum_5d']))
            self.momentum_data_dict = momentum_dict
            self.cache_momentum_5d_data(momentum_dict)
            print(f"[LAZY] 5日动能数据加载完成，用时 {time.time() - start:.2f}s")
        except Exception as exc:
            print(f"加载行业5日动能数据失败: {exc}")
            self.momentum_data_dict = {}
        return self.momentum_data_dict

    def _get_adx_ratios_for_date(self, date_str):
        """获取指定日期（或最近交易日）的ADX行业比例"""
        adx_df = self._ensure_adx_data()
        if adx_df is None or adx_df.empty:
            return {}
        lookup_date = date_str
        visited = set()
        while lookup_date and lookup_date not in visited:
            visited.add(lookup_date)
            ts = self.date_str_to_ts.get(lookup_date)
            if ts is not None and ts in adx_df.index:
                row = adx_df.loc[ts]
                if hasattr(row, 'to_dict'):
                    return row.to_dict()
                return dict(row)
            lookup_date = self.get_previous_trading_day(lookup_date)
        return {}

    def _get_momentum_for_date(self, date_str):
        """获取指定日期（或最近交易日）的行业5日动能"""
        momentum_dict = self._ensure_momentum_data_dict()
        if not momentum_dict:
            return {}
        lookup_date = date_str
        visited = set()
        while lookup_date and lookup_date not in visited:
            visited.add(lookup_date)
            if lookup_date in momentum_dict:
                return momentum_dict[lookup_date]
            lookup_date = self.get_previous_trading_day(lookup_date)
        return {}

    def _build_stock_info_for_entries(self, stock_entries, current_date):
        """根据缓存的股票数据构建行业个股信息列表"""
        stock_info = []
        previous_date = self.get_previous_trading_day(current_date)
        for stock_code, stock_name, _ in stock_entries:
            stock_data = self.get_cached_stock_data(stock_code)
            if (
                stock_data is None
                or stock_data.empty
                or current_date not in stock_data.index
            ):
                continue
            current_data = stock_data.loc[current_date]
            yesterday_amount_rank = 0
            if previous_date and previous_date in stock_data.index:
                yesterday_amount_rank = stock_data.loc[previous_date].get('AMOUNT_RANK', 0)

            stock_info.append({
                'code': stock_code,
                'name': stock_name,
                'trend': current_data.get('BASICTREND', 0),
                'amount': current_data.get('成交额', 0),
                'amount_change_pct': current_data.get('AMOUNT_CHANGE', 0),
                'amount_change_ma5': current_data.get('AMOUNT_CHANGE_MA5', 0),
                'adx': current_data.get('ADX', 0),
                'stdbias': current_data.get('STDBIAS', 0),
                'max_gain': current_data.get('FUTURE_MAX_GAIN', 0),
                'strategy_holding_days': current_data.get('启动突破策略持有时间', 0),
                'industry_rank': current_data.get('行业持有时间排名', 0),
                'amount_rank': current_data.get('AMOUNT_RANK', 0),
                'yesterday_amount_rank': yesterday_amount_rank,
                'startup_signal': current_data.get('启动突破信号', 0),
                'volume_ma5_percentile': current_data.get('成交额MA5分位数', None),
                'momentum_5d': current_data.get('MOMENTUM_5D', 0.0)
            })
        stock_info.sort(key=lambda x: (-x['trend'], -x['amount']))
        return stock_info

    def _compute_history_chart_data(self, industry_name, current_date, window=30):
        """构建历史图表所需的数据结构"""
        if self.market_structure_df is None or self.market_structure_df.empty:
            return None

        date_only = current_date.split()[0] if current_date else current_date
        recent_dates = self._get_recent_date_strings(date_only, window)
        if not recent_dates:
            return None

        industry_adx_data = self._ensure_adx_data()
        industry_trend_liquidity_data = self._ensure_trend_liquidity_data()
        industry_trend_liquidity_amount_data = self.trend_liquidity_amount_data or {}
        industry_momentum_data = self._ensure_momentum_data_dict()

        ranks, amounts, crowding_values, trend_crowding_values, adx_values = [], [], [], [], []
        trend_liquidity_values, trend_stock_counts = [], []
        trend_liquidity_amount_values = []
        momentum_5d_values, date_list = [], []
        free_mv_ratios, free_mv_pctiles = [], []

        for date_str in recent_dates:
            row = self._get_market_structure_row(date_str)
            if row is None:
                continue

            industry_amounts = row['industry_amounts']
            industry_crowding = row.get('industry_crowding', {})
            industry_trend_crowding = row.get('industry_trend_crowding', {})
            industry_trend_counts = row.get('industry_trend_stock_counts', {})
            if not isinstance(industry_trend_counts, dict) or pd.isna(industry_trend_counts):
                industry_trend_counts = {}
            if not isinstance(industry_trend_crowding, dict) or pd.isna(industry_trend_crowding):
                industry_trend_crowding = {}
            industry_trend_liquidity_ratio = industry_trend_liquidity_data.get(date_str, {})
            industry_trend_liquidity_amount = industry_trend_liquidity_amount_data.get(date_str, {})
            free_mv_ratio_dict = row.get('industry_free_float_mv_ratio', {})
            free_mv_pctile_dict = row.get('industry_free_float_mv_pctile_5y', {})

            sorted_industries = sorted(industry_amounts.items(), key=lambda x: x[1], reverse=True)
            rank = next((i + 1 for i, (ind, _) in enumerate(sorted_industries) if ind == industry_name), 0)

            if rank > 0:
                amount = industry_amounts.get(industry_name, 0) / 100000000
                crowding = industry_crowding.get(industry_name, 0) * 100 if isinstance(industry_crowding, dict) else 0
                trend_crowding = (
                    industry_trend_crowding.get(industry_name, 0) * 100
                    if isinstance(industry_trend_crowding, dict)
                    else 0
                )

                adx_ratio = 0.0
                ts = self.date_str_to_ts.get(date_str)
                if (
                    ts is not None
                    and industry_adx_data is not None
                    and not industry_adx_data.empty
                    and ts in industry_adx_data.index
                    and industry_name in industry_adx_data.columns
                ):
                    adx_ratio = industry_adx_data.loc[ts, industry_name]

                trend_liquidity_ratio = 0.0
                if isinstance(industry_trend_liquidity_ratio, dict):
                    trend_liquidity_ratio = industry_trend_liquidity_ratio.get(industry_name, 0.0)

                trend_liquidity_amount = 0.0
                if isinstance(industry_trend_liquidity_amount, dict):
                    trend_liquidity_amount = industry_trend_liquidity_amount.get(industry_name, 0.0) / 100000000

                trend_count = 0
                if isinstance(industry_trend_counts, dict):
                    trend_count = industry_trend_counts.get(industry_name, 0)
                    if pd.isna(trend_count):
                        trend_count = 0
                    try:
                        trend_count = int(trend_count)
                    except (TypeError, ValueError):
                        trend_count = 0

                momentum_5d_value = 0.0
                industry_momentum_day = industry_momentum_data.get(date_str, {})
                if isinstance(industry_momentum_day, dict):
                    momentum_5d_value = industry_momentum_day.get(industry_name, 0.0)

                free_ratio = 0.0
                free_pctile = 0.0
                if isinstance(free_mv_ratio_dict, dict):
                    val = free_mv_ratio_dict.get(industry_name, 0.0)
                    if pd.notna(val):
                        free_ratio = float(val) * 100  # 转为百分比
                if isinstance(free_mv_pctile_dict, dict):
                    val = free_mv_pctile_dict.get(industry_name, 0.0)
                    if pd.notna(val):
                        free_pctile = float(val) * 100  # 0-1 转百分比

                ranks.append(rank)
                amounts.append(amount)
                crowding_values.append(crowding)
                trend_crowding_values.append(trend_crowding)
                adx_values.append(adx_ratio)
                trend_liquidity_values.append(trend_liquidity_ratio)
                trend_liquidity_amount_values.append(trend_liquidity_amount)
                trend_stock_counts.append(trend_count)
                momentum_5d_values.append(momentum_5d_value)
                free_mv_ratios.append(free_ratio)
                free_mv_pctiles.append(free_pctile)
                date_list.append(date_str)

        if not date_list:
            return None

        return {
            'ranks': ranks,
            'amounts': amounts,
            'crowding_values': crowding_values,
            'trend_crowding_values': trend_crowding_values,
            'adx_values': adx_values,
            'trend_liquidity_values': trend_liquidity_values,
            'trend_liquidity_amount_values': trend_liquidity_amount_values,
            'trend_stock_counts': trend_stock_counts,
            'momentum_5d_values': momentum_5d_values,
            'free_mv_ratio_values': free_mv_ratios,
            'free_mv_pctile_values': free_mv_pctiles,
            'date_list': date_list,
            'industry_name': industry_name
        }

    
    def load_data(self):
        """加载市场结构数据和行业个股对应关系"""
        try:
            # 获取程序所在目录
            if getattr(sys, 'frozen', False):
                base_dir = os.path.dirname(sys.executable)
            else:
                base_dir = os.path.dirname(os.path.abspath(__file__))
            
            # 创建市场指标计算器实例
            data_dir = os.path.join(base_dir, "data")
            self.market_indicators = MarketIndicators(data_dir)
            
            # 加载市场结构数据
            self.market_structure_df = self.market_indicators.load_market_structure()
            self._prepare_market_structure_metadata()
            
            # 加载行业个股对应关系
            self.industry_stocks_df = self.market_indicators.load_industry_stocks()
            self._build_industry_stock_map()

            # 加载趋势个股数量和启动突破个股数量
            try:
                self.trend_stock_count = self.market_indicators.load_trend_stock_count(use_latest=True)
            except Exception:
                print("趋势个股数量数据文件不存在，需要先计算")
                self.trend_stock_count = None

            try:
                self.startup_breakthrough_count = self.market_indicators.load_startup_breakthrough_stock_count(use_latest=True)
            except Exception:
                print("启动突破个股数量数据文件不存在，需要先计算")
                self.startup_breakthrough_count = None
            
            # 清理当日行业突破缓存，避免使用旧数据
            self.industry_breakthrough_cache.clear()
            # 将指标懒加载缓存重置
            self.adx_data = None
            self.trend_liquidity_data = None
            self.momentum_data_dict = None
            
            # 初始化日期筛选器
            self.init_date_filters()
            
            # 自动选择最新日期（通过信号机制自动更新图表）
            if self.date_list.count() > 0:
                self._schedule_initial_date_selection()
            
            # 启动预加载（在后台线程中进行，避免阻塞UI）
            self.start_preload_cache()
            
        except Exception as e:
            import traceback
            print(f"加载数据出错: {e}")
            print(traceback.format_exc())
    
    def _schedule_initial_date_selection(self):
        """Use a queued selection to avoid blocking tab construction."""
        if getattr(self, '_initial_date_pending', False):
            return
        self._initial_date_pending = True
        QTimer.singleShot(0, self._select_initial_date)

    def _select_initial_date(self):
        """Select the most recent date once the event loop is idle."""
        if self.date_list.count() == 0:
            self._initial_date_pending = False
            return

        self._initial_date_pending = False
        self.date_list.setCurrentRow(0)

    def start_preload_cache(self):
        """启动缓存预加载"""
        try:
            import threading
            
            def preload_worker():
                """预加载工作线程"""
                try:
                    print("开始预加载热门行业数据...")
                    
                    # 获取最新日期
                    if not hasattr(self, 'all_dates') or not self.all_dates:
                        return
                    
                    latest_date = self.all_dates[0]  # 最新日期
                    
                    # 优化的智能预加载机制：预加载热门行业数据
                    if self.market_structure_df is not None:
                        latest_row = self.market_structure_df[self.market_structure_df['date'] == latest_date]
                        if not latest_row.empty:
                            industry_amounts = latest_row.iloc[0]['industry_amounts']
                            if isinstance(industry_amounts, dict):
                                # 按成交额排序，取前20个行业（增加预加载数量）
                                top_industries = sorted(industry_amounts.items(), 
                                                       key=lambda x: x[1], reverse=True)[:self.hot_industry_cache_size]
                                
                                # 统计预加载进度
                                preloaded_count = 0
                                skipped_count = 0
                                
                                for industry_name, amount in top_industries:
                                    try:
                                        # 优化：并行预加载行业股票数据和历史排名数据
                                        industry_cached = self.get_cached_industry_data(industry_name, latest_date) is not None
                                        history_cached = self.get_cached_history_ranking(industry_name, latest_date) is not None
                                        
                                        if not industry_cached:
                                            self.preload_industry_data(industry_name, latest_date)
                                            preloaded_count += 1
                                        else:
                                            skipped_count += 1
                                        
                                        if not history_cached:
                                            self.preload_history_ranking(industry_name, latest_date)
                                        
                                        # 每预加载5个行业后，检查一次内存使用情况
                                        if (preloaded_count % 5) == 0:
                                            import gc
                                            gc.collect()  # 强制垃圾回收，释放内存
                                            
                                    except Exception as e:
                                        print(f"预加载行业 {industry_name} 失败: {e}")
                                
                                print(f"[PRELOAD] 预加载完成: 新加载 {preloaded_count} 个行业, 跳过缓存 {skipped_count} 个")
                                print(f"[PRELOAD] 热门行业排序（前5）: {[name for name, _ in top_industries[:5]]}")
                                self.print_cache_stats()
                    
                except Exception as e:
                    print(f"预加载过程出错: {e}")
            
            # 在后台线程中运行预加载
            preload_thread = threading.Thread(target=preload_worker, daemon=True)
            preload_thread.start()
            
        except Exception as e:
            print(f"启动预加载失败: {e}")
    
    def preload_industry_data(self, industry_name, current_date):
        """预加载指定行业的数据（批量优化版）"""
        try:
            stock_entries = self.industry_stock_map.get(industry_name, [])
            if not stock_entries:
                self.cache_industry_data(industry_name, current_date, [])
                return
            
            loaded_count = 0
            batch_size = 10  # 批量处理大小
            stock_codes_to_load = []
            
            print(f"[PRELOAD] 开始预加载行业 '{industry_name}': {len(stock_entries)} 只股票")
            
            # 预加载股票数据（批量处理）
            for idx, (stock_code, stock_name, stock_file) in enumerate(stock_entries):
                if self.get_cached_stock_data(stock_code) is None and os.path.exists(stock_file):
                    stock_codes_to_load.append((stock_code, stock_name, stock_file))

                if len(stock_codes_to_load) >= batch_size or idx == len(stock_entries) - 1:
                    if stock_codes_to_load:
                        loaded_batch = self._batch_load_stocks(stock_codes_to_load)
                        loaded_count += loaded_batch
                        stock_codes_to_load = []

            stock_info = self._build_stock_info_for_entries(stock_entries, current_date)

            # 统一缓存所有结果，包括空结果
            self.cache_industry_data(industry_name, current_date, stock_info)
            if stock_info:
                print(f"[CACHE] 缓存了 {len(stock_info)} 条数据 - 行业: {industry_name}, 日期: {current_date}")
            else:
                print(f"[CACHE] 缓存了空数据标记 - 行业: {industry_name}, 日期: {current_date}")
            
            print(f"预加载行业 {industry_name}: 加载了 {loaded_count} 个新股票，处理了 {len(stock_info)} 只股票")
            
        except Exception as e:
            print(f"预加载行业 {industry_name} 数据失败: {e}")
    
    def _batch_load_stocks(self, stock_codes_to_load):
        """批量加载股票数据"""
        loaded_count = 0
        try:
            import time
            start_time = time.time()
            
            for stock_code, stock_name, stock_file in stock_codes_to_load:
                try:
                    stock_data = pd.read_pickle(stock_file)
                    self.cache_stock_data(stock_code, stock_data)
                    loaded_count += 1
                except Exception as e:
                    print(f"[BATCH] 加载股票 {stock_code} 失败: {e}")
                    continue
            
            end_time = time.time()
            if loaded_count > 0:
                print(f"[BATCH] 批量加载完成: {loaded_count} 只股票, 耗时: {end_time - start_time:.2f}秒")
            
        except Exception as e:
            print(f"[BATCH] 批量加载出错: {e}")
            
        return loaded_count
    
    def _process_async_queue(self):
        """处理异步加载队列"""
        if not self.async_loading_enabled or not self.loading_queue:
            self.async_timer.stop()
            return
            
        if self.current_loading_task is None:
            # 从队列中获取下一个任务
            task = self.loading_queue.pop(0)
            self.current_loading_task = task
            
            print(f"[ASYNC] 开始执行任务: {task['type']} - {task.get('industry_name', 'unknown')}")
            
            # 执行任务
            if task['type'] == 'industry_data':
                try:
                    self._async_load_industry_data(task)
                except Exception as e:
                    print(f"[ASYNC] 行业数据加载失败: {e}")
            elif task['type'] == 'history_ranking':
                try:
                    self._async_load_history_ranking(task)
                except Exception as e:
                    print(f"[ASYNC] 历史排名加载失败: {e}")
            
            # 清除当前任务
            self.current_loading_task = None
            
            # 如果还有任务，继续处理
            if self.loading_queue:
                # 设置较短的间隔以保持响应性
                self.async_timer.start(50)  # 50ms
            else:
                print("[ASYNC] 所有异步任务已完成")
                self.async_timer.stop()
    
    def add_async_task(self, task_type, **kwargs):
        """添加异步任务到队列"""
        if not self.async_loading_enabled:
            return False
            
        task = {
            'type': task_type,
            **kwargs
        }
        
        # 避免重复任务
        task_key = f"{task_type}_{kwargs.get('industry_name', '')}_{kwargs.get('date', '')}"
        existing = [t for t in self.loading_queue if f"{t['type']}_{t.get('industry_name', '')}_{t.get('date', '')}" == task_key]
        
        if not existing:
            self.loading_queue.append(task)
            print(f"[ASYNC] 添加任务到队列: {task_type} - {kwargs.get('industry_name', 'unknown')}")
            
            # 启动定时器
            if not self.async_timer.isActive():
                self.async_timer.start(100)  # 100ms
            
            return True
        
        return False
    
    def _async_load_industry_data(self, task):
        """异步加载行业数据"""
        industry_name = task.get('industry_name')
        date = task.get('date')
        callback = task.get('callback')
        
        if not industry_name or not date:
            return
            
        # 检查是否已经有缓存
        if self.get_cached_industry_data(industry_name, date) is not None:
            print(f"[ASYNC] 行业数据已存在缓存: {industry_name}")
            if callback:
                callback(industry_name, date, True)
            return
        
        # 执行实际的数据加载
        self.preload_industry_data(industry_name, date)
        
        # 调用回调函数
        if callback:
            callback(industry_name, date, True)
    
    def _async_load_history_ranking(self, task):
        """异步加载历史排名数据"""
        industry_name = task.get('industry_name')
        date = task.get('date')
        callback = task.get('callback')
        
        if not industry_name or not date:
            return
            
        # 检查是否已经有缓存
        if self.get_cached_history_ranking(industry_name, date) is not None:
            print(f"[ASYNC] 历史排名数据已存在缓存: {industry_name}")
            if callback:
                callback(industry_name, date, True)
            return
        
        # 执行实际的数据加载
        self.preload_history_ranking(industry_name, date)
        
        # 调用回调函数
        if callback:
            callback(industry_name, date, True)
    
    def _async_preload_adjacent_data(self, industry_name, current_date):
        """异步预加载相邻日期的数据"""
        if not self.async_loading_enabled:
            return
            
        try:
            date_only = current_date.split()[0]
            current_date_index = self.date_to_index.get(date_only)
            if current_date_index is not None:
                # 预加载前后2个交易日的数据
                adjacent_indices = []
                for offset in [-2, -1, 1, 2]:
                    adj_index = current_date_index + offset
                    if 0 <= adj_index < len(self.sorted_date_strings):
                        adjacent_indices.append(adj_index)
                
                for adj_index in adjacent_indices:
                    adj_date = self.sorted_date_strings[adj_index]
                    # 只有当数据不在缓存中时才添加任务
                    if self.get_cached_industry_data(industry_name, adj_date) is None:
                        self.add_async_task('industry_data',
                                          industry_name=industry_name,
                                          date=adj_date,
                                          callback=None)  # 预加载不需要回调
                
                print(f"[ASYNC] 为行业 {industry_name} 添加了 {len(adjacent_indices)} 个相邻日期的预加载任务")
                
        except Exception as e:
            print(f"[ASYNC] 预加载相邻数据失败: {e}")
    
    def _on_async_data_loaded(self, industry_name, date, success):
        """异步数据加载完成的回调函数"""
        if success:
            print(f"[ASYNC] 行业数据加载完成: {industry_name} - {date}")
            # 如果当前正在显示这个行业的数据，可以考虑刷新显示
            if (hasattr(self, 'current_selected_industry') and 
                self.current_selected_industry == industry_name):
                # 静默更新缓存统计
                self.print_cache_stats()
        else:
            print(f"[ASYNC] 行业数据加载失败: {industry_name} - {date}")
    
    def request_render(self, render_type='charts'):
        """请求渲染（使用节流机制）"""
        if not self.render_optimization_enabled:
            # 如果优化关闭，立即渲染
            self._immediate_render(render_type)
            return
            
        import time
        current_time = time.time() * 1000  # 转换为毫秒
        
        # 添加到待渲染请求
        self.pending_render_requests.add(render_type)
        
        # 检查是否需要节流
        time_since_last_render = current_time - self.last_render_time
        
        if time_since_last_render >= self.render_throttle_ms:
            # 立即渲染
            self._process_pending_renders()
        else:
            # 延迟渲染
            remaining_time = self.render_throttle_ms - time_since_last_render
            if not self.render_timer.isActive():
                self.render_timer.start(int(remaining_time))
    
    def _process_pending_renders(self):
        """处理待渲染请求"""
        if not self.pending_render_requests:
            return
            
        import time
        self.last_render_time = time.time() * 1000
        
        # 获取所有待渲染类型
        render_types = list(self.pending_render_requests)
        self.pending_render_requests.clear()
        
        print(f"[RENDER] 执行批量渲染: {render_types}")
        
        # 执行渲染
        for render_type in render_types:
            self._immediate_render(render_type)
    
    def _immediate_render(self, render_type):
        """立即执行渲染"""
        try:
            if render_type == 'charts':
                self._render_charts_optimized()
            elif render_type == 'tables':
                self._render_tables_optimized()
            # 可以添加更多渲染类型
                
        except Exception as e:
            print(f"[RENDER] 渲染失败 ({render_type}): {e}")
    
    def _render_charts_optimized(self):
        """优化的图表渲染"""
        try:
            # 检查canvas是否可见
            if not hasattr(self, 'canvas') or not self.canvas.isVisible():
                print("[RENDER] Canvas不可见，跳过图表渲染")
                return
                
            # 调用历史排名图表渲染函数
            # 这里需要根据当前选择的行业和图表数据来渲染
            if hasattr(self, 'current_selected_industry') and hasattr(self, 'current_chart_data'):
                self.render_history_ranking_chart(self.current_selected_industry, self.current_chart_data)
            else:
                print("[RENDER] 缺少必要的图表数据，跳过渲染")
            
        except Exception as e:
            print(f"[RENDER] 图表渲染出错: {e}")
    
    def _render_tables_optimized(self):
        """优化的表格渲染"""
        try:
            # 强制刷新所有表格的布局和滚动条
            from PyQt6.QtCore import QCoreApplication
            QCoreApplication.processEvents()  # 处理待处理的事件
            
            # 刷新市场结构表格
            if hasattr(self, 'market_structure_table'):
                self.market_structure_table.viewport().update()
                self.market_structure_table.updateGeometry()
            
            # 刷新行业表格
            if hasattr(self, 'industry_table'):
                self.industry_table.viewport().update()
                self.industry_table.updateGeometry()
                
            print("[RENDER] 表格渲染完成")
            
        except Exception as e:
            print(f"[RENDER] 表格渲染出错: {e}")
    
    def _optimized_history_canvas_draw(self):
        """优化的历史图表canvas绘制"""
        try:
            # 对历史排名图表进行优化绘制
            if hasattr(self, 'canvas') and self.canvas.isVisible():
                import time
                start_time = time.time()
                self.canvas.draw_idle()  # 优化：使用draw_idle提升响应性
                end_time = time.time()
                print(f"[RENDER] 历史图表绘制耗时: {(end_time - start_time)*1000:.1f}ms")
            else:
                print("[RENDER] Canvas不可见或不存在，跳过历史图表绘制")
                
        except Exception as e:
            print(f"[RENDER] 历史图表绘制失败: {e}")
            # 降级到普通绘制
            if hasattr(self, 'canvas'):
                self.canvas.draw()
    
    def preload_history_ranking(self, industry_name, current_date):
        """预加载指定行业的历史排名数据"""
        try:
            chart_data = self._compute_history_chart_data(industry_name, current_date, window=30)
            if chart_data:
                self.cache_history_ranking(industry_name, current_date, chart_data)
                print(f"预加载历史排名 {industry_name}: 处理了 {len(chart_data.get('date_list', []))} 个日期的数据")
            else:
                print(f"预加载行业 {industry_name} 历史排名失败: 无可用数据")

        except Exception as e:
            print(f"预加载行业 {industry_name} 历史排名失败: {e}")
    def setup_cache_shortcuts(self):
        """设置缓存管理快捷键"""
        try:
            from PyQt6.QtGui import QAction, QKeySequence
            from PyQt6.QtCore import Qt
            
            # 清除缓存快捷键 Ctrl+Shift+C
            clear_cache_action = QAction("清除缓存", self)
            clear_cache_action.setShortcut(QKeySequence("Ctrl+Shift+C"))
            clear_cache_action.triggered.connect(self.clear_cache_with_message)
            self.addAction(clear_cache_action)
            
            # 显示缓存统计快捷键 Ctrl+Shift+S
            show_stats_action = QAction("显示缓存统计", self)
            show_stats_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
            show_stats_action.triggered.connect(self.print_cache_stats)
            self.addAction(show_stats_action)
            
            # 切换缓存开关快捷键 Ctrl+Shift+T
            toggle_cache_action = QAction("切换缓存", self)
            toggle_cache_action.setShortcut(QKeySequence("Ctrl+Shift+T"))
            toggle_cache_action.triggered.connect(self.toggle_cache)
            self.addAction(toggle_cache_action)
            
            print("缓存管理快捷键已设置:")
            print("  Ctrl+Shift+C: 清除缓存")
            print("  Ctrl+Shift+S: 显示缓存统计")
            print("  Ctrl+Shift+T: 切换缓存开关")
            
        except Exception as e:
            print(f"设置缓存快捷键失败: {e}")
    
    def clear_cache_with_message(self):
        """清除缓存并显示消息"""
        stock_count = self.stock_data_cache.size()
        industry_count = self.industry_cache.size()
        history_count = self.history_ranking_cache.size()
        total_count = stock_count + industry_count + history_count
        self.clear_cache()
        print(f"已清除 {total_count} 个缓存项 (股票:{stock_count}, 行业:{industry_count}, 历史排名:{history_count})")
    
    def toggle_cache(self):
        """切换缓存开关"""
        self.cache_enabled = not self.cache_enabled
        self.stock_data_cache.set_enabled(self.cache_enabled)
        self.industry_cache.set_enabled(self.cache_enabled)
        self.history_ranking_cache.set_enabled(self.cache_enabled)
        status = "启用" if self.cache_enabled else "禁用"
        print(f"缓存已{status}")
    
    def on_date_selected(self, current, previous):
        """日期选择变化时的处理"""
        if not current:
            return
        try:
            # 从列表项文本中提取日期（去掉趋势行业数量部分）
            current_date = current.text().split('[')[0].strip()
            
            # 更新行业排名上方的日期显示
            if hasattr(self, 'industry_date_label'):
                self.industry_date_label.setText(f"当前显示日期: {current_date}")
            
            # 更新市场结构行业筛选表格
            self.update_market_structure_table(current_date)
            
            # 获取当前日期的市场结构数据
            row = self._get_market_structure_row(current_date)
            if row is None:
                return
            
            industry_amounts = row['industry_amounts']
            industry_durations = row.get('industry_durations', {})
            industry_start_dates = row.get('industry_liquidity_start_dates', {})
            industry_top10_start_dates = row.get('industry_top10_liquidity_start_dates', {})
            industry_crowding = row.get('industry_crowding', {})  # 获取拥挤度数据
            industry_trend_crowding = row.get('industry_trend_crowding', {})  # 趋势拥挤度（趋势成交额口径）
            industry_trend_counts = row.get('industry_trend_stock_counts', {})  # 趋势个股数量
            industry_free_float_pctile_5y = row.get('industry_free_float_mv_pctile_5y', {})  # 自由流通5年分位

            industry_adx_ratios = self._get_adx_ratios_for_date(current_date)
            industry_momentum_5d = self._get_momentum_for_date(current_date)
            
            # 确保 industry_durations 是字典类型
            if not isinstance(industry_durations, dict) or pd.isna(industry_durations):
                industry_durations = {}
                
            # 确保 industry_start_dates 是字典类型
            if not isinstance(industry_start_dates, dict) or pd.isna(industry_start_dates):
                industry_start_dates = {}
            
            # 确保 industry_top10_start_dates 是字典类型
            if not isinstance(industry_top10_start_dates, dict) or pd.isna(industry_top10_start_dates):
                industry_top10_start_dates = {}
                
            # 确保 industry_crowding 是字典类型
            if not isinstance(industry_crowding, dict) or pd.isna(industry_crowding):
                industry_crowding = {}
            if not isinstance(industry_trend_crowding, dict) or pd.isna(industry_trend_crowding):
                industry_trend_crowding = {}
            if not isinstance(industry_trend_counts, dict) or pd.isna(industry_trend_counts):
                industry_trend_counts = {}
            if not isinstance(industry_free_float_pctile_5y, dict) or pd.isna(industry_free_float_pctile_5y):
                industry_free_float_pctile_5y = {}

            # 计算排名变化（用于显示在持续天数后）
            current_sorted = sorted(industry_amounts.items(), key=lambda x: x[1], reverse=True)
            current_ranks = {industry: rank + 1 for rank, (industry, amount) in enumerate(current_sorted)}
            
            # 获取前一个交易日数据来计算排名变化
            prev_ranks = {}
            prev_industry_trend_counts = {}
            if self.market_structure_df is not None:
                date_only = current_date.split()[0] if current_date else current_date
                current_index = self.date_to_index.get(date_only)
                if current_index is not None and current_index > 0:
                    prev_row = self.market_structure_df.iloc[current_index - 1]
                    prev_industry_amounts = prev_row['industry_amounts']
                    if isinstance(prev_industry_amounts, dict):
                        prev_sorted = sorted(prev_industry_amounts.items(), key=lambda x: x[1], reverse=True)
                        prev_ranks = {industry: rank + 1 for rank, (industry, amount) in enumerate(prev_sorted)}
                    prev_industry_trend_counts = prev_row.get('industry_trend_stock_counts', {})
                    if not isinstance(prev_industry_trend_counts, dict) or pd.isna(prev_industry_trend_counts):
                        prev_industry_trend_counts = {}
            
            # 转换为列表并排序（按成交额排序），同时计算排名变化
            industry_list = []
            for ind, amt in industry_amounts.items():
                duration = industry_durations.get(ind, 0)
                start_date = industry_start_dates.get(ind, '/')
                top10_start_date = industry_top10_start_dates.get(ind, '/')
                crowding = industry_crowding.get(ind, 0)
                
                # 计算排名变化
                current_rank = current_ranks.get(ind, 999)
                prev_rank = prev_ranks.get(ind, 999)
                
                if prev_rank != 999:
                    if current_rank < prev_rank:
                        rank_change = f"+{prev_rank - current_rank}"
                    elif current_rank > prev_rank:
                        rank_change = f"-{current_rank - prev_rank}"
                    else:
                        rank_change = "0"
                else:
                    rank_change = "新"
                
                breakthrough_count = self.get_industry_breakthrough_count(ind, current_date)
                
                trend_stock_count = industry_trend_counts.get(ind, 0)
                if pd.isna(trend_stock_count):
                    trend_stock_count = 0
                try:
                    trend_stock_count = int(trend_stock_count)
                except (ValueError, TypeError):
                    trend_stock_count = 0
                
                total_stock_count = self.industry_total_stock_counts.get(ind, 0) or 0
                try:
                    total_stock_count = int(total_stock_count)
                except (ValueError, TypeError):
                    total_stock_count = 0
                
                prev_trend_count = prev_industry_trend_counts.get(ind)
                if prev_trend_count is not None:
                    if pd.isna(prev_trend_count):
                        prev_trend_count = 0
                    try:
                        prev_trend_count = int(prev_trend_count)
                    except (ValueError, TypeError):
                        prev_trend_count = 0
                
                # 获取5日动能数据
                momentum_5d = industry_momentum_5d.get(ind, 0.0)
                
                free_mv_pctile = industry_free_float_pctile_5y.get(ind, None)
                industry_list.append((ind, amt, breakthrough_count, duration, trend_stock_count, total_stock_count, start_date, top10_start_date, crowding, free_mv_pctile, rank_change, prev_trend_count, momentum_5d))
            
            industry_list.sort(key=lambda x: x[1], reverse=True)
            
            # 更新行业表格（注意：若用户曾排序，逐行 setItem 会触发行移动，需批量更新时禁用排序）
            industry_sorting_enabled, industry_sort_state = self._begin_table_batch_update(self.industry_table, "industry_table")
            try:
                self.industry_table.clearContents()
                self.industry_table.setRowCount(len(industry_list))
                self.industry_table.setColumnCount(12)
                self.industry_table.setHorizontalHeaderLabels(['行业名称', '成交额', '突破数', '持续天数', '趋势个股', '排名变化', '拥挤度', '自由流通分位(5年)', '起始日期', 'Top10起始', 'ADX趋势', '5日动能'])

                for i, (industry, amount, breakthrough_count, duration, trend_stock_count, total_stock_count, start_date, top10_start_date, crowding, free_mv_pctile, rank_change, prev_trend_count, momentum_5d) in enumerate(industry_list):
                    current_rank = i + 1  # 用于新进前10标色
                    # 行业名称
                    name_item = SortableTableWidgetItem(industry)
                    self.industry_table.setItem(i, 0, name_item)
                    
                    # 成交额
                    amount_in_billions = amount/100000000
                    amount_item = AmountTableWidgetItem(f"{amount_in_billions:.1f}亿")
                    amount_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.industry_table.setItem(i, 1, amount_item)
                    
                    # 突破数
                    try:
                        breakthrough_value = int(breakthrough_count)
                    except (TypeError, ValueError):
                        breakthrough_value = 0
                    breakthrough_item = NumericTableWidgetItem(str(breakthrough_value))
                    breakthrough_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    if breakthrough_value > 0:
                        breakthrough_item.setForeground(QColor('red'))
                    else:
                        breakthrough_item.setForeground(QColor('#555555'))
                    self.industry_table.setItem(i, 2, breakthrough_item)
                    
                    # 持续天数 - 只显示成交额大于100亿且持续天数大于0的行业持续天数
                    if amount_in_billions >= 100 and duration > 0:
                        duration_item = DurationTableWidgetItem(f"{duration}天")
                        duration_item.setForeground(QColor('red'))
                    else:
                        duration_item = DurationTableWidgetItem("")
                    duration_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.industry_table.setItem(i, 3, duration_item)
                    
                    # 趋势个股数量
                    total_display = total_stock_count if total_stock_count > 0 else 0
                    trend_text = f"{int(trend_stock_count)}/{int(total_display)}" if total_display else f"{int(trend_stock_count)}/-"
                    trend_sort_key = trend_stock_count
                    trend_count_item = SortableTableWidgetItem(trend_text, trend_sort_key)
                    trend_count_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    trend_diff = None
                    if prev_trend_count is not None:
                        trend_diff = trend_stock_count - prev_trend_count
                        if trend_diff > 0:
                            trend_count_item.setForeground(QColor('#C62828'))  # 红色：数量增加
                        elif trend_diff == 0:
                            trend_count_item.setForeground(QColor('#1565C0'))  # 蓝色：数量持平
                        else:
                            trend_count_item.setForeground(QColor('#2E7D32'))  # 绿色：数量减少
                    else:
                        if trend_stock_count > 0:
                            trend_count_item.setForeground(QColor('#1565C0'))  # 蓝色强调（无昨日数据）
                        else:
                            trend_count_item.setForeground(QColor('#555555'))
                    tooltip_total = total_stock_count if total_stock_count > 0 else "未知"
                    if prev_trend_count is not None and trend_diff is not None:
                        trend_count_item.setToolTip(
                            f"趋势个股: {trend_stock_count} / 总个股: {tooltip_total}\n昨日: {prev_trend_count} (Δ{trend_diff:+d})"
                        )
                    else:
                        trend_count_item.setToolTip(f"趋势个股: {trend_stock_count} / 总个股: {tooltip_total}")
                    self.industry_table.setItem(i, 4, trend_count_item)
                    
                    # 排名变化列（新增）
                    rank_change_item = RankChangeTableWidgetItem(rank_change)
                    rank_change_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    # 根据排名变化设置颜色
                    if rank_change == '新':
                        if current_rank <= 10:
                            rank_change_item.setForeground(QColor('#FF9800'))  # 橙色：新进前10
                        elif current_rank <= 20:
                            rank_change_item.setForeground(QColor('#1976D2'))  # 蓝色：新进前20
                        else:
                            rank_change_item.setForeground(QColor('#1976D2'))  # 其他新上榜
                    elif rank_change.startswith('+'):
                        rank_change_item.setForeground(QColor('#2E7D32'))  # 绿色（提升）
                    elif rank_change.startswith('-'):
                        rank_change_item.setForeground(QColor('#D32F2F'))  # 红色（下降）
                    else:
                        rank_change_item.setForeground(QColor('#000000'))  # 黑色（无变化）
                    self.industry_table.setItem(i, 5, rank_change_item)
                    
                    # 拥挤度 - 显示拥挤度数值并根据数值添加颜色标识
                    if crowding > 0:
                        crowding_item = PercentageTableWidgetItem(f"{crowding*100:.1f}%")
                        # 根据拥挤度数值设置颜色
                        if crowding >= 0.98:
                            crowding_item.setForeground(QColor('green'))  # 98%以上用绿色
                        elif crowding >= 0.9:
                            crowding_item.setForeground(QColor('red'))  # 90-98%用红色
                        elif crowding >= 0.5:
                            crowding_item.setForeground(QColor('orange'))  # 50-90%用橙色
                        else:
                            crowding_item.setForeground(QColor('black'))  # 50%以下用黑色
                    else:
                        crowding_item = NumericTableWidgetItem("")
                    try:
                        trend_crowding_value = industry_trend_crowding.get(industry, 0.0) if isinstance(industry_trend_crowding, dict) else 0.0
                        if crowding > 0 or trend_crowding_value > 0:
                            crowding_item.setToolTip(
                                f"总成交额口径: {crowding*100:.1f}%\n趋势成交额口径: {trend_crowding_value*100:.1f}%"
                            )
                    except Exception:
                        pass
                    crowding_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.industry_table.setItem(i, 6, crowding_item)

                    # 自由流通分位(5年)
                    if free_mv_pctile is not None and not pd.isna(free_mv_pctile):
                        free_item = PercentageTableWidgetItem(f"{free_mv_pctile*100:.1f}%")
                    else:
                        free_item = PercentageTableWidgetItem("")
                    free_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.industry_table.setItem(i, 7, free_item)
                    
                    # 起始日期
                    start_date_item = SortableTableWidgetItem(start_date if start_date != '/' else "")
                    start_date_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    if start_date != '/':
                        start_date_item.setForeground(QColor('blue'))
                    self.industry_table.setItem(i, 8, start_date_item)
                    
                    # Top10起始日期
                    top10_start_date_item = SortableTableWidgetItem(top10_start_date if top10_start_date != '/' else "")
                    top10_start_date_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    if top10_start_date != '/':
                        top10_start_date_item.setForeground(QColor('orange'))  # 用橙色区分Top10起始日期
                    self.industry_table.setItem(i, 9, top10_start_date_item)
                    
                    # ADX趋势比例（最后一列）
                    # 获取当前行业的ADX趋势比例
                    current_industry_adx = industry_adx_ratios.get(industry, 0.0)
                    if current_industry_adx > 0:
                        adx_item = NumericTableWidgetItem(f"{current_industry_adx:.3f}")
                        adx_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        # 根据ADX趋势比例设置颜色
                        if current_industry_adx >= 0.8:
                            adx_item.setForeground(QColor('red'))      # 80%以上用红色（趋势很强）
                        elif current_industry_adx >= 0.6:
                            adx_item.setForeground(QColor('orange'))   # 60-80%用橙色（趋势较强）
                        elif current_industry_adx >= 0.4:
                            adx_item.setForeground(QColor('blue'))     # 40-60%用蓝色（趋势适中）
                        else:
                            adx_item.setForeground(QColor('black'))    # 40%以下用黑色（趋势较弱）
                    else:
                        adx_item = NumericTableWidgetItem("")
                    self.industry_table.setItem(i, 10, adx_item)
                    
                    # 5日动能（第8列）
                    if momentum_5d != 0.0:
                        # 使用新的动能表格项，显示为亿元格式
                        momentum_item = MomentumTableWidgetItem(momentum_5d)
                        momentum_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        # 根据动能值设置颜色
                        if momentum_5d > 0:
                            momentum_item.setForeground(QColor('red'))      # 正动能用红色（上涨）
                        elif momentum_5d < 0:
                            momentum_item.setForeground(QColor('green'))    # 负动能用绿色（下跌）
                        else:
                            momentum_item.setForeground(QColor('black'))    # 零动能用黑色
                    else:
                        momentum_item = MomentumTableWidgetItem(0)
                    self.industry_table.setItem(i, 11, momentum_item)
                    
                    # 设置行号颜色标识（前10名且成交额>100亿标红）
                    if i < 10 and amount_in_billions > 100:  # 前10名且成交额>100亿
                        # 为该行的所有项目设置红色字体
                        for col in range(self.industry_table.columnCount()):
                            item = self.industry_table.item(i, col)
                            if item and item.text():  # 只对有内容的单元格设置颜色
                                if col in [0, 1]:
                                    # 新进前10用橙色，其余保持红色
                                    if rank_change == '新':
                                        item.setForeground(QColor('#FF9800'))
                                    else:
                                        item.setForeground(QColor('red'))
            
                # 调整列宽
                header = self.industry_table.horizontalHeader()
                self.industry_table.setColumnWidth(0, 108)   # 行业名称列宽
                self.industry_table.setColumnWidth(1, 70)    # 成交额列宽
                self.industry_table.setColumnWidth(2, 60)    # 突破数列宽
                self.industry_table.setColumnWidth(3, 60)    # 持续天数列宽
                self.industry_table.setColumnWidth(4, 70)    # 趋势个股列宽
                self.industry_table.setColumnWidth(5, 60)    # 排名变化列宽
                self.industry_table.setColumnWidth(6, 60)    # 拥挤度列宽
                self.industry_table.setColumnWidth(7, 95)    # 自由流通分位列宽
                self.industry_table.setColumnWidth(8, 80)    # 起始日期列宽
                self.industry_table.setColumnWidth(9, 75)    # Top10起始列宽
                self.industry_table.setColumnWidth(10, 70)   # ADX趋势比例列宽
                self.industry_table.setColumnWidth(11, 80)   # 5日动能列宽
                
                # 强制刷新行业表格布局
                self.industry_table.resizeRowsToContents()
                self.industry_table.viewport().update()
                self.industry_table.updateGeometry()
            finally:
                self._end_table_batch_update(self.industry_table, industry_sorting_enabled, industry_sort_state)
            
            # 清除当前选中行业在新日期的潜在问题缓存 (性能优化：注释掉此段以启用缓存)
            # if self.current_selected_industry and self.cache_enabled:
            #     if (self.current_selected_industry in self.industry_cache and 
            #         current_date in self.industry_cache[self.current_selected_industry]):
            #         # 删除可能存在的缓存，强制重新加载
            #         # del self.industry_cache[self.current_selected_industry][current_date]
            #         pass
                    
            # 如果有当前选择的行业，自动更新第四列个股列表（实现第四列与第二列数据联动）
            # 不管该行业是否在industry_amounts中都要更新（行业可能没有流动性数据但仍有股票）
            if self.current_selected_industry:
                self.update_stock_list(self.current_selected_industry, current_date, update_trend_chart=False)
                # 同时更新历史排名图表
                self.update_history_ranking(self.current_selected_industry, current_date)
            # 如果还没有选择行业，自动选择成交额最大的行业（默认显示最新一天数据）
            elif not self.current_selected_industry and industry_list:
                # 选择成交额最大的行业（已经按成交额排序，第一个就是最大的）
                top_industry = industry_list[0][0]  # 获取行业名称
                self.current_selected_industry = top_industry
                self.update_stock_list(top_industry, current_date, update_trend_chart=False)
                self.update_history_ranking(top_industry, current_date)
            
        except Exception as e:
            import traceback
            print(f"更新数据时出错: {e}")
            print(traceback.format_exc())
            
    def update_stock_list(self, industry_name, current_date, update_trend_chart=True):
        """
        更新个股列表 - 优化版，使用多线程加载
        """
        try:
            self.setUpdatesEnabled(False)  # 禁用UI更新

            # 检查缓存
            cached_data = self.get_cached_industry_data(industry_name, current_date)
            if cached_data:
                self.populate_stock_table(cached_data)
                self.setUpdatesEnabled(True)  # 重新启用UI更新
                return

            stock_entries = self.industry_stock_map.get(industry_name, [])
            if not stock_entries:
                self.stock_table.setRowCount(0)
                self.cache_industry_data(industry_name, current_date, [])
                self.setUpdatesEnabled(True)
                return

            # 判定需要加载的股票
            files_to_load = []
            for stock_code, stock_name, stock_file in stock_entries:
                if self.get_cached_stock_data(stock_code) is None and os.path.exists(stock_file):
                    files_to_load.append((stock_code, stock_name, stock_file))

            if not files_to_load:
                stock_info = self._build_stock_info_for_entries(stock_entries, current_date)
                self.cache_industry_data(industry_name, current_date, stock_info)
                self.populate_stock_table(stock_info)
                self.setUpdatesEnabled(True)
                return

            # 缓存未命中时显示加载提示
            self.stock_table.setRowCount(1)
            self.stock_table.setSpan(0, 0, 1, self.stock_table.columnCount())
            loading_item = QTableWidgetItem(f"正在加载 {industry_name} 板块数据...")
            loading_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.stock_table.setItem(0, 0, loading_item)
            self.setUpdatesEnabled(True)
            QApplication.processEvents()

            signal_emitter = WorkerSignalEmitter()
            signal_emitter.data_loaded.connect(
                lambda loaded_data, entries=stock_entries: self.on_stock_data_loaded(
                    industry_name, current_date, loaded_data, entries
                )
            )

            stock_loader = StockLoader(files_to_load, self.processed_dir, signal_emitter)
            self.thread_pool.start(stock_loader)

        except Exception as e:
            import traceback
            print(f"更新个股列表时出错 (行业: {industry_name}): {e}")
            print(traceback.format_exc())
            self.setUpdatesEnabled(True)

    def on_stock_data_loaded(self, industry_name, current_date, loaded_data, stock_entries):
        """处理后台线程加载完成的股票数据"""
        print(f"[DEBUG] on_stock_data_loaded callback started for {industry_name}.")
        callback_start_time = time.time()
        try:
            self.setUpdatesEnabled(False) # 禁用UI更新

            # 缓存新加载的数据
            cache_start_time = time.time()
            for stock_code, data in loaded_data.items():
                self.cache_stock_data(stock_code, data)
            if loaded_data:
                print(f"[DEBUG] Caching {len(loaded_data)} raw stock data items took: {time.time() - cache_start_time:.4f}s")

            # 重新组织所有需要的股票数据
            processing_start_time = time.time()
            stock_info = self._build_stock_info_for_entries(stock_entries, current_date)
            print(f"[DEBUG] Processing {len(stock_info)} stocks took: {time.time() - processing_start_time:.4f}s")

            # 排序并缓存
            sort_cache_start_time = time.time()
            self.cache_industry_data(industry_name, current_date, stock_info)
            print(f"[DEBUG] Sorting and caching processed data took: {time.time() - sort_cache_start_time:.4f}s")

            # 填充表格
            populate_start_time = time.time()
            self.populate_stock_table(stock_info)
            print(f"[DEBUG] populate_stock_table took: {time.time() - populate_start_time:.4f}s")
            
            # 更新历史排名图表
            history_start_time = time.time()
            self.update_history_ranking(industry_name, current_date)
            print(f"[DEBUG] Redundant update_history_ranking call took: {time.time() - history_start_time:.4f}s")

        except Exception as e:
            import traceback
            print(f"处理加载完成的股票数据时出错: {e}")
            print(traceback.format_exc())
        finally:
            self.setUpdatesEnabled(True) # 确保UI更新被重新启用
            print(f"[DEBUG] --- Total on_stock_data_loaded callback took: {time.time() - callback_start_time:.4f}s ---")
    
    def populate_stock_table(self, stock_info):
        """填充股票表格"""
        try:
            # 安全地清除和重建表格
            try:
                stock_sorting_enabled, stock_sort_state = False, None
                stock_sorting_enabled, stock_sort_state = self._begin_table_batch_update(self.stock_table, "stock_table")
                # 清除旧的内容
                self.stock_table.clearContents()
                self.stock_table.setRowCount(0)  # 清空表格
                self.current_stock_info = []
                
                if not stock_info:
                    print(f"没有有效的股票数据")
                    return
                    
                print(f"准备显示 {len(stock_info)} 只股票")
                self.stock_table.setRowCount(len(stock_info))
                self.current_stock_info = list(stock_info)
                
                # 定义更深的绿色
                dark_green = QColor(0, 128, 0)  # RGB值，可以调整为更深的绿色
                
                # 更新个股列表
                for row, stock in enumerate(stock_info):
                    try:
                        # 代码名称列 (包含策略持有时间)
                        trend_mark = "🔥" if stock['trend'] > 0 else "  "
                        # 添加策略持有时间
                        holding_time_str = f"({stock['strategy_holding_days']:.0f})" if stock['strategy_holding_days'] > 0 else ""
                        code_name = CodeNameTableWidgetItem(f"{trend_mark}{stock['code']} - {stock['name']} {holding_time_str}")
                        code_name.setData(Qt.ItemDataRole.UserRole, stock['code'])
                        code_name.setData(Qt.ItemDataRole.UserRole + 1, stock['name'])
                        code_name.setData(Qt.ItemDataRole.UserRole + 2, stock)
                        
                        # 根据启动突破信号设置名称颜色
                        if stock['startup_signal'] > 0:
                            code_name.setForeground(QColor('red'))  # 有启动突破信号时名称显示红色
                        
                        self.stock_table.setItem(row, 0, code_name)
                        
                        # 成交额排名列 (显示格式: 当日排名|昨日排名↑/↓)
                        if stock['amount_rank'] > 0:
                            today_rank = int(stock['amount_rank'])
                            yesterday_rank = int(stock['yesterday_amount_rank']) if stock['yesterday_amount_rank'] > 0 else 0
                            
                            # 计算排名变动
                            if yesterday_rank > 0:
                                if yesterday_rank > today_rank:
                                    change_symbol = "↑"
                                    rank_text = f"{today_rank}|{yesterday_rank}{change_symbol}"
                                    rank_color = QColor('red')  # 排名上升用红色
                                elif yesterday_rank < today_rank:
                                    change_symbol = "↓"
                                    rank_text = f"{today_rank}|{yesterday_rank}{change_symbol}"
                                    rank_color = QColor('green')  # 排名下降用绿色
                                else:
                                    rank_text = f"{today_rank}|{yesterday_rank}="
                                    rank_color = QColor('black')  # 排名不变用黑色
                            else:
                                # 昨日无排名数据，只显示今日排名
                                rank_text = f"{today_rank}|-"
                                rank_color = QColor('blue')  # 新上榜用蓝色
                        else:
                            rank_text = "-"
                            rank_color = QColor('gray')
                        
                        # 为复杂排名格式创建自定义排序项
                        if stock['amount_rank'] > 0:
                            amount_rank = NumericTableWidgetItem(f"{int(stock['amount_rank'])}")
                            amount_rank.setText(rank_text)  # 显示复杂格式，但按当日排名数值排序
                        else:
                            amount_rank = NumericTableWidgetItem(rank_text)
                        amount_rank.setForeground(rank_color)
                        amount_rank.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 1, amount_rank)
                        
                        # ADX列 (移到第2列)
                        adx = NumericTableWidgetItem(f"{stock['adx']:.0f}")
                        adx.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 2, adx)
                        
                        # 60日最大涨幅列 (移到第3列)
                        max_gain = PercentageTableWidgetItem(f"{stock['max_gain']:.1f}%")
                        if stock['max_gain'] > 0:
                            max_gain.setForeground(QColor('red'))
                        max_gain.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 3, max_gain)
                        
                        # 成交额列 (移到第4列)
                        amount = AmountTableWidgetItem(f"{stock['amount'] / 100000000:.2f}亿")
                        amount.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 4, amount)
                        
                        # 成交额MA5分位数列 (第5列)
                        if 'volume_ma5_percentile' in stock and not pd.isna(stock['volume_ma5_percentile']):
                            percentile_text = f"{stock['volume_ma5_percentile']:.0f}%"
                            percentile = PercentageTableWidgetItem(percentile_text)
                            # 根据分位数设置颜色：>80%红色，<20%绿色
                            if stock['volume_ma5_percentile'] > 80:
                                percentile.setForeground(QColor('red'))
                            elif stock['volume_ma5_percentile'] < 20:
                                percentile.setForeground(QColor('green'))
                        else:
                            percentile = NumericTableWidgetItem("-")
                            percentile.setForeground(QColor('gray'))
                        percentile.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 5, percentile)
                        
                        # 环比列 (移到第6列)
                        if stock['amount_change_pct'] > 0:
                            change_text = f"↑{stock['amount_change_pct']:.1f}%"
                            change = PercentageTableWidgetItem(change_text)
                            change.setForeground(QColor('red'))
                        elif stock['amount_change_pct'] < 0:
                            change_text = f"↓{abs(stock['amount_change_pct']):.1f}%"
                            change = PercentageTableWidgetItem(change_text)
                            change.setForeground(dark_green)
                        else:
                            change = PercentageTableWidgetItem("0.0%")
                        change.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 6, change)
                        
                        # BIAS列 (移到第7列)
                        bias = NumericTableWidgetItem(f"{stock['stdbias']:.1f}")
                        if stock['stdbias'] > 2:
                            bias.setForeground(QColor('red'))
                        elif stock['stdbias'] < -1:
                            bias.setForeground(dark_green)
                        bias.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 7, bias)
                        
                        # 行业排名列 (移到第8列)
                        industry_rank = NumericTableWidgetItem(f"{stock['industry_rank']:.0f}" if stock['industry_rank'] > 0 else "-")
                        if stock['industry_rank'] > 0:
                            # 根据排名设置颜色：前3名红色，4-10名橙色，其他黑色
                            if stock['industry_rank'] <= 3:
                                industry_rank.setForeground(QColor('red'))
                            elif stock['industry_rank'] <= 10:
                                industry_rank.setForeground(QColor('orange'))
                            else:
                                industry_rank.setForeground(QColor('black'))
                        else:
                            industry_rank.setForeground(QColor('gray'))
                        industry_rank.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 8, industry_rank)
                        
                        # 5日动能列 (第9列)
                        if 'momentum_5d' in stock and stock['momentum_5d'] is not None:
                            momentum_value = stock['momentum_5d']
                            if momentum_value != 0.0:
                                # 使用新的动能表格项，显示为亿元格式
                                momentum = MomentumTableWidgetItem(momentum_value)
                                momentum.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                                # 根据动能值设置颜色
                                if momentum_value > 0:
                                    momentum.setForeground(QColor('red'))      # 正动能用红色（上涨）
                                elif momentum_value < 0:
                                    momentum.setForeground(QColor('green'))    # 负动能用绿色（下跌）
                                else:
                                    momentum.setForeground(QColor('black'))    # 零动能用黑色
                            else:
                                momentum = MomentumTableWidgetItem(0)
                                momentum.setForeground(QColor('black'))
                        else:
                            momentum = MomentumTableWidgetItem(None)
                            momentum.setForeground(QColor('gray'))
                        momentum.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        self.stock_table.setItem(row, 9, momentum)
                        
                    except Exception as e:
                        print(f"更新股票表格第 {row} 行时出错 ({stock.get('code', 'unknown')}): {e}")
                        continue
                        
            except Exception as e:
                print(f"设置股票表格时出错: {e}")
                return
            finally:
                with suppress(Exception):
                    self._end_table_batch_update(self.stock_table, stock_sorting_enabled, stock_sort_state)
                
        except Exception as e:
            print(f"填充股票表格时出错: {e}")
            # 发生错误时清空表格，避免显示不完整的数据
            try:
                self.stock_table.setRowCount(0)
            except:
                pass

    def on_stock_table_clicked(self, item):
        """当点击股票列表时的处理"""
        # 不再更新K线图，保持原有的Position信号显示
        pass

    def on_stock_row_header_double_clicked(self, row):
        """双击个股列表序号时打开K线查看器"""
        try:
            if row < 0 or not hasattr(self, 'stock_table'):
                return

            stock_item = self.stock_table.item(row, 0)
            if stock_item is None:
                QMessageBox.warning(self, "提示", "无法获取该行的股票信息")
                return

            stock_data = stock_item.data(Qt.ItemDataRole.UserRole + 2)
            if not stock_data:
                stock_data = {
                    'code': stock_item.data(Qt.ItemDataRole.UserRole),
                    'name': stock_item.data(Qt.ItemDataRole.UserRole + 1)
                }

            if not stock_data or not stock_data.get('code'):
                QMessageBox.warning(self, "提示", "当前行没有有效的股票代码")
                return

            self._open_stock_viewer_window(stock_data)
        except Exception as e:
            print(f"双击个股序号时出错: {e}")
            QMessageBox.warning(self, "提示", f"打开股票查看器时发生错误: {e}")

    def on_stock_table_item_double_clicked(self, item):
        """双击代码-名称单元格时打开K线查看器"""
        try:
            if item is None or item.column() != 0:
                return
            self.on_stock_row_header_double_clicked(item.row())
        except Exception as e:
            print(f"双击个股单元格时出错: {e}")

    def _open_stock_viewer_window(self, stock_data):
        """使用StockViewer显示选中个股的K线图"""
        try:
            from utils.stock_viewer import StockViewer
        except ImportError as import_error:
            QMessageBox.critical(self, "错误", f"无法导入StockViewer模块: {import_error}")
            return

        stock_code = str(stock_data.get('code', '')).strip()
        stock_name = stock_data.get('name', '')

        if not stock_code:
            QMessageBox.warning(self, "提示", "没有有效的股票代码，无法打开K线图。")
            return

        # 清理已关闭的窗口引用
        self.open_stock_viewers = [viewer for viewer in self.open_stock_viewers if viewer]

        # 如果窗口已存在，则直接激活
        for viewer in self.open_stock_viewers:
            try:
                if viewer.isVisible() and viewer.stock_code_entry.text().strip() == stock_code:
                    viewer.raise_()
                    viewer.activateWindow()
                    return
            except Exception:
                continue

        try:
            stock_viewer = StockViewer(self.data_dir)
        except Exception as init_error:
            QMessageBox.critical(self, "错误", f"创建股票查看器失败: {init_error}")
            return

        stock_viewer.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        stock_viewer.stock_code_entry.setText(stock_code)

        # 根据当前选择的日期设置查看范围（若可用）
        current_item = getattr(self, 'date_list', None).currentItem() if hasattr(self, 'date_list') and self.date_list else None
        if current_item:
            date_text = current_item.text().split('[')[0].strip()
            selected_date = QDate.fromString(date_text, "yyyy-MM-dd")
            if selected_date.isValid():
                stock_viewer.end_date.setDate(selected_date)
                stock_viewer.start_date.setDate(selected_date.addYears(-1))

        stock_viewer.show()
        stock_viewer.raise_()
        stock_viewer.activateWindow()

        try:
            stock_viewer.query_stock()
        except Exception as query_error:
            print(f"自动查询股票 {stock_code} 数据时出错: {query_error}")

        self._register_stock_viewer(stock_viewer)

    def _register_stock_viewer(self, viewer):
        """登记新打开的StockViewer窗口，防止被回收"""
        if viewer not in self.open_stock_viewers:
            self.open_stock_viewers.append(viewer)
            viewer.destroyed.connect(lambda _=None, ref=viewer: self._unregister_stock_viewer(ref))

    def _unregister_stock_viewer(self, viewer):
        """移除已经关闭的StockViewer引用"""
        try:
            if viewer in self.open_stock_viewers:
                self.open_stock_viewers.remove(viewer)
        except Exception:
            pass

    def on_industry_clicked(self, item):
        """当点击行业表格时的处理"""
        row = item.row()
        industry_item = self.industry_table.item(row, 0)
        if industry_item:
            industry_name = industry_item.text()
            
            print(f"\n[DEBUG] --- Initiating industry switch to: {industry_name} ---")
            total_start_time = time.time()
            
            # 记录当前选择的行业
            old_industry = getattr(self, 'current_selected_industry', None)
            self.current_selected_industry = industry_name
            
            # 如果行业发生变化，清除相关缓存 (性能优化：注释掉此段以启用多行业缓存)
            # if old_industry != industry_name and hasattr(self, 'history_ranking_cache') and self.cache_enabled:
            #     if old_industry and old_industry in self.history_ranking_cache:
            #         del self.history_ranking_cache[old_industry]
            #     
            #     # 同时清除旧行业的个股数据缓存
            #     if old_industry and old_industry in self.industry_cache:
            #         del self.industry_cache[old_industry]
            
            current_item = self.date_list.currentItem()
            if current_item:
                current_date = current_item.text().split('[')[0].strip()
                # 调用更新方法，但避免重新绘制趋势图
                list_start_time = time.time()
                self.update_stock_list(industry_name, current_date, update_trend_chart=False)
                print(f"[DEBUG] update_stock_list (async setup) took: {time.time() - list_start_time:.4f}s")
                
                # 更新历史排名图表
                history_start_time = time.time()
                self.update_history_ranking(industry_name, current_date)
                print(f"[DEBUG] update_history_ranking took: {time.time() - history_start_time:.4f}s")

            print(f"[DEBUG] --- Total on_industry_clicked sync part took: {time.time() - total_start_time:.4f}s ---")

    def on_industry_date_double_clicked(self, row, column):
        """双击行业表格日期列时切换到对应日期"""
        try:
            # 检查是否点击了日期列（第5列：起始日期，第6列：Top10起始）
            if column in [5, 6]:  
                date_item = self.industry_table.item(row, column)
                if date_item and date_item.text() and date_item.text() != '/' and date_item.text().strip():
                    target_date = date_item.text().strip()
                    
                    # 在日期列表中查找并选择对应日期
                    for i in range(self.date_list.count()):
                        list_item = self.date_list.item(i)
                        if list_item:
                            # 提取日期部分（去掉趋势行业数量）
                            date_str = list_item.text().split('[')[0].strip()
                            if date_str == target_date:
                                # 选择该日期（会自动触发更新）
                                self.date_list.setCurrentRow(i)
                                
                                # 获取当前行的行业名称并保持选中
                                industry_item = self.industry_table.item(row, 0)
                                if industry_item:
                                    self.current_selected_industry = industry_item.text()
                                
                                print(f"[INFO] 双击日期切换成功: {target_date}")
                                break
                    else:
                        print(f"[WARNING] 未找到日期 {target_date} 在日期列表中")
        except Exception as e:
            print(f"[ERROR] 双击日期切换失败: {e}")

    def on_market_structure_clicked(self, item):
        """当点击市场结构筛选表格时的处理"""
        row = item.row()
        industry_item = self.market_structure_table.item(row, 0)
        if industry_item:
            industry_name = industry_item.text()
            # 记录当前选择的行业
            self.current_selected_industry = industry_name
            current_item = self.date_list.currentItem()
            if current_item:
                current_date = current_item.text().split('[')[0].strip()
                # 调用更新方法，联动第三列显示该行业的个股列表和历史排名
                self.update_stock_list(industry_name, current_date, update_trend_chart=False)
                # 更新历史排名图表
                self.update_history_ranking(industry_name, current_date)

    def update_history_ranking(self, industry_name, current_date):
        """更新行业历史排名图表"""
        try:
            # 首先检查缓存
            cached_chart_data = self.get_cached_history_ranking(industry_name, current_date)
            if cached_chart_data is not None:
                # 如果缓存缺少自由流通分位数据，强制重算
                if 'free_mv_pctile_values' not in cached_chart_data:
                    cached_chart_data = None
                elif not cached_chart_data.get('free_mv_pctile_values'):
                    cached_chart_data = None
                # 验证缓存数据是否为正确的行业
                if cached_chart_data is not None and ('industry_name' in cached_chart_data and 
                    cached_chart_data['industry_name'] == industry_name):
                    print(f"[DEBUG] History ranking cache HIT for {industry_name}.")
                    render_start_time = time.time()
                    self.render_history_ranking_chart(industry_name, cached_chart_data)
                    print(f"[DEBUG] Rendering history chart from CACHE took: {time.time() - render_start_time:.4f}s")
                    return

            print(f"[DEBUG] History ranking cache MISS for {industry_name}. Calculating...")
            calc_start_time = time.time()

            chart_data = self._compute_history_chart_data(industry_name, current_date, window=30)
            if chart_data is None:
                print(f"[DEBUG] 无法为 {industry_name} 生成历史数据")
                return

            # 缓存处理后的数据
            self.cache_history_ranking(industry_name, current_date, chart_data)
            
            # 渲染图表
            render_start_time = time.time()
            self.render_history_ranking_chart(industry_name, chart_data)
            print(f"[DEBUG] Rendering history chart from CALCULATION took: {time.time() - render_start_time:.4f}s")
            
            print(f"[DEBUG] Total history ranking calculation (cache miss) took: {time.time() - calc_start_time:.4f}s")
        except Exception as e:
            import traceback
            print(f"更新历史排名图表时出错: {e}")
            print(traceback.format_exc())
    
    def render_history_ranking_chart(self, industry_name, chart_data):
        """渲染历史排名图表"""
        try:
            # 保存当前渲染的数据，供优化渲染使用
            self.current_selected_industry = industry_name
            self.current_chart_data = chart_data
            
            # 检查canvas是否可见，如果不可见则跳过绘制
            if not hasattr(self, 'canvas') or not self.canvas.isVisible():
                print(f"Canvas不可见，跳过图表绘制 - 行业: {industry_name}")
                return
            
            self.history_axes = {}
            
            ranks = chart_data['ranks']
            amounts = chart_data['amounts']
            crowding_values = chart_data['crowding_values']
            trend_crowding_values = chart_data.get('trend_crowding_values', [])
            adx_values = chart_data.get('adx_values', [])
            trend_liquidity_values = chart_data.get('trend_liquidity_values', [])
            trend_liquidity_amount_values = chart_data.get('trend_liquidity_amount_values', [])
            trend_stock_counts = chart_data.get('trend_stock_counts', [])
            momentum_5d_values = chart_data.get('momentum_5d_values', [])
            free_mv_ratio_values = chart_data.get('free_mv_ratio_values', [])
            free_mv_pctile_values = chart_data.get('free_mv_pctile_values', [])
            date_list = chart_data['date_list']
            
            # 更新标签
            self.history_label.setText(f"历史排名走势 - {industry_name}（近30天）")
            
            # 清除旧图
            self.figure.clear()
            self.figure.patch.set_facecolor('#FFFBE6')  # 设置图形背景色
            
            # 创建八个子图（垂直排列）
            ax1 = self.figure.add_subplot(811)  # 排名走势
            ax2 = self.figure.add_subplot(812, sharex=ax1)  # 拥挤度走势
            ax3 = self.figure.add_subplot(813, sharex=ax1)  # ADX趋势走势
            ax4 = self.figure.add_subplot(814, sharex=ax1)  # 趋势流动性比例走势
            ax5 = self.figure.add_subplot(815, sharex=ax1)  # 趋势流动性金额走势
            ax6 = self.figure.add_subplot(816, sharex=ax1)  # 趋势个股数量走势
            ax7 = self.figure.add_subplot(817, sharex=ax1)  # 5日动能走势
            ax8 = self.figure.add_subplot(818, sharex=ax1)  # 自由流通市值占比与分位
            self.history_axes = {
                0: ax1,
                1: ax2,
                2: ax3,
                3: ax4,
                7: ax5,
                4: ax6,
                5: ax7,
                6: ax8,
            }
            
            # 设置子图背景色
            for axis in (ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8):
                axis.set_facecolor('#FFFBE6')
            
            # 使用索引作为X轴，而不是实际日期，避免非交易日间隔变大问题
            indices = np.arange(len(date_list))
            
            # 绘制排名走势（第一个子图）
            ax1.plot(indices, ranks, color='gray', linewidth=1.5)
            
            # 分别绘制前10名和其他排名的点
            for i, rank in enumerate(ranks):
                color = 'red' if rank <= 10 else 'gray'
                ax1.scatter(indices[i], rank, color=color, s=50, zorder=5)
                # 添加排名标签
                ax1.annotate(f'{rank}', 
                            (indices[i], rank),
                            xytext=(0, 5), 
                            textcoords='offset points',
                            ha='center',
                            color=color,
                            weight='bold' if rank <= 10 else 'normal')
            
            ax1.set_ylabel('排名', fontsize=10)
            ax1.set_title(f'{industry_name} - 排名走势', pad=10, fontsize=12)
            ax1.invert_yaxis()
            ax1.grid(True, linestyle='--', alpha=0.3)
            
            # 添加前10名分界线
            ax1.axhline(y=10.5, color='red', linestyle='--', alpha=0.3)
            ax1.text(indices[0], 10.5, 'TOP 10', color='red', alpha=0.8, 
                    verticalalignment='bottom', horizontalalignment='left')
            
            # 绘制拥挤度走势（第二个子图）- 删除成交额走势
            has_total = bool(crowding_values) and any(c > 0 for c in crowding_values)
            has_trend = bool(trend_crowding_values) and len(trend_crowding_values) == len(indices)
            if has_total or has_trend:
                if has_total:
                    ax2.plot(indices, crowding_values, color='purple', linewidth=2, label='总口径')
                if has_trend:
                    ax2.plot(indices, trend_crowding_values, color='gray', linewidth=1.5, linestyle='--', alpha=0.85, label='趋势口径')
                
                # 根据拥挤度值设置不同颜色的散点
                if has_total:
                    for i, crowding in enumerate(crowding_values):
                        if crowding >= 98:
                            color = 'green'  # 98%以上用绿色
                        elif crowding >= 90:
                            color = 'red'  # 90-98%用红色
                        elif crowding >= 50:
                            color = 'orange'  # 50-90%用橙色
                        else:
                            color = 'black'  # 50%以下用黑色
                        ax2.scatter(indices[i], crowding, color=color, s=50, zorder=5)
                if has_trend:
                    ax2.scatter(indices, trend_crowding_values, color='gray', s=20, zorder=4, alpha=0.6)
                
                # 只在最后一天添加拥挤度标签
                if has_total and len(crowding_values) > 0:
                    last_idx = indices[-1]
                    last_crowding = crowding_values[-1]
                    
                    # 根据拥挤度值设置标签颜色
                    if last_crowding >= 98:
                        label_color = 'green'
                    elif last_crowding >= 90:
                        label_color = 'red'
                    elif last_crowding >= 50:
                        label_color = 'orange'
                    else:
                        label_color = 'black'
                    
                    weight = 'bold' if last_crowding >= 90 else 'normal'
                    
                    # 只在最后一天添加标签
                    ax2.annotate(f'{last_crowding:.1f}%', 
                               (last_idx, last_crowding),
                               xytext=(0, 10), 
                               textcoords='offset points',
                               ha='center',
                               color=label_color,
                               weight=weight,
                               fontsize=10)
                
                # 添加拥挤度参考线
                ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.3)
                ax2.axhline(y=90, color='orange', linestyle='--', alpha=0.3)
                ax2.axhline(y=98, color='red', linestyle='--', alpha=0.3)
                if has_total and has_trend:
                    ax2.legend(loc='upper left', fontsize=8, frameon=False)
                        
            else:
                ax2.text(0.5, 0.5, '暂无拥挤度数据', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=ax2.transAxes, color='gray')
            
            ax2.set_ylabel('拥挤度(%)', fontsize=10)
            ax2.set_title(f'{industry_name} - 拥挤度走势(总/趋势)', pad=10, fontsize=12)
            ax2.grid(True, linestyle='--', alpha=0.3)
            
            # 绘制ADX趋势比例走势（第三个子图）
            if adx_values and any(a > 0 for a in adx_values):
                ax3.plot(indices, adx_values, color='blue', linewidth=2)
                
                # 根据ADX趋势比例值设置不同颜色的散点
                for i, adx_ratio in enumerate(adx_values):
                    if adx_ratio >= 0.8:
                        color = 'red'    # 80%以上用红色（趋势很强）
                    elif adx_ratio >= 0.6:
                        color = 'orange' # 60-80%用橙色（趋势较强）
                    elif adx_ratio >= 0.4:
                        color = 'green'  # 40-60%用绿色（趋势一般）
                    else:
                        color = 'gray'   # 40%以下用灰色（趋势较弱）
                    
                    ax3.scatter(indices[i], adx_ratio, color=color, s=50, zorder=5)
                
                # 只在最后一天添加ADX比例标签
                if len(adx_values) > 0:
                    last_idx = indices[-1]
                    last_adx = adx_values[-1]
                    
                    # 根据ADX比例值设置标签颜色
                    if last_adx >= 0.8:
                        label_color = 'red'
                    elif last_adx >= 0.6:
                        label_color = 'orange'
                    elif last_adx >= 0.4:
                        label_color = 'green'
                    else:
                        label_color = 'gray'
                    
                    weight = 'bold' if last_adx >= 0.6 else 'normal'
                    
                    # 只在最后一天添加标签
                    ax3.annotate(f'{last_adx:.3f}', 
                               (last_idx, last_adx),
                               xytext=(0, 10), 
                               textcoords='offset points',
                               ha='center',
                               color=label_color,
                               weight=weight,
                               fontsize=10)
                
                # 添加ADX比例参考线
                ax3.axhline(y=0.4, color='gray', linestyle='--', alpha=0.3)
                ax3.axhline(y=0.6, color='orange', linestyle='--', alpha=0.3)
                ax3.axhline(y=0.8, color='red', linestyle='--', alpha=0.3)
                        
            else:
                ax3.text(0.5, 0.5, '暂无ADX趋势数据', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=ax3.transAxes, color='gray')
            
            # 设置ax3的标题和Y轴标签
            ax3.set_ylabel('ADX趋势比例', fontsize=10)
            ax3.set_title(f'{industry_name} - ADX趋势比例走势', pad=10, fontsize=12)
            ax3.grid(True, linestyle='--', alpha=0.3)
            ax3.set_ylim(0, 1)  # 设置Y轴范围为0-1
            
            # 绘制趋势流动性比例走势（第四个子图）
            if trend_liquidity_values and any(tl > 0 for tl in trend_liquidity_values):
                ax4.plot(indices, trend_liquidity_values, color='darkgreen', linewidth=2,
                        rasterized=True)  # 光栅化提高渲染性能，移除所有scatter点
                
                # 只显示最后一个点的标记和标签 - 性能优化
                if len(trend_liquidity_values) > 0:
                    last_idx = indices[-1]
                    last_tl = trend_liquidity_values[-1]
                    
                    # 确定颜色
                    if last_tl >= 0.8:
                        label_color = 'darkred'
                    elif last_tl >= 0.6:
                        label_color = 'orange'
                    elif last_tl >= 0.4:
                        label_color = 'green'
                    else:
                        label_color = 'gray'
                    
                    weight = 'bold' if last_tl >= 0.6 else 'normal'
                    
                    # 只在最后一天添加标签
                    ax4.annotate(f'{last_tl:.3f}', 
                               (last_idx, last_tl),
                               xytext=(0, 10), 
                               textcoords='offset points',
                               ha='center',
                               color=label_color,
                               weight=weight,
                               fontsize=10)
                
                # 添加趋势流动性比例参考线
                ax4.axhline(y=0.4, color='gray', linestyle='--', alpha=0.3)
                ax4.axhline(y=0.6, color='orange', linestyle='--', alpha=0.3)
                ax4.axhline(y=0.8, color='red', linestyle='--', alpha=0.3)
                        
            else:
                ax4.text(0.5, 0.5, '暂无趋势流动性数据', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=ax4.transAxes, color='gray')
            
            # 设置ax4的标题和Y轴标签
            ax4.set_ylabel('趋势流动性比例', fontsize=10)
            ax4.set_title(f'{industry_name} - 趋势流动性比例走势', pad=10, fontsize=12)
            ax4.grid(True, linestyle='--', alpha=0.3)
            ax4.set_ylim(0, 1)  # 设置Y轴范围为0-1

            # 绘制趋势流动性金额走势（第五个子图）
            if trend_liquidity_amount_values and any(abs(tl) > 0 for tl in trend_liquidity_amount_values):
                amount_array = np.array(trend_liquidity_amount_values)
                ax5.plot(indices, amount_array, color='#1E88E5', linewidth=2, rasterized=True)
                ax5.axhline(y=0, color='gray', linestyle='--', alpha=0.3, linewidth=1)

                if len(amount_array) > 0:
                    last_idx = indices[-1]
                    last_amount = amount_array[-1]
                    ax5.scatter([last_idx], [last_amount], color='#1E88E5', s=55, zorder=5,
                               edgecolors='white', linewidths=1, alpha=0.9)
                    label_text = f'{last_amount:.0f}亿' if abs(last_amount) >= 100 else f'{last_amount:.1f}亿'
                    ax5.annotate(label_text,
                                 (last_idx, last_amount),
                                 xytext=(0, 10 if last_amount >= 0 else -10),
                                 textcoords='offset points',
                                 ha='center',
                                 va='bottom' if last_amount >= 0 else 'top',
                                 color='#1E88E5',
                                 fontsize=10,
                                 weight='bold')
            else:
                ax5.text(0.5, 0.5, '暂无行业趋势流动性数据',
                         horizontalalignment='center', verticalalignment='center',
                         transform=ax5.transAxes, color='gray')
            ax5.set_ylabel('趋势流动性(亿)', fontsize=10)
            ax5.set_title(f'{industry_name} - 趋势流动性(亿)', pad=10, fontsize=12)
            ax5.grid(True, linestyle='--', alpha=0.3)
            
            # 绘制趋势个股数量走势（第六个子图）
            total_stocks_in_industry = self.industry_total_stock_counts.get(industry_name, 0)
            if trend_stock_counts and len(trend_stock_counts) == len(indices):
                trend_counts_int = []
                for count in trend_stock_counts:
                    try:
                        trend_counts_int.append(int(count))
                    except (TypeError, ValueError):
                        trend_counts_int.append(0)
                ax6.plot(indices, trend_counts_int, color='#1565C0', linewidth=2)

                last_idx = indices[-1]
                last_trend = trend_counts_int[-1]
                if total_stocks_in_industry:
                    trend_label = f'{last_trend}/{total_stocks_in_industry}'
                else:
                    trend_label = f'{last_trend}'
                ax6.annotate(trend_label,
                             (last_idx, last_trend),
                             xytext=(0, 10 if last_trend >= 0 else -10),
                             textcoords='offset points',
                             ha='center',
                             va='bottom' if last_trend >= 0 else 'top',
                             color='#0D47A1',
                             weight='bold' if last_trend > 0 else 'normal',
                             fontsize=10)
            else:
                ax6.text(0.5, 0.5, '暂无趋势个股数据',
                         horizontalalignment='center', verticalalignment='center',
                         transform=ax6.transAxes, color='gray')
            ax6.set_ylabel('趋势个股(支)', fontsize=10)
            ax6.set_title(f'{industry_name} - 趋势个股数量', pad=10, fontsize=12)
            ax6.grid(True, linestyle='--', alpha=0.3)
            
            # 绘制5日动能走势（第七个子图） - 性能优化版本
            if momentum_5d_values:
                # 转换为亿元单位
                momentum_yi = [m / 100000000 for m in momentum_5d_values]
                
                # 绘制主线条（添加光栅化优化）
                ax7.plot(indices, momentum_yi, color='purple', linewidth=2, rasterized=True)
                
                # 添加零线
                ax7.axhline(y=0, color='black', linestyle='-', alpha=0.7, linewidth=1)
                
                # 优化填充正负区域（添加光栅化）
                ax7.fill_between(indices, momentum_yi, 0, 
                                where=np.array(momentum_yi) >= 0, 
                                color='red', alpha=0.2, interpolate=True, rasterized=True)
                ax7.fill_between(indices, momentum_yi, 0,
                                where=np.array(momentum_yi) < 0, 
                                color='green', alpha=0.2, interpolate=True, rasterized=True)
                
                # 只显示最后一个点的标记和标签
                if len(momentum_yi) > 0:
                    last_idx = indices[-1]
                    last_momentum = momentum_yi[-1]
                    
                    # 根据正负值确定颜色
                    point_color = 'darkred' if last_momentum >= 0 else 'darkgreen'
                    
                    # 添加最新数据点
                    ax7.scatter([last_idx], [last_momentum], color=point_color, s=50, zorder=5,
                              edgecolors='white', linewidths=1, alpha=0.9)
                    
                    # 添加数值标签
                    ax7.annotate(f'{last_momentum:.1f}亿', 
                               (last_idx, last_momentum),
                               xytext=(0, 10 if last_momentum >= 0 else -10), 
                               textcoords='offset points',
                               ha='center',
                               va='bottom' if last_momentum >= 0 else 'top',
                               color=point_color,
                               fontsize=9,
                               weight='bold')
            else:
                ax7.text(0.5, 0.5, '暂无5日动能数据', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=ax7.transAxes, color='gray')
            
            # 设置ax7的标题和Y轴标签
            ax7.set_ylabel('动能(亿)', fontsize=10)
            ax7.set_title(f'{industry_name} - 5日动能走势', pad=10, fontsize=12)
            ax7.grid(True, linestyle='--', alpha=0.3)

            # 绘制自由流通市值5年分位（第八个子图）
            if free_mv_pctile_values and len(free_mv_pctile_values) == len(indices):
                pctile_arr = np.array(free_mv_pctile_values) if free_mv_pctile_values else np.array([])
                if pctile_arr.size > 0:
                    ax8.plot(indices, pctile_arr, color='#43A047', linewidth=1.8, linestyle='-', alpha=0.9, label='5年分位(%)')

                # 最新标记
                if pctile_arr.size > 0:
                    last_idx = indices[-1]
                    last_pct = pctile_arr[-1]
                    ax8.scatter([last_idx], [last_pct], color='#43A047', s=45, zorder=5, edgecolors='white', linewidths=1)
                    ax8.annotate(f'{last_pct:.1f}%', (last_idx, last_pct),
                                 xytext=(0, 10), textcoords='offset points', ha='center',
                                 color='#43A047', fontsize=9, weight='bold')

                ax8.set_ylabel('分位(%)', fontsize=10)
                ax8.set_title(f'{industry_name} - 自由流通分位(5年)', pad=10, fontsize=12)
                ax8.grid(True, linestyle='--', alpha=0.3)
                ax8.set_ylim(bottom=0)
                if pctile_arr.size > 0:
                    ax8.legend(loc='upper right', fontsize=9, framealpha=0.8)
            else:
                ax8.text(0.5, 0.5, '暂无自由流通分位数据', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=ax8.transAxes, color='gray')
                ax8.set_title(f'{industry_name} - 自由流通分位(5年)', pad=10, fontsize=12)
                ax8.grid(True, linestyle='--', alpha=0.3)
            
            # 优化X轴标签显示
            if len(indices) <= 5:
                tick_indices = indices
            elif len(indices) <= 15:
                tick_indices = indices[::2]
            else:
                step = max(1, len(indices) // 8)
                tick_indices = indices[::step]
                if tick_indices[-1] != indices[-1]:
                    tick_indices = np.append(tick_indices, indices[-1])
            
            # 处理日期格式化，确保日期是datetime对象
            tick_labels = []
            for i in tick_indices:
                date_item = date_list[i]
                if isinstance(date_item, str):
                    # 如果是字符串，尝试解析为日期
                    try:
                        from datetime import datetime
                        date_obj = datetime.strptime(date_item, '%Y-%m-%d')
                        tick_labels.append(date_obj.strftime('%m-%d'))
                    except ValueError:
                        # 如果解析失败，直接使用字符串
                        tick_labels.append(str(date_item))
                else:
                    # 如果是datetime对象，直接格式化
                    tick_labels.append(date_item.strftime('%m-%d'))
            
            # 设置X轴刻度和标签
            axes = [ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8]
            for axis in axes:
                axis.set_xticks(tick_indices)
                axis.set_xticklabels(tick_labels, rotation=45)
            
            # 在前七个图表中隐藏X轴标签，只有最后一个显示
            for axis in axes[:-1]:
                axis.tick_params(axis='x', labelbottom=False)
            
            # 调整布局
            try:
                self.figure.tight_layout()
            except:
                # 如果tight_layout失败，使用subplots_adjust
                self.figure.subplots_adjust(left=0.1, right=0.95, top=0.95, bottom=0.1, hspace=0.3)
            
            # 使用优化的绘制方式
            self._optimized_history_canvas_draw()
            
        except Exception as e:
            import traceback
            print(f"渲染历史排名图表时出错: {e}")
            print(traceback.format_exc())

    def export_industry_ranking(self):
        """导出当前行业排名数据为CSV文件"""
        try:
            if not self.industry_table or self.industry_table.rowCount() == 0:
                return
                
            # 获取当前日期
            current_item = self.date_list.currentItem()
            if not current_item:
                return
                
            current_date = current_item.text().split('[')[0].strip()
            
            # 准备CSV数据
            data = []
            header = ['行业名称', '成交额(亿)', '突破数', '持续天数', '趋势个股', '排名变化', '拥挤度', '起始日期', 'Top10起始', 'ADX趋势', '5日动能']
            
            # 收集表格数据
            for row in range(self.industry_table.rowCount()):
                row_data = []
                for col in range(self.industry_table.columnCount()):
                    item = self.industry_table.item(row, col)
                    text = item.text() if item else ""
                    row_data.append(text)
                data.append(row_data)
            
            # 获取保存路径
            # 获取用户桌面路径
            desktop_path = os.path.join(os.path.expanduser('~'), 'Desktop')
            default_filename = f"行业排名_{current_date.replace('-', '')}.csv"
            default_path = os.path.join(desktop_path, default_filename)
            
            from PyQt6.QtWidgets import QFileDialog
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "保存CSV文件",
                default_path,
                "CSV文件 (*.csv)"
            )
            
            if not file_path:
                return
                
            # 写入CSV文件
            import csv
            with open(file_path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(data)
            
        except Exception as e:
            import traceback
            print(f"导出数据时出错: {e}")
            print(traceback.format_exc())

    def _should_manage_window_state(self) -> bool:
        """Return True only when running as a standalone top-level window."""
        # 在Tab中嵌入时会被设置父级，此时不应执行最大化/恢复逻辑
        return self.isWindow() and self.parent() is None

    def restore_window_state(self):
        """恢复窗口状态，仅在独立窗口时生效"""
        if not self._should_manage_window_state():
            return

        try:
            geometry = self.settings.value('geometry')
            if geometry:
                self.restoreGeometry(geometry)

            is_maximized = self.settings.value('isMaximized', True, type=bool)
            if is_maximized:
                self.showMaximized()
            else:
                self.showNormal()

        except Exception as e:
            print(f"恢复窗口状态时出错: {e}")
            self.showMaximized()

    def save_window_state(self):
        """保存窗口状态，仅在独立窗口时生效"""
        if not self._should_manage_window_state():
            return

        try:
            self.settings.setValue('geometry', self.saveGeometry())
            is_max = self.isMaximized()
            self.settings.setValue('isMaximized', is_max)
        except Exception as e:
            print(f"保存窗口状态时出错: {e}")
    
    def initial_canvas_setup(self):
        """初始化时的canvas设置"""
        try:
            # 检查当前是否在主窗口的标签页中
            parent_widget = self.parent()
            if parent_widget:
                # 如果有父窗口，尝试获取主窗口
                main_window = parent_widget
                while main_window.parent():
                    main_window = main_window.parent()
                
                # 如果是在QTabWidget中且是当前活动标签页，则显示canvas
                if hasattr(main_window, 'tab_widget'):
                    current_widget = main_window.tab_widget.currentWidget()
                    if current_widget == self:
                        # 是当前标签页，显示canvas
                        if hasattr(self, 'canvas'):
                            self.canvas.setEnabled(True)
                            self.canvas.setVisible(True)
                            self.canvas.show()
                            print("初始化：Canvas在当前标签页，已显示")
                    else:
                        # 不是当前标签页，确保Canvas完全隐藏
                        if hasattr(self, 'canvas'):
                            self.canvas.hide()
                            self.canvas.setVisible(False)
                            self.canvas.setEnabled(False)
                            print("初始化：Canvas不在当前标签页，已隐藏")
                else:
                    # 不在标签页环境中，默认隐藏
                    if hasattr(self, 'canvas'):
                        self.canvas.hide()
                        self.canvas.setVisible(False)
                        self.canvas.setEnabled(False)
        except Exception as e:
            print(f"初始化canvas设置时出错: {e}")
            import traceback
            traceback.print_exc()

    def on_tab_hidden(self):
        """标签页隐藏时调用"""
        try:
            # 清除matplotlib画布，防止重叠
            if hasattr(self, 'canvas'):
                # 1. 立即隐藏Canvas
                self.canvas.hide()
                self.canvas.setVisible(False)
                
                # 2. 将Canvas从布局中临时移除
                if hasattr(self, 'fourth_column_layout'):
                    self.fourth_column_layout.removeWidget(self.canvas)
                
                # 3. 设置Canvas的父组件为None，彻底断开连接
                self.canvas.setParent(None)
                
                # 4. 清除图形内容并强制重绘
                if hasattr(self, 'figure'):
                    self.figure.clear()
                    self.canvas.draw()
                
                # 5. 确保Canvas不再处理任何事件
                self.canvas.setEnabled(False)
                
                print("Canvas已完全隐藏、从布局中移除并断开父组件连接")
        except Exception as e:
            print(f"隐藏标签页时出错: {e}")
            import traceback
            traceback.print_exc()
    
    def on_tab_shown(self):
        """标签页显示时调用"""
        try:
            # 显示matplotlib画布
            if hasattr(self, 'canvas'):
                # 1. 重新设置Canvas的父组件
                if hasattr(self, 'fourth_column'):
                    self.canvas.setParent(self.fourth_column)
                
                # 2. 重新启用Canvas
                self.canvas.setEnabled(True)
                
                # 3. 重新添加到布局
                if hasattr(self, 'fourth_column_layout'):
                    # 检查Canvas是否已经在布局中
                    canvas_in_layout = False
                    for i in range(self.fourth_column_layout.count()):
                        item = self.fourth_column_layout.itemAt(i)
                        if item and item.widget() == self.canvas:
                            canvas_in_layout = True
                            break
                    
                    # 如果不在布局中，重新添加
                    if not canvas_in_layout:
                        self.fourth_column_layout.addWidget(self.canvas)
                
                # 4. 显示Canvas
                self.canvas.setVisible(True)
                self.canvas.show()
                
                # 5. 强制更新布局
                if hasattr(self, 'fourth_column'):
                    self.fourth_column.updateGeometry()
                    self.fourth_column.update()
                
                print("Canvas已重新连接父组件、添加到布局并显示")
                
                # 如果有当前选择的行业，重新绘制图表
                if hasattr(self, 'current_selected_industry') and self.current_selected_industry:
                    # 获取当前日期
                    if hasattr(self, 'date_list') and self.date_list.currentItem():
                        current_date_text = self.date_list.currentItem().text()
                        current_date = current_date_text.split('[')[0].strip()  # 提取纯日期部分
                        print(f"重新绘制图表 - 行业: {self.current_selected_industry}, 日期: {current_date}")
                        # 重新更新历史排名图表
                        self.update_history_ranking(self.current_selected_industry, current_date)
                else:
                    print("没有当前选择的行业，无需重新绘制")
        except Exception as e:
            print(f"显示标签页时出错: {e}")
            import traceback
            traceback.print_exc()

    def closeEvent(self, event):
        """窗口关闭事件"""
        self.save_window_state()
        super().closeEvent(event)

    def refresh_data(self):
        """刷新数据的公共方法，供外部调用"""
        try:
            print("刷新行业个股查看器数据...")
            # 重新加载数据
            self.load_data()
            print("行业个股查看器数据刷新完成")
        except Exception as e:
            import traceback
            print(f"刷新行业个股查看器数据时出错: {e}")
            print(traceback.format_exc())
    
    def zoom_industry_chart(self, checked=False):
        """放大选中的行业图表"""
        try:
            # 获取当前选择的行业
            if not hasattr(self, 'current_selected_industry') or not self.current_selected_industry:
                print("请先选择一个行业")
                return
            
            # 获取选择的图表类型（优先使用最近交互的子图）
            chart_type = getattr(self, 'active_chart_type', None)
            if chart_type is None and hasattr(self, 'chart_combo'):
                chart_type = self.chart_combo.currentData()
            if chart_type is None:
                print("请选择要放大的图表类型")
                return
            
            industry_name = self.current_selected_industry
            
            # 获取当前日期
            current_item = self.date_list.currentItem()
            if not current_item:
                print("请先选择一个日期")
                return
                
            current_date = current_item.text().split('[')[0].strip()
            
            print(f"准备放大图表 - 行业: {industry_name}, 图表类型: {chart_type}, 日期: {current_date}")
            
            # 创建进度提示对话框
            from PyQt6.QtWidgets import QProgressDialog
            from PyQt6.QtCore import Qt
            
            progress = QProgressDialog("正在加载历史数据...", "取消", 0, 100, self)
            progress.setWindowTitle("数据加载中")
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setMinimumDuration(0)
            progress.show()
            
            # 强制刷新界面
            from PyQt6.QtWidgets import QApplication
            QApplication.processEvents()
            
            # 获取优化后的历史数据
            chart_data = self.get_optimized_history_data(industry_name, current_date, progress)
            
            progress.close()
            
            if not chart_data:
                print("无法获取历史数据")
                return
            
            # 创建放大窗口
            self.chart_window = IndustryChartWindow(industry_name, chart_type, chart_data, self)
            
        except Exception as e:
            import traceback
            print(f"放大行业图表时出错: {e}")
            print(traceback.format_exc())
    
    def zoom_all_charts(self):
        """联动放大功能"""
        try:
            # 获取当前选择的行业
            if not hasattr(self, 'current_selected_industry') or not self.current_selected_industry:
                print("请先选择一个行业")
                return
            
            industry_name = self.current_selected_industry
            
            # 获取当前日期
            current_item = self.date_list.currentItem()
            if not current_item:
                print("请先选择一个日期")
                return
                
            current_date = current_item.text().split('[')[0].strip()
            
            print(f"准备联动放大 - 行业: {industry_name}, 日期: {current_date}")
            
            # 创建进度提示对话框
            from PyQt6.QtWidgets import QProgressDialog
            from PyQt6.QtCore import Qt
            
            progress = QProgressDialog("正在加载历史数据...", "取消", 0, 100, self)
            progress.setWindowTitle("数据加载中")
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setMinimumDuration(0)
            progress.show()
            
            # 强制刷新界面
            from PyQt6.QtWidgets import QApplication
            QApplication.processEvents()
            
            # 获取优化后的历史数据
            chart_data = self.get_optimized_history_data(industry_name, current_date, progress)
            
            progress.close()
            
            if not chart_data:
                print("无法获取历史数据")
                return
            
            # 创建多图联动窗口
            self.multi_chart_window = MultiChartWindow(industry_name, chart_data, self)
            
        except Exception as e:
            import traceback
            print(f"联动放大时出错: {e}")
            print(traceback.format_exc())
    
    def get_optimized_history_data(self, industry_name, current_date, progress_dialog=None):
        """获取从2011年开始的历史数据"""
        try:
            cache_key = f"{industry_name}_from_2011"
            if cache_key in self.multi_chart_cache:
                cached = self.multi_chart_cache[cache_key]
                # 如果缓存缺少自由流通分位或趋势流动性金额数据，则强制重算
                if cached and cached.get('free_mv_pctile_values') and 'trend_liquidity_amount_values' in cached:
                    print(f"使用缓存数据 - 行业: {industry_name}")
                    if progress_dialog:
                        progress_dialog.setValue(100)
                    return cached
                else:
                    # 缓存老版本，忽略并重建
                    self.multi_chart_cache.pop(cache_key, None)

            if not self.sorted_date_strings:
                print("无可用的市场结构数据")
                return None

            self._ensure_adx_data()
            self._ensure_trend_liquidity_data()
            self._ensure_momentum_data_dict()

            print(f"获取从2011年开始的历史数据 - 行业: {industry_name}")
            start_date = pd.to_datetime('2011-01-01')
            filtered_dates = [
                (date_str, self.date_str_to_ts.get(date_str))
                for date_str in self.sorted_date_strings
                if self.date_str_to_ts.get(date_str) is not None and self.date_str_to_ts[date_str] >= start_date
            ]
            filtered_dates = [(d, ts) for d, ts in filtered_dates if ts is not None]

            if not filtered_dates:
                print("2011年后无历史数据可用")
                return None

            total_dates = len(filtered_dates)
            print(f"从2011年开始数据加载 - 行业: {industry_name}, 共 {total_dates} 天数据")

            if progress_dialog:
                from PyQt6.QtWidgets import QApplication
                progress_dialog.setLabelText(f"正在处理 {industry_name} 的历史数据...")
                progress_dialog.setValue(10)
                QApplication.processEvents()

            ranks, amounts, crowding_values, adx_values = [], [], [], []
            trend_liquidity_values, trend_stock_counts = [], []
            trend_liquidity_amount_values = []
            momentum_5d_values, free_mv_pctile_values, date_list = [], [], []

            adx_df = self.adx_data if self.adx_data is not None else pd.DataFrame()
            trend_liquidity_dict = self.trend_liquidity_data or {}
            trend_liquidity_amount_dict = self.trend_liquidity_amount_data or {}
            momentum_dict = self.momentum_data_dict or {}

            for idx, (date_str, ts) in enumerate(filtered_dates):
                if progress_dialog:
                    progress_dialog.setValue(30 + int(idx / max(1, total_dates) * 60))
                    QApplication.processEvents()

                row = self._get_market_structure_row(date_str)
                if row is None:
                    continue

                industry_amounts = row['industry_amounts']
                industry_crowding = row.get('industry_crowding', {})
                industry_trend_counts = row.get('industry_trend_stock_counts', {})
                if not isinstance(industry_trend_counts, dict) or pd.isna(industry_trend_counts):
                    industry_trend_counts = {}
                industry_trend_liquidity_ratio = trend_liquidity_dict.get(date_str, {})
                industry_trend_liquidity_amount = trend_liquidity_amount_dict.get(date_str, {})

                sorted_industries = sorted(industry_amounts.items(), key=lambda x: x[1], reverse=True)
                rank = next((i + 1 for i, (ind, _) in enumerate(sorted_industries) if ind == industry_name), 0)
                if rank <= 0:
                    continue

                amount = industry_amounts.get(industry_name, 0) / 100000000
                crowding = industry_crowding.get(industry_name, 0) * 100 if isinstance(industry_crowding, dict) else 0

                adx_ratio = 0.0
                if (
                    ts is not None
                    and adx_df is not None
                    and not adx_df.empty
                    and ts in adx_df.index
                    and industry_name in adx_df.columns
                ):
                    adx_ratio = adx_df.loc[ts, industry_name]

                trend_liquidity_ratio = 0.0
                if isinstance(industry_trend_liquidity_ratio, dict):
                    trend_liquidity_ratio = industry_trend_liquidity_ratio.get(industry_name, 0.0)

                trend_liquidity_amount = 0.0
                if isinstance(industry_trend_liquidity_amount, dict):
                    trend_liquidity_amount = industry_trend_liquidity_amount.get(industry_name, 0.0) / 100000000

                trend_count = industry_trend_counts.get(industry_name, 0) if isinstance(industry_trend_counts, dict) else 0
                if pd.isna(trend_count):
                    trend_count = 0
                try:
                    trend_count = int(trend_count)
                except (TypeError, ValueError):
                    trend_count = 0

                momentum_day = momentum_dict.get(date_str, {})
                momentum_5d_value = momentum_day.get(industry_name, 0.0) if isinstance(momentum_day, dict) else 0.0

                free_pctile = 0.0
                free_mv_pctile_dict = row.get('industry_free_float_mv_pctile_5y', {})
                if isinstance(free_mv_pctile_dict, dict):
                    val = free_mv_pctile_dict.get(industry_name, 0.0)
                    if pd.notna(val):
                        free_pctile = float(val) * 100

                ranks.append(rank)
                amounts.append(amount)
                crowding_values.append(crowding)
                adx_values.append(adx_ratio)
                trend_liquidity_values.append(trend_liquidity_ratio)
                trend_liquidity_amount_values.append(trend_liquidity_amount)
                trend_stock_counts.append(trend_count)
                momentum_5d_values.append(momentum_5d_value)
                free_mv_pctile_values.append(free_pctile)
                date_list.append(date_str)

            chart_data = {
                'ranks': ranks,
                'amounts': amounts,
                'crowding_values': crowding_values,
                'adx_values': adx_values,
                'trend_liquidity_values': trend_liquidity_values,
                'trend_liquidity_amount_values': trend_liquidity_amount_values,
                'trend_stock_counts': trend_stock_counts,
                'momentum_5d_values': momentum_5d_values,
                'free_mv_pctile_values': free_mv_pctile_values,
                'date_list': date_list,
                'industry_name': industry_name
            }

            self.multi_chart_cache[cache_key] = chart_data
            print(f"完整历史数据获取完成 - 行业: {industry_name}, 处理了 {len(date_list)} 个日期的数据")
            if progress_dialog:
                progress_dialog.setValue(100)
            return chart_data

        except Exception as e:
            import traceback
            print(f"获取完整历史数据失败 - 行业: {industry_name}: {e}")
            print(traceback.format_exc())
            return None
    def get_full_history_data(self, industry_name, current_date):
        """获取行业的完整历史数据（从数据开始到最新）"""
        try:
            # 不使用缓存，因为缓存的是近30天的数据，我们需要完整历史数据
            print(f"获取完整历史数据 - 行业: {industry_name}")
            
            # 获取所有可用的历史数据（从数据库开始到最新，不受当前日期限制）
            dates = pd.to_datetime(self.market_structure_df['date'])
            available_dates = dates.sort_values()  # 获取所有日期，按时间正序排列用于绘图
            
            print(f"获取完整历史数据 - 行业: {industry_name}, 共 {len(available_dates)} 天数据（完整历史）")
            
            # 准备数据
            ranks = []
            amounts = []
            crowding_values = []
            adx_values = []
            trend_liquidity_values = []
            trend_liquidity_amount_values = []
            momentum_5d_values = []
            date_list = []
            
            # 加载ADX行业趋势比例数据
            industry_adx_data = pd.DataFrame()
            try:
                from utils.market_indicators import MarketIndicators
                mi = MarketIndicators(self.data_dir)
                adx_data = mi.load_adx_industry_trend_ratio(use_latest=True)
                if adx_data is not None and not adx_data.empty:
                    industry_adx_data = adx_data
            except Exception as e:
                print(f"加载ADX趋势比例数据失败: {e}")
            
            # 加载行业趋势流动性比例数据
            industry_trend_liquidity_data = {}
            industry_trend_liquidity_amount_data = {}
            try:
                trend_liquidity_df = mi.load_industry_trend_liquidity_ratio()
                if trend_liquidity_df is not None and not trend_liquidity_df.empty:
                    # 将数据转换为按日期和行业索引的字典格式
                    for _, row_data in trend_liquidity_df.iterrows():
                        date_key = pd.to_datetime(row_data['date']).strftime('%Y-%m-%d')
                        industry_name_key = row_data['industry']
                        ratio = row_data['trend_liquidity_ratio']
                        trend_amount = row_data['trend_amount'] if 'trend_amount' in trend_liquidity_df.columns else 0
                        
                        if date_key not in industry_trend_liquidity_data:
                            industry_trend_liquidity_data[date_key] = {}
                        if date_key not in industry_trend_liquidity_amount_data:
                            industry_trend_liquidity_amount_data[date_key] = {}
                        industry_trend_liquidity_data[date_key][industry_name_key] = ratio
                        industry_trend_liquidity_amount_data[date_key][industry_name_key] = trend_amount
            except Exception as e:
                print(f"加载行业趋势流动性比例数据失败: {e}")
                industry_trend_liquidity_data = {}
                industry_trend_liquidity_amount_data = {}

            # 加载行业5日动能数据
            industry_momentum_data = {}
            try:
                from utils.market_indicators import MarketIndicators
                mi = MarketIndicators(self.data_dir)
                momentum_df = mi.load_industry_momentum_5d(use_latest=True)
                if momentum_df is not None and not momentum_df.empty:
                    # 将数据转换为按日期和行业索引的字典格式
                    for _, row_data in momentum_df.iterrows():
                        date_key = pd.to_datetime(row_data['date']).strftime('%Y-%m-%d')
                        industry_name_key = row_data['industry']
                        momentum_value = row_data['momentum_5d']
                        
                        if date_key not in industry_momentum_data:
                            industry_momentum_data[date_key] = {}
                        industry_momentum_data[date_key][industry_name_key] = momentum_value
            except Exception as e:
                print(f"加载行业5日动能数据失败: {e}")
                industry_momentum_data = {}
            
            for date in available_dates:
                date_str = date.strftime('%Y-%m-%d')
                matching_rows = self.market_structure_df[self.market_structure_df['date'] == date_str]
                if matching_rows.empty:
                    continue
                    
                row = matching_rows.iloc[0]
                industry_amounts = row['industry_amounts']
                industry_crowding = row.get('industry_crowding', {})
                industry_trend_liquidity_ratio = industry_trend_liquidity_data.get(date_str, {})
                industry_trend_liquidity_amount = industry_trend_liquidity_amount_data.get(date_str, {})
                
                # 获取行业排名
                sorted_industries = sorted(industry_amounts.items(), key=lambda x: x[1], reverse=True)
                rank = next((i + 1 for i, (ind, _) in enumerate(sorted_industries) if ind == industry_name), 0)
                
                if rank > 0:
                    amount = industry_amounts.get(industry_name, 0) / 100000000  # 转换为亿
                    crowding = industry_crowding.get(industry_name, 0) * 100 if isinstance(industry_crowding, dict) else 0  # 转换为百分比
                    
                    # 获取ADX趋势比例数据
                    adx_ratio = 0.0
                    if not industry_adx_data.empty and date in industry_adx_data.index and industry_name in industry_adx_data.columns:
                        adx_ratio = industry_adx_data.loc[date, industry_name]
                    
                    # 获取趋势流动性比例数据
                    trend_liquidity_ratio = 0.0
                    if isinstance(industry_trend_liquidity_ratio, dict):
                        trend_liquidity_ratio = industry_trend_liquidity_ratio.get(industry_name, 0.0)

                    trend_liquidity_amount = 0.0
                    if isinstance(industry_trend_liquidity_amount, dict):
                        trend_liquidity_amount = industry_trend_liquidity_amount.get(industry_name, 0.0) / 100000000
                    
                    # 获取趋势个股数量
                    trend_count = 0
                    if isinstance(industry_trend_counts, dict):
                        trend_count = industry_trend_counts.get(industry_name, 0)
                        if pd.isna(trend_count):
                            trend_count = 0
                        try:
                            trend_count = int(trend_count)
                        except (TypeError, ValueError):
                            trend_count = 0

                    # 获取5日动能数据
                    momentum_5d_value = 0.0
                    industry_momentum_day = industry_momentum_data.get(date_str, {})
                    if isinstance(industry_momentum_day, dict):
                        momentum_5d_value = industry_momentum_day.get(industry_name, 0.0)
                    
                    ranks.append(rank)
                    amounts.append(amount)
                    crowding_values.append(crowding)
                    adx_values.append(adx_ratio)
                    trend_liquidity_values.append(trend_liquidity_ratio)
                    trend_liquidity_amount_values.append(trend_liquidity_amount)
                    trend_stock_counts.append(trend_count)
                    momentum_5d_values.append(momentum_5d_value)
                    date_list.append(date)
            
            # 准备图表数据
            chart_data = {
                'ranks': ranks,
                'amounts': amounts,
                'crowding_values': crowding_values,
                'adx_values': adx_values,
                'trend_liquidity_values': trend_liquidity_values,
                'trend_liquidity_amount_values': trend_liquidity_amount_values,
                'trend_stock_counts': trend_stock_counts,
                'momentum_5d_values': momentum_5d_values,
                'date_list': date_list,
                'industry_name': industry_name  # 添加行业名称标记，用于验证数据正确性
            }
            
            print(f"[DEBUG] 为行业 {industry_name} 生成了包含 {len(ranks)} 条记录的图表数据")
            print(f"[DEBUG] 趋势流动性数据长度: {len(trend_liquidity_values)}")
            
            print(f"完整历史数据获取完成 - 行业: {industry_name}, 处理了 {len(date_list)} 个日期的数据")
            return chart_data
            
        except Exception as e:
            import traceback
            print(f"获取完整历史数据失败 - 行业: {industry_name}: {e}")
            print(traceback.format_exc())
            return None

def main():
    app = QApplication(sys.argv)
    viewer = IndustryStockViewer()
    viewer.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
