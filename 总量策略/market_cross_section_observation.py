#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import pandas as pd
import re
from datetime import datetime
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                            QHBoxLayout, QLabel, QSplitter,
                            QComboBox, QLineEdit, QScrollArea,
                            QTableWidget, QTableWidgetItem, QHeaderView,
                            QDialog, QCheckBox, QPushButton, QGroupBox, QSizePolicy,
                            QRadioButton, QButtonGroup, QGridLayout, QToolButton,
                            QAbstractItemView, QStyle, QFileDialog)
from PyQt6.QtCore import Qt, QRect, QSettings, QTimer, QCoreApplication, QSize, QUrl, QStandardPaths
from PyQt6.QtGui import QColor, QScreen
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.dates as mdates
import numpy as np
import math
# Use direct import for utils, assuming it's findable via sys.path modification
from utils.market_indicators import MarketIndicators
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from font_config import ensure_chinese_font
from ui_scaling import apply_screen_scaling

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


# Custom QTableWidgetItem for numeric sorting
class NumericTableWidgetItem(QTableWidgetItem):
    """自定义表格项，支持按数值排序而非字符串排序"""

    def __lt__(self, other):
        """重写比较方法，优先使用 UserRole 中存储的数值进行比较"""
        # 尝试获取 UserRole 中的数值
        self_value = self.data(Qt.ItemDataRole.UserRole)
        other_value = other.data(Qt.ItemDataRole.UserRole)

        # 如果两个都有数值，按数值比较
        if self_value is not None and other_value is not None:
            try:
                return float(self_value) < float(other_value)
            except (ValueError, TypeError):
                pass

        # 如果只有一个有数值，有数值的排在前面（小于没有数值的）
        if self_value is not None and other_value is None:
            return True
        if self_value is None and other_value is not None:
            return False

        # 如果都没有数值，按文本比较
        return super().__lt__(other)


class ChartWindow(QMainWindow):
    """放大显示单个图表的窗口，提供与市场结构查看器一致的交互体验"""

    def __init__(self, title, figure_data, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.parent_window = parent
        self.figure_data = figure_data or {}

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        layout.setContentsMargins(6, 6, 6, 6)

        content_layout = QHBoxLayout()
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(10)

        chart_layout = QVBoxLayout()
        chart_layout.setContentsMargins(0, 0, 0, 0)
        chart_layout.setSpacing(4)

        self.figure = Figure(figsize=(12, 8))
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        chart_layout.addWidget(self.toolbar)
        chart_layout.addWidget(self.canvas)

        info_widget = QWidget()
        info_widget.setMaximumWidth(200)
        info_layout = QVBoxLayout(info_widget)
        info_layout.setContentsMargins(4, 4, 4, 4)
        info_layout.setSpacing(6)
        info_layout.addWidget(QLabel("日期信息"))
        self.start_date_label = QLabel("起始日期: -")
        self.end_date_label = QLabel("终止日期: -")
        info_layout.addWidget(self.start_date_label)
        info_layout.addWidget(self.end_date_label)
        info_layout.addStretch()

        content_layout.addLayout(chart_layout, stretch=1)
        content_layout.addWidget(info_widget)
        layout.addLayout(content_layout)

        self.crosshair_visible = False
        self.horizontal_line = None
        self.vertical_line = None
        self.text_annotation = None

        self.canvas.mpl_connect('axes_enter_event', self.on_axes_enter)
        self.canvas.mpl_connect('axes_leave_event', self.on_axes_leave)
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)

        self.plot_data()
        self.update_date_range()

        screen = QApplication.primaryScreen()
        geometry = screen.geometry() if screen else QRect(0, 0, 1600, 900)
        self.resize(int(geometry.width() * 0.8), int(geometry.height() * 0.8))

    def plot_data(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)

        for label, data in self.figure_data.items():
            x_data = data.get('x')
            if x_data is None:
                continue

            y_data = data.get('y')
            if y_data is not None:
                ax.plot(x_data, y_data,
                        color=data.get('color', 'blue'),
                        linewidth=data.get('linewidth', 1.5),
                        label=label)
                if 'current_point' in data:
                    cx, cy = data['current_point']
                    ax.scatter([cx], [cy], color='red', s=50, zorder=5)
                    if 'annotation' in data:
                        ax.annotate(data['annotation'], (cx, cy), xytext=(0, 6),
                                    textcoords='offset points', ha='center', color='red', fontsize=10)
            elif 'y_up' in data:
                ax.plot(data['x'], data['y_up'],
                        color=data.get('color_up', 'red'),
                        linewidth=data.get('linewidth', 1.5),
                        label=f"{label}(涨停)")
                if 'y_down' in data:
                    ax.plot(data['x'], data['y_down'],
                            color=data.get('color_down', 'green'),
                            linewidth=data.get('linewidth', 1.5),
                            label=f"{label}(跌停)")

            if data.get('bar', False):
                ax.bar(data['x'], data.get('y', []),
                       color=data.get('color', 'blue'), alpha=0.7)

        ax.set_title(self.windowTitle(), fontsize=14, pad=12)
        data_values = list(self.figure_data.values())
        last_data = data_values[-1] if data_values else {}
        if last_data and 'ylabel' in last_data:
            ax.set_ylabel(last_data['ylabel'])

        formatter_data = next((d for d in self.figure_data.values() if 'format_date' in d), None)
        if formatter_data:
            formatter = formatter_data['format_date']

            def _format_tick(value, position):
                try:
                    converted = mdates.num2date(value)
                except Exception:
                    converted = value
                try:
                    return formatter(converted, position)
                except Exception:
                    if hasattr(converted, 'strftime'):
                        return converted.strftime('%Y-%m-%d')
                    return str(converted)

            ax.xaxis.set_major_formatter(plt.FuncFormatter(_format_tick))
            for label in ax.get_xticklabels():
                label.set_rotation(45)
                label.set_ha('right')

        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='upper left')

        ax.grid(True, linestyle='--', alpha=0.3)
        self.figure.subplots_adjust(left=0.08, right=0.95, top=0.96, bottom=0.14)
        self.canvas.draw()

    def update_date_range(self):
        x_values = []
        for data in self.figure_data.values():
            series = data.get('x')
            if series is None:
                continue
            if hasattr(series, 'tolist'):
                x_values.extend(series.tolist())
            else:
                x_values.extend(list(series))

        if not x_values:
            return

        first = self._format_display_date(min(x_values))
        last = self._format_display_date(max(x_values))
        self.start_date_label.setText(f"起始日期: {first}")
        self.end_date_label.setText(f"终止日期: {last}")

    def on_axes_enter(self, _event):
        self.crosshair_visible = True

    def on_axes_leave(self, _event):
        self.crosshair_visible = False
        self.remove_crosshair()
        self.canvas.draw_idle()

    def on_mouse_move(self, event):
        if not self.crosshair_visible or not event.inaxes or event.xdata is None:
            return

        nearest = self._find_nearest_point(event.xdata)
        if nearest is None:
            return

        x_val, y_val, display_label = nearest

        ax = event.inaxes
        self.remove_crosshair()
        self.horizontal_line = ax.axhline(y=y_val, color='gray', linestyle='--', alpha=0.5, zorder=1)
        self.vertical_line = ax.axvline(x=x_val, color='gray', linestyle='--', alpha=0.5, zorder=1)

        self.text_annotation = ax.text(x_val, y_val,
                                       display_label,
                                       bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
                                       fontsize=9, color='black')
        self.canvas.draw_idle()

    def remove_crosshair(self):
        for item in (self.horizontal_line, self.vertical_line, self.text_annotation):
            if item is not None:
                item.remove()
        self.horizontal_line = None
        self.vertical_line = None
        self.text_annotation = None

    def _find_nearest_point(self, x_pos):
        nearest = None
        smallest_delta = None

        for label, data in self.figure_data.items():
            x_sequence = self._to_sequence(data.get('x'))
            if not x_sequence:
                continue

            y_sequence = None
            if 'y' in data:
                y_sequence = self._to_sequence(data.get('y'))
            elif 'y_up' in data:
                y_sequence = self._to_sequence(data.get('y_up'))
            if not y_sequence:
                continue

            converted, original = self._convert_x_values(x_sequence)
            if not converted:
                continue

            idx = int(np.argmin(np.abs(np.array(converted) - x_pos)))
            delta = abs(converted[idx] - x_pos)

            if smallest_delta is None or delta < smallest_delta:
                smallest_delta = delta
                display_x = original[idx]
                display_y = y_sequence[idx]
                text = f"日期: {self._format_display_date(display_x)}\n值: {display_y:.2f}"
                nearest = (converted[idx], display_y, text)

        return nearest

    def _convert_x_values(self, x_values):
        converted = []
        originals = []
        for val in x_values:
            originals.append(val)
            converted.append(self._to_mpl_float(val))
        return converted, originals

    def _to_mpl_float(self, value):
        if hasattr(value, 'to_pydatetime'):
            return mdates.date2num(value.to_pydatetime())
        if isinstance(value, datetime):
            return mdates.date2num(value)
        return float(value)

    def _to_sequence(self, data):
        if data is None:
            return []
        if hasattr(data, 'tolist'):
            return list(data.tolist())
        try:
            return list(data)
        except TypeError:
            return []

    def _format_display_date(self, value):
        if hasattr(value, 'strftime'):
            return value.strftime('%Y-%m-%d')
        try:
            # Matplotlib float date
            return mdates.num2date(float(value)).strftime('%Y-%m-%d')
        except Exception:
            return str(value)


class MultiChartWindow(QMainWindow):
    """显示多个图表的联动窗口（1主图+2副图）"""

    def __init__(self, title, charts_data, parent=None):
        """
        初始化多图表窗口

        Args:
            title: 窗口标题
            charts_data: 包含3个图表数据的字典，格式：
                {
                    'main': {'title': '主图标题', 'data': {series_name: {x, y, color, ...}}},
                    'sub1': {'title': '副图1标题', 'data': {series_name: {x, y, color, ...}}},
                    'sub2': {'title': '副图2标题', 'data': {series_name: {x, y, color, ...}}}
                }
            parent: 父窗口
        """
        super().__init__(parent)
        self.setWindowTitle(title)
        self.parent_window = parent
        self.charts_data = charts_data or {}

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        layout.setContentsMargins(6, 6, 6, 6)

        content_layout = QHBoxLayout()
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(10)

        chart_layout = QVBoxLayout()
        chart_layout.setContentsMargins(0, 0, 0, 0)
        chart_layout.setSpacing(4)

        # 创建图表，使用GridSpec设置高度比例
        from matplotlib.gridspec import GridSpec
        self.figure = Figure(figsize=(14, 10))
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        chart_layout.addWidget(self.toolbar)
        chart_layout.addWidget(self.canvas)

        info_widget = QWidget()
        info_widget.setMaximumWidth(200)
        info_layout = QVBoxLayout(info_widget)
        info_layout.setContentsMargins(4, 4, 4, 4)
        info_layout.setSpacing(6)
        info_layout.addWidget(QLabel("日期信息"))
        self.start_date_label = QLabel("起始日期: -")
        self.end_date_label = QLabel("终止日期: -")
        info_layout.addWidget(self.start_date_label)
        info_layout.addWidget(self.end_date_label)
        info_layout.addStretch()

        content_layout.addLayout(chart_layout, stretch=1)
        content_layout.addWidget(info_widget)
        layout.addLayout(content_layout)

        # 十字线相关属性
        self.crosshair_visible = False
        self.vertical_lines = []  # 存储所有子图的垂直线
        self.text_annotations = []  # 存储所有子图的文本标注

        # 性能优化：缓存预处理的数据
        self.cached_line_data = {}  # {ax: [(xdata_converted, ydata, line_obj), ...]}

        # 连接事件
        self.canvas.mpl_connect('axes_enter_event', self.on_axes_enter)
        self.canvas.mpl_connect('axes_leave_event', self.on_axes_leave)
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)

        # 绘制图表
        self.plot_charts()
        self.update_date_range()

        # 预处理并缓存数据
        self._cache_line_data()

        # 设置窗口大小
        screen = QApplication.primaryScreen()
        geometry = screen.geometry() if screen else QRect(0, 0, 1600, 900)
        self.resize(int(geometry.width() * 0.85), int(geometry.height() * 0.85))

    def plot_charts(self):
        """绘制所有图表"""
        self.figure.clear()

        # 使用GridSpec创建3个子图，高度比例为3:1.5:1.5
        gs = self.figure.add_gridspec(3, 1, height_ratios=[3, 1.5, 1.5], hspace=0.25)

        # 创建3个子图，共享X轴
        self.ax_main = self.figure.add_subplot(gs[0])
        self.ax_sub1 = self.figure.add_subplot(gs[1], sharex=self.ax_main)
        self.ax_sub2 = self.figure.add_subplot(gs[2], sharex=self.ax_main)

        # 存储所有axes用于联动
        self.axes = [self.ax_main, self.ax_sub1, self.ax_sub2]

        # 提取并存储日期索引（用于X轴格式化）
        self.date_indices = {}
        for chart_key in ['main', 'sub1', 'sub2']:
            if chart_key in self.charts_data:
                chart_info = self.charts_data[chart_key]
                if 'date_index' in chart_info:
                    self.date_indices[chart_key] = chart_info['date_index']

        # 绘制主图
        if 'main' in self.charts_data:
            self._plot_single_chart(self.ax_main, self.charts_data['main'])

        # 绘制副图1
        if 'sub1' in self.charts_data:
            self._plot_single_chart(self.ax_sub1, self.charts_data['sub1'])

        # 绘制副图2
        if 'sub2' in self.charts_data:
            self._plot_single_chart(self.ax_sub2, self.charts_data['sub2'])

        # 只在最下面的子图显示X轴标签
        plt.setp(self.ax_main.get_xticklabels(), visible=False)
        plt.setp(self.ax_sub1.get_xticklabels(), visible=False)

        # 格式化X轴显示交易日
        # 优先使用主图的date_index，如果不存在则使用其他图的
        date_index = None
        if 'main' in self.date_indices:
            date_index = self.date_indices['main']
        elif 'sub1' in self.date_indices:
            date_index = self.date_indices['sub1']
        elif 'sub2' in self.date_indices:
            date_index = self.date_indices['sub2']

        if date_index is not None:
            self._format_x_axis_trading_days(self.ax_sub2, date_index)
        else:
            self._format_x_axis(self.ax_sub2)

        self.figure.tight_layout()
        self.canvas.draw()

    def _plot_single_chart(self, ax, chart_info):
        """绘制单个图表"""
        title = chart_info.get('title', '')
        data = chart_info.get('data', {})

        ax.set_title(title, fontsize=11, pad=8)

        # 绘制所有数据系列
        for label, series_data in data.items():
            x_data = series_data.get('x')
            if x_data is None:
                continue

            y_data = series_data.get('y')
            if y_data is not None:
                ax.plot(x_data, y_data,
                       color=series_data.get('color', 'blue'),
                       linewidth=series_data.get('linewidth', 1.5),
                       linestyle=series_data.get('linestyle', '-'),
                       label=label)

                # 标注当前点
                if 'current_point' in series_data:
                    cx, cy = series_data['current_point']
                    ax.scatter([cx], [cy], color='red', s=50, zorder=5)
                    if 'annotation' in series_data:
                        ax.annotate(series_data['annotation'], (cx, cy),
                                   xytext=(0, 6), textcoords='offset points',
                                   ha='center', color='red', fontsize=9)

            # 柱状图
            if series_data.get('bar', False):
                ax.bar(x_data, series_data.get('y', []),
                      color=series_data.get('color', 'blue'), alpha=0.7)

        # 设置Y轴标签
        last_data = list(data.values())[-1] if data else {}
        if 'ylabel' in last_data:
            ax.set_ylabel(last_data['ylabel'])

        # 图例
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='upper left', fontsize=8)

        ax.grid(True, linestyle='--', alpha=0.3)

    def _format_x_axis(self, ax):
        """格式化X轴日期标签（旧版，自动日期定位）"""
        # 使用AutoDateLocator自动选择合适的日期间隔
        from matplotlib.dates import AutoDateLocator, DateFormatter

        locator = AutoDateLocator()
        formatter = DateFormatter('%Y-%m-%d')

        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)

        # 旋转标签
        for label in ax.get_xticklabels():
            label.set_rotation(45)
            label.set_ha('right')

    def _format_x_axis_trading_days(self, ax, date_index):
        """格式化X轴，只显示交易日（不显示休息日）"""
        try:
            if len(date_index) == 0:
                return

            import pandas as pd
            if not isinstance(date_index, pd.DatetimeIndex):
                return

            # 根据数据量动态调整标签间隔
            n_points = len(date_index)
            if n_points <= 60:
                interval = 10
            elif n_points <= 250:
                interval = 30
            elif n_points <= 500:
                interval = 50
            elif n_points <= 1000:
                interval = 100
            else:
                # 2010至今约3600点，显示约18-20个标签
                interval = max(50, n_points // 20)

            # 生成刻度位置和标签
            tick_positions = list(range(0, n_points, interval))
            if tick_positions and tick_positions[-1] != n_points - 1:
                tick_positions.append(n_points - 1)  # 确保最后一个点也显示

            # 对于长时间范围，使用年-月格式；短时间范围使用完整日期
            if n_points > 500:
                tick_labels = [date_index[i].strftime('%Y-%m') for i in tick_positions]
            else:
                tick_labels = [date_index[i].strftime('%Y-%m-%d') for i in tick_positions]

            # 设置刻度
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=8)

        except Exception as e:
            print(f"[WARN] 格式化交易日X轴失败: {e}")

    def update_date_range(self):
        """更新日期范围显示"""
        date_values = []

        # 优先从 chart_info 的 date_index 提取真实日期
        for chart_key, chart_info in self.charts_data.items():
            # 方法1：从 chart_info 级别的 date_index 提取
            chart_date_index = chart_info.get('date_index')
            if chart_date_index is not None and len(chart_date_index) > 0:
                date_values.extend([chart_date_index[0], chart_date_index[-1]])
                continue

            # 方法2：从 series_data 的 date_index 提取
            data = chart_info.get('data', {})
            for series_data in data.values():
                series_date_index = series_data.get('date_index')
                if series_date_index is not None and len(series_date_index) > 0:
                    date_values.extend([series_date_index[0], series_date_index[-1]])
                    break  # 只需要一个系列的 date_index

        # 如果找到了真实日期，使用它们
        if date_values:
            first = self._format_display_date(min(date_values))
            last = self._format_display_date(max(date_values))
            self.start_date_label.setText(f"起始日期: {first}")
            self.end_date_label.setText(f"终止日期: {last}")
            return

        # Fallback：如果没有 date_index，使用 x 值（兼容旧代码）
        x_values = []
        for chart_key, chart_info in self.charts_data.items():
            data = chart_info.get('data', {})
            for series_data in data.values():
                series = series_data.get('x')
                if series is None:
                    continue
                if hasattr(series, 'tolist'):
                    x_values.extend(series.tolist())
                else:
                    x_values.extend(list(series))

        if not x_values:
            return

        first = self._format_display_date(min(x_values))
        last = self._format_display_date(max(x_values))
        self.start_date_label.setText(f"起始日期: {first}")
        self.end_date_label.setText(f"终止日期: {last}")

    def on_axes_enter(self, event):
        """鼠标进入坐标轴"""
        self.crosshair_visible = True

    def on_axes_leave(self, event):
        """鼠标离开坐标轴"""
        self.crosshair_visible = False
        self.remove_crosshairs()
        self.canvas.draw_idle()

    def on_mouse_move(self, event):
        """鼠标移动事件 - 实现联动十字线（优化版）"""
        if not self.crosshair_visible or not event.inaxes or event.xdata is None:
            return

        x_pos = event.xdata

        # 移除旧的十字线
        self.remove_crosshairs()

        # 将整数X坐标转换为真实日期
        date_str = self._get_date_at_index(int(round(x_pos)))

        # 在所有子图上绘制垂直线和对应的Y值标注
        for ax in self.axes:
            # 绘制垂直线
            vline = ax.axvline(x=x_pos, color='gray', linestyle='--', alpha=0.5, zorder=1)
            self.vertical_lines.append(vline)

            # 查找该子图在此X位置的Y值（使用缓存和二分搜索）
            y_val = self._find_y_at_x(ax, x_pos)
            if y_val is not None:
                # 绘制水平线
                hline = ax.axhline(y=y_val, color='gray', linestyle='--', alpha=0.5, zorder=1)
                self.vertical_lines.append(hline)

                # 添加文本标注
                label_text = f"{date_str}\n{y_val:.2f}"
                text_ann = ax.text(x_pos, y_val, label_text,
                                  bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
                                  fontsize=8, color='black', zorder=10)
                self.text_annotations.append(text_ann)

        self.canvas.draw_idle()

    def remove_crosshairs(self):
        """移除所有十字线"""
        for line in self.vertical_lines:
            if line is not None:
                line.remove()
        for text in self.text_annotations:
            if text is not None:
                text.remove()
        self.vertical_lines = []
        self.text_annotations = []

    def _cache_line_data(self):
        """预处理并缓存所有line的数据以提升性能"""
        import numpy as np

        for ax in self.axes:
            cached_lines = []
            for line in ax.get_lines():
                xdata = line.get_xdata()
                ydata = line.get_ydata()

                if len(xdata) == 0 or len(ydata) == 0:
                    continue

                # 预转换所有xdata为matplotlib浮点数
                xdata_converted = np.array([self._to_mpl_float(x) for x in xdata])

                # 存储转换后的数据
                cached_lines.append((xdata_converted, ydata, line))

            self.cached_line_data[ax] = cached_lines

    def _find_y_at_x(self, ax, x_pos):
        """在指定X位置查找Y值（优化版：使用缓存和二分搜索）"""
        import numpy as np

        # 使用缓存的数据
        cached_lines = self.cached_line_data.get(ax, [])
        if not cached_lines:
            return None

        x_pos_float = self._to_mpl_float(x_pos)
        nearest_y = None
        min_distance = float('inf')

        for xdata_converted, ydata, line in cached_lines:
            # 使用二分搜索快速定位最近点
            idx = np.searchsorted(xdata_converted, x_pos_float)

            # 检查边界
            if idx >= len(xdata_converted):
                idx = len(xdata_converted) - 1

            # 比较idx和idx-1，选择更近的那个
            candidates = []
            if idx > 0:
                candidates.append((idx - 1, abs(xdata_converted[idx - 1] - x_pos_float)))
            if idx < len(xdata_converted):
                candidates.append((idx, abs(xdata_converted[idx] - x_pos_float)))

            if candidates:
                best_idx, distance = min(candidates, key=lambda x: x[1])
                if distance < min_distance:
                    min_distance = distance
                    nearest_y = ydata[best_idx]

        return nearest_y

    def _to_mpl_float(self, value):
        """转换为matplotlib浮点数"""
        if hasattr(value, 'to_pydatetime'):
            return mdates.date2num(value.to_pydatetime())
        if isinstance(value, datetime):
            return mdates.date2num(value)
        return float(value)

    def _get_date_at_index(self, idx):
        """将整数索引映射到真实日期字符串"""
        # 优先从 date_indices 查找
        for chart_key in ['main', 'sub1', 'sub2']:
            if chart_key in self.date_indices:
                date_index = self.date_indices[chart_key]
                if 0 <= idx < len(date_index):
                    return date_index[idx].strftime('%Y-%m-%d')

        # Fallback：如果没有 date_index，返回索引字符串
        return f"Index {idx}"

    def _format_display_date(self, value):
        """格式化显示日期"""
        if hasattr(value, 'strftime'):
            return value.strftime('%Y-%m-%d')
        try:
            return mdates.num2date(float(value)).strftime('%Y-%m-%d')
        except Exception:
            return str(value)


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
})

class MarketCrossSectionObservation(QMainWindow):
    def __init__(self):
        super().__init__()

        # 设置窗口标题
        self.setWindowTitle("Market Cross-Section Observation")
        apply_screen_scaling(self, width_ratio=0.9, height_ratio=0.9, min_width=1400, min_height=900)

        # 初始化数据属性
        self.market_structure_df = None
        self.industry_stocks_df = None
        self.trend_liquidity_data = None
        self.trend_industry_count = None
        self.trend_liquidity_ratio = None
        self.trend_liquidity_ratio_kama = None
        self.trend_liquidity_ratio_kama_macd = None
        self.trend_liquidity_ratio_kama_signal = None
        self.trend_liquidity_ratio_kama_histogram = None
        self.absolute_winter = None
        self.index_metrics_df = None  # 新增：用于存储指数回测指标
        self.market_style_data = None  # 新增：用于存储市场风格数据
        self.market_style_plot_data = {}
        self.market_style_zoom_buttons = {}
        self.market_style_title_labels = {}
        self.market_style_widgets = {}
        self.market_style_figures = {}
        self.market_style_canvases = {}
        self.market_style_configs = [
            {"title": "大盘成长/大盘价值", "key": "growth_value_ratio", "color": "blue"},
            {"title": "小盘成长/大盘成长", "key": "small_large_growth_ratio", "color": "green"},
            {"title": "小盘成长/大盘价值", "key": "small_growth_large_value_ratio", "color": "purple"},
        ]
        self.trend_export_button = None
        self.trend_export_selector = None

        # 指数选择与图表相关属性
        self.available_indices = []
        self.filtered_indices = []
        self.index_data_cache = {}
        self.index_data_dir = None
        self.selected_index_code = None
        self.index_search_edit = None
        self.index_table_widget = None
        self.index_chart_configs = [
            {"key": "main", "title": "指数主图"},
            {"key": "indicator1", "title": "副图指标1"},
            {"key": "indicator2", "title": "副图指标2"},
        ]
        self.index_chart_widgets = {}
        self.index_chart_figures = {}
        self.index_chart_canvases = {}
        self.index_chart_toolbars = {}
        self.index_chart_zoom_buttons = {}
        self.index_chart_export_buttons = {}
        self.index_chart_plot_data = {}
        self.index_chart_config_map = {cfg["key"]: cfg for cfg in self.index_chart_configs}
        self.current_index_display_name = None
        self.current_index_recent_data = None

        # 中间列指数选择与图表相关属性（风格指数专用）
        self.middle_available_indices = []
        self.middle_filtered_indices = []
        self.middle_index_data_cache = {}
        self.middle_selected_index_code = None
        self.middle_index_search_edit = None
        self.middle_index_table_widget = None

        # 申万指数映射数据
        self.shenwan_index_mapping = None
        self.middle_index_chart_configs = [
            {"key": "main", "title": "指数主图"},
            {"key": "indicator1", "title": "副图指标1"},
            {"key": "indicator2", "title": "副图指标2"},
        ]
        self.middle_index_chart_widgets = {}
        self.middle_index_chart_figures = {}
        self.middle_index_chart_canvases = {}
        self.middle_index_chart_toolbars = {}
        self.middle_index_chart_zoom_buttons = {}
        self.middle_index_chart_export_buttons = {}
        self.middle_index_chart_plot_data = {}
        self.middle_index_chart_config_map = {cfg["key"]: cfg for cfg in self.middle_index_chart_configs}
        self.middle_current_index_display_name = None
        self.middle_current_index_recent_data = None
        self.middle_current_index_metrics = None

        # 添加存储趋势图表数据的属性
        self.saved_chart_data = None
        self.open_chart_windows = []

        # === 数据缓存机制 ===
        self.stock_data_cache = {}  # 股票数据缓存 {stock_code: dataframe}
        self.industry_cache = {}    # 行业数据缓存 {industry_name: {date: processed_data}}
        self.history_ranking_cache = {}  # 历史排名缓存 {industry_name: {end_date: chart_data}}
        self.cache_hit_count = 0    # 缓存命中计数
        self.cache_miss_count = 0   # 缓存未命中计数
        self.max_cache_size = 500   # 最大缓存股票数量
        self.cache_enabled = True   # 缓存开关

        # 初始化窗口尺寸调整的节流定时器
        self.resize_debounce_timer = QTimer(self)
        self.resize_debounce_timer.setSingleShot(True)
        self.resize_debounce_timer.setInterval(200)
        self.resize_debounce_timer.timeout.connect(self.handle_resize_timeout)

        # 初始化调试标志，避免重复输出调试信息
        self._debug_printed = False

        # 设置数据目录路径
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(base_dir, "data")
        project_root = os.path.dirname(base_dir)
        self.index_data_dir = os.path.join(project_root, "指数策略", "csi_data")
        self.index_indicator_dir = os.path.join(project_root, "指数策略", "processed_data")

        # 指数指标缓存
        self.index_indicator_cache = {}
        self.current_index_metrics = None

        # 创建市场指标计算器实例
        self.market_indicators = MarketIndicators(self.data_dir)

        # 初始化设置
        self.settings = QSettings('MarketCrossSectionObservation', 'WindowState')

        # 设置窗口尺寸
        self.window_width = 1800
        self.window_height = 1000
        self.setGeometry(100, 100, self.window_width, self.window_height)
        QTimer.singleShot(0, self._maximize_on_startup)

        # 设置窗口背景色
        self.setStyleSheet("""
            QMainWindow {
                background-color: #FFFBE6;
            }
            QWidget {
                background-color: #FFFBE6;
            }
            QLabel {
                color: black;
            }
            QComboBox {
                background-color: white;
                color: black;
            }
            QPushButton {
                background-color: #F0F0F0;
                color: black;
                border: 1px solid #CCCCCC;
                padding: 5px;
            }
            QPushButton:hover {
                background-color: #E0E0E0;
            }
        """)

        # 初始化用户界面
        self.init_ui()

        # 加载数据
        self.load_data()

    def init_ui(self):
        """初始化用户界面"""
        # 创建中央窗口部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 创建主布局
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(5, 5, 5, 5)

        # 创建主分割器
        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        # 创建第一列（趋势图表列）
        first_column = self.create_trend_column()
        main_splitter.addWidget(first_column)

        # 创建第二列（市场风格列）
        second_column = self.create_market_style_column()
        main_splitter.addWidget(second_column)

        # 创建第三列（行业指数列）
        third_column = self.create_right_column()
        main_splitter.addWidget(third_column)

        # 设置分割器的初始比例（三列布局：34%, 33%, 33%）
        total_width = self.window_width - 50
        first_width = int(total_width * 0.34)
        second_width = int(total_width * 0.33)
        third_width = int(total_width * 0.33)
        main_splitter.setSizes([first_width, second_width, third_width])

        # 将主分割器添加到主布局
        main_layout.addWidget(main_splitter)

    def create_trend_column(self):
        """创建趋势图表列 - 2列网格布局"""
        trend_column = QWidget()
        trend_layout = QVBoxLayout(trend_column)
        trend_layout.setContentsMargins(0, 0, 0, 0)

        # 创建简化的控制面板
        control_panel = QWidget()
        control_panel.setMaximumHeight(40)
        control_layout = QHBoxLayout(control_panel)
        control_layout.setContentsMargins(5, 0, 5, 0)
        control_layout.setSpacing(5)

        # 添加标题标签
        title_label = QLabel("趋势图表网格")
        title_label.setStyleSheet("font-weight: bold; font-size: 12px;")

        # 添加控件到控制面板
        control_layout.addWidget(title_label)
        control_layout.addStretch()
        export_selector = QComboBox()
        export_selector.setEnabled(False)
        export_selector.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        export_selector.setMinimumWidth(160)
        export_selector.setToolTip("暂无可导出的图表")
        export_selector.addItem("全部图表", userData="all")
        control_layout.addWidget(export_selector)
        self.trend_export_selector = export_selector
        export_button = QToolButton()
        export_button.setAutoRaise(True)
        export_button.setToolTip("暂无可导出的数据")
        export_button.setCursor(Qt.CursorShape.PointingHandCursor)
        export_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        export_button.setIconSize(QSize(16, 16))
        export_button.setFixedSize(QSize(22, 22))
        export_button.setEnabled(False)
        export_button.clicked.connect(self.export_trend_column_data)
        control_layout.addWidget(export_button)
        self.trend_export_button = export_button

        # 将控制面板添加到趋势布局
        trend_layout.addWidget(control_panel)

        # 创建滚动区域 - 优化滚动配置
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        # 保存滚动区域引用以便后续计算视口高度
        self.trend_scroll_area = scroll_area

        # 设置滚动区域样式
        scroll_area.setStyleSheet("""
            QScrollArea {
                border: 1px solid #CCCCCC;
                background-color: #FFFBE6;
            }
        """)

        trend_layout.addWidget(scroll_area)

        # 创建网格容器
        grid_container = QWidget()
        grid_container.setStyleSheet("background-color: #FFFBE6;")
        scroll_area.setWidget(grid_container)

        # 创建图表网格布局
        self.create_charts_grid(grid_container)

        return trend_column

    def create_charts_grid(self, container):
        """创建图表网格布局"""
        # 定义所有图表配置
        self.chart_titles = [
            "流动性比例",
            "趋势个股数量",
            "大盘成长/大盘价值",
            "小盘成长/大盘成长",
            "小盘成长/大盘价值",
        ]

        total_charts = len(self.chart_titles)
        left_indices = list(range(total_charts))
        right_indices = []
        columns = 1
        rows = len(left_indices) if left_indices else math.ceil(total_charts / columns)

        # 创建网格布局 - 单列图表垂直排列
        grid_layout = QGridLayout(container)
        grid_layout.setContentsMargins(12, 12, 12, 12)
        grid_layout.setSpacing(10)  # 初始值，稍后根据分辨率动态调整

        # 存储图表组件
        self.chart_figures = {}
        self.chart_canvases = {}
        self.chart_widgets = {}
        self.chart_zoom_buttons = {}
        self.chart_title_labels = {}
        self.trend_grid_layout = grid_layout
        self.trend_grid_container = container
        self.left_column_indices = left_indices
        self.right_column_indices = right_indices

        # 创建单列图表（按顺序依次向下）
        for row, idx in enumerate(left_indices):
            chart_widget = self.create_single_chart(self.chart_titles[idx], idx)
            grid_layout.addWidget(chart_widget, row, 0)

        # 重新计算容器尺寸以适应调整后的图表高度
        from PyQt6.QtGui import QGuiApplication
        screen = QGuiApplication.primaryScreen()
        if screen:
            screen_geometry = screen.availableGeometry()
            screen_height = screen_geometry.height()
            screen_width = screen_geometry.width()
        else:
            screen_height = 1080
            screen_width = 1920

        single_chart_height = max(280, int(screen_height * 0.28))  # 根据分辨率调整基础高度
        spacing = max(8, int(screen_height * 0.01))  # 自适应间距
        margins = max(20, int(screen_height * 0.03))  # 自适应边距
        total_height = rows * single_chart_height + max(rows - 1, 0) * spacing + margins

        self.chart_min_height = single_chart_height
        self.chart_spacing = spacing
        self.chart_margins = margins
        self.chart_rows = rows

        grid_layout.setSpacing(spacing)

        max_container_height = int(screen_height * 0.9)
        actual_height = min(total_height, max_container_height)
        container.setMinimumHeight(actual_height)
        min_width = max(400, int(screen_width * 0.25))  # 三列布局时第一列宽度较小
        container.setMinimumWidth(min_width)  # 调整最小宽度适应三列布局

        print(f"[INFO] 创建网格布局: 左列{rows}行, 右列{len(right_indices)}图, 总图表数: {total_charts}")
        print(f"[INFO] 图表尺寸: 左列单图{single_chart_height}px, 间距{spacing}px")
        print(f"[INFO] 容器尺寸: 需要{total_height}px, 实际{actual_height}px, 宽度{min_width}px")

        self.refresh_trend_export_selector_options()

        QTimer.singleShot(0, self.update_chart_sizes)

    def refresh_trend_export_selector_options(self):
        """刷新趋势列导出下拉选项"""
        combo = getattr(self, 'trend_export_selector', None)
        if combo is None:
            return

        chart_titles = getattr(self, 'chart_titles', [])

        combo.blockSignals(True)
        combo.clear()
        combo.addItem("全部图表", userData="all")
        for idx, title in enumerate(chart_titles):
            combo.addItem(title, userData=idx)
        combo.setCurrentIndex(0 if combo.count() > 0 else -1)
        combo.blockSignals(False)

        if combo.isEnabled():
            combo.setToolTip("选择要导出的图表")
        else:
            combo.setToolTip("暂无可导出的图表")

    def create_single_chart(self, title, chart_index):
        """创建单个图表组件"""
        chart_widget = QWidget()
        chart_layout = QVBoxLayout(chart_widget)
        chart_layout.setContentsMargins(1, 1, 1, 1)
        chart_layout.setSpacing(2)

        # 标题条，包含标题文本与放大按钮
        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(4, 2, 4, 2)
        header_layout.setSpacing(4)

        title_label = QLabel(title)
        title_label.setStyleSheet("font-weight: bold; font-size: 11px; color: #202020;")

        zoom_button = QToolButton()
        zoom_button.setAutoRaise(True)
        zoom_button.setToolTip("放大查看")
        zoom_button.setCursor(Qt.CursorShape.PointingHandCursor)
        zoom_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarMaxButton))
        zoom_button.setIconSize(QSize(16, 16))
        zoom_button.setFixedSize(QSize(22, 22))

        header_layout.addWidget(title_label)
        header_layout.addStretch()
        header_layout.addWidget(zoom_button)

        chart_layout.addWidget(header_widget)

        # 创建图表 - 调整尺寸适应三列布局中的第一列
        figure = Figure(figsize=(4.5, 3.8))  # 缩小横向尺寸适应更窄的列宽
        figure.patch.set_facecolor('#FFFBE6')
        canvas = ScrollForwardingCanvas(figure)

        # 存储图表组件
        self.chart_figures[chart_index] = figure
        self.chart_canvases[chart_index] = canvas

        # 添加到布局
        chart_layout.addWidget(canvas)

        chart_widget.setMinimumWidth(280)  # 三列布局适应更窄的第一列
        min_height = getattr(self, 'chart_min_height', 300)
        chart_widget.setMinimumHeight(min_height)
        chart_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.chart_widgets[chart_index] = chart_widget
        self.chart_zoom_buttons[chart_index] = zoom_button
        self.chart_title_labels[chart_index] = title_label
        zoom_button.clicked.connect(lambda _=False, idx=chart_index: self.show_chart_window(idx))

        return chart_widget

    def update_chart_sizes(self):
        """根据窗口尺寸自适应调整趋势图表大小"""
        if not hasattr(self, 'chart_widgets') or not self.chart_widgets:
            return

        try:
            left_count = len(getattr(self, 'left_column_indices', []))
            rows = max(1, left_count if left_count else getattr(self, 'chart_rows', 1))
            spacing = getattr(self, 'chart_spacing', 10)
            margins = getattr(self, 'chart_margins', 24)
            base_height = getattr(self, 'chart_min_height', 280)

            # 使用滚动区域视口的真实高度进行计算
            if hasattr(self, 'trend_scroll_area') and self.trend_scroll_area:
                available_height = self.trend_scroll_area.viewport().height() - 50
            else:
                available_height = self.centralWidget().height() - 100

            if available_height <= 0:
                available_height = self.height() - 160
            if available_height <= 0:
                available_height = rows * base_height

            usable_height = available_height - spacing * (rows - 1) - margins
            if rows > 0:
                per_row_height = usable_height // rows
            else:
                per_row_height = usable_height
            calculated_height = max(base_height, per_row_height)

            column_height = rows * calculated_height + max(rows - 1, 0) * spacing
            total_needed_height = column_height + margins
            container = getattr(self, 'trend_grid_container', None)
            if container is not None:
                container.setMinimumHeight(total_needed_height)
                container.updateGeometry()
            grid_layout = getattr(self, 'trend_grid_layout', None)
            if grid_layout is not None:
                grid_layout.setSpacing(spacing)

            for index, widget in self.chart_widgets.items():
                target_height = calculated_height
                # 使用setMinimumHeight代替setFixedHeight，允许自然拉伸
                widget.setMinimumHeight(target_height)
                # 取消任何之前可能的最大高度限制
                widget.setMaximumHeight(16777215)
                widget.updateGeometry()
                canvas = self.chart_canvases.get(index)
                figure = self.chart_figures.get(index)
                if not canvas or not figure:
                    continue

                # 让Canvas跟随Widget尺寸，避免与布局管理器冲突
                # canvas.resize(widget.size())  # REMOVED: Causing jitter
                canvas.updateGeometry()
                canvas.draw_idle()

            # 统一右列每个图表的高度，与左列一致
            for index, widget in self.market_style_widgets.items():
                widget.setMinimumHeight(target_height)
                widget.setMaximumHeight(16777215)
                widget.updateGeometry()
                canvas = self.market_style_canvases.get(index)
                if canvas:
                    # canvas.resize(widget.size())  # REMOVED: Causing jitter
                    canvas.updateGeometry()
                    canvas.draw_idle()

            # 右列容器的间距也与左列保持一致
            if hasattr(self, 'market_style_container_layout') and self.market_style_container_layout:
                self.market_style_container_layout.setSpacing(spacing)
                # 使用与左列相同的外边距
                self.market_style_container_layout.setContentsMargins(self.chart_margins, self.chart_margins,
                                                                      self.chart_margins, self.chart_margins)
        except Exception as e:
            print(f"[WARN] 更新趋势图尺寸时出错: {e}")


    def _should_manage_window_state(self) -> bool:
        """Only manage window state when running standalone (not inside tabs)."""
        return self.isWindow() and self.parent() is None

    def _maximize_on_startup(self):
        """应用启动后尝试最大化主窗口"""
        if not self._should_manage_window_state():
            return

        try:
            if not self.isMaximized():
                self.showMaximized()
        except Exception as e:
            print(f"[WARN] 启动时最大化窗口失败: {e}")



    def create_market_style_column(self):
        """创建中间列指数选择与图表列（仅显示风格指数）"""
        middle_column = QWidget()
        middle_layout = QVBoxLayout(middle_column)
        middle_layout.setContentsMargins(0, 0, 0, 0)
        middle_layout.setSpacing(4)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        middle_layout.addWidget(splitter)

        # 创建指数选择区域
        index_selection_widget = self.middle_column_create_index_selection_widget()
        splitter.addWidget(index_selection_widget)

        # 清空并创建图表容器
        self.middle_index_chart_widgets.clear()
        self.middle_index_chart_figures.clear()
        self.middle_index_chart_canvases.clear()
        self.middle_index_chart_toolbars.clear()
        self.middle_index_chart_zoom_buttons.clear()
        self.middle_index_chart_plot_data.clear()

        # 创建三个图表区域
        for config in self.middle_index_chart_configs:
            chart_widget = self.middle_column_create_index_chart_section(config['title'], config['key'])
            splitter.addWidget(chart_widget)
            self.middle_index_chart_widgets[config['key']] = chart_widget

        # 设置分割器初始大小
        splitter.setSizes([180, 280, 220, 220])

        # 清空原市场风格图表容器相关引用
        self.market_style_scroll_area = None
        self.market_style_container_layout = None
        self.market_style_figures = {}
        self.market_style_canvases = {}
        self.market_style_zoom_buttons = {}
        self.market_style_title_labels = {}
        self.market_style_widgets = {}

        return middle_column
    def create_market_style_chart(self, config, chart_index):
        """创建单个市场风格图表"""
        chart_widget = QWidget()
        chart_layout = QVBoxLayout(chart_widget)
        chart_layout.setContentsMargins(1, 1, 1, 1)
        chart_layout.setSpacing(2)

        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(4, 2, 4, 2)
        header_layout.setSpacing(4)

        title_label = QLabel(config['title'])
        title_label.setStyleSheet("font-weight: bold; font-size: 11px; color: #202020;")

        zoom_button = QToolButton()
        zoom_button.setAutoRaise(True)
        zoom_button.setToolTip("放大查看")
        zoom_button.setCursor(Qt.CursorShape.PointingHandCursor)
        zoom_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarMaxButton))
        zoom_button.setIconSize(QSize(16, 16))
        zoom_button.setFixedSize(QSize(22, 22))
        zoom_button.clicked.connect(lambda _=False, idx=chart_index: self.show_market_style_chart_window(idx))

        header_layout.addWidget(title_label)
        header_layout.addStretch()
        header_layout.addWidget(zoom_button)

        chart_layout.addWidget(header_widget)

        # 创建matplotlib图表 - 增加尺寸以提供更好的显示效果
        figure = Figure(figsize=(6, 4))
        figure.patch.set_facecolor('#FFFBE6')
        canvas = ScrollForwardingCanvas(figure)

        # 存储图表组件
        self.market_style_figures[chart_index] = figure
        self.market_style_canvases[chart_index] = canvas
        self.market_style_zoom_buttons[chart_index] = zoom_button
        self.market_style_title_labels[chart_index] = title_label
        self.market_style_widgets[chart_index] = chart_widget

        chart_layout.addWidget(canvas)
        # 移除固定高度限制，允许动态调整
        # chart_widget.setFixedHeight(200)  # 已移除

        chart_widget.setMinimumWidth(280)
        chart_widget.setMinimumHeight(getattr(self, 'chart_min_height', 300))
        chart_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)


        return chart_widget

    def refresh_market_style_charts(self):
        """刷新市场风格图表"""
        print("[INFO] 刷新市场风格图表...")
        try:
            # 重新加载市场风格数据
            self.market_style_data = self.market_indicators.load_market_style_ratios()

            if self.market_style_data is not None:
                self.update_market_style_charts()
                print("[INFO] 市场风格图表刷新完成")
            else:
                print("[WARNING] 无法加载市场风格数据")
        except Exception as e:
            print(f"[ERROR] 刷新市场风格图表失败: {e}")

    def update_market_style_charts(self):
        """更新市场风格图表"""
        try:
            if self.market_style_data is None or self.market_style_data.empty:
                print("[WARNING] 没有市场风格数据可供显示")
                return

            # 过滤数据范围（显示近一年数据）
            date_mask = self.market_style_data.index >= self.get_one_year_ago_date()
            plot_data = self.market_style_data[date_mask]

            style_chart_configs = getattr(self, 'market_style_configs', [
                {"title": "大盘成长/大盘价值", "key": "growth_value_ratio", "color": "blue"},
                {"title": "小盘成长/大盘成长", "key": "small_large_growth_ratio", "color": "green"},
                {"title": "小盘成长/大盘价值", "key": "small_growth_large_value_ratio", "color": "purple"}
            ])

            self.market_style_plot_data = {}

            for i, config in enumerate(style_chart_configs):
                if i in self.market_style_figures and config['key'] in plot_data.columns:
                    self.plot_market_style_chart(i, config, plot_data)

        except Exception as e:
            print(f"[ERROR] 更新市场风格图表失败: {e}")

    def plot_market_style_chart(self, chart_index, config, data):
        """绘制单个市场风格图表"""
        try:
            figure = self.market_style_figures[chart_index]
            canvas = self.market_style_canvases[chart_index]

            # 清除之前的图表
            figure.clear()
            figure.patch.set_facecolor('#FFFBE6')

            # 创建子图
            ax = figure.add_subplot(111)
            ax.set_facecolor('#FFFBE6')

            # 获取数据
            y_data = data[config['key']]
            x_data = data.index  # 使用日期索引而不是范围

            def _format_date_label(dt_obj, _pos, fmt='%Y-%m-%d'):
                try:
                    return dt_obj.strftime(fmt)
                except Exception:
                    return str(dt_obj)

            plot_payload = {
                config['title']: {
                    'x': x_data,
                    'y': y_data.values,
                    'color': config['color'],
                    'linewidth': 1.5,
                    'ylabel': '比值',
                    'format_date': lambda value, pos, func=_format_date_label: func(value, pos)
                }
            }

            # 绘制趋势线
            ax.plot(x_data, y_data, color=config['color'], linewidth=1.5, label=config['title'])

            # 标注最新值
            if len(y_data) > 0:
                latest_value = y_data.iloc[-1]
                latest_x = y_data.index[-1]
                ax.plot(latest_x, latest_value, 'ro', markersize=6)
                ax.annotate(f'{latest_value:.4f}',
                            xy=(latest_x, latest_value),
                            xytext=(10, 10), textcoords='offset points',
                            bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                            fontsize=8)

                if pd.notna(latest_value):
                    plot_payload[config['title']]['current_point'] = (latest_x, latest_value)
                    plot_payload[config['title']]['annotation'] = f'{latest_value:.4f}'

            # 设置X轴日期格式
            try:
                from matplotlib.dates import DateFormatter, MonthLocator
                ax.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
                ax.xaxis.set_major_locator(MonthLocator(interval=1))  # 每月显示一个标签

                # 旋转日期标签
                for label in ax.get_xticklabels():
                    label.set_rotation(45)
                    label.set_ha('right')
                    label.set_fontsize(6)
            except Exception as e:
                print(f"[WARNING] 设置市场风格图表日期格式时出错: {e}")

            # 设置图表样式 - 优化字体大小和间距
            ax.set_title(config['title'], fontsize=11, pad=6)
            ax.tick_params(axis='both', which='major', labelsize=9)
            ax.grid(True, alpha=0.3)

            # 优化布局以更好利用增加的空间
            figure.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.20)

            # 刷新画布
            canvas.draw()

            self.market_style_plot_data[chart_index] = plot_payload

        except Exception as e:
            print(f"[ERROR] 绘制市场风格图表 {chart_index} 失败: {e}")

    def create_right_column(self):
        """创建指数选择与图表列"""
        right_column = QWidget()
        right_layout = QVBoxLayout(right_column)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        right_layout.addWidget(splitter)

        index_selection_widget = self.create_index_selection_widget()
        splitter.addWidget(index_selection_widget)

        self.index_chart_widgets.clear()
        self.index_chart_figures.clear()
        self.index_chart_canvases.clear()
        self.index_chart_toolbars.clear()
        self.index_chart_zoom_buttons.clear()
        self.index_chart_plot_data.clear()

        for config in self.index_chart_configs:
            chart_widget = self.create_index_chart_section(config['title'], config['key'])
            splitter.addWidget(chart_widget)
            self.index_chart_widgets[config['key']] = chart_widget

        splitter.setSizes([180, 280, 220, 220])

        return right_column

    def create_index_selection_widget(self):
        """创建指数选择区域（仅显示行业指数）"""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)

        title_label = QLabel("指数选择 (行业)")
        title_label.setStyleSheet("font-weight: bold; font-size: 12px;")
        header_layout.addWidget(title_label)
        header_layout.addStretch()

        layout.addLayout(header_layout)

        search_widget = QWidget()
        search_layout = QHBoxLayout(search_widget)
        search_layout.setContentsMargins(0, 0, 0, 0)
        search_layout.setSpacing(4)
        search_layout.addWidget(QLabel("搜索:"))

        self.index_search_edit = QLineEdit()
        self.index_search_edit.setPlaceholderText("输入指数代码或名称过滤")
        self.index_search_edit.textChanged.connect(self.on_index_search_text_changed)
        search_layout.addWidget(self.index_search_edit)

        layout.addWidget(search_widget)

        self.index_table_widget = QTableWidget()
        self.index_table_widget.setColumnCount(8)
        self.index_table_widget.setHorizontalHeaderLabels(['指数代码', '指数名称', '涨跌幅', '成交额', '拥挤度', 'State', 'ADX', 'Bias'])
        self.index_table_widget.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.index_table_widget.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.index_table_widget.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.index_table_widget.verticalHeader().setVisible(False)
        header = self.index_table_widget.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self.index_table_widget.setColumnWidth(1, 120)  # 缩小指数名称列宽，为后面指标留空间
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.ResizeToContents)
        header.setMinimumSectionSize(65)  # 设置最小列宽，防止排序箭头挤占空间
        font = QApplication.font()
        self.index_table_widget.setFont(font)
        self.index_table_widget.setSortingEnabled(True)
        # 为表头预留排序箭头空间
        self.index_table_widget.setStyleSheet("""
            QHeaderView::section {
                padding: 4px 20px 4px 4px;
            }
        """)
        self.index_table_widget.itemSelectionChanged.connect(self.on_index_selection_changed)
        layout.addWidget(self.index_table_widget)
        if self.available_indices:
            self.populate_index_table(self.available_indices)
        else:
            self.load_available_indices()

        return container

    def middle_column_create_index_selection_widget(self):
        """创建中间列指数选择区域（仅显示风格指数）"""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)

        title_label = QLabel("指数选择 (风格)")
        title_label.setStyleSheet("font-weight: bold; font-size: 12px;")
        header_layout.addWidget(title_label)
        header_layout.addStretch()

        layout.addLayout(header_layout)

        search_widget = QWidget()
        search_layout = QHBoxLayout(search_widget)
        search_layout.setContentsMargins(0, 0, 0, 0)
        search_layout.setSpacing(4)
        search_layout.addWidget(QLabel("搜索:"))

        self.middle_index_search_edit = QLineEdit()
        self.middle_index_search_edit.setPlaceholderText("输入指数代码或名称过滤")
        self.middle_index_search_edit.textChanged.connect(self.middle_column_on_index_search_text_changed)
        search_layout.addWidget(self.middle_index_search_edit)

        layout.addWidget(search_widget)

        self.middle_index_table_widget = QTableWidget()
        self.middle_index_table_widget.setColumnCount(8)
        self.middle_index_table_widget.setHorizontalHeaderLabels(['指数代码', '指数名称', '涨跌幅', '成交额', '拥挤度', 'State', 'ADX', 'Bias'])
        self.middle_index_table_widget.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.middle_index_table_widget.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.middle_index_table_widget.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.middle_index_table_widget.verticalHeader().setVisible(False)
        header = self.middle_index_table_widget.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self.middle_index_table_widget.setColumnWidth(1, 120)  # 缩小指数名称列宽，为后面指标留空间
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.ResizeToContents)
        header.setMinimumSectionSize(65)  # 设置最小列宽，防止排序箭头挤占空间
        font = QApplication.font()
        self.middle_index_table_widget.setFont(font)
        self.middle_index_table_widget.setSortingEnabled(True)
        # 为表头预留排序箭头空间
        self.middle_index_table_widget.setStyleSheet("""
            QHeaderView::section {
                padding: 4px 20px 4px 4px;
            }
        """)
        self.middle_index_table_widget.itemSelectionChanged.connect(self.middle_column_on_index_selection_changed)
        layout.addWidget(self.middle_index_table_widget)

        # 加载并筛选801开头的指数
        if self.middle_available_indices:
            self.middle_column_populate_index_table(self.middle_available_indices)
        else:
            self.middle_column_load_available_indices()

        return container

    def create_index_chart_section(self, title, key):
        """创建指数图表区域（包含图表与占位信息）"""
        chart_container = QWidget()
        layout = QVBoxLayout(chart_container)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)

        title_label = QLabel(title)
        title_label.setStyleSheet("font-weight: bold; font-size: 12px;")

        zoom_button = QToolButton()
        zoom_button.setAutoRaise(True)
        zoom_button.setToolTip("放大查看")
        zoom_button.setCursor(Qt.CursorShape.PointingHandCursor)
        zoom_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarMaxButton))
        zoom_button.setIconSize(QSize(16, 16))
        zoom_button.setFixedSize(QSize(22, 22))
        zoom_button.setEnabled(False)
        zoom_button.clicked.connect(lambda _=False, chart_key=key: self.show_index_chart_window(chart_key))

        header_layout.addWidget(title_label)
        header_layout.addStretch()

        # 为副图添加导出按钮
        if key in ['indicator1', 'indicator2']:
            export_button = QToolButton()
            export_button.setAutoRaise(True)
            export_button.setToolTip("导出数据")
            export_button.setCursor(Qt.CursorShape.PointingHandCursor)
            export_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
            export_button.setIconSize(QSize(16, 16))
            export_button.setFixedSize(QSize(22, 22))
            export_button.setEnabled(False)
            export_button.clicked.connect(lambda _=False, chart_key=key: self.export_index_chart_data(chart_key))
            header_layout.addWidget(export_button)
            self.index_chart_export_buttons[key] = export_button

        header_layout.addWidget(zoom_button)

        layout.addWidget(header_widget)

        figure = Figure(figsize=(6, 3))
        canvas = FigureCanvas(figure)
        toolbar = NavigationToolbar(canvas, chart_container)
        toolbar.setIconSize(QSize(14, 14))
        layout.addWidget(toolbar)
        layout.addWidget(canvas, stretch=1)

        placeholder_label = QLabel("请选择指数以查看图表")
        placeholder_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        placeholder_label.setStyleSheet("color: gray; font-size: 10px;")
        layout.addWidget(placeholder_label)

        chart_container.placeholder_label = placeholder_label
        chart_container.title_label = title_label
        chart_container.base_title = title
        chart_container.chart_key = key

        self.index_chart_figures[key] = figure
        self.index_chart_canvases[key] = canvas
        self.index_chart_toolbars[key] = toolbar
        self.index_chart_zoom_buttons[key] = zoom_button

        return chart_container

    def middle_column_create_index_chart_section(self, title, key):
        """创建中间列指数图表区域（包含图表与占位信息）"""
        chart_container = QWidget()
        layout = QVBoxLayout(chart_container)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)

        title_label = QLabel(title)
        title_label.setStyleSheet("font-weight: bold; font-size: 12px;")

        zoom_button = QToolButton()
        zoom_button.setAutoRaise(True)
        zoom_button.setToolTip("放大查看")
        zoom_button.setCursor(Qt.CursorShape.PointingHandCursor)
        zoom_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarMaxButton))
        zoom_button.setIconSize(QSize(16, 16))
        zoom_button.setFixedSize(QSize(22, 22))
        zoom_button.setEnabled(False)
        zoom_button.clicked.connect(lambda _=False, chart_key=key: self.middle_column_show_index_chart_window(chart_key))

        header_layout.addWidget(title_label)
        header_layout.addStretch()

        # 为副图添加导出按钮
        if key in ['indicator1', 'indicator2']:
            export_button = QToolButton()
            export_button.setAutoRaise(True)
            export_button.setToolTip("导出数据")
            export_button.setCursor(Qt.CursorShape.PointingHandCursor)
            export_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
            export_button.setIconSize(QSize(16, 16))
            export_button.setFixedSize(QSize(22, 22))
            export_button.setEnabled(False)
            export_button.clicked.connect(lambda _=False, chart_key=key: self.export_middle_column_chart_data(chart_key))
            header_layout.addWidget(export_button)
            self.middle_index_chart_export_buttons[key] = export_button

        header_layout.addWidget(zoom_button)

        layout.addWidget(header_widget)

        figure = Figure(figsize=(6, 3))
        canvas = FigureCanvas(figure)
        toolbar = NavigationToolbar(canvas, chart_container)
        toolbar.setIconSize(QSize(14, 14))
        layout.addWidget(toolbar)
        layout.addWidget(canvas, stretch=1)

        placeholder_label = QLabel("请选择指数以查看图表")
        placeholder_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        placeholder_label.setStyleSheet("color: gray; font-size: 10px;")
        layout.addWidget(placeholder_label)

        chart_container.placeholder_label = placeholder_label
        chart_container.title_label = title_label
        chart_container.base_title = title
        chart_container.chart_key = key

        self.middle_index_chart_figures[key] = figure
        self.middle_index_chart_canvases[key] = canvas
        self.middle_index_chart_toolbars[key] = toolbar
        self.middle_index_chart_zoom_buttons[key] = zoom_button

        return chart_container

    def load_shenwan_index_mapping(self):
        """加载申万指数映射数据，返回按指数类型分类的字典"""
        if self.shenwan_index_mapping is not None:
            return self.shenwan_index_mapping

        try:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            shenwan_excel_path = os.path.join(project_root, "指数策略", "代码清单", "申万指数.xlsx")

            if not os.path.exists(shenwan_excel_path):
                print(f"[WARN] 申万指数文件不存在: {shenwan_excel_path}")
                return {"风格": [], "行业": []}

            df = pd.read_excel(shenwan_excel_path)

            # 检查必要的列是否存在
            if '证券代码' not in df.columns or '证券名称' not in df.columns or '指数类型' not in df.columns:
                print("[ERROR] 申万指数文件缺少必要的列（证券代码、证券名称、指数类型）")
                return {"风格": [], "行业": []}

            # 按指数类型分组
            style_indices = []  # 风格指数
            industry_indices = []  # 行业指数

            for _, row in df.iterrows():
                code = str(row['证券代码']).strip()
                name = str(row['证券名称']).strip()
                index_type = str(row['指数类型']).strip()

                # 去掉.SL后缀（如果有）
                if '.SL' in code:
                    code = code.split('.SL')[0]

                # 确保代码格式正确
                if code and code != 'nan':
                    if index_type == '风格':
                        style_indices.append((code, name))
                    elif index_type == '行业':
                        industry_indices.append((code, name))

            self.shenwan_index_mapping = {
                "风格": style_indices,
                "行业": industry_indices
            }

            print(f"[INFO] 成功加载申万指数: 风格{len(style_indices)}个, 行业{len(industry_indices)}个")
            return self.shenwan_index_mapping

        except Exception as e:
            print(f"[ERROR] 加载申万指数映射失败: {e}")
            return {"风格": [], "行业": []}

    def load_available_indices(self):
        """加载可用指数列表（仅行业指数）"""
        if self.available_indices:
            return self.available_indices

        # 加载申万指数映射
        shenwan_mapping = self.load_shenwan_index_mapping()

        # 获取行业指数列表
        industry_indices = shenwan_mapping.get("行业", [])

        if not industry_indices:
            print("[WARN] 未找到行业指数")
            self.available_indices = []
            self.filtered_indices = []
            return self.available_indices

        # 验证指数数据文件是否存在
        valid_indices = []
        for code, name in industry_indices:
            # 检查是否有对应的数据文件
            if self.index_data_dir and os.path.exists(self.index_data_dir):
                from pathlib import Path
                base_path = Path(self.index_data_dir)
                pattern = f"{code}-*.csv"
                candidates = list(base_path.glob(pattern))
                if candidates:
                    valid_indices.append((code, name))

        if not valid_indices:
            print("[WARN] 未找到有效的行业指数数据文件")
            self.available_indices = []
            self.filtered_indices = []
            return self.available_indices

        self.available_indices = valid_indices
        self.filtered_indices = list(self.available_indices)

        print(f"[INFO] 第三列加载行业指数: {len(valid_indices)}个")
        self.populate_index_table(self.available_indices)
        return self.available_indices

    def populate_index_table(self, indices):
        """根据过滤结果填充指数列表"""
        if self.index_table_widget is None:
            return

        current_code = self.selected_index_code

        self.index_table_widget.blockSignals(True)
        self.index_table_widget.setSortingEnabled(False)
        self.index_table_widget.setRowCount(0)

        for row, (code, name) in enumerate(indices):
            self.index_table_widget.insertRow(row)
            code_text = str(code) if code is not None else ""
            name_text = str(name) if name is not None else ""

            metrics = self.load_index_indicator_metrics(code)
            state_value = metrics.get('state') if metrics else None
            stdbias_value = metrics.get('stdbias') if metrics else None
            crowding_value = metrics.get('crowding') if metrics else None
            amount_value = metrics.get('amount') if metrics else None
            adx_value = metrics.get('adx') if metrics else None

            # state显示逻辑：1显示"趋势"，-1显示"强趋势"
            if state_value is not None and not pd.isna(state_value):
                if state_value == 1:
                    state_display = "趋势"
                elif state_value == -1:
                    state_display = "强趋势"
                else:
                    state_display = self._format_metric_value(state_value, precision=None)
            else:
                state_display = "--"
            adx_display = self._format_metric_value(adx_value, precision=2)
            stdbias_display = self._format_metric_value(stdbias_value, precision=2)
            # 拥挤度转换为百分数显示，保留2位小数
            crowding_display = self._format_metric_value(crowding_value * 100 if crowding_value is not None and not pd.isna(crowding_value) else crowding_value, precision=2)
            if crowding_value is not None and not pd.isna(crowding_value):
                crowding_display = crowding_display + '%'

            # 成交额转换为亿元显示
            amount_display = self._format_metric_value(amount_value / 1e8 if amount_value is not None and not pd.isna(amount_value) else None, precision=2)

            code_item = QTableWidgetItem(code_text)
            code_item.setData(Qt.ItemDataRole.UserRole, code)
            code_item.setFlags(code_item.flags() & ~Qt.ItemFlag.ItemIsEditable)

            name_item = QTableWidgetItem(name_text)
            name_item.setData(Qt.ItemDataRole.UserRole, code)
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)

            # 计算涨跌幅
            change_value = self.calculate_daily_change(code)
            if change_value is not None and not pd.isna(change_value):
                change_display = f"{change_value:+.2f}%"
            else:
                change_display = "--"

            change_item = NumericTableWidgetItem(change_display)
            change_item.setFlags(change_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            change_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if change_value is not None and not pd.isna(change_value):
                try:
                    change_item.setData(Qt.ItemDataRole.UserRole, float(change_value))
                    # 设置颜色：正数红色，负数绿色
                    if change_value > 0:
                        change_item.setForeground(QColor(220, 38, 38))  # 红色
                    elif change_value < 0:
                        change_item.setForeground(QColor(22, 163, 74))  # 绿色
                except Exception:
                    pass

            amount_item = NumericTableWidgetItem(amount_display)
            amount_item.setFlags(amount_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            amount_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if amount_value is not None and not pd.isna(amount_value):
                try:
                    amount_item.setData(Qt.ItemDataRole.UserRole, float(amount_value))
                except Exception:
                    pass

            state_item = QTableWidgetItem(state_display)
            state_item.setFlags(state_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            state_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            adx_item = NumericTableWidgetItem(adx_display)
            adx_item.setFlags(adx_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            adx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if adx_value is not None and not pd.isna(adx_value):
                try:
                    adx_item.setData(Qt.ItemDataRole.UserRole, float(adx_value))
                except Exception:
                    pass

            stdbias_item = NumericTableWidgetItem(stdbias_display)
            stdbias_item.setFlags(stdbias_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            stdbias_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if stdbias_value is not None and not pd.isna(stdbias_value):
                try:
                    stdbias_item.setData(Qt.ItemDataRole.UserRole, float(stdbias_value))
                except Exception:
                    pass

            crowding_item = NumericTableWidgetItem(crowding_display)
            crowding_item.setFlags(crowding_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            crowding_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if crowding_value is not None and not pd.isna(crowding_value):
                try:
                    crowding_item.setData(Qt.ItemDataRole.UserRole, float(crowding_value))
                    # 设置颜色：高拥挤度警示
                    if crowding_value > 0.9:
                        crowding_item.setForeground(QColor(220, 38, 38))  # 红色
                    elif crowding_value > 0.8:
                        crowding_item.setForeground(QColor(234, 88, 12))  # 橙色
                except Exception:
                    pass

            self.index_table_widget.setItem(row, 0, code_item)
            self.index_table_widget.setItem(row, 1, name_item)
            self.index_table_widget.setItem(row, 2, change_item)
            self.index_table_widget.setItem(row, 3, amount_item)
            self.index_table_widget.setItem(row, 4, crowding_item)
            self.index_table_widget.setItem(row, 5, state_item)
            self.index_table_widget.setItem(row, 6, adx_item)
            self.index_table_widget.setItem(row, 7, stdbias_item)

        self.index_table_widget.blockSignals(False)
        self.index_table_widget.setSortingEnabled(True)
        self.index_table_widget.sortItems(3, Qt.SortOrder.DescendingOrder)  # 默认按成交额降序排序

        target_row = None
        row_count = self.index_table_widget.rowCount()
        if current_code:
            for row in range(row_count):
                item = self.index_table_widget.item(row, 0)
                if item and item.data(Qt.ItemDataRole.UserRole) == current_code:
                    target_row = row
                    break
        if target_row is None and row_count > 0:
            target_row = 0

        if target_row is not None:
            self.index_table_widget.selectRow(target_row)
            target_item = self.index_table_widget.item(target_row, 0)
            if target_item is not None:
                self.index_table_widget.scrollToItem(target_item, QAbstractItemView.ScrollHint.PositionAtCenter)

        self.adjust_index_table_column_widths()

    def adjust_index_table_column_widths(self):
        """调整指数选择表格列宽，使指数名称列约为代码列宽度的两倍"""
        table = self.index_table_widget
        if table is None or table.columnCount() < 2:
            return

        try:
            table.resizeColumnToContents(0)
        except Exception:
            pass

        code_width = table.columnWidth(0)
        if code_width <= 0:
            code_width = 80

        name_width = max(int(code_width * 2), 120)
        table.setColumnWidth(1, name_width)

    def middle_column_load_available_indices(self):
        """加载中间列可用指数列表（仅风格指数）"""
        if self.middle_available_indices:
            return self.middle_available_indices

        # 加载申万指数映射
        shenwan_mapping = self.load_shenwan_index_mapping()

        # 获取风格指数列表
        style_indices = shenwan_mapping.get("风格", [])

        if not style_indices:
            print("[WARN] 未找到风格指数")
            self.middle_available_indices = []
            self.middle_filtered_indices = []
            return self.middle_available_indices

        # 验证指数数据文件是否存在
        valid_indices = []
        for code, name in style_indices:
            # 检查是否有对应的数据文件
            if self.index_data_dir and os.path.exists(self.index_data_dir):
                from pathlib import Path
                base_path = Path(self.index_data_dir)
                pattern = f"{code}-*.csv"
                candidates = list(base_path.glob(pattern))
                if candidates:
                    valid_indices.append((code, name))

        if not valid_indices:
            print("[WARN] 未找到有效的风格指数数据文件")
            self.middle_available_indices = []
            self.middle_filtered_indices = []
            return self.middle_available_indices

        self.middle_available_indices = valid_indices
        self.middle_filtered_indices = list(self.middle_available_indices)

        print(f"[INFO] 第二列加载风格指数: {len(valid_indices)}个")
        self.middle_column_populate_index_table(self.middle_available_indices)
        return self.middle_available_indices

    def middle_column_populate_index_table(self, indices):
        """填充中间列指数列表"""
        if self.middle_index_table_widget is None:
            return

        current_code = self.middle_selected_index_code

        self.middle_index_table_widget.blockSignals(True)
        self.middle_index_table_widget.setSortingEnabled(False)
        self.middle_index_table_widget.setRowCount(0)

        for row, (code, name) in enumerate(indices):
            self.middle_index_table_widget.insertRow(row)
            code_text = str(code) if code is not None else ""
            name_text = str(name) if name is not None else ""

            metrics = self.load_index_indicator_metrics(code)
            state_value = metrics.get('state') if metrics else None
            stdbias_value = metrics.get('stdbias') if metrics else None
            crowding_value = metrics.get('crowding') if metrics else None
            amount_value = metrics.get('amount') if metrics else None
            adx_value = metrics.get('adx') if metrics else None

            # state显示逻辑：1显示"趋势"，-1显示"强趋势"
            if state_value is not None and not pd.isna(state_value):
                if state_value == 1:
                    state_display = "趋势"
                elif state_value == -1:
                    state_display = "强趋势"
                else:
                    state_display = self._format_metric_value(state_value, precision=None)
            else:
                state_display = "--"
            adx_display = self._format_metric_value(adx_value, precision=2)
            stdbias_display = self._format_metric_value(stdbias_value, precision=2)
            # 拥挤度转换为百分数显示，保留2位小数
            crowding_display = self._format_metric_value(crowding_value * 100 if crowding_value is not None and not pd.isna(crowding_value) else crowding_value, precision=2)
            if crowding_value is not None and not pd.isna(crowding_value):
                crowding_display = crowding_display + '%'

            # 成交额转换为亿元显示
            amount_display = self._format_metric_value(amount_value / 1e8 if amount_value is not None and not pd.isna(amount_value) else None, precision=2)

            code_item = QTableWidgetItem(code_text)
            code_item.setData(Qt.ItemDataRole.UserRole, code)
            code_item.setFlags(code_item.flags() & ~Qt.ItemFlag.ItemIsEditable)

            name_item = QTableWidgetItem(name_text)
            name_item.setData(Qt.ItemDataRole.UserRole, code)
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)

            # 计算涨跌幅
            change_value = self.calculate_daily_change(code)
            if change_value is not None and not pd.isna(change_value):
                change_display = f"{change_value:+.2f}%"
            else:
                change_display = "--"

            change_item = NumericTableWidgetItem(change_display)
            change_item.setFlags(change_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            change_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if change_value is not None and not pd.isna(change_value):
                try:
                    change_item.setData(Qt.ItemDataRole.UserRole, float(change_value))
                    # 设置颜色：正数红色，负数绿色
                    if change_value > 0:
                        change_item.setForeground(QColor(220, 38, 38))  # 红色
                    elif change_value < 0:
                        change_item.setForeground(QColor(22, 163, 74))  # 绿色
                except Exception:
                    pass

            amount_item = NumericTableWidgetItem(amount_display)
            amount_item.setFlags(amount_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            amount_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if amount_value is not None and not pd.isna(amount_value):
                try:
                    amount_item.setData(Qt.ItemDataRole.UserRole, float(amount_value))
                except Exception:
                    pass

            state_item = QTableWidgetItem(state_display)
            state_item.setFlags(state_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            state_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            adx_item = NumericTableWidgetItem(adx_display)
            adx_item.setFlags(adx_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            adx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if adx_value is not None and not pd.isna(adx_value):
                try:
                    adx_item.setData(Qt.ItemDataRole.UserRole, float(adx_value))
                except Exception:
                    pass

            stdbias_item = NumericTableWidgetItem(stdbias_display)
            stdbias_item.setFlags(stdbias_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            stdbias_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if stdbias_value is not None and not pd.isna(stdbias_value):
                try:
                    stdbias_item.setData(Qt.ItemDataRole.UserRole, float(stdbias_value))
                except Exception:
                    pass

            crowding_item = NumericTableWidgetItem(crowding_display)
            crowding_item.setFlags(crowding_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            crowding_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if crowding_value is not None and not pd.isna(crowding_value):
                try:
                    crowding_item.setData(Qt.ItemDataRole.UserRole, float(crowding_value))
                    # 设置颜色：高拥挤度警示
                    if crowding_value > 0.9:
                        crowding_item.setForeground(QColor(220, 38, 38))  # 红色
                    elif crowding_value > 0.8:
                        crowding_item.setForeground(QColor(234, 88, 12))  # 橙色
                except Exception:
                    pass

            self.middle_index_table_widget.setItem(row, 0, code_item)
            self.middle_index_table_widget.setItem(row, 1, name_item)
            self.middle_index_table_widget.setItem(row, 2, change_item)
            self.middle_index_table_widget.setItem(row, 3, amount_item)
            self.middle_index_table_widget.setItem(row, 4, crowding_item)
            self.middle_index_table_widget.setItem(row, 5, state_item)
            self.middle_index_table_widget.setItem(row, 6, adx_item)
            self.middle_index_table_widget.setItem(row, 7, stdbias_item)

        self.middle_index_table_widget.blockSignals(False)
        self.middle_index_table_widget.setSortingEnabled(True)
        self.middle_index_table_widget.sortItems(6, Qt.SortOrder.DescendingOrder)  # 默认按ADX降序排序

        target_row = None
        row_count = self.middle_index_table_widget.rowCount()
        if current_code:
            for row in range(row_count):
                item = self.middle_index_table_widget.item(row, 0)
                if item and item.data(Qt.ItemDataRole.UserRole) == current_code:
                    target_row = row
                    break
        if target_row is None and row_count > 0:
            target_row = 0

        if target_row is not None:
            self.middle_index_table_widget.selectRow(target_row)
            target_item = self.middle_index_table_widget.item(target_row, 0)
            if target_item is not None:
                self.middle_index_table_widget.scrollToItem(target_item, QAbstractItemView.ScrollHint.PositionAtCenter)

        self.middle_column_adjust_index_table_column_widths()

    def middle_column_adjust_index_table_column_widths(self):
        """调整中间列指数选择表格列宽"""
        table = self.middle_index_table_widget
        if table is None or table.columnCount() < 2:
            return

        try:
            table.resizeColumnToContents(0)
        except Exception:
            pass

        code_width = table.columnWidth(0)
        if code_width <= 0:
            code_width = 80

        name_width = max(int(code_width * 2), 120)
        table.setColumnWidth(1, name_width)

    def on_index_search_text_changed(self, text):
        """搜索框文本变化时过滤指数列表"""
        if not self.available_indices:
            return

        query = text.strip().lower()
        if not query:
            self.filtered_indices = list(self.available_indices)
        else:
            filtered = []
            for code, name in self.available_indices:
                if query in code.lower() or query in name.lower():
                    filtered.append((code, name))
            self.filtered_indices = filtered

        self.populate_index_table(self.filtered_indices)

    def on_index_selection_changed(self):
        """处理指数选择变更"""
        if self.index_table_widget is None:
            return

        selection_model = self.index_table_widget.selectionModel()
        if selection_model is None:
            return

        selected_rows = selection_model.selectedRows()
        if not selected_rows:
            self.selected_index_code = None
            return

        row_index = selected_rows[0].row()
        item = self.index_table_widget.item(row_index, 0)
        if item is None:
            return

        selected_code = item.data(Qt.ItemDataRole.UserRole)
        if not selected_code:
            self.selected_index_code = None
            return

        if selected_code == self.selected_index_code:
            return

        self.selected_index_code = selected_code
        self.refresh_index_charts()

    def middle_column_on_index_search_text_changed(self, text):
        """中间列搜索框文本变化时过滤指数列表"""
        if not self.middle_available_indices:
            return

        query = text.strip().lower()
        if not query:
            self.middle_filtered_indices = list(self.middle_available_indices)
        else:
            filtered = []
            for code, name in self.middle_available_indices:
                if query in code.lower() or query in name.lower():
                    filtered.append((code, name))
            self.middle_filtered_indices = filtered

        self.middle_column_populate_index_table(self.middle_filtered_indices)

    def middle_column_on_index_selection_changed(self):
        """处理中间列指数选择变更"""
        if self.middle_index_table_widget is None:
            return

        selection_model = self.middle_index_table_widget.selectionModel()
        if selection_model is None:
            return

        selected_rows = selection_model.selectedRows()
        if not selected_rows:
            self.middle_selected_index_code = None
            return

        row_index = selected_rows[0].row()
        item = self.middle_index_table_widget.item(row_index, 0)
        if item is None:
            return

        selected_code = item.data(Qt.ItemDataRole.UserRole)
        if not selected_code:
            self.middle_selected_index_code = None
            return

        if selected_code == self.middle_selected_index_code:
            return

        self.middle_selected_index_code = selected_code
        self.middle_column_refresh_index_charts()

    def refresh_index_charts(self):
        """更新指数图表"""
        if not self.index_chart_widgets:
            return

        if not self.selected_index_code:
            self.current_index_display_name = None
            self.current_index_recent_data = None
            self.current_index_metrics = None
            self.clear_index_charts("请选择指数以查看图表")
            return

        df = self.load_index_dataframe(self.selected_index_code)
        if df is None or df.empty:
            self.current_index_display_name = None
            self.current_index_recent_data = None
            self.current_index_metrics = None
            self.clear_index_charts("未能加载指数数据")
            return

        recent_data = df.tail(252).copy()
        if recent_data.empty:
            self.current_index_display_name = None
            self.current_index_recent_data = None
            self.current_index_metrics = None
            self.clear_index_charts("指数数据不足")
            return

        index_name = self.get_index_display_name(self.selected_index_code)
        metrics = self.load_index_indicator_metrics(self.selected_index_code)

        self.current_index_display_name = index_name
        self.current_index_recent_data = recent_data
        self.current_index_metrics = metrics

        self.render_index_main_chart(recent_data, index_name)
        self.render_index_change_chart(recent_data, index_name)
        self.render_index_volume_chart(recent_data, index_name)


    def clear_index_charts(self, message="请选择指数以查看图表"):
        """清空指数图表并展示占位信息"""
        self.current_index_metrics = None
        for config in self.index_chart_configs:
            key = config['key']
            figure = self.index_chart_figures.get(key)
            canvas = self.index_chart_canvases.get(key)
            container = self.index_chart_widgets.get(key)
            if figure is not None:
                figure.clear()
            if canvas is not None:
                canvas.draw_idle()
            self.index_chart_plot_data.pop(key, None)
            self.update_index_zoom_button(key, False)
            if container is not None:
                placeholder = getattr(container, 'placeholder_label', None)
                if placeholder is not None:
                    placeholder.setText(message)
                    placeholder.show()
                base_title = getattr(container, 'base_title', None)
                title_label = getattr(container, 'title_label', None)
                if base_title and title_label is not None:
                    title_label.setText(base_title)

    def middle_column_refresh_index_charts(self):
        """更新中间列指数图表"""
        if not self.middle_index_chart_widgets:
            return

        if not self.middle_selected_index_code:
            self.middle_current_index_display_name = None
            self.middle_current_index_recent_data = None
            self.middle_current_index_metrics = None
            self.middle_column_clear_index_charts("请选择指数以查看图表")
            return

        df = self.load_index_dataframe(self.middle_selected_index_code)
        if df is None or df.empty:
            self.middle_current_index_display_name = None
            self.middle_current_index_recent_data = None
            self.middle_current_index_metrics = None
            self.middle_column_clear_index_charts("未能加载指数数据")
            return

        recent_data = df.tail(252).copy()
        if recent_data.empty:
            self.middle_current_index_display_name = None
            self.middle_current_index_recent_data = None
            self.middle_current_index_metrics = None
            self.middle_column_clear_index_charts("指数数据不足")
            return

        # 从中间列的指数列表中获取名称
        index_name = self.middle_selected_index_code
        for code, name in self.middle_available_indices:
            if code == self.middle_selected_index_code:
                index_name = name
                break

        metrics = self.load_index_indicator_metrics(self.middle_selected_index_code)

        self.middle_current_index_display_name = index_name
        self.middle_current_index_recent_data = recent_data
        self.middle_current_index_metrics = metrics

        self.middle_column_render_index_main_chart(recent_data, index_name)
        self.middle_column_render_index_change_chart(recent_data, index_name)
        self.middle_column_render_index_volume_chart(recent_data, index_name)

    def middle_column_clear_index_charts(self, message="请选择指数以查看图表"):
        """清空中间列指数图表并展示占位信息"""
        self.middle_current_index_metrics = None
        for config in self.middle_index_chart_configs:
            key = config['key']
            figure = self.middle_index_chart_figures.get(key)
            canvas = self.middle_index_chart_canvases.get(key)
            container = self.middle_index_chart_widgets.get(key)
            if figure is not None:
                figure.clear()
            if canvas is not None:
                canvas.draw_idle()
            self.middle_index_chart_plot_data.pop(key, None)
            self.middle_column_update_index_zoom_button(key, False)
            if container is not None:
                placeholder = getattr(container, 'placeholder_label', None)
                if placeholder is not None:
                    placeholder.setText(message)
                    placeholder.show()
                base_title = getattr(container, 'base_title', None)
                title_label = getattr(container, 'title_label', None)
                if base_title and title_label is not None:
                    title_label.setText(base_title)

    def load_index_dataframe(self, index_code):
        """加载并缓存指定指数的数据"""
        if not index_code or not self.index_data_dir or not os.path.exists(self.index_data_dir):
            return None

        if index_code in self.index_data_cache:
            return self.index_data_cache[index_code]

        from pathlib import Path
        base_path = Path(self.index_data_dir)
        pattern = f"{index_code}-*.csv"
        candidates = sorted([p for p in base_path.glob(pattern) if '收益率' not in p.stem])
        if not candidates:
            candidates = sorted(base_path.glob(pattern))
        if not candidates:
            print(f"[WARN] 未找到指数数据文件: {index_code}")
            return None

        file_path = candidates[0]
        try:
            df = pd.read_csv(file_path)
        except Exception as e:
            print(f"[ERROR] 读取指数数据失败 {file_path}: {e}")
            return None

        if 'date' not in df.columns:
            print(f"[WARN] 指数数据缺少date列: {file_path}")
            return None

        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['date'])
        df = df.sort_values('date')
        df.set_index('date', inplace=True)

        self.index_data_cache[index_code] = df
        return df


    def load_index_indicator_metrics(self, index_code):
        """加载指数指标（position/state/stdbias）"""
        if not index_code:
            return {}

        if index_code in self.index_indicator_cache:
            return self.index_indicator_cache[index_code]

        indicator_dir = getattr(self, 'index_indicator_dir', None)
        if not indicator_dir or not os.path.exists(indicator_dir):
            self.index_indicator_cache[index_code] = {}
            return {}

        from pathlib import Path
        base_path = Path(indicator_dir)
        pattern = f"{index_code}-*_indicators.csv"
        candidates = sorted([p for p in base_path.glob(pattern) if '收益率' not in p.stem])
        if not candidates:
            candidates = sorted(base_path.glob(pattern))
        if not candidates:
            self.index_indicator_cache[index_code] = {}
            return {}

        file_path = candidates[0]
        metrics = {}
        try:
            df = pd.read_csv(file_path)
        except Exception as exc:
            print(f"[WARN] 读取指数指标失败 {file_path}: {exc}")
            self.index_indicator_cache[index_code] = metrics
            return metrics

        if 'date' not in df.columns:
            self.index_indicator_cache[index_code] = metrics
            return metrics

        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['date'])
        if df.empty:
            self.index_indicator_cache[index_code] = metrics
            return metrics

        df = df.sort_values('date')
        latest = df.iloc[-1]
        metrics = {
            'position': self._extract_indicator_value(latest, ['position', 'POSITION']),
            'state': self._extract_indicator_value(latest, ['state', 'STATE']),
            'stdbias': self._extract_indicator_value(latest, ['stdbias', 'STDBIAS']),
            'crowding': self._extract_indicator_value(latest, ['crowding', 'CROWDING']),
            'pct_change': self._extract_indicator_value(latest, ['pct_change', 'PCT_CHANGE']),
            'amount': self._extract_indicator_value(latest, ['amount', 'AMOUNT']),
            'adx': self._extract_indicator_value(latest, ['ADX', 'adx']),
        }

        self.index_indicator_cache[index_code] = metrics
        return metrics

    def load_index_crowding_series(self, index_code):
        """加载指数拥挤度历史序列"""
        if not index_code:
            return None

        indicator_dir = getattr(self, 'index_indicator_dir', None)
        if not indicator_dir or not os.path.exists(indicator_dir):
            return None

        from pathlib import Path
        base_path = Path(indicator_dir)
        pattern = f"{index_code}-*_indicators.csv"
        candidates = sorted([p for p in base_path.glob(pattern) if '收益率' not in p.stem])
        if not candidates:
            candidates = sorted(base_path.glob(pattern))
        if not candidates:
            return None

        file_path = candidates[0]
        try:
            df = pd.read_csv(file_path)
        except Exception as exc:
            print(f"[WARN] 读取指数指标失败 {file_path}: {exc}")
            return None

        if 'date' not in df.columns:
            return None

        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['date'])
        if df.empty:
            return None

        df = df.sort_values('date')
        df = df.set_index('date')

        # 提取拥挤度列
        crowding_col = None
        for col in ['crowding', 'CROWDING', 'Crowding']:
            if col in df.columns:
                crowding_col = col
                break

        if crowding_col is None:
            return None

        crowding_series = df[crowding_col].copy()
        crowding_series.name = '拥挤度'

        return crowding_series

    def _extract_indicator_value(self, row, keys):
        for key in keys:
            if key in row.index:
                value = row[key]
                if isinstance(value, str):
                    value = value.strip()
                return value
        return None

    def _format_metric_value(self, value, precision=2):
        if value is None or pd.isna(value):
            return '--'

        if isinstance(value, (int, np.integer)):
            return str(int(value))

        if isinstance(value, (float, np.floating)):
            if precision is None or float(value).is_integer():
                return str(int(round(float(value))))
            return f"{float(value):.{precision}f}"

        return str(value)

    def calculate_daily_change(self, index_code):
        """从processed_data获取计算好的涨跌幅（%）"""
        try:
            # 从processed_data读取PCT_CHANGE
            metrics = self.load_index_indicator_metrics(index_code)
            pct_change = metrics.get('pct_change')

            if pct_change is not None and not pd.isna(pct_change):
                return pct_change

            return None

        except Exception as e:
            print(f"[WARN] 获取涨跌幅失败 {index_code}: {e}")
            return None

    def compose_index_metrics_text(self, metrics, separator=' | '):
        if not metrics:
            return ''

        parts = []
        for label, key, precision in (('Pos', 'position', 2), ('State', 'state', None), ('StdBias', 'stdbias', 2)):
            formatted = self._format_metric_value(metrics.get(key), precision=precision)
            parts.append(f"{label}: {formatted}")
        return separator.join(parts)

    def get_index_display_name(self, index_code):
        """根据指数代码获取名称"""
        for code, name in self.available_indices:
            if code == index_code:
                return name
        return index_code


    def render_index_main_chart(self, data, index_name):
        figure = self.index_chart_figures.get('main')
        canvas = self.index_chart_canvases.get('main')
        container = self.index_chart_widgets.get('main')
        if not figure or not canvas or not container:
            return

        self.update_index_zoom_button('main', False)

        figure.clear()
        ax = figure.add_subplot(111)

        close_series = data.get('close')
        if close_series is not None:
            close_series = close_series.dropna()
        if close_series is None or close_series.empty:
            self.index_chart_plot_data.pop('main', None)
            placeholder = getattr(container, 'placeholder_label', None)
            if placeholder is not None:
                placeholder.setText('收盘价数据缺失')
                placeholder.show()
            title_label = getattr(container, 'title_label', None)
            base_title = getattr(container, 'base_title', None)
            if title_label is not None and base_title:
                title_label.setText(f'{base_title}（{index_name}）')
            canvas.draw_idle()
            return

        # 使用数值索引绘图，确保X轴只显示交易日
        x_positions = range(len(close_series))
        ax.plot(x_positions, close_series.values, color='#1E88E5', linewidth=1.6, label='收盘价')

        ma20_series = close_series.rolling(window=20).mean().dropna()
        if not ma20_series.empty:
            # MA20的X轴位置需要对齐到原始数据
            ma20_start_idx = len(close_series) - len(ma20_series)
            ma20_x_positions = range(ma20_start_idx, len(close_series))
            ax.plot(ma20_x_positions, ma20_series.values, color='#FB8C00', linewidth=1.2, linestyle='--', label='MA20')

        latest_date = close_series.index[-1]
        latest_value = close_series.iloc[-1]
        latest_x = len(close_series) - 1
        self.annotate_latest_point(ax, latest_x, latest_value, f'{latest_value:.2f}')

        ax.set_ylabel('指数点位')
        ax.set_title(f'{index_name} - 收盘价走势', fontsize=10, pad=8)
        ax.grid(True, alpha=0.2)
        ax.legend(loc='upper left', fontsize=8)
        self.format_index_chart_dates(ax, close_series.index)

        figure.tight_layout()
        canvas.draw_idle()

        placeholder = getattr(container, 'placeholder_label', None)
        if placeholder is not None:
            placeholder.hide()

        title_label = getattr(container, 'title_label', None)
        base_title = getattr(container, 'base_title', None)
        if title_label is not None and base_title:
            title_label.setText(f'{base_title}（{index_name}）')

        plot_payload = {
            '收盘价': {
                'x': range(len(close_series)),
                'y': close_series.values,
                'color': '#1E88E5',
                'linewidth': 1.6,
                'ylabel': '指数点位',
                'current_point': (latest_x, latest_value),
                'annotation': f'{latest_value:.2f}',
            }
        }
        if not ma20_series.empty:
            ma20_start_idx = len(close_series) - len(ma20_series)
            plot_payload['MA20'] = {
                'x': range(ma20_start_idx, len(close_series)),
                'y': ma20_series.values,
                'color': '#FB8C00',
                'linewidth': 1.2,
            }

        self.index_chart_plot_data['main'] = plot_payload
        self.update_index_zoom_button('main', True)
        self._update_index_zoom_tooltip('main', index_name)

    def middle_column_render_index_main_chart(self, data, index_name):
        figure = self.middle_index_chart_figures.get('main')
        canvas = self.middle_index_chart_canvases.get('main')
        container = self.middle_index_chart_widgets.get('main')
        if not figure or not canvas or not container:
            return

        self.middle_column_update_index_zoom_button('main', False)

        figure.clear()
        ax = figure.add_subplot(111)

        close_series = data.get('close')
        if close_series is not None:
            close_series = close_series.dropna()
        if close_series is None or close_series.empty:
            self.middle_index_chart_plot_data.pop('main', None)
            placeholder = getattr(container, 'placeholder_label', None)
            if placeholder is not None:
                placeholder.setText('收盘价数据缺失')
                placeholder.show()
            title_label = getattr(container, 'title_label', None)
            base_title = getattr(container, 'base_title', None)
            if title_label is not None and base_title:
                title_label.setText(f'{base_title}（{index_name}）')
            canvas.draw_idle()
            return

        # 使用数值索引绘图，确保X轴只显示交易日
        x_positions = range(len(close_series))
        ax.plot(x_positions, close_series.values, color='#1E88E5', linewidth=1.6, label='收盘价')

        ma20_series = close_series.rolling(window=20).mean().dropna()
        if not ma20_series.empty:
            # MA20的X轴位置需要对齐到原始数据
            ma20_start_idx = len(close_series) - len(ma20_series)
            ma20_x_positions = range(ma20_start_idx, len(close_series))
            ax.plot(ma20_x_positions, ma20_series.values, color='#FB8C00', linewidth=1.2, linestyle='--', label='MA20')

        latest_date = close_series.index[-1]
        latest_value = close_series.iloc[-1]
        latest_x = len(close_series) - 1
        self.annotate_latest_point(ax, latest_x, latest_value, f'{latest_value:.2f}')

        ax.set_ylabel('指数点位')
        ax.set_title(f'{index_name} - 收盘价走势', fontsize=10, pad=8)
        ax.grid(True, alpha=0.2)
        ax.legend(loc='upper left', fontsize=8)
        self.format_index_chart_dates(ax, close_series.index)

        figure.tight_layout()
        canvas.draw_idle()

        placeholder = getattr(container, 'placeholder_label', None)
        if placeholder is not None:
            placeholder.hide()

        title_label = getattr(container, 'title_label', None)
        base_title = getattr(container, 'base_title', None)
        if title_label is not None and base_title:
            title_label.setText(f'{base_title}（{index_name}）')

        plot_payload = {
            '收盘价': {
                'x': range(len(close_series)),
                'y': close_series.values,
                'color': '#1E88E5',
                'linewidth': 1.6,
                'ylabel': '指数点位',
                'current_point': (latest_x, latest_value),
                'annotation': f'{latest_value:.2f}',
            }
        }
        if not ma20_series.empty:
            ma20_start_idx = len(close_series) - len(ma20_series)
            plot_payload['MA20'] = {
                'x': range(ma20_start_idx, len(close_series)),
                'y': ma20_series.values,
                'color': '#FB8C00',
                'linewidth': 1.2,
            }

        self.middle_index_chart_plot_data['main'] = plot_payload
        self.middle_column_update_index_zoom_button('main', True)
        self.middle_column__update_index_zoom_tooltip('main', index_name)

    def render_index_change_chart(self, data, index_name):
        figure = self.index_chart_figures.get('indicator1')
        canvas = self.index_chart_canvases.get('indicator1')
        container = self.index_chart_widgets.get('indicator1')
        if not figure or not canvas or not container:
            return

        self.update_index_zoom_button('indicator1', False)

        figure.clear()
        ax = figure.add_subplot(111)

        # 加载拥挤度历史序列
        crowding_series = None
        if self.selected_index_code:
            crowding_series = self.load_index_crowding_series(self.selected_index_code)
            if crowding_series is not None:
                # 只取最近252天的数据（与data的长度匹配）
                crowding_series = crowding_series.tail(252).dropna()

        if crowding_series is None or crowding_series.empty:
            self.index_chart_plot_data.pop('indicator1', None)
            placeholder = getattr(container, 'placeholder_label', None)
            if placeholder is not None:
                placeholder.setText('拥挤度指标数据缺失')
                placeholder.show()
            title_label = getattr(container, 'title_label', None)
            base_title = getattr(container, 'base_title', None)
            if title_label is not None and base_title:
                title_label.setText(base_title)
            canvas.draw_idle()
            return

        label = '拥挤度(%)'
        unit = '%'

        # 使用数值索引绘图，确保X轴只显示交易日，转换为百分比
        x_positions = range(len(crowding_series))
        crowding_pct = crowding_series.values * 100  # 转换为百分比
        ax.plot(x_positions, crowding_pct, color='#3B82F6', linewidth=2.0, label='拥挤度')

        # 添加拥挤度警戒线（百分比）
        ax.axhline(80, color='#F59E0B', linewidth=1.0, linestyle='--', alpha=0.5, label='警戒线 80%')
        ax.axhline(90, color='#DC2626', linewidth=1.0, linestyle='--', alpha=0.5, label='高风险线 90%')

        # 填充不同区域的背景色（百分比）
        ax.fill_between(x_positions, 0, 80, color='#10B981', alpha=0.1)  # 低拥挤度区域
        ax.fill_between(x_positions, 80, 90, color='#F59E0B', alpha=0.1)  # 警戒区域
        ax.fill_between(x_positions, 90, 100, color='#DC2626', alpha=0.1)  # 高风险区域

        latest_date = crowding_series.index[-1]
        latest_value = crowding_series.iloc[-1]
        latest_x = len(crowding_series) - 1
        display_value = f'{latest_value * 100:.2f}%'
        self.annotate_latest_point(ax, latest_x, latest_value * 100, display_value)

        ax.set_ylabel(f'{label}')
        ax.set_title(f'{index_name} - 日度{label}', fontsize=10, pad=8)
        ax.grid(True, axis='y', alpha=0.2)
        ax.legend(loc='upper left', fontsize=8)
        self.format_index_chart_dates(ax, crowding_series.index)

        figure.tight_layout()
        canvas.draw_idle()

        placeholder = getattr(container, 'placeholder_label', None)
        if placeholder is not None:
            placeholder.hide()

        title_label = getattr(container, 'title_label', None)
        base_title = getattr(container, 'base_title', None)
        if title_label is not None and base_title:
            title_label.setText(f'{base_title}（{index_name}）')

        plot_payload = {
            label: {
                'x': range(len(crowding_series)),
                'y': crowding_series.values * 100,  # 百分比
                'color': '#3B82F6',
                'bar': False,
                'ylabel': f'{label}',
                'current_point': (latest_x, latest_value * 100),
                'annotation': display_value,
            }
        }

        self.index_chart_plot_data['indicator1'] = plot_payload
        self.update_index_zoom_button('indicator1', True)
        self._update_index_zoom_tooltip('indicator1', index_name)

    def middle_column_render_index_change_chart(self, data, index_name):
        figure = self.middle_index_chart_figures.get('indicator1')
        canvas = self.middle_index_chart_canvases.get('indicator1')
        container = self.middle_index_chart_widgets.get('indicator1')
        if not figure or not canvas or not container:
            return

        self.middle_column_update_index_zoom_button('indicator1', False)

        figure.clear()
        ax = figure.add_subplot(111)

        # 加载拥挤度历史序列
        crowding_series = None
        if self.middle_selected_index_code:
            crowding_series = self.load_index_crowding_series(self.middle_selected_index_code)
            if crowding_series is not None:
                # 只取最近252天的数据（与data的长度匹配）
                crowding_series = crowding_series.tail(252).dropna()

        if crowding_series is None or crowding_series.empty:
            self.middle_index_chart_plot_data.pop('indicator1', None)
            placeholder = getattr(container, 'placeholder_label', None)
            if placeholder is not None:
                placeholder.setText('拥挤度指标数据缺失')
                placeholder.show()
            title_label = getattr(container, 'title_label', None)
            base_title = getattr(container, 'base_title', None)
            if title_label is not None and base_title:
                title_label.setText(base_title)
            canvas.draw_idle()
            return

        label = '拥挤度(%)'
        unit = '%'

        # 使用数值索引绘图，确保X轴只显示交易日，转换为百分比
        x_positions = range(len(crowding_series))
        crowding_pct = crowding_series.values * 100  # 转换为百分比
        ax.plot(x_positions, crowding_pct, color='#3B82F6', linewidth=2.0, label='拥挤度')

        # 添加拥挤度警戒线（百分比）
        ax.axhline(80, color='#F59E0B', linewidth=1.0, linestyle='--', alpha=0.5, label='警戒线 80%')
        ax.axhline(90, color='#DC2626', linewidth=1.0, linestyle='--', alpha=0.5, label='高风险线 90%')

        # 填充不同区域的背景色（百分比）
        ax.fill_between(x_positions, 0, 80, color='#10B981', alpha=0.1)  # 低拥挤度区域
        ax.fill_between(x_positions, 80, 90, color='#F59E0B', alpha=0.1)  # 警戒区域
        ax.fill_between(x_positions, 90, 100, color='#DC2626', alpha=0.1)  # 高风险区域

        latest_date = crowding_series.index[-1]
        latest_value = crowding_series.iloc[-1]
        latest_x = len(crowding_series) - 1
        display_value = f'{latest_value * 100:.2f}%'
        self.annotate_latest_point(ax, latest_x, latest_value * 100, display_value)

        ax.set_ylabel(f'{label}')
        ax.set_title(f'{index_name} - 日度{label}', fontsize=10, pad=8)
        ax.grid(True, axis='y', alpha=0.2)
        ax.legend(loc='upper left', fontsize=8)
        self.format_index_chart_dates(ax, crowding_series.index)

        figure.tight_layout()
        canvas.draw_idle()

        placeholder = getattr(container, 'placeholder_label', None)
        if placeholder is not None:
            placeholder.hide()

        title_label = getattr(container, 'title_label', None)
        base_title = getattr(container, 'base_title', None)
        if title_label is not None and base_title:
            title_label.setText(f'{base_title}（{index_name}）')

        plot_payload = {
            label: {
                'x': range(len(crowding_series)),
                'y': crowding_series.values * 100,  # 百分比
                'color': '#3B82F6',
                'bar': False,
                'ylabel': f'{label}',
                'current_point': (latest_x, latest_value * 100),
                'annotation': display_value,
            }
        }

        self.middle_index_chart_plot_data['indicator1'] = plot_payload
        self.middle_column_update_index_zoom_button('indicator1', True)
        self.middle_column__update_index_zoom_tooltip('indicator1', index_name)


    def render_index_volume_chart(self, data, index_name):
        figure = self.index_chart_figures.get('indicator2')
        canvas = self.index_chart_canvases.get('indicator2')
        container = self.index_chart_widgets.get('indicator2')
        if not figure or not canvas or not container:
            return

        self.update_index_zoom_button('indicator2', False)

        figure.clear()
        ax = figure.add_subplot(111)

        unit = None
        volume_series = None
        if 'amount' in data.columns:
            volume_series = data['amount'].dropna() / 1e8
            unit = '成交额 (亿元)'
        elif 'volume' in data.columns:
            volume_series = data['volume'].dropna() / 1e6
            unit = '成交量 (百万手)'

        if volume_series is None or volume_series.empty:
            self.index_chart_plot_data.pop('indicator2', None)
            placeholder = getattr(container, 'placeholder_label', None)
            if placeholder is not None:
                placeholder.setText('成交量数据缺失')
                placeholder.show()
            title_label = getattr(container, 'title_label', None)
            base_title = getattr(container, 'base_title', None)
            if title_label is not None and base_title:
                title_label.setText(base_title)
            canvas.draw_idle()
            return

        # 使用数值索引绘图，确保X轴只显示交易日
        x_positions = range(len(volume_series))
        ax.bar(x_positions, volume_series.values, color='#8E24AA', width=0.8, alpha=0.8)

        latest_date = volume_series.index[-1]
        latest_value = volume_series.iloc[-1]
        latest_x = len(volume_series) - 1
        self.annotate_latest_point(ax, latest_x, latest_value, f'{latest_value:.2f}')

        ax.set_ylabel(unit)
        ax.set_title(f'{index_name} - 成交趋势', fontsize=10, pad=8)
        ax.grid(True, axis='y', alpha=0.2)
        self.format_index_chart_dates(ax, volume_series.index)

        figure.tight_layout()
        canvas.draw_idle()

        placeholder = getattr(container, 'placeholder_label', None)
        if placeholder is not None:
            placeholder.hide()

        title_label = getattr(container, 'title_label', None)
        base_title = getattr(container, 'base_title', None)
        if title_label is not None and base_title:
            title_label.setText(f'{base_title}（{index_name}）')

        plot_payload = {
            unit: {
                'x': range(len(volume_series)),
                'y': volume_series.values,
                'color': '#8E24AA',
                'bar': True,
                'ylabel': unit,
                'current_point': (latest_x, latest_value),
                'annotation': f'{latest_value:.2f}',
            }
        }

        self.index_chart_plot_data['indicator2'] = plot_payload
        self.update_index_zoom_button('indicator2', True)
        self._update_index_zoom_tooltip('indicator2', index_name)

    def middle_column_render_index_volume_chart(self, data, index_name):
        figure = self.middle_index_chart_figures.get('indicator2')
        canvas = self.middle_index_chart_canvases.get('indicator2')
        container = self.middle_index_chart_widgets.get('indicator2')
        if not figure or not canvas or not container:
            return

        self.middle_column_update_index_zoom_button('indicator2', False)

        figure.clear()
        ax = figure.add_subplot(111)

        unit = None
        volume_series = None
        if 'amount' in data.columns:
            volume_series = data['amount'].dropna() / 1e8
            unit = '成交额 (亿元)'
        elif 'volume' in data.columns:
            volume_series = data['volume'].dropna() / 1e6
            unit = '成交量 (百万手)'

        if volume_series is None or volume_series.empty:
            self.middle_index_chart_plot_data.pop('indicator2', None)
            placeholder = getattr(container, 'placeholder_label', None)
            if placeholder is not None:
                placeholder.setText('成交量数据缺失')
                placeholder.show()
            title_label = getattr(container, 'title_label', None)
            base_title = getattr(container, 'base_title', None)
            if title_label is not None and base_title:
                title_label.setText(base_title)
            canvas.draw_idle()
            return

        # 使用数值索引绘图，确保X轴只显示交易日
        x_positions = range(len(volume_series))
        ax.bar(x_positions, volume_series.values, color='#8E24AA', width=0.8, alpha=0.8)

        latest_date = volume_series.index[-1]
        latest_value = volume_series.iloc[-1]
        latest_x = len(volume_series) - 1
        self.annotate_latest_point(ax, latest_x, latest_value, f'{latest_value:.2f}')

        ax.set_ylabel(unit)
        ax.set_title(f'{index_name} - 成交趋势', fontsize=10, pad=8)
        ax.grid(True, axis='y', alpha=0.2)
        self.format_index_chart_dates(ax, volume_series.index)

        figure.tight_layout()
        canvas.draw_idle()

        placeholder = getattr(container, 'placeholder_label', None)
        if placeholder is not None:
            placeholder.hide()

        title_label = getattr(container, 'title_label', None)
        base_title = getattr(container, 'base_title', None)
        if title_label is not None and base_title:
            title_label.setText(f'{base_title}（{index_name}）')

        plot_payload = {
            unit: {
                'x': range(len(volume_series)),
                'y': volume_series.values,
                'color': '#8E24AA',
                'bar': True,
                'ylabel': unit,
                'current_point': (latest_x, latest_value),
                'annotation': f'{latest_value:.2f}',
            }
        }

        self.middle_index_chart_plot_data['indicator2'] = plot_payload
        self.middle_column_update_index_zoom_button('indicator2', True)
        self.middle_column__update_index_zoom_tooltip('indicator2', index_name)


    def format_index_chart_dates(self, ax, index):
        """格式化X轴，只显示交易日（不显示休息日）"""
        try:
            if len(index) == 0:
                return
            import pandas as pd
            if isinstance(index, pd.DatetimeIndex):
                # 计算合适的刻度间隔，避免标签过密
                n_points = len(index)
                if n_points <= 30:
                    interval = 5  # 少于30个点，每5个显示一个
                elif n_points <= 60:
                    interval = 10  # 30-60个点，每10个显示一个
                elif n_points <= 120:
                    interval = 20  # 60-120个点，每20个显示一个
                else:
                    interval = 30  # 超过120个点，每30个显示一个

                # 生成刻度位置和标签
                tick_positions = list(range(0, n_points, interval))
                if tick_positions and tick_positions[-1] != n_points - 1:
                    tick_positions.append(n_points - 1)  # 确保最后一个点也显示

                tick_labels = [index[i].strftime('%Y-%m-%d') for i in tick_positions]

                # 设置刻度
                ax.set_xticks(tick_positions)
                ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=8)
        except Exception as e:
            print(f"[WARN] 格式化指数图表日期轴失败: {e}")


    def annotate_latest_point(self, ax, x_value, y_value, text):
        try:
            ax.scatter([x_value], [y_value], color='#D32F2F', s=30, zorder=5)
            ax.annotate(
                text,
                xy=(x_value, y_value),
                xytext=(0, 8),
                textcoords='offset points',
                ha='center',
                color='#D32F2F',
                fontsize=8,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7)
            )
        except Exception as e:
            print(f"[WARN] 标注指数最新数值失败: {e}")


    def update_index_zoom_button(self, key, enabled):
        button = self.index_chart_zoom_buttons.get(key)
        if button is None:
            return
        button.setEnabled(enabled)
        if not enabled:
            button.setToolTip("暂无可放大的数据")

        # 同步更新导出按钮状态（仅对副图）
        if key in ['indicator1', 'indicator2']:
            export_button = self.index_chart_export_buttons.get(key)
            if export_button is not None:
                export_button.setEnabled(enabled)
                if not enabled:
                    export_button.setToolTip("暂无可导出的数据")
                else:
                    export_button.setToolTip("导出数据")

    def middle_column_update_index_zoom_button(self, key, enabled):
        button = self.middle_index_chart_zoom_buttons.get(key)
        if button is None:
            return
        button.setEnabled(enabled)
        if not enabled:
            button.setToolTip("暂无可放大的数据")

        # 同步更新导出按钮状态（仅对副图）
        if key in ['indicator1', 'indicator2']:
            export_button = self.middle_index_chart_export_buttons.get(key)
            if export_button is not None:
                export_button.setEnabled(enabled)
                if not enabled:
                    export_button.setToolTip("暂无可导出的数据")
                else:
                    export_button.setToolTip("导出数据")


    def _update_index_zoom_tooltip(self, key, index_name):
        button = self.index_chart_zoom_buttons.get(key)
        if button is None:
            return
        config_title = self.index_chart_config_map.get(key, {}).get('title', key)
        button.setToolTip(f"放大查看 {index_name} {config_title}")

    def middle_column__update_index_zoom_tooltip(self, key, index_name):
        button = self.middle_index_chart_zoom_buttons.get(key)
        if button is None:
            return
        config_title = self.index_chart_config_map.get(key, {}).get('title', key)
        button.setToolTip(f"放大查看 {index_name} {config_title}")


    def build_index_full_3charts_data(self, index_code):
        """构建第三列指数的3个图表全量数据（2010年至今）"""
        if not index_code:
            return None

        # 加载指数完整数据（不限于252天）
        df = self.load_index_dataframe(index_code)
        if df is None or df.empty:
            print(f"[WARN] 无法加载指数数据: {index_code}")
            return None

        # 过滤2010年至今的数据
        start_date = pd.Timestamp('2010-01-01')
        df = df[df.index >= start_date]
        if df.empty:
            print(f"[WARN] 2010年至今无数据: {index_code}")
            return None

        # 加载拥挤度完整数据
        crowding_full = self.load_index_crowding_series(index_code)
        if crowding_full is not None:
            crowding_full = crowding_full[crowding_full.index >= start_date]

        index_name = self.get_index_display_name(index_code)

        charts_data = {}

        # 主图：收盘价 + MA20（使用数值索引代替日期索引，避免显示非交易日）
        close_series = df.get('close')
        if close_series is not None:
            close_series = close_series.dropna()
            if not close_series.empty:
                main_data = {
                    '收盘价': {
                        'x': list(range(len(close_series))),
                        'y': close_series.values,
                        'color': '#1E88E5',
                        'linewidth': 1.6,
                        'ylabel': '指数点位',
                        'current_point': (len(close_series) - 1, close_series.iloc[-1]),
                        'annotation': f'{close_series.iloc[-1]:.2f}',
                        'date_index': close_series.index
                    }
                }

                # 添加MA20（需要对齐起始位置）
                ma20_series = close_series.rolling(window=20).mean().dropna()
                if not ma20_series.empty:
                    ma20_start_idx = len(close_series) - len(ma20_series)
                    main_data['MA20'] = {
                        'x': list(range(ma20_start_idx, len(close_series))),
                        'y': ma20_series.values,
                        'color': '#FB8C00',
                        'linewidth': 1.2,
                        'linestyle': '--',
                        'ylabel': '指数点位'
                    }

                charts_data['main'] = {
                    'title': f'{index_name} - 收盘价走势',
                    'data': main_data,
                    'date_index': close_series.index
                }

        # 副图1：拥挤度
        if crowding_full is not None and not crowding_full.empty:
            crowding_full = crowding_full.dropna()
            if not crowding_full.empty:
                charts_data['sub1'] = {
                    'title': f'{index_name} - 拥挤度',
                    'data': {
                        '拥挤度(%)': {
                            'x': list(range(len(crowding_full))),
                            'y': crowding_full.values * 100,  # 百分比
                            'color': '#3B82F6',
                            'linewidth': 2.0,
                            'ylabel': '拥挤度(%)',
                            'current_point': (len(crowding_full) - 1, crowding_full.iloc[-1] * 100),
                            'annotation': f'{crowding_full.iloc[-1] * 100:.2f}%',
                            'date_index': crowding_full.index
                        }
                    },
                    'date_index': crowding_full.index
                }

        # 副图2：成交量
        volume_series = df.get('volume')
        if volume_series is not None:
            volume_series = volume_series.dropna()
            if not volume_series.empty:
                charts_data['sub2'] = {
                    'title': f'{index_name} - 成交量',
                    'data': {
                        '成交量': {
                            'x': list(range(len(volume_series))),
                            'y': volume_series.values,
                            'color': '#9C27B0',
                            'linewidth': 1.2,
                            'ylabel': '成交量',
                            'bar': True,
                            'current_point': (len(volume_series) - 1, volume_series.iloc[-1]),
                            'annotation': f'{volume_series.iloc[-1]:.0f}',
                            'date_index': volume_series.index
                        }
                    },
                    'date_index': volume_series.index
                }

        return charts_data if charts_data else None

    def show_index_chart_window(self, chart_key):
        """显示第三列指数图表放大窗口（多图联动）"""
        if not self.selected_index_code:
            print("[INFO] 未选择指数")
            return

        # 收集3个图表的全量数据
        charts_data = self.build_index_full_3charts_data(self.selected_index_code)
        if not charts_data:
            print(f"[INFO] 指数 {self.selected_index_code} 暂无可放大数据")
            return

        index_name = self.current_index_display_name or self.get_index_display_name(self.selected_index_code or '')
        window_title = f"{index_name} - 指数图表"

        try:
            window = MultiChartWindow(window_title, charts_data, self)
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            window.destroyed.connect(lambda _=None, w=window: self._cleanup_chart_window(w))
            window.show()
            self.open_chart_windows.append(window)
        except Exception as e:
            import traceback
            print(f"[ERROR] 显示指数图表放大窗口失败: {e}")
            print(traceback.format_exc())

    def export_index_chart_data(self, chart_key):
        """导出第三列副图数据（包含主图收盘价和副图数据）"""
        if not self.selected_index_code:
            print("[INFO] 未选择指数")
            return

        # 映射chart_key到数据key
        key_mapping = {
            'indicator1': 'sub1',
            'indicator2': 'sub2'
        }

        data_key = key_mapping.get(chart_key)
        if not data_key:
            print(f"[ERROR] 无效的图表键: {chart_key}")
            return

        # 获取全量数据
        charts_data = self.build_index_full_3charts_data(self.selected_index_code)
        if not charts_data:
            print(f"[INFO] 指数 {self.selected_index_code} 暂无可导出数据")
            return

        # 检查主图和副图数据是否存在
        if 'main' not in charts_data or data_key not in charts_data:
            print(f"[WARN] 缺少必要的图表数据")
            return

        try:
            # 提取收盘价数据
            close_data = charts_data['main']['data'].get('收盘价')
            if not close_data:
                print("[WARN] 无收盘价数据")
                return

            close_dates = close_data['date_index']
            close_values = close_data['y']

            # 提取副图数据（第一个指标）
            sub_chart_data = charts_data[data_key]['data']
            sub_key = list(sub_chart_data.keys())[0]  # 获取第一个指标名称
            sub_data = sub_chart_data[sub_key]
            sub_dates = sub_data['date_index']
            sub_values = sub_data['y']

            # 创建DataFrame并对齐数据
            # 使用收盘价的日期为基准
            df_export = pd.DataFrame({
                'Date': close_dates,
                'Close': close_values
            })

            # 创建副图DataFrame
            df_sub = pd.DataFrame({
                'Date': sub_dates,
                sub_key: sub_values
            })

            # 合并数据（左连接，以收盘价日期为准）
            df_export = df_export.merge(df_sub, on='Date', how='left')

            # 获取指数名称用于文件名
            index_name = self.get_index_display_name(self.selected_index_code)
            default_filename = f"{index_name}_{sub_key}.csv"

            # 弹出保存对话框
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "导出数据",
                default_filename,
                "CSV Files (*.csv)"
            )

            if file_path:
                # 导出为CSV
                df_export.to_csv(file_path, index=False, encoding='utf-8-sig')
                print(f"[INFO] 数据已导出到: {file_path}")

        except Exception as e:
            import traceback
            print(f"[ERROR] 导出数据失败: {e}")
            print(traceback.format_exc())

    def middle_build_index_full_3charts_data(self, index_code):
        """构建第二列(801列)指数的3个图表全量数据（2010年至今）"""
        if not index_code:
            return None

        # 加载指数完整数据（不限于252天）
        df = self.load_index_dataframe(index_code)
        if df is None or df.empty:
            print(f"[WARN] 无法加载指数数据: {index_code}")
            return None

        # 过滤2010年至今的数据
        start_date = pd.Timestamp('2010-01-01')
        df = df[df.index >= start_date]
        if df.empty:
            print(f"[WARN] 2010年至今无数据: {index_code}")
            return None

        # 加载拥挤度完整数据
        crowding_full = self.load_index_crowding_series(index_code)
        if crowding_full is not None:
            crowding_full = crowding_full[crowding_full.index >= start_date]

        index_name = self.get_index_display_name(index_code)

        charts_data = {}

        # 主图：收盘价 + MA20（使用数值索引代替日期索引，避免显示非交易日）
        close_series = df.get('close')
        if close_series is not None:
            close_series = close_series.dropna()
            if not close_series.empty:
                main_data = {
                    '收盘价': {
                        'x': list(range(len(close_series))),
                        'y': close_series.values,
                        'color': '#1E88E5',
                        'linewidth': 1.6,
                        'ylabel': '指数点位',
                        'current_point': (len(close_series) - 1, close_series.iloc[-1]),
                        'annotation': f'{close_series.iloc[-1]:.2f}',
                        'date_index': close_series.index
                    }
                }

                # 添加MA20（需要对齐起始位置）
                ma20_series = close_series.rolling(window=20).mean().dropna()
                if not ma20_series.empty:
                    ma20_start_idx = len(close_series) - len(ma20_series)
                    main_data['MA20'] = {
                        'x': list(range(ma20_start_idx, len(close_series))),
                        'y': ma20_series.values,
                        'color': '#FB8C00',
                        'linewidth': 1.2,
                        'linestyle': '--',
                        'ylabel': '指数点位'
                    }

                charts_data['main'] = {
                    'title': f'{index_name} - 收盘价走势',
                    'data': main_data,
                    'date_index': close_series.index
                }

        # 副图1：拥挤度
        if crowding_full is not None and not crowding_full.empty:
            crowding_full = crowding_full.dropna()
            if not crowding_full.empty:
                charts_data['sub1'] = {
                    'title': f'{index_name} - 拥挤度',
                    'data': {
                        '拥挤度(%)': {
                            'x': list(range(len(crowding_full))),
                            'y': crowding_full.values * 100,  # 百分比
                            'color': '#3B82F6',
                            'linewidth': 2.0,
                            'ylabel': '拥挤度(%)',
                            'current_point': (len(crowding_full) - 1, crowding_full.iloc[-1] * 100),
                            'annotation': f'{crowding_full.iloc[-1] * 100:.2f}%',
                            'date_index': crowding_full.index
                        }
                    },
                    'date_index': crowding_full.index
                }

        # 副图2：成交量
        volume_series = df.get('volume')
        if volume_series is not None:
            volume_series = volume_series.dropna()
            if not volume_series.empty:
                charts_data['sub2'] = {
                    'title': f'{index_name} - 成交量',
                    'data': {
                        '成交量': {
                            'x': list(range(len(volume_series))),
                            'y': volume_series.values,
                            'color': '#9C27B0',
                            'linewidth': 1.2,
                            'ylabel': '成交量',
                            'bar': True,
                            'current_point': (len(volume_series) - 1, volume_series.iloc[-1]),
                            'annotation': f'{volume_series.iloc[-1]:.0f}',
                            'date_index': volume_series.index
                        }
                    },
                    'date_index': volume_series.index
                }

        return charts_data if charts_data else None

    def middle_column_show_index_chart_window(self, chart_key):
        """显示第二列(801列)指数图表放大窗口（多图联动）"""
        if not self.middle_selected_index_code:
            print("[INFO] 未选择指数")
            return

        # 收集3个图表的全量数据
        charts_data = self.middle_build_index_full_3charts_data(self.middle_selected_index_code)
        if not charts_data:
            print(f"[INFO] 指数 {self.middle_selected_index_code} 暂无可放大数据")
            return

        index_name = self.middle_current_index_display_name or self.get_index_display_name(self.middle_selected_index_code or '')
        window_title = f"{index_name} - 指数图表"

        try:
            window = MultiChartWindow(window_title, charts_data, self)
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            window.destroyed.connect(lambda _=None, w=window: self._cleanup_chart_window(w))
            window.show()
            self.open_chart_windows.append(window)
        except Exception as e:
            import traceback
            print(f"[ERROR] 显示指数图表放大窗口失败: {e}")
            print(traceback.format_exc())

    def export_middle_column_chart_data(self, chart_key):
        """导出第二列副图数据（包含主图收盘价和副图数据）"""
        if not self.middle_selected_index_code:
            print("[INFO] 未选择指数")
            return

        # 映射chart_key到数据key
        key_mapping = {
            'indicator1': 'sub1',
            'indicator2': 'sub2'
        }

        data_key = key_mapping.get(chart_key)
        if not data_key:
            print(f"[ERROR] 无效的图表键: {chart_key}")
            return

        # 获取全量数据
        charts_data = self.middle_build_index_full_3charts_data(self.middle_selected_index_code)
        if not charts_data:
            print(f"[INFO] 指数 {self.middle_selected_index_code} 暂无可导出数据")
            return

        # 检查主图和副图数据是否存在
        if 'main' not in charts_data or data_key not in charts_data:
            print(f"[WARN] 缺少必要的图表数据")
            return

        try:
            # 提取收盘价数据
            close_data = charts_data['main']['data'].get('收盘价')
            if not close_data:
                print("[WARN] 无收盘价数据")
                return

            close_dates = close_data['date_index']
            close_values = close_data['y']

            # 提取副图数据（第一个指标）
            sub_chart_data = charts_data[data_key]['data']
            sub_key = list(sub_chart_data.keys())[0]  # 获取第一个指标名称
            sub_data = sub_chart_data[sub_key]
            sub_dates = sub_data['date_index']
            sub_values = sub_data['y']

            # 创建DataFrame并对齐数据
            # 使用收盘价的日期为基准
            df_export = pd.DataFrame({
                'Date': close_dates,
                'Close': close_values
            })

            # 创建副图DataFrame
            df_sub = pd.DataFrame({
                'Date': sub_dates,
                sub_key: sub_values
            })

            # 合并数据（左连接，以收盘价日期为准）
            df_export = df_export.merge(df_sub, on='Date', how='left')

            # 获取指数名称用于文件名
            index_name = self.get_index_display_name(self.middle_selected_index_code)
            default_filename = f"{index_name}_{sub_key}.csv"

            # 弹出保存对话框
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "导出数据",
                default_filename,
                "CSV Files (*.csv)"
            )

            if file_path:
                # 导出为CSV
                df_export.to_csv(file_path, index=False, encoding='utf-8-sig')
                print(f"[INFO] 数据已导出到: {file_path}")

        except Exception as e:
            import traceback
            print(f"[ERROR] 导出数据失败: {e}")
            print(traceback.format_exc())

    def get_one_year_ago_date(self):
        """获取1年前的日期用于数据过滤"""
        from datetime import datetime
        import pandas as pd

        current_date = datetime.now()
        one_year_ago = current_date - pd.DateOffset(years=1)
        return pd.Timestamp(one_year_ago.date())

    def load_data(self):
        """加载数据"""
        try:
            print("[INFO] 开始加载数据...")

            # 获取项目根目录路径
            base_dir = os.path.dirname(os.path.abspath(__file__))
            data_dir = os.path.join(base_dir, "data")
            self.market_indicators = MarketIndicators(data_dir)

            # 加载市场结构数据
            self.market_structure_df = self.market_indicators.load_market_structure()

            # 加载行业个股对应关系
            self.industry_stocks_df = self.market_indicators.load_industry_stocks()

            # 加载趋势个股流动性数据
            self.trend_liquidity_data = self.market_indicators.load_trend_liquidity(use_latest=True)

            # 加载趋势行业数量数据
            self.trend_industry_count = self.market_indicators.load_trend_industry_count(use_latest=True)

            # 加载趋势流动性比例数据
            self.trend_liquidity_ratio = self.market_indicators.load_trend_liquidity_ratio(use_latest=True)

            # 加载趋势流动性比例KAMA数据
            self.trend_liquidity_ratio_kama = self.market_indicators.load_trend_liquidity_ratio_kama(use_latest=True)

            # 加载趋势流动性比例KAMA-MACD数据
            self.trend_liquidity_ratio_kama_macd = self.market_indicators.load_trend_liquidity_ratio_kama_macd(use_latest=True)
            self.trend_liquidity_ratio_kama_signal = self.market_indicators.load_trend_liquidity_ratio_kama_signal(use_latest=True)
            self.trend_liquidity_ratio_kama_histogram = self.market_indicators.load_trend_liquidity_ratio_kama_histogram(use_latest=True)

            # 加载绝对冬季判断指标数据
            try:
                self.absolute_winter = self.market_indicators.load_absolute_winter(use_latest=True)
            except:
                print("[INFO] 绝对冬季指标数据文件不存在，需要先计算")
                self.absolute_winter = None

            # 加载趋势个股数量数据
            self.trend_stock_count = self.market_indicators.load_trend_stock_count(use_latest=True)

            # 加载其他数据（跌停、涨停等）
            try:
                self.limit_up_count = self.market_indicators.load_limit_up_count(use_latest=True)
            except:
                print("[INFO] 涨停数据文件不存在，需要先计算")
                self.limit_up_count = None

            try:
                self.limit_down_count = self.market_indicators.load_limit_down_count(use_latest=True)
            except:
                print("[INFO] 跌停数据文件不存在，需要先计算")
                self.limit_down_count = None

            # 加载250日新高数量数据
            try:
                self.new_high_250_count = self.market_indicators.load_new_high_250_count(use_latest=True)
            except:
                print("[INFO] 250日新高数据文件不存在，需要先计算")
                self.new_high_250_count = None

            # 加载启动突破个股数量数据
            try:
                self.startup_breakthrough_stock_count = self.market_indicators.load_startup_breakthrough_stock_count(use_latest=True)
            except:
                print("[INFO] 启动突破个股数量数据文件不存在，需要先计算")
                self.startup_breakthrough_stock_count = None

            # 加载动量赚钱效应数据
            try:
                self.momentum_profit_effect = self.market_indicators.load_momentum_profit_effect(use_latest=True)
            except:
                print("[INFO] 动量赚钱效应数据文件不存在，需要先计算")
                self.momentum_profit_effect = None

            # 加载前50涨幅最大股票平均涨幅数据
            try:
                self.top_50_gainers_avg_return = self.market_indicators.load_top_50_gainers_avg_return(use_latest=True)
            except:
                print("[INFO] 前50涨幅最大股票平均涨幅数据文件不存在，需要先计算")
                self.top_50_gainers_avg_return = None

            # 加载第10名涨幅股票涨幅数据
            try:
                self.top_10th_gainer_return = self.market_indicators.load_top_10th_gainer_return(use_latest=True)
            except:
                print("[INFO] 第10名涨幅股票涨幅数据文件不存在，需要先计算")
                self.top_10th_gainer_return = None

            # 加载市场风格数据
            try:
                self.market_style_data = self.market_indicators.load_market_style_ratios()
                if self.market_style_data is not None:
                    print(f"[INFO] 成功加载市场风格数据，共{len(self.market_style_data)}条记录")
                    # 初始化市场风格图表
                    self.update_market_style_charts()
                else:
                    print("[INFO] 市场风格数据文件不存在")
            except Exception as e:
                print(f"[INFO] 加载市场风格数据失败: {e}")
                self.market_style_data = None

            # 初始化图表数据
            if self.trend_liquidity_data is not None:
                # 预处理日期索引（显示近一年数据）
                date_mask = self.trend_liquidity_data.index >= self.get_one_year_ago_date()
                plot_data = self.trend_liquidity_data[date_mask]
                self.all_dates = sorted(plot_data.index)
                self.date_to_idx = {date: idx for idx, date in enumerate(self.all_dates)}

                # 更新初始图表
                if len(self.all_dates) > 0:
                    latest_date = self.all_dates[-1].strftime('%Y-%m-%d')
                    self.update_trend_liquidity_chart(latest_date)

            self.update_trend_export_button_state()

            print("[INFO] 数据加载完成")

        except Exception as e:
            import traceback
            print(f"[ERROR] 加载数据出错: {e}")
            print(traceback.format_exc())

    def update_trend_export_button_state(self):
        """根据数据可用性更新趋势列导出按钮状态"""
        button = getattr(self, 'trend_export_button', None)
        if button is None:
            return

        def _has_data(obj) -> bool:
            if obj is None:
                return False
            empty_attr = getattr(obj, "empty", None)
            if empty_attr is not None:
                try:
                    return not empty_attr
                except Exception:
                    pass
            try:
                return len(obj) > 0
            except Exception:
                return True

        data_sources = [
            getattr(self, 'trend_liquidity_ratio', None),
            getattr(self, 'trend_liquidity_ratio_kama', None),
            getattr(self, 'trend_stock_count', None),
            getattr(self, 'market_style_data', None),
        ]

        has_data = any(_has_data(source) for source in data_sources)
        button.setEnabled(has_data)
        button.setToolTip("导出选定图表数据" if has_data else "暂无可导出的数据")

        selector = getattr(self, 'trend_export_selector', None)
        if selector is not None:
            selector.setEnabled(has_data and selector.count() > 0)
            selector.setToolTip("选择要导出的图表" if selector.isEnabled() else "暂无可导出的图表")
            if selector.isEnabled() and selector.currentIndex() == -1:
                selector.setCurrentIndex(0)

    def export_trend_column_data(self):
        """导出第一列趋势图表数据到Excel文件"""
        try:
            chart_titles = getattr(self, 'chart_titles', [])
            if not chart_titles:
                print("[INFO] 暂无趋势图表数据可导出")
                return

            selector = getattr(self, 'trend_export_selector', None)
            selection = "all"
            if selector is not None and selector.count() > 0:
                current_data = selector.currentData()
                if current_data not in (None, "all"):
                    selection = current_data

            export_payloads = []
            export_titles = []
            if selection == "all":
                for idx, title in enumerate(chart_titles):
                    payload = self.build_full_chart_data(idx)
                    if payload:
                        export_payloads.append((title, payload))
                        export_titles.append(title)
            else:
                try:
                    chart_index = int(selection)
                except (TypeError, ValueError):
                    print(f"[WARN] 无效的图表选择: {selection}")
                    return

                if chart_index < 0 or chart_index >= len(chart_titles):
                    print(f"[WARN] 图表索引超出范围: {chart_index}")
                    return

                payload = self.build_full_chart_data(chart_index)
                if not payload:
                    print(f"[INFO] 图表 {chart_titles[chart_index]} 暂无可导出数据")
                    return

                export_payloads.append((chart_titles[chart_index], payload))
                export_titles.append(chart_titles[chart_index])

            if not export_payloads:
                print("[INFO] 暂无趋势图表数据可导出")
                return

            timestamp = datetime.now().strftime('%Y%m%d')
            if selection == "all":
                default_filename = f"趋势图表数据_{timestamp}.xlsx"
            else:
                title_component = re.sub(r'[\\\\/:*?\"<>|]', '_', export_titles[0])
                default_filename = f"{title_component}_{timestamp}.xlsx"

            desktop_dir = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DesktopLocation)
            if not desktop_dir:
                desktop_dir = os.path.expanduser("~/Desktop")
                if not os.path.isdir(desktop_dir):
                    desktop_dir = os.getcwd()
            default_path = os.path.join(desktop_dir, default_filename)

            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "导出趋势列数据",
                default_path,
                "Excel Files (*.xlsx)"
            )

            if not file_path:
                return

            if not file_path.lower().endswith(".xlsx"):
                file_path += ".xlsx"

            used_sheet_names = set()
            with pd.ExcelWriter(file_path) as writer:
                for title, payload in export_payloads:
                    df = self._convert_chart_payload_to_dataframe(payload)
                    if df is None or df.empty:
                        continue
                    sheet_name = self._ensure_unique_sheet_name(
                        self._sanitize_sheet_name(title),
                        used_sheet_names
                    )
                    df.to_excel(writer, sheet_name=sheet_name, index=False)

            print(f"[INFO] 趋势列数据已导出到: {file_path}")

        except Exception as e:
            import traceback
            print(f"[ERROR] 导出趋势列数据失败: {e}")
            print(traceback.format_exc())

    def _convert_chart_payload_to_dataframe(self, payload):
        """将图表数据payload转换为DataFrame"""
        if not payload:
            return pd.DataFrame()

        axis_label = "Date"
        for series_payload in payload.values():
            normalized = self._normalize_sequence(series_payload.get('x') if isinstance(series_payload, dict) else None)
            if normalized:
                axis_label = "Date" if self._is_datetime_like(normalized[0]) else "Index"
                break

        frames = []
        for series_name, series_payload in payload.items():
            if not isinstance(series_payload, dict):
                continue
            x_values = self._normalize_sequence(series_payload.get('x'))
            y_values = self._normalize_sequence(series_payload.get('y'))
            if not x_values or not y_values:
                continue
            length = min(len(x_values), len(y_values))
            if length == 0:
                continue
            frame = pd.DataFrame({
                axis_label: x_values[:length],
                series_name: y_values[:length]
            })
            frames.append(frame)

        if not frames:
            return pd.DataFrame()

        merged = frames[0]
        for frame in frames[1:]:
            merged = pd.merge(merged, frame, on=axis_label, how='outer')

        try:
            merged.sort_values(by=axis_label, inplace=True)
        except TypeError:
            pass
        merged.reset_index(drop=True, inplace=True)

        if axis_label == "Date":
            try:
                converted = pd.to_datetime(merged[axis_label], errors='coerce')
                if converted.notna().any():
                    merged[axis_label] = converted.dt.date
            except Exception:
                pass

        return merged

    def _normalize_sequence(self, values):
        """将各种序列类型统一转换为列表"""
        if values is None:
            return []
        if isinstance(values, (pd.Index, pd.Series)):
            return values.tolist()
        if isinstance(values, np.ndarray):
            return values.tolist()
        if isinstance(values, (pd.Timestamp, datetime)):
            return [values]
        if isinstance(values, str):
            return [values]
        try:
            return list(values)
        except TypeError:
            return [values]

    def _is_datetime_like(self, value):
        """判断值是否类似日期"""
        if isinstance(value, (pd.Timestamp, datetime, np.datetime64)):
            return True
        try:
            parsed = pd.to_datetime(value, errors='coerce')
            return pd.notna(parsed)
        except Exception:
            return False

    def _sanitize_sheet_name(self, name: str) -> str:
        """清理Excel工作表名称"""
        cleaned = re.sub(r'[\\/:*?\[\]]', '_', name or '')
        cleaned = cleaned.strip() or "Sheet1"
        return cleaned[:31]

    def _ensure_unique_sheet_name(self, name: str, used_names) -> str:
        """确保Excel工作表名称唯一"""
        original = name
        counter = 1
        while name in used_names:
            suffix = f"_{counter}"
            trimmed = original[:31 - len(suffix)]
            name = f"{trimmed}{suffix}"
            counter += 1
        used_names.add(name)
        return name

    def update_trend_liquidity_chart(self, current_date):
        """更新趋势个股流动性图表"""
        try:
            # 防止重复调用：如果当前日期和数据没有变化，直接返回
            if (hasattr(self, '_last_chart_date') and
                self._last_chart_date == current_date and
                hasattr(self, '_chart_initialized') and
                self._chart_initialized):
                return

            # 记录当前日期
            self._last_chart_date = current_date
            self._chart_initialized = True

            # 清除之前的图表数据
            self._chart_data = []

            # 将日期字符串转换为datetime对象
            current_dt = pd.to_datetime(current_date)

            # 预处理日期索引 - 显示近一年数据
            date_mask = self.trend_liquidity_data.index >= self.get_one_year_ago_date()
            plot_data = self.trend_liquidity_data[date_mask]

            # 找到有效日期的公共交集
            common_dates = plot_data.index.intersection(self.trend_industry_count.index)

            if len(common_dates) == 0:
                print("[ERROR] 没有找到公共日期")
                return

            # 排序日期，确保按时间顺序
            common_dates = common_dates.sort_values()

            # 处理数据并准备图表数据
            self.prepare_chart_data(plot_data, common_dates, current_dt)

            # 渲染图表数据
            self.render_all_trend_charts()

        except Exception as e:
            import traceback
            print(f"[ERROR] 更新趋势图表时出错: {e}")
            print(traceback.format_exc())

    def prepare_chart_data(self, plot_data, common_dates, current_dt):
        """准备图表数据"""
        try:
            # 仅在当前日期显示的数据上使用公共日期
            plot_data = plot_data[common_dates]
            # 使用实际日期作为X轴数据
            x_dates = plot_data.index

            # 处理趋势流动性比例数据（现在作为第一个图表）
            self.prepare_ratio_data(common_dates, current_dt)

            # 处理趋势个股数量数据
            self.prepare_stock_count_data(common_dates, current_dt)

            # 追加市场风格相关图表数据
            self.prepare_market_style_chart_data(current_dt)

            # 单列保留五张趋势相关图表

        except Exception as e:
            import traceback
            print(f"[ERROR] 准备图表数据时出错: {e}")
            print(traceback.format_exc())

    def prepare_ratio_data(self, common_dates, current_dt):
        """准备流动性比例数据"""
        try:
            if self.trend_liquidity_ratio is not None and not self.trend_liquidity_ratio.empty:
                ratio_common_dates = self.trend_liquidity_ratio.index.intersection(common_dates)
                if len(ratio_common_dates) > 0:
                    ratio_common_dates = ratio_common_dates.sort_values()
                    ratio_data = self.trend_liquidity_ratio[ratio_common_dates]

                    ratio_chart_data = {
                        '流动性比例': {
                            'x': ratio_data.index,
                            'y': ratio_data.values,
                            'color': 'purple',
                            'linewidth': 1.5,
                            'ylabel': '比例(%)',
                            'format_date': lambda x, p: x.strftime('%Y-%m-%d') if hasattr(x, 'strftime') else str(x)
                        }
                    }

                    # 添加KAMA数据
                    if hasattr(self, 'trend_liquidity_ratio_kama') and self.trend_liquidity_ratio_kama is not None:
                        kama_common_dates = self.trend_liquidity_ratio_kama.index.intersection(ratio_common_dates)
                        if len(kama_common_dates) > 0:
                            kama_common_dates = kama_common_dates.sort_values()
                            kama_data = self.trend_liquidity_ratio_kama[kama_common_dates]

                            ratio_chart_data['流动性比例KAMA'] = {
                                'x': kama_data.index,
                                'y': kama_data.values,
                                'color': 'orange',
                                'linewidth': 2.0,
                                'ylabel': '比例(%)',
                                'format_date': lambda x, p: x.strftime('%Y-%m-%d') if hasattr(x, 'strftime') else str(x)
                            }

                            # 添加当前点
                            if current_dt in kama_data.index:
                                current_kama = kama_data.loc[current_dt]
                                ratio_chart_data['流动性比例KAMA']['current_point'] = (current_dt, current_kama)
                                ratio_chart_data['流动性比例KAMA']['annotation'] = f'{current_kama:.1f}%'

                    if current_dt in ratio_data.index:
                        current_ratio = ratio_data.loc[current_dt]
                        ratio_chart_data['流动性比例']['current_point'] = (current_dt, current_ratio)
                        ratio_chart_data['流动性比例']['annotation'] = f'{current_ratio:.1f}%'

                    self._chart_data.append(ratio_chart_data)

        except Exception as e:
            print(f"[ERROR] 准备流动性比例数据时出错: {e}")

    def prepare_stock_count_data(self, common_dates, current_dt):
        """准备个股数量数据"""
        try:
            if hasattr(self, 'trend_stock_count') and self.trend_stock_count is not None and not self.trend_stock_count.empty:
                stock_count_common_dates = self.trend_stock_count.index.intersection(common_dates)
                if len(stock_count_common_dates) > 0:
                    stock_count_common_dates = stock_count_common_dates.sort_values()
                    stock_count_data = self.trend_stock_count[stock_count_common_dates]

                    stock_count_chart_data = {
                        '趋势个股数量': {
                            'x': stock_count_data.index,
                            'y': stock_count_data.values,
                            'color': 'orange',
                            'linewidth': 1.5,
                            'ylabel': '数量(只)',
                            'format_date': lambda x, p: x.strftime('%Y-%m-%d') if hasattr(x, 'strftime') else str(x)
                        }
                    }
                    if current_dt in stock_count_data.index:
                        current_stock_count = stock_count_data.loc[current_dt]
                        stock_count_chart_data['趋势个股数量']['current_point'] = (current_dt, current_stock_count)
                        stock_count_chart_data['趋势个股数量']['annotation'] = f'{current_stock_count}只'
                    self._chart_data.append(stock_count_chart_data)

        except Exception as e:
            print(f"[ERROR] 准备个股数量数据时出错: {e}")



    def prepare_market_style_chart_data(self, current_dt):
        """准备市场风格比例数据供趋势列使用"""
        try:
            if self.market_style_data is None or self.market_style_data.empty:
                try:
                    self.market_style_data = self.market_indicators.load_market_style_ratios()
                except Exception as load_err:
                    print(f"[WARN] 加载市场风格数据失败: {load_err}")
                    return

            if self.market_style_data is None or self.market_style_data.empty:
                for config in self.market_style_configs:
                    title = config.get('title')
                    if title:
                        self._chart_data.append({title: {'x': [], 'y': [], 'color': config.get('color', 'blue'), 'linewidth': 1.5}})
                return

            try:
                filtered_data = self.market_style_data[self.market_style_data.index >= self.get_one_year_ago_date()]
            except Exception:
                filtered_data = self.market_style_data

            for config in self.market_style_configs:
                title = config.get('title')
                key = config.get('key')
                color = config.get('color', 'blue')
                if not title:
                    continue

                chart_payload = {
                    title: {
                        'x': [],
                        'y': [],
                        'color': color,
                        'linewidth': 1.5,
                        'ylabel': '比值',
                        'format_date': lambda x, p: x.strftime('%Y-%m-%d') if hasattr(x, 'strftime') else str(x)
                    }
                }

                if key and key in filtered_data.columns:
                    series = filtered_data[key].dropna().sort_index()
                    if not series.empty:
                        chart_payload[title]['x'] = series.index
                        chart_payload[title]['y'] = series.values

                        if current_dt in series.index:
                            latest_val = series.loc[current_dt]
                            chart_payload[title]['current_point'] = (current_dt, latest_val)
                            try:
                                chart_payload[title]['annotation'] = f"{float(latest_val):.4f}"
                            except Exception:
                                chart_payload[title]['annotation'] = str(latest_val)

                self._chart_data.append(chart_payload)

        except Exception as e:
            print(f"[ERROR] 准备市场风格图表数据时出错: {e}")
    def prepare_limit_data(self, common_dates, current_dt):
        """准备涨跌停数据"""
        try:
            if hasattr(self, 'limit_up_count') and self.limit_up_count is not None and not self.limit_up_count.empty:
                limit_up_common_dates = self.limit_up_count.index.intersection(common_dates)
                if len(limit_up_common_dates) > 0:
                    limit_up_common_dates = limit_up_common_dates.sort_values()
                    limit_up_data = self.limit_up_count[limit_up_common_dates]

                    limit_chart_data = {
                        '涨跌停数量': {
                            'x': limit_up_data.index,
                            'y_up': limit_up_data.values,
                            'color_up': 'red',
                            'linewidth': 1.5,
                            'ylabel': '数量(只)',
                            'format_date': lambda x, p: x.strftime('%Y-%m-%d') if hasattr(x, 'strftime') else str(x)
                        }
                    }

                    # 如果有跌停数据，也添加进去
                    if hasattr(self, 'limit_down_count') and self.limit_down_count is not None and not self.limit_down_count.empty:
                        limit_down_common_dates = self.limit_down_count.index.intersection(common_dates)
                        if len(limit_down_common_dates) > 0:
                            limit_down_common_dates = limit_down_common_dates.sort_values()
                            limit_down_data = self.limit_down_count[limit_down_common_dates]
                            limit_chart_data['涨跌停数量']['y_down'] = limit_down_data.values
                            limit_chart_data['涨跌停数量']['color_down'] = 'green'

                    if current_dt in limit_up_data.index:
                        current_limit_up = limit_up_data.loc[current_dt]
                        limit_chart_data['涨跌停数量']['current_point'] = (current_dt, current_limit_up)
                        limit_chart_data['涨跌停数量']['annotation'] = f'涨停{current_limit_up}只'

                    self._chart_data.append(limit_chart_data)

        except Exception as e:
            print(f"[ERROR] 准备涨跌停数据时出错: {e}")

    def prepare_new_high_250_data(self, common_dates, current_dt):
        """准备250日新高数据"""
        try:
            if hasattr(self, 'new_high_250_count') and self.new_high_250_count is not None and not self.new_high_250_count.empty:
                new_high_common_dates = self.new_high_250_count.index.intersection(common_dates)
                if len(new_high_common_dates) > 0:
                    new_high_common_dates = new_high_common_dates.sort_values()
                    new_high_data = self.new_high_250_count[new_high_common_dates]

                    new_high_chart_data = {
                        '250日新高数量': {
                            'x': new_high_data.index,
                            'y': new_high_data.values,
                            'color': 'darkgreen',
                            'linewidth': 1.5,
                            'ylabel': '数量(只)',
                            'format_date': lambda x, p: x.strftime('%Y-%m-%d') if hasattr(x, 'strftime') else str(x)
                        }
                    }
                    if current_dt in new_high_data.index:
                        current_new_high = new_high_data.loc[current_dt]
                        new_high_chart_data['250日新高数量']['current_point'] = (current_dt, current_new_high)
                        new_high_chart_data['250日新高数量']['annotation'] = f'{current_new_high}只'
                    self._chart_data.append(new_high_chart_data)

        except Exception as e:
            print(f"[ERROR] 准备250日新高数据时出错: {e}")

    def prepare_startup_breakthrough_data(self, common_dates, current_dt):
        """准备启动突破个股数据"""
        try:
            if hasattr(self, 'startup_breakthrough_stock_count') and self.startup_breakthrough_stock_count is not None and not self.startup_breakthrough_stock_count.empty:
                startup_common_dates = self.startup_breakthrough_stock_count.index.intersection(common_dates)
                if len(startup_common_dates) > 0:
                    startup_common_dates = startup_common_dates.sort_values()
                    startup_data = self.startup_breakthrough_stock_count[startup_common_dates]

                    startup_chart_data = {
                        '启动突破个股数量': {
                            'x': startup_data.index,
                            'y': startup_data.values,
                            'color': 'darkblue',
                            'linewidth': 1.5,
                            'ylabel': '数量(只)',
                            'format_date': lambda x, p: x.strftime('%Y-%m-%d') if hasattr(x, 'strftime') else str(x)
                        }
                    }
                    if current_dt in startup_data.index:
                        current_startup = startup_data.loc[current_dt]
                        startup_chart_data['启动突破个股数量']['current_point'] = (current_dt, current_startup)
                        startup_chart_data['启动突破个股数量']['annotation'] = f'{current_startup}只'
                    self._chart_data.append(startup_chart_data)

        except Exception as e:
            print(f"[ERROR] 准备启动突破个股数据时出错: {e}")

    def prepare_momentum_profit_data(self, common_dates, current_dt):
        """准备动量赚钱效应数据"""
        try:
            if hasattr(self, 'momentum_profit_effect') and self.momentum_profit_effect is not None and not self.momentum_profit_effect.empty:
                momentum_common_dates = self.momentum_profit_effect.index.intersection(common_dates)
                if len(momentum_common_dates) > 0:
                    momentum_common_dates = momentum_common_dates.sort_values()
                    momentum_data = self.momentum_profit_effect[momentum_common_dates]

                    momentum_chart_data = {
                        '动量赚钱效应': {
                            'x': momentum_data.index,
                            'y': momentum_data.values,
                            'color': 'darkred',
                            'linewidth': 1.5,
                            'ylabel': '效应值',
                            'format_date': lambda x, p: x.strftime('%Y-%m-%d') if hasattr(x, 'strftime') else str(x)
                        }
                    }
                    if current_dt in momentum_data.index:
                        current_momentum = momentum_data.loc[current_dt]
                        momentum_chart_data['动量赚钱效应']['current_point'] = (current_dt, current_momentum)
                        momentum_chart_data['动量赚钱效应']['annotation'] = f'{current_momentum:.2f}'
                    self._chart_data.append(momentum_chart_data)

        except Exception as e:
            print(f"[ERROR] 准备动量赚钱效应数据时出错: {e}")

    def prepare_kama_macd_data(self, common_dates, current_dt):
        """准备趋势流动性比例KAMA-MACD数据"""
        try:
            if (hasattr(self, 'trend_liquidity_ratio_kama_macd') and self.trend_liquidity_ratio_kama_macd is not None and not self.trend_liquidity_ratio_kama_macd.empty):
                kama_macd_common_dates = self.trend_liquidity_ratio_kama_macd.index.intersection(common_dates)
                if len(kama_macd_common_dates) > 0:
                    kama_macd_common_dates = kama_macd_common_dates.sort_values()
                    kama_macd_data = self.trend_liquidity_ratio_kama_macd[kama_macd_common_dates]

                    kama_macd_chart_data = {
                        '趋势流动性比例KAMA-MACD': {
                            'x': kama_macd_data.index,
                            'y': kama_macd_data.values,
                            'color': 'brown',
                            'linewidth': 1.5,
                            'ylabel': 'MACD值',
                            'format_date': lambda x, p: x.strftime('%Y-%m-%d') if hasattr(x, 'strftime') else str(x)
                        }
                    }

                    # 添加信号线
                    if (hasattr(self, 'trend_liquidity_ratio_kama_signal') and self.trend_liquidity_ratio_kama_signal is not None and not self.trend_liquidity_ratio_kama_signal.empty):
                        signal_common_dates = self.trend_liquidity_ratio_kama_signal.index.intersection(kama_macd_common_dates)
                        if len(signal_common_dates) > 0:
                            signal_common_dates = signal_common_dates.sort_values()
                            signal_data = self.trend_liquidity_ratio_kama_signal[signal_common_dates]
                            kama_macd_chart_data['KAMA-MACD信号线'] = {
                                'x': signal_data.index,
                                'y': signal_data.values,
                                'color': 'orange',
                                'linewidth': 1.0,
                                'ylabel': 'MACD值',
                                'format_date': lambda x, p: x.strftime('%Y-%m-%d') if hasattr(x, 'strftime') else str(x)
                            }

                    if current_dt in kama_macd_data.index:
                        current_kama_macd = kama_macd_data.loc[current_dt]
                        kama_macd_chart_data['趋势流动性比例KAMA-MACD']['current_point'] = (current_dt, current_kama_macd)
                        kama_macd_chart_data['趋势流动性比例KAMA-MACD']['annotation'] = f'{current_kama_macd:.3f}'
                    self._chart_data.append(kama_macd_chart_data)

        except Exception as e:
            print(f"[ERROR] 准备趋势流动性比例KAMA-MACD数据时出错: {e}")

    def prepare_top_gainers_data(self, common_dates, current_dt):
        """准备前50涨幅最大股票和第10名涨幅数据"""
        try:
            # 处理前50涨幅最大股票平均涨幅
            if hasattr(self, 'top_50_gainers_avg_return') and self.top_50_gainers_avg_return is not None and not self.top_50_gainers_avg_return.empty:
                top50_common_dates = self.top_50_gainers_avg_return.index.intersection(common_dates)
                if len(top50_common_dates) > 0:
                    top50_common_dates = top50_common_dates.sort_values()
                    top50_data = self.top_50_gainers_avg_return[top50_common_dates]

                    top50_chart_data = {
                        '前50涨幅最大股票平均涨幅': {
                            'x': top50_data.index,
                            'y': top50_data.values * 100,  # 转换为百分比
                            'color': 'purple',
                            'linewidth': 1.5,
                            'ylabel': '涨幅(%)',
                            'format_date': lambda x, p: x.strftime('%Y-%m-%d') if hasattr(x, 'strftime') else str(x)
                        }
                    }
                    if current_dt in top50_data.index:
                        current_top50 = top50_data.loc[current_dt] * 100
                        top50_chart_data['前50涨幅最大股票平均涨幅']['current_point'] = (current_dt, current_top50)
                        top50_chart_data['前50涨幅最大股票平均涨幅']['annotation'] = f'{current_top50:.2f}%'
                    self._chart_data.append(top50_chart_data)

            # 处理第10名涨幅股票涨幅
            if hasattr(self, 'top_10th_gainer_return') and self.top_10th_gainer_return is not None and not self.top_10th_gainer_return.empty:
                top10th_common_dates = self.top_10th_gainer_return.index.intersection(common_dates)
                if len(top10th_common_dates) > 0:
                    top10th_common_dates = top10th_common_dates.sort_values()
                    top10th_data = self.top_10th_gainer_return[top10th_common_dates]

                    top10th_chart_data = {
                        '第10名涨幅股票涨幅': {
                            'x': top10th_data.index,
                            'y': top10th_data.values * 100,  # 转换为百分比
                            'color': 'darkmagenta',
                            'linewidth': 1.5,
                            'ylabel': '涨幅(%)',
                            'format_date': lambda x, p: x.strftime('%Y-%m-%d') if hasattr(x, 'strftime') else str(x)
                        }
                    }
                    if current_dt in top10th_data.index:
                        current_top10th = top10th_data.loc[current_dt] * 100
                        top10th_chart_data['第10名涨幅股票涨幅']['current_point'] = (current_dt, current_top10th)
                        top10th_chart_data['第10名涨幅股票涨幅']['annotation'] = f'{current_top10th:.2f}%'
                    self._chart_data.append(top10th_chart_data)

        except Exception as e:
            print(f"[ERROR] 准备前50涨幅最大股票和第10名涨幅数据时出错: {e}")

    def handle_resize_timeout(self):
        """窗口尺寸调整节流后的回调"""
        try:
            self.update_chart_sizes()
        except Exception as e:
            print(f"[WARN] 延迟更新趋势图尺寸失败: {e}")


    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'resize_debounce_timer'):
            self.resize_debounce_timer.start(240)


    def render_all_trend_charts(self):
        """渲染所有趋势图表到网格布局"""
        try:
            if not self._chart_data:
                print("[INFO] 没有图表数据可供渲染")
                return

            # 批量渲染所有图表
            for chart_index in range(len(self.chart_titles)):
                if chart_index in self.chart_figures and chart_index < len(self._chart_data):
                    self.render_chart_at_position(chart_index)

            self.update_chart_sizes()

            # 保存图表数据
            self.saved_chart_data = self._chart_data.copy() if self._chart_data else None
            self.update_trend_export_button_state()
            print(f"[INFO] 成功渲染 {len(self.chart_titles)} 个图表")

        except Exception as e:
            import traceback
            print(f"[ERROR] 渲染趋势图表时出错: {e}")
            print(traceback.format_exc())

    def render_chart_at_position(self, chart_index):
        """在指定网格位置渲染图表"""
        try:
            if chart_index >= len(self._chart_data) or chart_index not in self.chart_figures:
                return

            figure = self.chart_figures[chart_index]
            canvas = self.chart_canvases[chart_index]
            chart_data = self._chart_data[chart_index]

            # 清除之前的图表
            figure.clear()
            figure.patch.set_facecolor('#FFFBE6')

            # 创建子图
            ax = figure.add_subplot(111)
            ax.set_facecolor('#FFFBE6')

            # 渲染图表内容，构建交易日映射去除非交易日间隔
            date_position_map, ordered_dates = self._build_trading_day_map(chart_data)

            for series_name, series_data in chart_data.items():
                self.plot_series_data(ax, series_name, series_data, date_position_map)

            if ordered_dates:
                self._apply_trading_day_ticks(ax, ordered_dates)

            # 针对未做投影的图表保持原日期格式逻辑
            if not ordered_dates:
                try:
                    from matplotlib.dates import DateFormatter, MonthLocator

                    has_date_data = False
                    for series_name, series_data in chart_data.items():
                        x = series_data.get('x', [])
                        if hasattr(x, 'dtype') and len(x) > 0:
                            if hasattr(x.iloc[0] if hasattr(x, 'iloc') else x[0], 'strftime'):
                                has_date_data = True
                                break

                    if has_date_data:
                        ax.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
                        ax.xaxis.set_major_locator(MonthLocator(interval=1))

                        for label in ax.get_xticklabels():
                            label.set_rotation(45)
                            label.set_ha('right')
                            label.set_fontsize(6)

                except Exception as e:
                    print(f"[WARNING] 设置日期格式时出错: {e}")

            # 设置图表标题和格式
            if chart_index < len(self.chart_titles):
                ax.set_title(self.chart_titles[chart_index], fontsize=10, pad=8)

            # 设置字体大小以适应小图表
            ax.tick_params(axis='both', which='major', labelsize=8)  # 调整字体提升可读性
            ax.grid(True, alpha=0.3)

            # 调整图例
            legend = ax.legend(loc='upper left', fontsize=6)
            if legend:
                legend.set_frame_on(True)
                legend.get_frame().set_facecolor('white')
                legend.get_frame().set_alpha(0.8)

            # 调整布局以适应更窄的三列布局
            figure.subplots_adjust(left=0.15, right=0.95, top=0.90, bottom=0.20)  # 增加左边距以适应更窄宽度

            # 刷新画布
            canvas.draw()

        except Exception as e:
            print(f"[ERROR] 渲染图表 {chart_index} 时出错: {e}")


    def build_full_chart_data(self, chart_index):
        """构建图表的全量数据"""
        full_chart_data = {}

        # 定义辅助函数
        def format_date(dt_obj, pos):
            """格式化日期"""
            try:
                return dt_obj.strftime('%Y-%m-%d') if hasattr(dt_obj, 'strftime') else str(dt_obj)
            except:
                return str(dt_obj)

        def add_current_point(entry_dict, series, format_func):
            """添加当前点标记"""
            if not series.empty:
                last_idx = series.index[-1]
                last_val = series.iloc[-1]
                if pd.notna(last_val):
                    entry_dict['current_point'] = (last_idx, last_val)
                    annotation = format_func(last_val)
                    if annotation:
                        entry_dict['annotation'] = annotation

        def format_count(value, suffix='只'):
            """格式化数量"""
            try:
                return f'{int(value)}{suffix}' if pd.notna(value) else None
            except:
                return None

        try:
            if chart_index == 0:
                ratio_series = getattr(self, 'trend_liquidity_ratio', None)
                if ratio_series is not None and not ratio_series.empty:
                    ratio_series = ratio_series.dropna().sort_index()
                    if not ratio_series.empty:
                        ratio_entry = {
                            'x': ratio_series.index,
                            'y': ratio_series.values,
                            'color': 'purple',
                            'linewidth': 1.5,
                            'ylabel': '比例(%)',
                            'format_date': format_date,
                        }
                        add_current_point(ratio_entry, ratio_series, lambda v: f"{float(v):.1f}%" if pd.notna(v) else None)
                        full_chart_data['流动性比例'] = ratio_entry

                        kama_series = getattr(self, 'trend_liquidity_ratio_kama', None)
                        if kama_series is not None and not kama_series.empty:
                            kama_series = kama_series.dropna().sort_index()
                            if not kama_series.empty:
                                if '流动性比例' in full_chart_data:
                                    common_index = kama_series.index.intersection(ratio_series.index).sort_values()
                                    kama_series = kama_series.loc[common_index]
                                if not kama_series.empty:
                                    kama_entry = {
                                        'x': kama_series.index,
                                        'y': kama_series.values,
                                        'color': 'orange',
                                        'linewidth': 2.0,
                                        'ylabel': '比例(%)',
                                        'format_date': format_date,
                                    }
                                    add_current_point(kama_entry, kama_series, lambda v: f"{float(v):.1f}%" if pd.notna(v) else None)
                                    full_chart_data['流动性比例KAMA'] = kama_entry

            elif chart_index == 1:
                stock_series = getattr(self, 'trend_stock_count', None)
                if stock_series is not None and not stock_series.empty:
                    stock_series = stock_series.dropna().sort_index()
                    if not stock_series.empty:
                        stock_entry = {
                            'x': stock_series.index,
                            'y': stock_series.values,
                            'color': 'orange',
                            'linewidth': 1.5,
                            'ylabel': '数量(只)',
                            'format_date': format_date,
                        }
                        add_current_point(stock_entry, stock_series, lambda v: format_count(v, '?'))
                        full_chart_data['趋势个股数量'] = stock_entry

            else:
                style_payload = self.build_market_style_full_chart_data(chart_index - 2)
                if style_payload:
                    return style_payload

        except Exception as e:
            print(f"[WARN] ???????????: {e}")

        return full_chart_data
    def build_market_style_full_chart_data(self, chart_index):
        """构建市场风格图表的全量数据"""
        configs = getattr(self, 'market_style_configs', [])
        if not configs or chart_index < 0 or chart_index >= len(configs):
            return {}

        try:
            if self.market_style_data is None or self.market_style_data.empty:
                try:
                    self.market_style_data = self.market_indicators.load_market_style_ratios()
                except Exception as load_err:
                    print(f"[WARN] 重新加载市场风格数据失败: {load_err}")
                    return {}

            config = configs[chart_index]
            key = config.get('key')
            if not key or key not in self.market_style_data.columns:
                return {}

            series = self.market_style_data[key].dropna()
            if series.empty:
                return {}

            series = series.sort_index()

            def _format_date(dt_obj, _pos, fmt='%Y-%m-%d'):
                try:
                    return dt_obj.strftime(fmt)
                except Exception:
                    return str(dt_obj)

            payload = {
                config['title']: {
                    'x': series.index,
                    'y': series.values,
                    'color': config.get('color', 'blue'),
                    'linewidth': 1.5,
                    'ylabel': '比值',
                    'format_date': lambda value, pos, func=_format_date: func(value, pos)
                }
            }

            last_idx = series.index[-1]
            last_val = series.iloc[-1]
            if pd.notna(last_val):
                payload[config['title']]['current_point'] = (last_idx, last_val)
                payload[config['title']]['annotation'] = f'{float(last_val):.4f}'

            return payload

        except Exception as e:
            print(f"[WARN] 构建市场风格全量数据时出错: {e}")
            return {}

    def show_chart_window(self, chart_index):
        """显示放大后的单个图表窗口"""
        chart_data = getattr(self, 'saved_chart_data', None) or getattr(self, '_chart_data', [])
        if not chart_data:
            print("[INFO] 没有可用的图表数据用于放大显示")
            return

        if chart_index < 0 or chart_index >= len(chart_data):
            print(f"[WARN] 图表索引 {chart_index} 超出范围")
            return

        if chart_index >= len(self.chart_titles):
            title = f"图表 {chart_index + 1}"
        else:
            title = self.chart_titles[chart_index]

        figure_payload = self.build_full_chart_data(chart_index) or chart_data[chart_index]

        try:
            window = ChartWindow(title, figure_payload, self)
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            window.destroyed.connect(lambda _=None, w=window: self._cleanup_chart_window(w))
            window.show()
            self.open_chart_windows.append(window)
        except Exception as e:
            import traceback
            print(f"[ERROR] 显示放大图表时出错: {e}")
            print(traceback.format_exc())

    def show_market_style_chart_window(self, chart_index):
        """显示市场风格图表的放大窗口"""
        configs = getattr(self, 'market_style_configs', [])
        if not configs or chart_index < 0 or chart_index >= len(configs):
            print(f"[WARN] 市场风格图表索引 {chart_index} 超出范围")
            return

        title = configs[chart_index].get('title', f'市场风格图表{chart_index + 1}')
        payload = self.build_market_style_full_chart_data(chart_index) or self.market_style_plot_data.get(chart_index)

        if not payload:
            print("[INFO] 暂无可放大的市场风格数据")
            return

        try:
            window = ChartWindow(title, payload, self)
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            window.destroyed.connect(lambda _=None, w=window: self._cleanup_chart_window(w))
            window.show()
            self.open_chart_windows.append(window)
        except Exception as e:
            import traceback
            print(f"[ERROR] 显示市场风格放大图表失败: {e}")
            print(traceback.format_exc())

    def _cleanup_chart_window(self, window):
        try:
            if window in self.open_chart_windows:
                self.open_chart_windows.remove(window)
        except Exception:
            pass

    def _extract_datetime_values(self, x_values):
        """提取序列中的交易日日期列表"""
        if x_values is None:
            return []

        try:
            if isinstance(x_values, (pd.DatetimeIndex, pd.PeriodIndex)):
                return [pd.Timestamp(val) for val in x_values if pd.notna(val)]
        except Exception:
            pass

        try:
            if isinstance(x_values, pd.Index) and hasattr(x_values, 'dtype'):
                if np.issubdtype(x_values.dtype, np.datetime64):
                    return [pd.Timestamp(val) for val in x_values if pd.notna(val)]
        except Exception:
            pass

        try:
            if hasattr(x_values, 'dtype') and np.issubdtype(x_values.dtype, np.datetime64):
                return [pd.Timestamp(val) for val in list(x_values) if pd.notna(val)]
        except Exception:
            pass

        if isinstance(x_values, pd.Series) and hasattr(x_values, 'dtype'):
            if np.issubdtype(x_values.dtype, np.datetime64):
                return [pd.Timestamp(val) for val in x_values if pd.notna(val)]

        if isinstance(x_values, (list, tuple)):
            if not x_values:
                return []
            first = x_values[0]
            if isinstance(first, (pd.Timestamp, datetime)):
                return [pd.Timestamp(val) for val in x_values if pd.notna(val)]
            if hasattr(first, 'to_pydatetime'):
                converted = []
                for val in x_values:
                    try:
                        converted.append(pd.Timestamp(val))
                    except Exception:
                        return []
                return converted
            return []

        return []

    def _build_trading_day_map(self, chart_data):
        """构建日期到连续序号的映射，移除非交易日空档"""
        all_dates = []
        for series_data in chart_data.values():
            dates = self._extract_datetime_values(series_data.get('x'))
            if dates:
                all_dates.extend(dates)

        if not all_dates:
            return {}, []

        unique_dates = sorted(set(all_dates))
        date_position_map = {date: idx for idx, date in enumerate(unique_dates)}
        return date_position_map, unique_dates

    def _apply_trading_day_ticks(self, ax, ordered_dates):
        """根据交易日序列设置X轴刻度"""
        if not ordered_dates:
            return

        total = len(ordered_dates)
        if total == 0:
            return

        max_ticks = 6
        interval = max(1, total // max_ticks)

        tick_positions = list(range(0, total, interval))
        if tick_positions[-1] != total - 1:
            tick_positions.append(total - 1)

        tick_labels = [ordered_dates[pos].strftime('%Y-%m-%d') for pos in tick_positions]

        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=7)
        ax.set_xlim(-0.5, total - 0.5)

    def plot_series_data(self, ax, series_name, series_data, date_position_map=None):
        """绘制单个数据系列"""
        try:
            x_values = series_data.get('x')
            if x_values is None:
                return

            positions = []
            position_lookup = None

            # 如果提供了交易日映射，优先使用映射到连续序号
            datetime_values = self._extract_datetime_values(x_values) if date_position_map else []
            if date_position_map and datetime_values:
                positions = []
                fallback = False
                for dt in datetime_values:
                    pos = date_position_map.get(dt)
                    if pos is None:
                        fallback = True
                        break
                    positions.append(pos)
                if fallback:
                    # 极端情况下缺少映射，退回到顺序索引
                    positions = list(range(len(datetime_values)))
                    position_lookup = {dt: idx for idx, dt in enumerate(datetime_values)}
                else:
                    position_lookup = date_position_map
            else:
                if isinstance(x_values, (pd.Index, pd.Series)):
                    positions = list(x_values)
                elif hasattr(x_values, 'tolist'):
                    positions = x_values.tolist()
                else:
                    positions = list(x_values)

            # 处理不同类型的数据
            if 'y_up' in series_data:
                y_up = series_data['y_up']
                y_up_values = y_up.values if hasattr(y_up, 'values') else y_up
                ax.plot(positions, y_up_values,
                        color=series_data.get('color_up', series_data.get('color', 'red')),
                        linewidth=series_data.get('linewidth', 1.5),
                        label=f'{series_name}(涨停)')

                if 'y_down' in series_data:
                    y_down = series_data['y_down']
                    y_down_values = y_down.values if hasattr(y_down, 'values') else y_down
                    ax.plot(positions, y_down_values,
                            color=series_data.get('color_down', 'green'),
                            linewidth=series_data.get('linewidth', 1.5),
                            label=f'{series_name}(跌停)')
            else:
                y_values = series_data.get('y')
                if y_values is None:
                    return
                y_plot = y_values.values if hasattr(y_values, 'values') else y_values
                ax.plot(positions, y_plot,
                        color=series_data.get('color', 'blue'),
                        linewidth=series_data.get('linewidth', 1.5),
                        label=series_name)

            # 标记当前点
            if 'current_point' in series_data:
                current_x, current_y = series_data['current_point']
                plot_x = current_x
                if position_lookup is not None:
                    try:
                        plot_x = position_lookup.get(pd.Timestamp(current_x))
                    except Exception:
                        try:
                            plot_x = position_lookup.get(pd.Timestamp(str(current_x)))
                        except Exception:
                            plot_x = None
                if plot_x is not None:
                    ax.plot([plot_x], [current_y], 'ro', markersize=6)
                    if 'annotation' in series_data:
                        ax.annotate(series_data['annotation'],
                                    xy=(plot_x, current_y),
                                    xytext=(10, 10),
                                    textcoords='offset points',
                                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                                    fontsize=8)

        except Exception as e:
            print(f"[ERROR] 绘制数据系列 {series_name} 时出错: {e}")


def main():
    print("[INFO] 启动Market Cross-Section Observation程序...")

    try:
        app = QApplication(sys.argv)

        # 设置应用程序图标和名称
        app.setApplicationName("Market Cross-Section Observation")
        app.setApplicationVersion("1.0")

        print("[INFO] 创建主窗口...")
        # 创建主窗口
        window = MarketCrossSectionObservation()
        print("[INFO] 显示主窗口...")
        window.show()

        print("[INFO] 进入主事件循环...")
        sys.exit(app.exec())

    except Exception as e:
        import traceback
        print(f"[ERROR] 程序启动失败: {e}")
        print(traceback.format_exc())

if __name__ == '__main__':
    main()
