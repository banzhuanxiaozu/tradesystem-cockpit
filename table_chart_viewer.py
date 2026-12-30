#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple, standalone spreadsheet chart viewer.

Features:
- Pick a CSV/XLSX file and optionally select sheet.
- Choose x 轴列（或使用索引）和多条 y 轴列，绘制折线图。
- Matplotlib 风格与市场结构/趋势流动性查看器一致（浅黄背景、网格、导航工具栏）。
"""

import os
import sys
import traceback

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QComboBox,
    QVBoxLayout,
    QWidget,
    QGroupBox,
    QDialog,
    QCheckBox,
)

from font_config import ensure_chinese_font

# Match existing viewer palette
ensure_chinese_font()
plt.rcParams.update(
    {
        "figure.facecolor": "#FFFBE6",
        "axes.facecolor": "#FFFBE6",
        "axes.grid": True,
        "grid.color": "#E0E0E0",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "font.size": 10,
        "lines.linewidth": 1.8,
    }
)





def render_chart_on_ax(ax, x_values, x_label, df, y_cols, h_lines, x_is_date, title, ma_windows=None, show_original=True, highlight_series=None, highlight_thresholds=None, highlight_ma_series=None, highlight_ma_thresholds=None):
    """Shared plotting logic for main window and popup."""
    if ma_windows is None:
        ma_windows = []

    for col in y_cols:
        try:
            y = pd.to_numeric(df[col], errors="coerce")
        except Exception:
            continue
        
        line_color = None
        # Plot original series
        if show_original:
            line, = ax.plot(x_values, y, label=col)
            line_color = line.get_color()
        else:
            # If not showing original, we still need a color for the MA
            # We can use a dummy plot or cycle colors. 
            # Simplest is to plot invisible line to advance cycler and get color
            line, = ax.plot(x_values, y, label=col, alpha=0)
            line_color = line.get_color()
        
        # Plot Moving Averages
        for i, w in enumerate(ma_windows):
            if len(y) >= w:
                ma = y.rolling(window=w).mean()
                # First MA is orange, others follow line color
                c = "orange" if i == 0 else line_color
                ax.plot(x_values, ma, color=c, linestyle="--", alpha=0.8 if i == 0 else 0.6, linewidth=1.5 if i == 0 else 1.0, label=f"{col} MA{w}")

    # Draw background highlights
    if highlight_series is not None:
        # 1. Threshold highlights
        if highlight_thresholds:
            # Colors for different thresholds (can be extended)
            highlight_colors = ["#FFCDD2", "#E1BEE7", "#C5CAE9", "#B2DFDB"]  # Red, Purple, Indigo, Teal (light)
            
            for i, threshold in enumerate(highlight_thresholds):
                color = highlight_colors[i % len(highlight_colors)]
                mask = (highlight_series > threshold).to_numpy()
                _draw_highlight_spans(ax, mask, color, f"Highlight > {threshold}")

        # 2. MA highlights (Value > MA)
        if highlight_ma_series is not None:
            mask = (highlight_series > highlight_ma_series).to_numpy()
            _draw_highlight_spans(ax, mask, "#FFE0B2", "Highlight > MA")  # Light Orange

        # 3. MA Threshold highlights (MA > Threshold)
        if highlight_ma_series is not None and highlight_ma_thresholds:
            # Colors for different thresholds (can be extended)
            # Use a different palette, e.g., Blues
            ma_highlight_colors = ["#B3E5FC", "#81D4FA", "#4FC3F7", "#29B6F6"]
            
            for i, threshold in enumerate(highlight_ma_thresholds):
                color = ma_highlight_colors[i % len(ma_highlight_colors)]
                mask = (highlight_ma_series > threshold).to_numpy()
                _draw_highlight_spans(ax, mask, color, f"Highlight MA > {threshold}")


    # Draw horizontal lines
    for h_val in h_lines:
        ax.axhline(y=h_val, color="gray", linestyle="--", alpha=0.7, linewidth=1.2)

    # ax.set_title(title, fontsize=12)
    # ax.set_xlabel(x_label)
    ax.set_ylabel("值")
    ax.grid(True, linestyle="--", alpha=0.35)
    # Move legend outside to the right
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, fontsize=8, handlelength=1.2)
    
    if x_is_date:
        # Optimize x-axis ticks if too dense
        n = len(x_values)
        max_ticks = 15
        if n > max_ticks:
            step = (n + max_ticks - 1) // max_ticks
            ticks = list(range(0, n, step))
            ax.set_xticks(ticks)
        ax.tick_params(axis="x", labelrotation=45)


def _draw_highlight_spans(ax, mask, color, label_prefix):
    """Helper to draw spans from boolean mask."""
    import numpy as np
    padded_mask = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded_mask.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    
    first = True
    for start, end in zip(starts, ends):
        label = label_prefix if first else ""
        ax.axvspan(start - 0.5, end - 1 + 0.5, color=color, alpha=0.3, label=label)
        first = False



class CustomNavigationToolbar(NavigationToolbar):
    def save_figure(self, *args, **kwargs):
        # Save original states
        axes_states = []
        for ax in self.canvas.figure.axes:
            axes_states.append({
                'ax': ax,
                'title_vis': ax.title.get_visible(),
                'xlabel_vis': ax.xaxis.label.get_visible(),
                # We assume labelbottom is True by default in this app, 
                # but let's just force it off and on.
            })
            
            # Hide elements
            ax.title.set_visible(False)
            ax.xaxis.label.set_visible(False)
            # ax.tick_params(axis='x', labelbottom=False)
        
        # Re-layout to reclaim space
        self.canvas.figure.tight_layout()
            
        try:
            # Use context to set high DPI for saving
            with plt.rc_context({'savefig.dpi': 300}):
                super().save_figure(*args, **kwargs)
        finally:
            # Restore elements
            for state in axes_states:
                ax = state['ax']
                ax.title.set_visible(state['title_vis'])
                ax.xaxis.label.set_visible(state['xlabel_vis'])
                # ax.tick_params(axis='x', labelbottom=True)
            
            # Restore layout
            self.canvas.figure.tight_layout()
            self.canvas.draw_idle()


class ChartPopup(QDialog):
    def __init__(self, parent=None, title="图表放大"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1200, 800)
        # Make it a bit independent window-like
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMinMaxButtonsHint)
        
        layout = QVBoxLayout(self)
        self.figure = Figure(figsize=(12, 8), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = CustomNavigationToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

    def plot(self, **kwargs):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        render_chart_on_ax(ax, **kwargs)
        self.figure.tight_layout()
        self.canvas.draw()


class TableChartViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("表格图表查看器")
        self.df: pd.DataFrame | None = None
        self.sheet_map: dict[str, str] = {}

        central = QWidget(self)
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # --- Top Control Area (Grouped) ---
        control_group = QGroupBox("数据与配置")
        control_layout = QVBoxLayout(control_group)
        control_layout.setSpacing(8)

        # 1. File selection
        file_row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("选择 CSV 或 Excel 文件...")
        browse_btn = QPushButton("选择文件")
        browse_btn.clicked.connect(self._choose_file)
        file_row.addWidget(QLabel("文件路径:"))
        file_row.addWidget(self.path_edit)
        file_row.addWidget(browse_btn)
        control_layout.addLayout(file_row)

        # 2. Data selection grid
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        # Row 0: Sheet
        grid.addWidget(QLabel("表/Sheet:"), 0, 0, alignment=Qt.AlignmentFlag.AlignRight)
        self.sheet_combo = QComboBox()
        self.sheet_combo.currentIndexChanged.connect(self._load_selected_sheet)
        grid.addWidget(self.sheet_combo, 0, 1)

        # Row 1: X Axis
        grid.addWidget(QLabel("X轴列:"), 1, 0, alignment=Qt.AlignmentFlag.AlignRight)
        self.x_combo = QComboBox()
        grid.addWidget(self.x_combo, 1, 1)

        # Row 2: Horizontal Lines
        grid.addWidget(QLabel("Y轴横线:"), 2, 0, alignment=Qt.AlignmentFlag.AlignRight)
        self.hlines_edit = QLineEdit()
        self.hlines_edit.setPlaceholderText("输入数值，用逗号分隔")
        grid.addWidget(self.hlines_edit, 2, 1)

        # Row 3: MA
        grid.addWidget(QLabel("均线(MA):"), 3, 0, alignment=Qt.AlignmentFlag.AlignRight)
        self.ma_edit = QLineEdit()
        self.ma_edit.setPlaceholderText("输入周期，用逗号分隔")
        grid.addWidget(self.ma_edit, 3, 1)

        # Row 4: Date Range
        grid.addWidget(QLabel("日期范围:"), 4, 0, alignment=Qt.AlignmentFlag.AlignRight)
        date_row = QHBoxLayout()
        self.start_date_edit = QLineEdit()
        self.start_date_edit.setPlaceholderText("开始日期 (YYYYMMDD)")
        self.end_date_edit = QLineEdit()
        self.end_date_edit.setPlaceholderText("结束日期")
        date_row.addWidget(self.start_date_edit)
        date_row.addWidget(QLabel("-"))
        date_row.addWidget(self.end_date_edit)
        grid.addLayout(date_row, 4, 1)

        # Row 5: Y Axis
        grid.addWidget(QLabel("Y轴列(多选):"), 5, 0, alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        self.y_list = QListWidget()
        self.y_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        self.y_list.setMaximumHeight(120) # Limit height
        grid.addWidget(self.y_list, 5, 1)

        # Row 6: Highlight Condition
        grid.addWidget(QLabel("高亮条件:"), 6, 0, alignment=Qt.AlignmentFlag.AlignRight)
        hl_row = QHBoxLayout()
        self.hl_col_combo = QComboBox()
        self.hl_col_combo.setPlaceholderText("选择列")
        self.hl_val_edit = QLineEdit()
        self.hl_val_edit.setPlaceholderText("阈值(>val)，逗号分隔")
        self.hl_ma_edit = QLineEdit()
        self.hl_ma_edit.setPlaceholderText("MA周期(>MA)")
        self.hl_ma_edit.setFixedWidth(100)
        self.hl_ma_val_edit = QLineEdit()
        self.hl_ma_val_edit.setPlaceholderText("MA阈值(MA>val)")
        self.hl_ma_val_edit.setFixedWidth(100)
        hl_row.addWidget(self.hl_col_combo, stretch=1)
        hl_row.addWidget(self.hl_val_edit, stretch=1)
        hl_row.addWidget(self.hl_ma_edit, stretch=0)
        hl_row.addWidget(self.hl_ma_val_edit, stretch=0)
        grid.addLayout(hl_row, 6, 1)

        control_layout.addLayout(grid)
        main_layout.addWidget(control_group)

        # --- Action Buttons ---
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        
        self.reverse_check = QCheckBox("倒序绘制")
        btn_row.addWidget(self.reverse_check)

        self.show_origin_check = QCheckBox("显示原始数据")
        self.show_origin_check.setChecked(True)
        btn_row.addWidget(self.show_origin_check)
        
        self.plot_btn = QPushButton("绘制图表")
        self.plot_btn.setMinimumWidth(100)
        self.plot_btn.clicked.connect(self._plot_chart)
        
        self.pop_btn = QPushButton("🔍 放大/弹窗")
        self.pop_btn.setMinimumWidth(100)
        self.pop_btn.clicked.connect(self._open_popup)

        btn_row.addWidget(self.plot_btn)
        btn_row.addWidget(self.pop_btn)
        main_layout.addLayout(btn_row)

        # --- Plot Area ---
        self.figure = Figure(figsize=(10, 6), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        
        plot_layout = QVBoxLayout()
        plot_layout.addWidget(self.toolbar)
        plot_layout.addWidget(self.canvas)
        
        # Add plot area to main layout with stretch
        main_layout.addLayout(plot_layout, stretch=1)

        self.resize(1100, 850)

    # -------------------- File & sheet handling --------------------
    def _choose_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择数据文件",
            os.path.expanduser("~/Downloads"),
            "数据文件 (*.csv *.xlsx *.xls);;所有文件 (*.*)",
        )
        if not file_path:
            return
        self.path_edit.setText(file_path)
        self._init_sheets(file_path)

    def _init_sheets(self, file_path: str):
        self.sheet_combo.blockSignals(True)
        self.sheet_combo.clear()
        self.sheet_map.clear()

        try:
            ext = os.path.splitext(file_path)[1].lower()
            if ext in [".xlsx", ".xls"]:
                excel = pd.ExcelFile(file_path)
                for name in excel.sheet_names:
                    self.sheet_map[name] = name
                    self.sheet_combo.addItem(name, name)
            else:
                # treat as CSV
                name = "CSV"
                self.sheet_map[name] = name
                self.sheet_combo.addItem(name, name)
            self.sheet_combo.blockSignals(False)
            self._load_selected_sheet()
        except Exception as exc:
            self.sheet_combo.blockSignals(False)
            QMessageBox.critical(self, "加载失败", f"读取文件失败:\n{exc}")

    def _load_selected_sheet(self):
        file_path = self.path_edit.text().strip()
        if not file_path:
            return
        sheet_key = self.sheet_combo.currentData()
        if sheet_key is None:
            return
        try:
            ext = os.path.splitext(file_path)[1].lower()
            if ext in [".xlsx", ".xls"]:
                self.df = pd.read_excel(file_path, sheet_name=sheet_key)
            else:
                self.df = pd.read_csv(file_path)
            if self.df.empty:
                QMessageBox.warning(self, "提示", "表格为空。")
            self._populate_columns()
        except Exception as exc:
            QMessageBox.critical(self, "加载失败", f"读取表/Sheet 失败:\n{exc}")

    def _populate_columns(self):
        if self.df is None:
            return
        cols = list(self.df.columns)
        self.x_combo.clear()
        self.x_combo.addItem("索引", None)
        for col in cols:
            self.x_combo.addItem(col, col)
            
        self.hl_col_combo.clear()
        self.hl_col_combo.addItem("无", None)
        for col in cols:
            self.hl_col_combo.addItem(col, col)

        self.y_list.clear()
        for col in cols:
            item = QListWidgetItem(col)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.y_list.addItem(item)

        # Default X-axis to the first column (Column A) if available
        if cols:
            self.x_combo.setCurrentIndex(1)

    # -------------------- Plotting --------------------
    def _parse_x(self, series: pd.Series):
        """Return a safe x-axis sequence and whether it represents dates."""
        if pd.api.types.is_datetime64_any_dtype(series):
            return series.dt.strftime("%Y-%m-%d").fillna(""), True

        # 1. Try explicit YYYYMMDD format (common in finance/user data)
        try:
            parsed = pd.to_datetime(series, format="%Y%m%d", errors="coerce")
            if parsed.notna().sum() >= len(series) * 0.6:
                return parsed.dt.strftime("%Y-%m-%d").fillna(""), True
        except Exception:
            pass

        # 2. Try generic parse (treat as date if majority succeeds)
        try:
            parsed = pd.to_datetime(series, errors="coerce")
            if parsed.notna().sum() >= len(series) * 0.6:
                return parsed.dt.strftime("%Y-%m-%d").fillna(""), True
        except Exception:
            pass

        # Prefer numeric if most values are numeric (handles object dtypes with floats)
        if pd.api.types.is_numeric_dtype(series):
            return series, False
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().sum() >= len(series) * 0.6:
            return numeric, False

        # Fallback to strings to avoid categorical type errors on mixed types
        return series.fillna("").astype(str), False

    def _get_plot_params(self):
        """Helper to gather all plotting parameters."""
        if self.df is None or self.df.empty:
            QMessageBox.warning(self, "提示", "请先加载有效的表格。")
            return None

        # Handle reversal
        if self.reverse_check.isChecked():
            plot_df = self.df.iloc[::-1]
        else:
            plot_df = self.df

        x_data_key = self.x_combo.currentData()
        if x_data_key is None:
            x_series = pd.Series(plot_df.index)
            x_label = "索引"
        else:
            x_series = plot_df[x_data_key]
            x_label = str(x_data_key)
        x_values, x_is_date = self._parse_x(x_series)

        # Filter by date range if applicable
        if x_is_date:
            start_txt = self.start_date_edit.text().strip()
            end_txt = self.end_date_edit.text().strip()
            if start_txt or end_txt:
                try:
                    # Helper to normalize date string to YYYY-MM-DD
                    def normalize_date(s):
                        if not s: return None
                        # Try parsing user input
                        return pd.to_datetime(s).strftime("%Y-%m-%d")
                    
                    s_date = normalize_date(start_txt)
                    e_date = normalize_date(end_txt)
                    
                    mask = pd.Series([True] * len(x_values), index=x_values.index)
                    if s_date:
                        mask &= (x_values >= s_date)
                    if e_date:
                        mask &= (x_values <= e_date)
                    
                    # Apply filter
                    x_values = x_values[mask]
                    plot_df = plot_df.loc[mask]
                except Exception:
                    # Ignore date parse errors in filter
                    pass

        y_cols = []
        for idx in range(self.y_list.count()):
            item = self.y_list.item(idx)
            if item.checkState() == Qt.CheckState.Checked:
                y_cols.append(item.text())
        if not y_cols:
            QMessageBox.warning(self, "提示", "请选择至少一个 Y 轴列。")
            return None
            
        # Parse horizontal lines
        h_lines = []
        h_text = self.hlines_edit.text().strip()
        if h_text:
            parts = h_text.replace("，", ",").split(",")
            for p in parts:
                try:
                    val = float(p.strip())
                    h_lines.append(val)
                except ValueError:
                    pass

        # Parse MA windows
        ma_windows = []
        ma_text = self.ma_edit.text().strip()
        if ma_text:
            parts = ma_text.replace("，", ",").split(",")
            for p in parts:
                try:
                    val = int(p.strip())
                    if val > 0:
                        ma_windows.append(val)
                except ValueError:
                    pass

        # Parse Highlight settings
        highlight_series = None
        highlight_thresholds = []
        highlight_ma_series = None
        highlight_ma_thresholds = []
        
        hl_col = self.hl_col_combo.currentData()
        if hl_col:
            try:
                # Need full series for MA calculation if filtering is applied
                full_series = pd.to_numeric(self.df[hl_col], errors="coerce")
                
                # 1. Parse Thresholds
                hl_text = self.hl_val_edit.text().strip()
                if hl_text:
                    parts = hl_text.replace("，", ",").split(",")
                    for p in parts:
                        try:
                            val = float(p.strip())
                            highlight_thresholds.append(val)
                        except ValueError:
                            pass
                
                # 2. Parse MA and MA Thresholds
                ma_text = self.hl_ma_edit.text().strip()
                if ma_text:
                    try:
                        ma_win = int(ma_text)
                        if ma_win > 0:
                            # Calculate MA on full series
                            full_ma = full_series.rolling(window=ma_win).mean()
                            # Slice to match plot_df
                            highlight_ma_series = full_ma.loc[plot_df.index]
                            
                            # Parse MA Thresholds
                            ma_val_text = self.hl_ma_val_edit.text().strip()
                            if ma_val_text:
                                parts = ma_val_text.replace("，", ",").split(",")
                                for p in parts:
                                    try:
                                        val = float(p.strip())
                                        highlight_ma_thresholds.append(val)
                                    except ValueError:
                                        pass
                    except ValueError:
                        pass
                
                # Slice highlight series to match plot_df
                highlight_series = full_series.loc[plot_df.index]
                
            except Exception:
                pass

        return {
            "x_values": x_values,
            "x_label": x_label,
            "df": plot_df,
            "y_cols": y_cols,
            "h_lines": h_lines,
            "ma_windows": ma_windows,
            "x_is_date": x_is_date,
            "show_original": self.show_origin_check.isChecked(),
            "title": os.path.basename(self.path_edit.text()),
            "highlight_series": highlight_series,
            "highlight_thresholds": highlight_thresholds,
            "highlight_ma_series": highlight_ma_series,
            "highlight_ma_thresholds": highlight_ma_thresholds
        }

    def _plot_chart(self):
        params = self._get_plot_params()
        if not params:
            return

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        render_chart_on_ax(ax, **params)
        self.figure.tight_layout()
        self.canvas.draw()
        
    def _open_popup(self):
        params = self._get_plot_params()
        if not params:
            return
            
        popup = ChartPopup(self, title=f"放大查看 - {params['title']}")
        popup.plot(**params)
        popup.exec()


def main():
    app = QApplication(sys.argv)
    viewer = TableChartViewer()
    viewer.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
