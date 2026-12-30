#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PyQt6 viewer for the Trend Liquidity HMM indicator.

The layout mimics the Market Structure Viewer style while focusing on
state-centric visuals: time series highlighting, state distribution,
transition matrix heatmap, and future probability projection.
"""

import os
import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from PyQt6.QtCore import Qt, QDate
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QFileDialog,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QMainWindow,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from font_config import ensure_chinese_font
from ui_scaling import apply_screen_scaling

# 尝试加载 HMM 分析模块（本地 numpy / scikit-learn 可能 ABI 不兼容）
ANALYSIS_IMPORT_ERROR: str | None = None
try:
    from trend_liquidity_hmm_analysis import (
        DEFAULT_OUTPUT_CSV,
        DEFAULT_OUTPUT_DURATIONS,
        DEFAULT_OUTPUT_FUTURE,
        DEFAULT_OUTPUT_TRANSITIONS,
        compute_state_durations,
        run_hmm_analysis,
        state_labels_for_count,
    )
except Exception as exc:  # pragma: no cover - 兼容运行时环境
    ANALYSIS_IMPORT_ERROR = f"{exc}"

    # 回退到静态路径，便于在无法导入依赖时仍能读取已有 CSV
    _BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    _DATA_DIR = os.path.join(_BASE_DIR, "data")
    DEFAULT_OUTPUT_CSV = os.path.join(_DATA_DIR, "hmm_trend_liquidity_states.csv")
    DEFAULT_OUTPUT_TRANSITIONS = os.path.join(_DATA_DIR, "hmm_trend_liquidity_transition_matrix.csv")
    DEFAULT_OUTPUT_DURATIONS = os.path.join(_DATA_DIR, "hmm_trend_liquidity_state_durations.csv")
    DEFAULT_OUTPUT_FUTURE = os.path.join(_DATA_DIR, "hmm_trend_liquidity_future_probabilities.csv")

    def state_labels_for_count(n_states: int) -> list[str]:
        labels = [
            "恐慌性探底",
            "熊市反弹",
            "低位快速杀跌",
            "筑底/复苏初期",
            "加速下跌",
            "中位快速回调",
            "牛市主升浪",
            "高位放量杀跌",
            "牛市中继/盘整",
            "高位盘整/筑顶",
            "极端高亢/顶部",
        ]
        return [labels[i] if i < len(labels) else f"状态{i}" for i in range(n_states)]

    def compute_state_durations(states: np.ndarray, index: pd.Index, state_names: list[str]) -> pd.DataFrame:
        durations: list[dict[str, object]] = []
        if len(states) == 0:
            return pd.DataFrame(columns=["state", "state_name", "occurrences", "avg_duration_days", "max_duration_days"])

        current_state = states[0]
        run_length = 1
        start_date = index[0]
        for prev, curr, date in zip(states[:-1], states[1:], index[1:]):
            if curr == prev:
                run_length += 1
                continue
            durations.append(
                {
                    "state": current_state,
                    "state_name": state_names[current_state],
                    "start_date": start_date,
                    "end_date": date,
                    "duration_days": run_length,
                }
            )
            current_state = curr
            run_length = 1
            start_date = date
        durations.append(
            {
                "state": current_state,
                "state_name": state_names[current_state],
                "start_date": start_date,
                "end_date": index[-1],
                "duration_days": run_length,
            }
        )
        durations_df = pd.DataFrame(durations)
        if durations_df.empty:
            return durations_df
        summary = durations_df.groupby(["state", "state_name"])["duration_days"].agg(["count", "mean", "max"])
        summary = summary.rename(columns={"count": "occurrences", "mean": "avg_duration_days", "max": "max_duration_days"})
        return summary.reset_index()

    def run_hmm_analysis(*_args, **_kwargs):
        raise RuntimeError(
            "无法运行 HMM 分析：依赖加载失败（可能是 numpy 与 scikit-learn/hmmlearn 二进制不兼容）。\n"
            f"原始错误：{ANALYSIS_IMPORT_ERROR}"
        )

# Configure matplotlib for Chinese labels compatibility
ensure_chinese_font()

LEGACY_LABEL_MAP: dict[str, str] = {"加速上涨": "加速下跌"}

STATE_STYLE_PRESETS: dict[int, tuple[str, float]] = {
    0: ("bearish", 0.55),
    1: ("bearish", 0.35),
    2: ("bearish", 0.20),
    3: ("neutral", 0.55),
    4: ("bearish", 0.40),
    5: ("neutral", 0.25),
    6: ("bullish", 0.10),
    7: ("bearish", -0.05),
    8: ("bullish", 0.05),
    9: ("neutral", 0.00),
    10: ("bullish", -0.10),
}

class TrendLiquidityHMMViewer(QWidget):
    """Trend liquidity state viewer with PyQt6 front-end."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setFont(QFont("Microsoft YaHei", 9))
        apply_screen_scaling(self, width_ratio=0.88, height_ratio=0.85, min_width=1280, min_height=820)
        self.data_path = DEFAULT_OUTPUT_CSV
        self.transition_path = DEFAULT_OUTPUT_TRANSITIONS
        self.duration_path = DEFAULT_OUTPUT_DURATIONS
        self.future_path = DEFAULT_OUTPUT_FUTURE
        self.base_category_colors = {
            "bearish": "#e03131",
            "neutral": "#3b5bdb",
            "bullish": "#2f9e44",
        }
        self._fallback_cycle = ["neutral", "bullish", "bearish"]
        self.palette: list[str] = self._build_state_palette(11)

        self.df: pd.DataFrame | None = None
        self.filtered_df: pd.DataFrame | None = None
        self.transition_df: pd.DataFrame | None = None
        self.duration_df: pd.DataFrame | None = None
        self.future_df: pd.DataFrame | None = None
        self.state_labels: list[str] = []
        self.summary_labels: dict[str, QLabel] = {}
        self.filtered_duration_summary: pd.DataFrame | None = None
        self.filtered_transition_matrix: pd.DataFrame | None = None
        self.recent_state_distribution: pd.Series | None = None
        self.filtered_segments: list[dict[str, object]] = []
        self.filtered_transition_positions: list[int] = []
        self.filtered_transition_dates: list[pd.Timestamp] = []
        self._mute_empty_warning: bool = False
        self._hover_state_idx: int | None = None
        self._main_axis = None
        self.analysis_available: bool = ANALYSIS_IMPORT_ERROR is None
        self.analysis_error_hint: str = self._build_dependency_hint(ANALYSIS_IMPORT_ERROR)
        self._analysis_warning_shown: bool = False

        self._build_ui()
        if not self.analysis_available:
            self.recompute_button.setEnabled(False)
            self.recompute_button.setToolTip(self.analysis_error_hint)
        self.load_data(initial=True)

    # ------------------------------------------------------------------
    # UI construction

    def _build_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        control_layout = QHBoxLayout()
        control_layout.setSpacing(6)

        control_layout.addWidget(QLabel("起始日期:"))
        self.start_date_edit = QDateEdit(calendarPopup=True)
        self.start_date_edit.setDisplayFormat("yyyy-MM-dd")
        control_layout.addWidget(self.start_date_edit)

        control_layout.addWidget(QLabel("结束日期:"))
        self.end_date_edit = QDateEdit(calendarPopup=True)
        self.end_date_edit.setDisplayFormat("yyyy-MM-dd")
        control_layout.addWidget(self.end_date_edit)

        control_layout.addWidget(QLabel("状态筛选:"))
        self.state_combo = QComboBox()
        self.state_combo.addItem("全部")
        control_layout.addWidget(self.state_combo)

        self.highlight_selected_checkbox = QCheckBox("仅突出选中状态")
        self.highlight_selected_checkbox.setChecked(False)
        control_layout.addWidget(self.highlight_selected_checkbox)

        self.refresh_button = QPushButton("刷新数据")
        self.refresh_button.clicked.connect(self.refresh_data)
        control_layout.addWidget(self.refresh_button)

        self.recompute_button = QPushButton("重新计算")
        self.recompute_button.clicked.connect(self.recompute_hmm)
        control_layout.addWidget(self.recompute_button)

        self.export_button = QPushButton("导出CSV")
        self.export_button.clicked.connect(self.export_filtered_data)
        control_layout.addWidget(self.export_button)

        self.enlarge_button = QPushButton("放大状态分段")
        self.enlarge_button.clicked.connect(self.show_enlarged_chart)
        control_layout.addWidget(self.enlarge_button)

        control_layout.addStretch()
        main_layout.addLayout(control_layout)

        summary_frame = QFrame()
        summary_frame.setFrameShape(QFrame.Shape.StyledPanel)
        summary_frame.setObjectName("summaryFrame")
        summary_layout = QGridLayout(summary_frame)
        summary_layout.setContentsMargins(12, 6, 12, 6)
        summary_layout.setHorizontalSpacing(24)
        summary_layout.setVerticalSpacing(4)

        summary_specs = [
            ("current_state", "当前状态"),
            ("state_duration", "已持续天数"),
            ("last_switch", "最近转折日"),
            ("future_projection", "未来5日最可能状态"),
        ]
        for col, (key, title) in enumerate(summary_specs):
            title_label = QLabel(title)
            title_label.setStyleSheet("color: #606060; font-size:10pt;")
            value_label = QLabel("--")
            value_label.setObjectName(f"summary_{key}")
            value_label.setStyleSheet("font-weight:600; font-size:12pt; color:#202020;")
            summary_layout.addWidget(title_label, 0, col, alignment=Qt.AlignmentFlag.AlignLeft)
            summary_layout.addWidget(value_label, 1, col, alignment=Qt.AlignmentFlag.AlignLeft)
            self.summary_labels[key] = value_label

        main_layout.addWidget(summary_frame)

        splitter = QSplitter(Qt.Orientation.Vertical)

        # Matplotlib canvas
        self.figure = Figure(figsize=(11, 8), dpi=96)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.mpl_connect("motion_notify_event", self._on_canvas_hover)
        self.canvas.mpl_connect("figure_leave_event", self._on_canvas_leave)
        splitter.addWidget(self.canvas)

        # Tables
        self.tab_widget = QTabWidget()
        self.tab_widget.setTabPosition(QTabWidget.TabPosition.South)

        self.summary_table = QTableWidget()
        self.summary_table.setColumnCount(5)
        self.summary_table.setHorizontalHeaderLabels(
            ["状态", "出现次数", "平均持续(交易日)", "最长持续(交易日)", "均值(%)"]
        )
        self.summary_table.horizontalHeader().setStretchLastSection(True)
        self.tab_widget.addTab(self.summary_table, "状态持续统计")

        self.transition_table = QTableWidget()
        self.tab_widget.addTab(self.transition_table, "转移矩阵")

        self.future_table = QTableWidget()
        self.tab_widget.addTab(self.future_table, "未来概率(数值)")

        splitter.addWidget(self.tab_widget)
        splitter.setSizes([500, 250])
        main_layout.addWidget(splitter)

        # Signals
        self.start_date_edit.dateChanged.connect(self.update_filters)
        self.end_date_edit.dateChanged.connect(self.update_filters)
        self.state_combo.currentIndexChanged.connect(self.update_plots)
        self.highlight_selected_checkbox.stateChanged.connect(self.update_plots)

    # ------------------------------------------------------------------
    # Helpers

    @staticmethod
    def _build_dependency_hint(error_text: str | None) -> str:
        if not error_text:
            return ""
        lower = error_text.lower()
        if "dtype size changed" in lower or "pyobject" in lower:
            return (
                "当前 numpy 与 scikit-learn/hmmlearn 二进制不兼容，无法导入 HMM 依赖。\n"
                "可选择升级 scikit-learn>=1.5.*（并重装 hmmlearn）或将 numpy 降级到 1.26.x 后重新安装相关包。\n"
                f"原始错误：{error_text}"
            )
        return f"依赖加载失败：{error_text}"

    def _style_for_state(self, idx: int) -> tuple[str, float]:
        if idx in STATE_STYLE_PRESETS:
            return STATE_STYLE_PRESETS[idx]
        cycle_group = self._fallback_cycle[idx % len(self._fallback_cycle)]
        tone = 0.35 - 0.1 * (idx // len(self._fallback_cycle))
        tone = max(min(tone, 0.65), -0.45)
        return cycle_group, tone

    @staticmethod
    def _adjust_color_lightness(hex_color: str, amount: float) -> str:
        rgb = np.array(mcolors.to_rgb(hex_color))
        amount = float(max(min(amount, 0.9), -0.9))
        if amount >= 0:
            rgb = rgb + (1.0 - rgb) * amount
        else:
            rgb = rgb * (1.0 + amount)
        rgb = np.clip(rgb, 0.0, 1.0)
        return mcolors.to_hex(rgb)

    def _build_state_palette(self, n_states: int) -> list[str]:
        colors: list[str] = []
        for idx in range(n_states):
            group, tone = self._style_for_state(idx)
            base_color = self.base_category_colors.get(group, "#3b5bdb")
            colors.append(self._adjust_color_lightness(base_color, tone))
        return colors

    def _color_for_state(self, state_idx: int) -> str:
        if not self.palette:
            self.palette = self._build_state_palette(len(self.state_labels))
        return self.palette[state_idx % len(self.palette)]

    def _color_for_label(self, label: str, fallback_index: int = 0) -> str:
        if label in self.state_labels:
            idx = self.state_labels.index(label)
            return self._color_for_state(idx)
        if self.palette:
            return self.palette[fallback_index % len(self.palette)]
        return "#888888"

    def _reset_summary_labels(self) -> None:
        for label in self.summary_labels.values():
            label.setText("--")

    def _determine_highlight_state(
        self, unique_states: np.ndarray
    ) -> tuple[int | None, str | None, bool]:
        selected_state_idx = self.state_combo.currentData()
        manual_highlight_only = (
            self.highlight_selected_checkbox.isChecked()
            and selected_state_idx is not None
        )
        manual_highlight_idx = (
            int(selected_state_idx) if selected_state_idx in unique_states else None
        )
        hover_idx = (
            int(self._hover_state_idx)
            if self._hover_state_idx is not None and self._hover_state_idx in unique_states
            else None
        )

        highlight_idx = manual_highlight_idx if manual_highlight_only and manual_highlight_idx is not None else hover_idx
        if highlight_idx is not None and highlight_idx not in unique_states:
            highlight_idx = None
        show_only_highlight = manual_highlight_only and highlight_idx is not None
        highlight_label = self.state_labels[highlight_idx] if highlight_idx is not None else None
        return highlight_idx, highlight_label, show_only_highlight

    def _plot_state_timeseries(
        self,
        ax,
        display_df: pd.DataFrame,
        segments: list[dict[str, object]],
        transition_positions: list[int],
        highlight_idx: int | None,
        highlight_label: str | None,
        show_only_highlight: bool,
        title: str = "趋势流动性 - 状态分段",
    ) -> None:
        state_array = display_df["state"].to_numpy(dtype=int)
        values = display_df["value"].to_numpy(dtype=float)
        dates = display_df.index.to_list()
        x_positions = np.arange(len(display_df), dtype=int)

        ax.plot(
            x_positions,
            values,
            color="#2f3e46",
            linewidth=1.2,
            label="趋势流动性比值",
        )

        for segment in segments:
            if show_only_highlight and segment["state"] != highlight_idx:
                continue
            color = self._color_for_state(int(segment["state"]))
            is_highlight_segment = highlight_idx is not None and segment["state"] == highlight_idx
            if highlight_idx is None:
                alpha = 0.18
            elif is_highlight_segment:
                alpha = 0.34
            else:
                alpha = 0.06
            start_idx = int(segment["start_idx"])
            end_idx = int(segment["end_idx"])
            ax.axvspan(start_idx - 0.5, end_idx + 0.5, color=color, alpha=alpha)

        for state_idx in sorted(np.unique(state_array)):
            if show_only_highlight and state_idx != highlight_idx:
                continue
            mask = state_array == state_idx
            color = self._color_for_state(int(state_idx))
            is_highlight_state = highlight_idx is not None and state_idx == highlight_idx
            if highlight_idx is None:
                alpha = 0.55
                size = 18
            elif is_highlight_state:
                alpha = 0.95
                size = 28
            else:
                alpha = 0.18
                size = 14
            ax.scatter(
                x_positions[mask],
                values[mask],
                s=size,
                alpha=alpha,
                color=color,
                label=self.state_labels[state_idx],
            )

        for switch_pos in transition_positions[-8:]:
            ax.axvline(
                switch_pos - 0.5,
                color="#868e96",
                linestyle="--",
                linewidth=0.8,
                alpha=0.55,
            )

        ax.set_title(title, fontsize=12)
        ax.set_ylabel("比值 (%)")
        ax.legend(loc="upper left", fontsize=8, ncol=2)
        ax.set_xlim(-0.5, len(dates) - 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True, prune="both"))

        def format_date(x_value: float, _pos: int) -> str:
            idx = int(round(x_value))
            if 0 <= idx < len(dates):
                return dates[idx].strftime("%Y-%m-%d")
            return ""

        ax.xaxis.set_major_formatter(FuncFormatter(format_date))
        ax.grid(True, alpha=0.25)
        if highlight_label:
            highlight_text = f"高亮: {highlight_label}"
            ax.text(
                0.99,
                0.04,
                highlight_text,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=10,
                color=self._color_for_state(highlight_idx),
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "#f8f9fa",
                    "edgecolor": "#dee2e6",
                    "linewidth": 0.6,
                },
            )

    def _compute_state_segments(self, df: pd.DataFrame) -> list[dict[str, object]]:
        if df.empty:
            return []

        segments: list[dict[str, object]] = []
        states = df["state"].to_numpy(dtype=int)
        dates = df.index.to_list()
        start_idx = 0

        for idx in range(1, len(states)):
            if states[idx] != states[idx - 1]:
                segments.append(
                    {
                        "state": states[idx - 1],
                        "start_idx": start_idx,
                        "end_idx": idx - 1,
                        "start_ts": dates[start_idx],
                        "end_ts": dates[idx - 1],
                        "length": idx - start_idx,
                    }
                )
                start_idx = idx

        segments.append(
            {
                "state": states[-1],
                "start_idx": start_idx,
                "end_idx": len(states) - 1,
                "start_ts": dates[start_idx],
                "end_ts": dates[-1],
                "length": len(states) - start_idx,
            }
        )
        return segments

    def _compute_transition_matrix(self, df: pd.DataFrame) -> pd.DataFrame | None:
        if df.empty:
            return None

        unique_states = sorted(df["state"].unique())
        if not unique_states:
            return None

        labels = [self.state_labels[int(idx)] for idx in unique_states]
        matrix = pd.DataFrame(0.0, index=labels, columns=labels)
        state_series = df["state"].to_numpy(dtype=int)
        transitions = list(zip(state_series[:-1], state_series[1:]))

        if not transitions:
            return matrix

        for prev, curr in transitions:
            prev_label = self.state_labels[int(prev)]
            curr_label = self.state_labels[int(curr)]
            if prev_label in matrix.index and curr_label in matrix.columns:
                matrix.loc[prev_label, curr_label] += 1

        for label in matrix.index:
            total = matrix.loc[label].sum()
            if total > 0:
                matrix.loc[label] = matrix.loc[label] / total
        return matrix

    def _compute_recent_distribution(self, df: pd.DataFrame, window_days: int = 60) -> pd.Series | None:
        if df.empty:
            return None

        last_date = df.index.max()
        window_start = last_date - pd.Timedelta(days=window_days)
        window_df = df[df.index >= window_start]
        if window_df.empty:
            window_df = df

        counts = window_df["state"].value_counts(normalize=True)
        if counts.empty:
            return None

        counts = counts.sort_values(ascending=True)
        counts.index = [self.state_labels[int(idx)] for idx in counts.index]
        return counts

    def _update_state_summary(self) -> None:
        if self.filtered_df is None or self.filtered_df.empty:
            self._reset_summary_labels()
            return

        last_state_idx = int(self.filtered_df["state"].iloc[-1])
        current_label = self.state_labels[last_state_idx]
        self.summary_labels["current_state"].setText(current_label)

        if self.filtered_segments:
            last_segment = self.filtered_segments[-1]
            length = max(1, int(last_segment.get("length", 1)))
            duration_text = f"{length} 个交易日"
            self.summary_labels["state_duration"].setText(duration_text)
            start_ts = last_segment.get("start_ts")
            if isinstance(start_ts, pd.Timestamp):
                self.summary_labels["last_switch"].setText(start_ts.strftime("%Y-%m-%d"))
            else:
                self.summary_labels["last_switch"].setText("--")
        else:
            self.summary_labels["state_duration"].setText("--")
            self.summary_labels["last_switch"].setText("--")

        future_text = "--"
        if self.future_df is not None and not self.future_df.empty:
            step_idx = min(5, len(self.future_df) - 1)
            if step_idx >= 0:
                step_series = self.future_df.iloc[step_idx]
                if not step_series.empty:
                    top_state = step_series.idxmax()
                    top_prob = step_series.max()
                    future_text = f"{top_state} {top_prob:.1%}"
        self.summary_labels["future_projection"].setText(future_text)

    # ------------------------------------------------------------------
    # Data loading helpers

    def _ensure_hmm_outputs(self):
        """Run analysis if any artifact is missing."""
        paths = [
            self.data_path,
            self.transition_path,
            self.duration_path,
            self.future_path,
        ]
        missing = [path for path in paths if not os.path.exists(path)]
        if missing:
            if not self.analysis_available:
                raise RuntimeError(
                    "缺少 HMM 结果文件，且当前环境无法重新计算。\n"
                    f"{self.analysis_error_hint or '请先修复 numpy / scikit-learn / hmmlearn 后重试。'}"
                )
            run_hmm_analysis()

    def load_data(self, initial: bool = False):
        self._analysis_warning_shown = False
        try:
            self._ensure_hmm_outputs()
            self.df = pd.read_csv(self.data_path, parse_dates=["date"])
            self.df.sort_values("date", inplace=True)
            self.df.set_index("date", inplace=True)

            self.transition_df = pd.read_csv(self.transition_path, index_col=0)
            self.duration_df = pd.read_csv(self.duration_path)
            self.future_df = pd.read_csv(self.future_path, index_col=0)

            if "state_name" in self.df.columns:
                self.df["state_name"] = self.df["state_name"].replace(LEGACY_LABEL_MAP)
            if self.duration_df is not None and "state_name" in self.duration_df.columns:
                self.duration_df["state_name"] = self.duration_df["state_name"].replace(LEGACY_LABEL_MAP)
            if self.transition_df is not None:
                self.transition_df.rename(index=LEGACY_LABEL_MAP, columns=LEGACY_LABEL_MAP, inplace=True)
            if self.future_df is not None:
                self.future_df.rename(columns=LEGACY_LABEL_MAP, inplace=True)

            unique_states = sorted(self.df["state"].unique())
            max_state = max(unique_states)
            self.state_labels = state_labels_for_count(max_state + 1)
            self.palette = self._build_state_palette(len(self.state_labels))

            self.state_combo.blockSignals(True)
            self.state_combo.clear()
            self.state_combo.addItem("全部")
            for idx in unique_states:
                label = self.state_labels[idx]
                self.state_combo.addItem(label, idx)
            self.state_combo.blockSignals(False)

            previous_warning_state = self._mute_empty_warning
            self._mute_empty_warning = True

            if initial:
                self.start_date_edit.blockSignals(True)
                self.end_date_edit.blockSignals(True)
                min_date = self.df.index.min()
                max_date = self.df.index.max()
                default_start = pd.Timestamp(2024, 7, 1)
                if max_date >= default_start:
                    start_date = default_start
                else:
                    start_date = min_date
                if start_date < min_date:
                    start_date = min_date
                if start_date > max_date:
                    start_date = min_date
                self.start_date_edit.setDate(QDate(start_date.year, start_date.month, start_date.day))
                self.end_date_edit.setDate(QDate(max_date.year, max_date.month, max_date.day))
                self.start_date_edit.blockSignals(False)
                self.end_date_edit.blockSignals(False)
            else:
                # 若有新数据，自动将结束日期推到最新，避免停留在旧日期
                min_date = self.df.index.min()
                max_date = self.df.index.max()
                current_start = pd.Timestamp(self.start_date_edit.date().toPyDate())
                current_end = pd.Timestamp(self.end_date_edit.date().toPyDate())
                self.start_date_edit.blockSignals(True)
                self.end_date_edit.blockSignals(True)
                if current_end < max_date:
                    self.end_date_edit.setDate(QDate(max_date.year, max_date.month, max_date.day))
                if current_start > max_date:
                    self.start_date_edit.setDate(QDate(max_date.year, max_date.month, max_date.day))
                if current_start < min_date:
                    self.start_date_edit.setDate(QDate(min_date.year, min_date.month, min_date.day))
                self.start_date_edit.blockSignals(False)
                self.end_date_edit.blockSignals(False)

            self.update_filters()
            self._mute_empty_warning = previous_warning_state
        except Exception as exc:
            message = f"加载HMM分析结果失败:\n{exc}"
            if not self.analysis_available and self.analysis_error_hint:
                message = f"{message}\n\n{self.analysis_error_hint}"
            message = f"{message}\n\n{traceback.format_exc()}"
            if not self._analysis_warning_shown:
                QMessageBox.critical(self, "加载失败", message)
                self._analysis_warning_shown = True

    # ------------------------------------------------------------------
    # Actions

    def update_filters(self):
        if self.df is None:
            return
        start = self.start_date_edit.date().toPyDate()
        end = self.end_date_edit.date().toPyDate()

        mask = (self.df.index >= pd.Timestamp(start)) & (self.df.index <= pd.Timestamp(end))
        self.filtered_df = self.df.loc[mask].copy()
        self._hover_state_idx = None
        if self.filtered_df.empty:
            self.filtered_duration_summary = None
            self.filtered_transition_matrix = None
            self.recent_state_distribution = None
            self.filtered_segments = []
            self.filtered_transition_positions = []
            self.filtered_transition_dates = []
            self._update_state_summary()
            if not self._mute_empty_warning:
                QMessageBox.warning(self, "提示", "筛选区间内没有数据，请调整日期。")
            self.update_plots()
            self.populate_tables()
            return

        self.filtered_segments = self._compute_state_segments(self.filtered_df)
        self.filtered_transition_positions = [
            int(segment["start_idx"]) for segment in self.filtered_segments[1:]
        ]
        self.filtered_transition_dates = [
            segment["start_ts"] for segment in self.filtered_segments[1:]
        ]

        duration_summary = compute_state_durations(
            self.filtered_df["state"].to_numpy(dtype=int),
            self.filtered_df.index,
            self.state_labels,
        )
        if duration_summary is not None and not duration_summary.empty:
            duration_summary["state_mean"] = duration_summary["state"].apply(
                lambda idx: self.filtered_df.loc[self.filtered_df["state"] == idx, "value"].mean()
            )
            self.filtered_duration_summary = duration_summary
        else:
            self.filtered_duration_summary = None

        self.filtered_transition_matrix = self._compute_transition_matrix(self.filtered_df)
        self.recent_state_distribution = self._compute_recent_distribution(self.filtered_df)
        self._update_state_summary()
        self.update_plots()
        self.populate_tables()

    def update_plots(self):
        self.figure.clear()
        self._main_axis = None

        if self.filtered_df is None or self.filtered_df.empty:
            self.figure.text(
                0.5,
                0.5,
                "筛选区间内没有数据",
                ha="center",
                va="center",
                fontsize=12,
                color="#666666",
            )
            self.canvas.draw()
            return

        display_df = self.filtered_df.copy()
        state_array = display_df["state"].to_numpy(dtype=int)
        unique_states = np.unique(state_array)
        highlight_idx, highlight_label, show_only_highlight = self._determine_highlight_state(unique_states)

        gs = self.figure.add_gridspec(
            2,
            2,
            height_ratios=[2.6, 1.8],
            width_ratios=[3.0, 1.6],
            hspace=0.32,
            wspace=0.32,
        )

        # Time series with state shading
        ax_ts = self.figure.add_subplot(gs[0, 0])
        self._main_axis = ax_ts
        self._plot_state_timeseries(
            ax_ts,
            display_df,
            self.filtered_segments,
            self.filtered_transition_positions,
            highlight_idx,
            highlight_label,
            show_only_highlight,
            title="趋势流动性 - 状态分段",
        )

        # Recent distribution
        ax_dist = self.figure.add_subplot(gs[0, 1])
        if self.recent_state_distribution is not None and not self.recent_state_distribution.empty:
            distribution = self.recent_state_distribution
            bar_colors = [
                self._color_for_label(label, idx)
                for idx, label in enumerate(distribution.index)
            ]
            bars = ax_dist.barh(distribution.index, distribution.values, color=bar_colors)
            if highlight_label:
                for bar, label in zip(bars, distribution.index):
                    if label == highlight_label:
                        bar.set_edgecolor("#212529")
                        bar.set_linewidth(1.2)
                    else:
                        bar.set_edgecolor("none")
                        bar.set_linewidth(0.0)
            ax_dist.set_xlabel("占比")
            max_value = float(distribution.values.max()) if len(distribution.values) else 0.0
            upper_limit = min(1.0, max_value * 1.1) if max_value > 0 else 0.2
            ax_dist.set_xlim(0, upper_limit)
            for value, y in zip(distribution.values, distribution.index):
                text_x = min(value + 0.015, upper_limit * 0.98)
                ax_dist.text(
                    text_x,
                    y,
                    f"{value:.1%}",
                    va="center",
                    fontsize=9,
                    color="#343a40",
                )
        else:
            ax_dist.text(
                0.5,
                0.5,
                "最近 60 日无数据",
                ha="center",
                va="center",
                fontsize=11,
                color="#777777",
            )
            ax_dist.set_xlim(0, 1)
        ax_dist.set_title("状态占比（近 60 日）", fontsize=11)
        ax_dist.grid(True, axis="x", alpha=0.2)

        # Future probabilities
        ax_future = self.figure.add_subplot(gs[1, 0])
        if self.future_df is not None and not self.future_df.empty:
            horizon = min(20, len(self.future_df))
            future_df = self.future_df.iloc[:horizon]
            top_states = future_df.iloc[0].sort_values(ascending=False).head(4).index
            for label in top_states:
                color = self._color_for_label(label)
                linewidth = 1.8 if highlight_label and label == highlight_label else 1.1
                line_alpha = 1.0 if highlight_label is None or label == highlight_label else 0.35
                ax_future.plot(
                    future_df.index,
                    future_df[label],
                    label=label,
                    linewidth=linewidth,
                    alpha=line_alpha,
                    color=color,
                )
            ax_future.set_ylim(0, 1.0)
            ax_future.set_xlim(future_df.index.min(), future_df.index.max())
            ax_future.legend(loc="upper right", fontsize=8)
        else:
            ax_future.text(
                0.5,
                0.5,
                "未来概率预测缺失",
                ha="center",
                va="center",
                fontsize=11,
                color="#777777",
            )
        ax_future.set_title("未来概率投射", fontsize=11)
        ax_future.set_xlabel("步数（日）")
        ax_future.set_ylabel("概率")
        ax_future.grid(True, alpha=0.25)

        # Transition heatmap
        ax_heat = self.figure.add_subplot(gs[1, 1])
        transition_matrix = self.filtered_transition_matrix
        if transition_matrix is None or transition_matrix.empty:
            transition_matrix = self.transition_df

        if transition_matrix is not None and not transition_matrix.empty:
            data = transition_matrix.to_numpy(dtype=float)
            im = ax_heat.imshow(data, cmap="Blues", vmin=0.0, vmax=1.0)
            ax_heat.set_xticks(range(len(transition_matrix.columns)))
            ax_heat.set_yticks(range(len(transition_matrix.index)))
            ax_heat.set_xticklabels(transition_matrix.columns, rotation=45, ha="right", fontsize=8)
            ax_heat.set_yticklabels(transition_matrix.index, fontsize=8)
            for (i, j), value in np.ndenumerate(data):
                if np.isnan(value):
                    text = "--"
                else:
                    text = f"{value:.0%}" if value >= 0.995 else f"{value:.1%}"
                ax_heat.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#1b2735" if value < 0.6 else "#ffffff",
                )
            ax_heat.figure.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)
            if highlight_label and highlight_label in transition_matrix.index:
                idx = transition_matrix.index.get_loc(highlight_label)
                ax_heat.axhline(idx - 0.5, color="#343a40", linewidth=1.1)
                ax_heat.axhline(idx + 0.5, color="#343a40", linewidth=1.1)
                ax_heat.axvline(idx - 0.5, color="#343a40", linewidth=1.1)
                ax_heat.axvline(idx + 0.5, color="#343a40", linewidth=1.1)
        else:
            ax_heat.text(
                0.5,
                0.5,
                "转移矩阵不可用",
                ha="center",
                va="center",
                fontsize=11,
                color="#777777",
            )
        ax_heat.set_title("状态转移概率", fontsize=11)
        ax_heat.set_xlabel("下一个状态")
        ax_heat.set_ylabel("当前位置")

        self.canvas.draw()

    # ------------------------------------------------------------------
    # Enlarged window (aligned with Market Structure Viewer style)

    def _format_date_for_index(self, dates: list[pd.Timestamp], x_value: float) -> str:
        idx = int(round(x_value))
        if 0 <= idx < len(dates):
            return dates[idx].strftime("%Y-%m-%d")
        return ""

    def _create_crosshair_handlers(self, canvas, ax, dates, values):
        crosshair = {"h": None, "v": None, "text": None}

        def remove_crosshair():
            for key, artist in crosshair.items():
                if artist is not None:
                    artist.remove()
                    crosshair[key] = None

        def on_motion(event):
            if event.inaxes != ax or event.xdata is None or event.ydata is None:
                remove_crosshair()
                canvas.draw_idle()
                return
            x = float(event.xdata)
            y = float(event.ydata)
            remove_crosshair()
            crosshair["h"] = ax.axhline(y=y, color="gray", linestyle="--", alpha=0.45, zorder=2)
            crosshair["v"] = ax.axvline(x=x, color="gray", linestyle="--", alpha=0.45, zorder=2)
            idx = int(round(x))
            date_text = self._format_date_for_index(dates, x)
            value_text = values[idx] if 0 <= idx < len(values) else y
            rel_x = event.x / canvas.figure.bbox.width
            rel_y = event.y / canvas.figure.bbox.height
            if rel_x > 0.5:
                text_x = x - (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.06
                ha = "right"
            else:
                text_x = x + (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.02
                ha = "left"
            if rel_y > 0.5:
                text_y = y - (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.08
                va = "top"
            else:
                text_y = y + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02
                va = "bottom"
            crosshair["text"] = ax.text(
                text_x,
                text_y,
                f"日期: {date_text}\n值: {value_text:.2f}",
                bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "gray", "alpha": 0.85},
                ha=ha,
                va=va,
                fontsize=9,
            )
            canvas.draw_idle()

        def on_leave(_event):
            remove_crosshair()
            canvas.draw_idle()

        canvas.mpl_connect("motion_notify_event", on_motion)
        canvas.mpl_connect("axes_leave_event", on_leave)
        return on_motion, on_leave

    def _open_trend_chart_window(
        self,
        display_df: pd.DataFrame,
        segments: list[dict[str, object]],
        transition_positions: list[int],
        highlight_idx: int | None,
        highlight_label: str | None,
        show_only_highlight: bool,
    ):
        dates = display_df.index.to_list()
        values = display_df["value"].to_numpy(dtype=float)

        class TrendStateChartWindow(QMainWindow):
            def __init__(self, outer: "TrendLiquidityHMMViewer"):
                super().__init__(outer)
                self.outer = outer
                self.setWindowTitle("趋势流动性 - 状态分段（放大）")
                central = QWidget(self)
                self.setCentralWidget(central)
                main_layout = QHBoxLayout(central)
                chart_layout = QVBoxLayout()

                self.figure = Figure(figsize=(12, 7), dpi=100)
                self.canvas = FigureCanvas(self.figure)
                self.toolbar = NavigationToolbar(self.canvas, self)
                chart_layout.addWidget(self.toolbar)
                chart_layout.addWidget(self.canvas)

                side = QVBoxLayout()
                side.addWidget(QLabel("日期信息"))
                self.start_label = QLabel("起始日期: --")
                self.end_label = QLabel("终止日期: --")
                side.addWidget(self.start_label)
                side.addWidget(self.end_label)
                side.addStretch()

                main_layout.addLayout(chart_layout, stretch=5)
                main_layout.addLayout(side, stretch=1)

                self.ax = self.figure.add_subplot(111)
                outer._plot_state_timeseries(
                    self.ax,
                    display_df,
                    segments,
                    transition_positions,
                    highlight_idx,
                    highlight_label,
                    show_only_highlight,
                    title="趋势流动性 - 状态分段（放大）",
                )
                self.figure.tight_layout()
                self.canvas.draw()

                self._wire_crosshair()
                self._update_date_range()
                screen = self.screen().availableGeometry() if self.screen() else None
                if screen:
                    self.resize(int(screen.width() * 0.82), int(screen.height() * 0.82))
                else:
                    self.resize(1280, 820)

            def _wire_crosshair(self):
                self.outer._create_crosshair_handlers(self.canvas, self.ax, dates, values)
                self.canvas.mpl_connect("draw_event", lambda _evt: self._update_date_range())

            def _update_date_range(self):
                x_min, x_max = self.ax.get_xlim()
                start_text = self.outer._format_date_for_index(dates, x_min)
                end_text = self.outer._format_date_for_index(dates, x_max)
                if start_text:
                    self.start_label.setText(f"起始日期: {start_text}")
                if end_text:
                    self.end_label.setText(f"终止日期: {end_text}")

        window = TrendStateChartWindow(self)
        window.show()

    def _on_canvas_hover(self, event):
        if self.filtered_df is None or self.filtered_df.empty:
            return
        if self.highlight_selected_checkbox.isChecked():
            if self._hover_state_idx is not None:
                self._hover_state_idx = None
            return
        target_axis = getattr(self, "_main_axis", None)
        if event.inaxes != target_axis:
            if self._hover_state_idx is not None:
                self._hover_state_idx = None
                self.update_plots()
            return
        if event.xdata is None:
            return
        idx = int(round(event.xdata))
        if 0 <= idx < len(self.filtered_df):
            state_idx = int(self.filtered_df["state"].iloc[idx])
            if self._hover_state_idx != state_idx:
                self._hover_state_idx = state_idx
                self.update_plots()
        elif self._hover_state_idx is not None:
            self._hover_state_idx = None
            self.update_plots()

    def _on_canvas_leave(self, _event):
        if self._hover_state_idx is not None:
            self._hover_state_idx = None
            self.update_plots()

    def populate_tables(self):
        if self.filtered_df is None or self.filtered_df.empty:
            self.summary_table.setRowCount(0)
            self.future_table.setRowCount(0)
            self.transition_table.setRowCount(0)
            return

        # Summary table (filtered scope)
        if self.filtered_duration_summary is not None and not self.filtered_duration_summary.empty:
            durations = self.filtered_duration_summary.sort_values("state").reset_index(drop=True)
            self.summary_table.setRowCount(len(durations))
            for row, (_, rec) in enumerate(durations.iterrows()):
                state_label = str(rec["state_name"])
                occ_text = f"{rec['occurrences']:.0f}" if not pd.isna(rec["occurrences"]) else "--"
                avg_text = f"{rec['avg_duration_days']:.1f}" if not pd.isna(rec["avg_duration_days"]) else "--"
                max_text = f"{rec['max_duration_days']:.0f}" if not pd.isna(rec["max_duration_days"]) else "--"

                self.summary_table.setItem(row, 0, QTableWidgetItem(state_label))
                self.summary_table.setItem(row, 1, QTableWidgetItem(occ_text))
                self.summary_table.setItem(row, 2, QTableWidgetItem(avg_text))
                self.summary_table.setItem(row, 3, QTableWidgetItem(max_text))
                state_mean = rec.get("state_mean", float("nan"))
                if pd.isna(state_mean):
                    value_item = QTableWidgetItem("--")
                else:
                    value_item = QTableWidgetItem(f"{state_mean:.2f}")
                self.summary_table.setItem(row, 4, value_item)
        else:
            self.summary_table.setRowCount(0)

        # Transition table
        matrix = self.filtered_transition_matrix
        if matrix is None or matrix.empty:
            matrix = self.transition_df

        if matrix is not None and not matrix.empty:
            states = list(matrix.index)
            self.transition_table.setRowCount(len(states))
            self.transition_table.setColumnCount(len(states))
            self.transition_table.setHorizontalHeaderLabels(states)
            self.transition_table.setVerticalHeaderLabels(states)
            for i, row_label in enumerate(states):
                for j, col_label in enumerate(states):
                    value = matrix.loc[row_label, col_label]
                    if pd.isna(value):
                        text = "--"
                    else:
                        text = f"{value:.2%}"
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.transition_table.setItem(i, j, item)
        else:
            self.transition_table.setRowCount(0)
            self.transition_table.setColumnCount(0)

        # Future probabilities table (top 15 steps)
        if self.future_df is not None and not self.future_df.empty:
            horizon = min(15, len(self.future_df))
            display_future = self.future_df.iloc[:horizon]
            self.future_table.setRowCount(horizon)
            self.future_table.setColumnCount(len(display_future.columns))
            self.future_table.setHorizontalHeaderLabels(list(display_future.columns))
            for row in range(horizon):
                for col, label in enumerate(display_future.columns):
                    value = display_future.iloc[row, col]
                    item = QTableWidgetItem(f"{value:.2%}")
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.future_table.setItem(row, col, item)
        else:
            self.future_table.setRowCount(0)
            self.future_table.setColumnCount(0)

    def show_enlarged_chart(self):
        if self.filtered_df is None or self.filtered_df.empty:
            QMessageBox.warning(self, "提示", "没有可展示的数据，请先加载有效区间。")
            return
        unique_states = np.unique(self.filtered_df["state"].to_numpy(dtype=int))
        highlight_idx, highlight_label, show_only_highlight = self._determine_highlight_state(unique_states)
        self._open_trend_chart_window(
            self.filtered_df,
            self.filtered_segments,
            self.filtered_transition_positions,
            highlight_idx,
            highlight_label,
            show_only_highlight,
        )

    def refresh_data(self):
        self.load_data(initial=False)

    def recompute_hmm(self):
        if not self.analysis_available:
            QMessageBox.warning(
                self,
                "依赖缺失",
                self.analysis_error_hint or "无法导入 HMM 依赖，请先修复 numpy/scikit-learn/hmmlearn 后重试。",
            )
            return
        try:
            run_hmm_analysis()
            self.load_data(initial=False)
            QMessageBox.information(self, "完成", "HMM 分析已重新计算并加载。")
        except Exception as exc:
            QMessageBox.critical(self, "失败", f"重新计算失败:\n{exc}")

    def export_filtered_data(self):
        if self.filtered_df is None or self.filtered_df.empty:
            QMessageBox.warning(self, "提示", "没有可导出的数据。")
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出筛选数据",
            os.path.join(os.path.expanduser("~"), "trend_liquidity_hmm_filtered.csv"),
            "CSV Files (*.csv)",
        )
        if not file_path:
            return
        try:
            self.filtered_df.to_csv(file_path, encoding="utf-8-sig")
            QMessageBox.information(self, "成功", f"已导出到: {file_path}")
        except Exception as exc:
            QMessageBox.critical(self, "失败", f"导出失败: {exc}")

    # ------------------------------------------------------------------
    # Tab hooks (for parent QTabWidget integration)

    def on_tab_shown(self):
        self.refresh_data()

    def on_tab_hidden(self):
        pass


if __name__ == "__main__":
    from PyQt6.QtWidgets import QApplication

    import sys

    app = QApplication(sys.argv)
    viewer = TrendLiquidityHMMViewer()
    viewer.show()
    sys.exit(app.exec())
