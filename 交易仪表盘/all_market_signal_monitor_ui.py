from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QLinearGradient, QPainter, QPalette
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QProgressBar,
    QSizePolicy,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from signal_logic import calculate_all_signals


@dataclass
class MarketSignalRow:
    """Container for a single signal row."""

    code: str
    name: str
    industry: str
    industry_crowding: float
    industry_hot_level: str
    momentum_signal: str
    momentum_state: str
    percent_b: float
    squeeze: bool
    volume_power: bool
    energy_value: float
    spectrum_strength: float
    holding_state: str
    holding_days: int
    holding_return: float
    sell_hint: str
    entry_date: str
    entry_price: float
    max_return: float
    max_drawdown: float
    last_signal: str
    last_signal_date: str
    max_return_date: str
    max_drawdown_date: str
    peak_price: float
    trough_price: float
    drawdown_days: int
    win_rate: float
    industry_strength: float
    industry_hot: bool
    opportunity_hint: str


class SpectrumStateDelegate(QStyledItemDelegate):
    """Paint gradient background for bull/bear spectrum state."""

    def paint(self, painter: QPainter, option, index) -> None:
        data = index.data(Qt.ItemDataRole.UserRole)
        if not data:
            super().paint(painter, option, index)
            return

        state = data.get("state", "空头")
        strength = float(data.get("strength", 0.4))
        strength = max(0.1, min(strength, 1.0))

        if state == "多头":
            start_color = QColor(255, 210, 210)
            end_color = QColor(255, 70, 70)
        else:
            start_color = QColor(200, 255, 220)
            end_color = QColor(60, 200, 120)

        alpha = int(140 + 100 * strength)
        start_color.setAlpha(alpha)
        end_color.setAlpha(alpha)

        gradient = QLinearGradient(option.rect.topLeft(), option.rect.topRight())
        gradient.setColorAt(0.0, start_color)
        gradient.setColorAt(1.0, end_color)

        painter.save()
        painter.fillRect(option.rect, gradient)
        painter.restore()

        option.palette.setColor(QPalette.ColorRole.Text, QColor(20, 20, 20))
        super().paint(painter, option, index)


class KLineDialog(QDialog):
    """Popup dialog to display a lightweight K-line chart with indicators."""

    def __init__(self, code: str, history: pd.DataFrame, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{code} 简易K线图")
        self.resize(980, 520)

        layout = QVBoxLayout(self)
        figure = Figure(figsize=(10, 5))
        canvas = FigureCanvas(figure)
        layout.addWidget(canvas)

        data = calculate_all_signals(history)
        ax = figure.add_subplot(111)
        self._plot_kline(ax, data)
        canvas.draw()

    def _plot_kline(self, ax, data: pd.DataFrame) -> None:
        data = data.tail(60).reset_index(drop=True)
        x = np.arange(len(data))
        up_color = "#E74C3C"
        down_color = "#2ECC71"

        for idx, row in data.iterrows():
            open_price = row["Open"]
            close_price = row["Close"]
            high = row["High"]
            low = row["Low"]
            color = up_color if close_price >= open_price else down_color

            ax.plot([idx, idx], [low, high], color=color, linewidth=1)
            rect = Rectangle(
                (idx - 0.3, min(open_price, close_price)),
                0.6,
                abs(close_price - open_price) or 0.001,
                facecolor=color,
                edgecolor=color,
                alpha=0.85,
            )
            ax.add_patch(rect)

        ax.plot(x, data["Buy_Line"], color="#FF6B6B", linewidth=1.6, label="Buy")
        ax.plot(x, data["Sell_Line"], color="#1E90FF", linewidth=1.4, label="Sell")
        ax.plot(x, data["BB_Upper"], color="#9B59B6", linewidth=1.0, alpha=0.8, label="BB Upper")
        ax.plot(x, data["BB_Middle"], color="#95A5A6", linewidth=1.0, alpha=0.7, label="BB Mid")
        ax.plot(x, data["BB_Lower"], color="#9B59B6", linewidth=1.0, alpha=0.8, label="BB Lower")

        ax.set_title("K线 + 益盟频谱 / 布林带")
        ax.grid(True, alpha=0.2)
        ax.legend(loc="upper left", fontsize=9, frameon=False)
        ax.set_xlim(-1, len(data))


class AllMarketSignalMonitorUI(QWidget):
    """全市场逢源信号监测 Tab."""

    def __init__(self) -> None:
        super().__init__()
        self._blink_targets: List[QLabel] = []
        self._history_store: Dict[str, pd.DataFrame] = {}
        self._latest_trade_date: str | None = None
        self._root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self._all_rows: List[MarketSignalRow] = []
        self._build_ui()
        self._load_real_data()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        header = QHBoxLayout()
        self.title_label = QLabel("全市场逢源信号监测")
        self.title_label.setStyleSheet("font-size: 20px; font-weight: 600;")
        header.addWidget(self.title_label)

        header.addStretch(1)

        self.update_label = QLabel("")
        header.addWidget(self.update_label)

        self.refresh_button = QPushButton("刷新最新数据")
        self.refresh_button.clicked.connect(self._load_real_data)
        header.addWidget(self.refresh_button)

        layout.addLayout(header)

        filter_bar = QHBoxLayout()
        self.filter_momentum = QComboBox()
        self.filter_momentum.addItems(["动量: 全部", "动量: B", "动量: S"])
        self.filter_squeeze = QComboBox()
        self.filter_squeeze.addItems(["波动率: 全部", "波动率: 即将变盘"])
        self.filter_volume = QComboBox()
        self.filter_volume.addItems(["量能: 全部", "量能: 资金强势"])
        self.filter_hot = QComboBox()
        self.filter_hot.addItems(["热点: 全部", "热点: 热点", "热点: 强热点"])
        self.filter_latest = QComboBox()
        self.filter_latest.addItems(["信号日: 全部", "信号日: 仅最新"])
        for combo in (self.filter_momentum, self.filter_squeeze, self.filter_volume):
            combo.currentIndexChanged.connect(self._apply_filters)
            combo.setStyleSheet("QComboBox {padding:4px 8px; border:1px solid #DADADA; border-radius:8px;}")
        for combo in (self.filter_hot, self.filter_latest):
            combo.currentIndexChanged.connect(self._apply_filters)
            combo.setStyleSheet("QComboBox {padding:4px 8px; border:1px solid #DADADA; border-radius:8px;}")

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("搜索代码/名称/行业")
        self.search_input.textChanged.connect(self._apply_filters)
        self.search_input.setStyleSheet("QLineEdit {padding:4px 8px; border:1px solid #DADADA; border-radius:8px;}")

        self.reset_button = QPushButton("重置筛选")
        self.reset_button.clicked.connect(self._reset_filters)
        self.reset_button.setStyleSheet("QPushButton {padding:4px 10px;}")

        self.count_label = QLabel("筛选结果: 0 / 0")
        self.count_label.setStyleSheet("color:#555;")

        filter_bar.addWidget(self.filter_momentum)
        filter_bar.addWidget(self.filter_squeeze)
        filter_bar.addWidget(self.filter_volume)
        filter_bar.addWidget(self.filter_hot)
        filter_bar.addWidget(self.filter_latest)
        filter_bar.addWidget(self.search_input)
        filter_bar.addWidget(self.reset_button)
        filter_bar.addStretch(1)
        filter_bar.addWidget(self.count_label)
        layout.addLayout(filter_bar)

        self.table = QTableWidget(0, 27)
        self.table.setHorizontalHeaderLabels(
            [
                "代码",
                "名称",
                "行业",
                "行业拥挤度",
                "动量信号",
                "频谱状态",
                "%B",
                "挤压状态",
                "量能确认",
                "动力值",
                "持有状态",
                "持有天数",
                "持有涨幅",
                "买入日",
                "买入价",
                "区间最高涨幅",
                "区间最大回撤",
                "最高涨幅日",
                "最大回撤日",
                "区间最高价",
                "区间最低价",
                "回撤用时",
                "区间胜率",
                "最近信号",
                "热点级别",
                "机会提示",
                "卖出提示",
            ]
        )
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setAlternatingRowColors(True)
        self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.table.setItemDelegateForColumn(3, SpectrumStateDelegate(self.table))
        self.table.cellClicked.connect(self._handle_cell_clicked)
        layout.addWidget(self.table)

        self.blink_timer = QTimer(self)
        self.blink_timer.timeout.connect(self._toggle_blink)
        self.blink_timer.start(650)

        self._set_filters_enabled(False)

    def _toggle_blink(self) -> None:
        for label in self._blink_targets:
            current = label.property("blink_on")
            next_state = not bool(current)
            label.setProperty("blink_on", next_state)
            if next_state:
                label.setStyleSheet(
                    "background-color:#FF3B30;color:#fff;border-radius:8px;padding:2px 8px;"
                )
            else:
                label.setStyleSheet(
                    "background-color:#FF8A80;color:#fff;border-radius:8px;padding:2px 8px;"
                )

    def _handle_cell_clicked(self, row: int, column: int) -> None:
        if column == 2:
            item = self.table.item(row, column)
            if item and item.text():
                self.search_input.setText(item.text())
            return
        if column == 24:
            item = self.table.item(row, column)
            if item and item.text():
                text = item.text()
                if text in ("热点", "强热点"):
                    self.filter_hot.setCurrentText(f"热点: {text}")
            return
        if column == 25:
            item = self.table.item(row, column)
            if item and item.text():
                hint = item.text()
                if "买入" in hint or "B" in hint:
                    self.filter_momentum.setCurrentText("动量: B")
                if "回撤" in hint or "警惕" in hint:
                    self.filter_momentum.setCurrentText("动量: S")
            return
        if column != 0:
            return
        item = self.table.item(row, 0)
        if not item:
            return
        code = item.text()
        history = self._history_store.get(code)
        if history is None and self._latest_trade_date:
            history = self._load_history_for_code(code, self._latest_trade_date)
        if history is None:
            return
        dialog = KLineDialog(code, history, self)
        dialog.exec()

    def _load_real_data(self) -> None:
        latest_date = self._get_latest_trade_date()
        if not latest_date:
            self._history_store = {}
            self._populate_table([])
            self.update_label.setText("未找到最新日线数据，请先运行 update.py")
            self._set_filters_enabled(False)
            return

        cache = self._load_signal_storage(latest_date)
        if cache is None:
            self._history_store = {}
            self._populate_table([])
            self.update_label.setText("未找到指标数据，请先运行 update.py")
            self._set_filters_enabled(False)
            return
        rows = cache

        self._history_store = {}
        self._latest_trade_date = latest_date
        self._populate_table(rows)
        self.update_label.setText(f"更新时间：{latest_date}")
        self._set_filters_enabled(True)

    def _populate_table(self, rows: List[MarketSignalRow]) -> None:
        self._all_rows = rows
        self._apply_filters()

    def _apply_filters(self) -> None:
        rows = self._all_rows
        momentum_filter = self.filter_momentum.currentText()
        squeeze_filter = self.filter_squeeze.currentText()
        volume_filter = self.filter_volume.currentText()
        hot_filter = self.filter_hot.currentText()
        latest_filter = self.filter_latest.currentText()

        if "B" in momentum_filter:
            rows = [row for row in rows if row.momentum_signal == "B"]
        elif "S" in momentum_filter:
            rows = [row for row in rows if row.momentum_signal == "S"]

        if "即将变盘" in squeeze_filter:
            rows = [row for row in rows if row.squeeze]

        if "资金强势" in volume_filter:
            rows = [row for row in rows if row.volume_power]

        if "强热点" in hot_filter:
            rows = [row for row in rows if row.industry_hot_level == "强热点"]
        elif "热点" in hot_filter:
            rows = [row for row in rows if row.industry_hot_level in ("热点", "强热点")]

        if "仅最新" in latest_filter and self._latest_trade_date:
            rows = [row for row in rows if row.last_signal_date == self._latest_trade_date]

        keyword = self.search_input.text().strip()
        if keyword:
            keyword_upper = keyword.upper()
            rows = [
                row
                for row in rows
                if keyword_upper in row.code.upper() or keyword in row.name or keyword in row.industry
            ]

        self.count_label.setText(f"筛选结果: {len(rows)} / {len(self._all_rows)}")

        self.table.setSortingEnabled(False)
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(len(rows))
        self._blink_targets.clear()

        for row_idx, row in enumerate(rows):
            code_item = QTableWidgetItem(row.code)
            name_item = QTableWidgetItem(row.name)
            industry_item = QTableWidgetItem(row.industry)
            crowding_item = QTableWidgetItem()
            crowding_item.setData(Qt.ItemDataRole.EditRole, float(row.industry_crowding))

            signal_item = QTableWidgetItem(row.momentum_signal)
            signal_rank = 2 if row.momentum_signal == "B" else 0 if row.momentum_signal == "S" else 1
            signal_item.setData(Qt.ItemDataRole.EditRole, signal_rank)

            state_item = QTableWidgetItem(row.momentum_state)
            state_item.setData(
                Qt.ItemDataRole.UserRole,
                {"state": row.momentum_state, "strength": row.spectrum_strength},
            )

            percent_item = QTableWidgetItem()
            percent_item.setData(Qt.ItemDataRole.EditRole, float(row.percent_b))

            squeeze_item = QTableWidgetItem("即将变盘" if row.squeeze else "-")
            if row.squeeze:
                squeeze_item.setBackground(QColor("#FFF3CD"))

            volume_item = QTableWidgetItem("资金强势" if row.volume_power else "-")
            if row.volume_power:
                volume_item.setForeground(QColor("#C0392B"))

            energy_item = QTableWidgetItem()
            energy_item.setData(Qt.ItemDataRole.EditRole, float(row.energy_value))

            self.table.setItem(row_idx, 0, code_item)
            self.table.setItem(row_idx, 1, name_item)
            self.table.setItem(row_idx, 2, industry_item)
            self.table.setItem(row_idx, 3, crowding_item)
            self.table.setItem(row_idx, 4, signal_item)
            self.table.setItem(row_idx, 5, state_item)
            self.table.setItem(row_idx, 6, percent_item)
            self.table.setItem(row_idx, 7, squeeze_item)
            self.table.setItem(row_idx, 8, volume_item)
            holding_item = QTableWidgetItem(row.holding_state)
            holding_item.setData(Qt.ItemDataRole.EditRole, row.holding_state)

            days_item = QTableWidgetItem()
            days_item.setData(Qt.ItemDataRole.EditRole, int(row.holding_days))

            return_item = QTableWidgetItem()
            return_item.setData(Qt.ItemDataRole.EditRole, float(row.holding_return))

            entry_date_item = QTableWidgetItem(str(row.entry_date))
            entry_price_item = QTableWidgetItem()
            entry_price_item.setData(Qt.ItemDataRole.EditRole, float(row.entry_price))

            max_return_item = QTableWidgetItem()
            max_return_item.setData(Qt.ItemDataRole.EditRole, float(row.max_return))

            max_drawdown_item = QTableWidgetItem()
            max_drawdown_item.setData(Qt.ItemDataRole.EditRole, float(row.max_drawdown))

            max_return_date_item = QTableWidgetItem(str(row.max_return_date))
            max_drawdown_date_item = QTableWidgetItem(str(row.max_drawdown_date))

            peak_price_item = QTableWidgetItem()
            peak_price_item.setData(Qt.ItemDataRole.EditRole, float(row.peak_price))

            trough_price_item = QTableWidgetItem()
            trough_price_item.setData(Qt.ItemDataRole.EditRole, float(row.trough_price))

            drawdown_days_item = QTableWidgetItem()
            drawdown_days_item.setData(Qt.ItemDataRole.EditRole, int(row.drawdown_days))

            win_rate_item = QTableWidgetItem()
            win_rate_item.setData(Qt.ItemDataRole.EditRole, float(row.win_rate))

            last_signal_item = QTableWidgetItem(f"{row.last_signal} {row.last_signal_date}")
            if row.last_signal == "B":
                last_signal_item.setForeground(QColor("#C0392B"))
            elif row.last_signal == "S":
                last_signal_item.setForeground(QColor("#27AE60"))

            sell_item = QTableWidgetItem(row.sell_hint)
            if row.sell_hint != "-":
                sell_item.setForeground(QColor("#C0392B"))

            hot_item = QTableWidgetItem(row.industry_hot_level)
            if row.industry_hot_level != "-":
                hot_item.setForeground(QColor("#D35400"))

            hint_item = QTableWidgetItem(row.opportunity_hint)
            if row.opportunity_hint != "-":
                hint_item.setForeground(QColor("#C0392B"))

            self.table.setItem(row_idx, 9, energy_item)
            self.table.setItem(row_idx, 10, holding_item)
            self.table.setItem(row_idx, 11, days_item)
            self.table.setItem(row_idx, 12, return_item)
            self.table.setItem(row_idx, 13, entry_date_item)
            self.table.setItem(row_idx, 14, entry_price_item)
            self.table.setItem(row_idx, 15, max_return_item)
            self.table.setItem(row_idx, 16, max_drawdown_item)
            self.table.setItem(row_idx, 17, max_return_date_item)
            self.table.setItem(row_idx, 18, max_drawdown_date_item)
            self.table.setItem(row_idx, 19, peak_price_item)
            self.table.setItem(row_idx, 20, trough_price_item)
            self.table.setItem(row_idx, 21, drawdown_days_item)
            self.table.setItem(row_idx, 22, win_rate_item)
            self.table.setItem(row_idx, 23, last_signal_item)
            self.table.setItem(row_idx, 24, hot_item)
            self.table.setItem(row_idx, 25, hint_item)
            self.table.setItem(row_idx, 26, sell_item)

            self._set_signal_badge(row_idx, row.momentum_signal)
            self._set_crowding_bar(row_idx, row.industry_crowding)
            self._set_percent_bar(row_idx, row.percent_b)
            self._set_energy_bar(row_idx, row.energy_value, row.volume_power)
            self._set_return_badge(row_idx, 12, row.holding_return)
            self._set_return_badge(row_idx, 15, row.max_return)
            self._set_return_badge(row_idx, 16, row.max_drawdown)
            self._set_return_badge(row_idx, 22, row.win_rate)

            if self._latest_trade_date and row.last_signal_date == self._latest_trade_date:
                last_signal_item.setBackground(QColor("#FFF3CD"))

        self.table.setSortingEnabled(True)
        self.table.sortItems(9, Qt.SortOrder.DescendingOrder)
        self.table.setUpdatesEnabled(True)

    def _set_filters_enabled(self, enabled: bool) -> None:
        for combo in (self.filter_momentum, self.filter_squeeze, self.filter_volume, self.filter_hot, self.filter_latest):
            combo.setEnabled(enabled)
        self.search_input.setEnabled(enabled)
        self.reset_button.setEnabled(enabled)
        if not enabled:
            self.filter_momentum.setCurrentIndex(0)
            self.filter_squeeze.setCurrentIndex(0)
            self.filter_volume.setCurrentIndex(0)
            self.filter_hot.setCurrentIndex(0)
            self.filter_latest.setCurrentIndex(0)
            self.search_input.clear()

    def _reset_filters(self) -> None:
        self.filter_momentum.setCurrentIndex(0)
        self.filter_squeeze.setCurrentIndex(0)
        self.filter_volume.setCurrentIndex(0)
        self.filter_hot.setCurrentIndex(0)
        self.filter_latest.setCurrentIndex(0)
        self.search_input.clear()

    def _set_signal_badge(self, row: int, signal: str) -> None:
        label = QLabel(signal)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if signal == "B":
            label.setStyleSheet("background-color:#FF3B30;color:#fff;border-radius:8px;padding:2px 8px;")
            label.setProperty("blink_on", True)
            self._blink_targets.append(label)
        elif signal == "S":
            label.setStyleSheet("background-color:#2ECC71;color:#fff;border-radius:8px;padding:2px 8px;")
        else:
            label.setStyleSheet("color:#666;")
        self.table.setCellWidget(row, 4, label)

    def _set_crowding_bar(self, row: int, value: float) -> None:
        bar = QProgressBar()
        bar.setRange(0, 100)
        percent = int(max(0, min(value, 1)) * 100)
        bar.setValue(percent)
        bar.setFormat(f"{percent}%")
        bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bar.setStyleSheet(
            "QProgressBar {border:1px solid #D0D0D0;border-radius:6px;height:14px;text-align:center;}"
            "QProgressBar::chunk {background-color:#F39C12;border-radius:6px;}"
        )
        self.table.setCellWidget(row, 3, bar)

    def _set_percent_bar(self, row: int, value: float) -> None:
        bar = QProgressBar()
        bar.setRange(0, 100)
        percent = int(max(0, min(value, 1)) * 100)
        bar.setValue(percent)
        bar.setFormat(f"{percent}%")
        bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bar.setStyleSheet(
            "QProgressBar {border:1px solid #D0D0D0;border-radius:6px;height:14px;text-align:center;}"
            "QProgressBar::chunk {background-color:#5DADE2;border-radius:6px;}"
        )
        self.table.setCellWidget(row, 6, bar)

    def _set_energy_bar(self, row: int, value: float, strong: bool) -> None:
        bar = QProgressBar()
        bar.setRange(0, 100)
        energy = int(max(0, min(value, 100)))
        bar.setValue(energy)
        bar.setFormat(f"{energy}")
        bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        color = "#FF6B6B" if strong else "#F5B041"
        bar.setStyleSheet(
            "QProgressBar {border:1px solid #D0D0D0;border-radius:6px;height:14px;text-align:center;}"
            f"QProgressBar::chunk {{background-color:{color};border-radius:6px;}}"
        )
        self.table.setCellWidget(row, 9, bar)

    def _set_return_badge(self, row: int, column: int, value: float) -> None:
        label = QLabel(f"{value:.2f}%")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if value >= 0:
            label.setStyleSheet("color:#C0392B;")
        else:
            label.setStyleSheet("color:#27AE60;")
        self.table.setCellWidget(row, column, label)

    def _get_latest_trade_date(self) -> str | None:
        snapshot_dir = os.path.join(self._root_dir, "data", "market_data", "daily_snapshots")
        if not os.path.isdir(snapshot_dir):
            return None
        candidates = [name.replace(".parquet", "") for name in os.listdir(snapshot_dir) if name.endswith(".parquet")]
        if not candidates:
            return None
        return max(candidates)

    def _load_signal_storage(self, latest_date: str) -> List[MarketSignalRow] | None:
        indicator_dir = os.path.join(self._root_dir, "data", "market_indicators")
        latest_path = os.path.join(indicator_dir, "all_market_signal_latest.parquet")
        snapshot_path = os.path.join(indicator_dir, "all_market_signal_snapshots", f"{latest_date}.parquet")
        if not (os.path.exists(latest_path) or os.path.exists(snapshot_path)):
            return None
        try:
            cached = pd.read_parquet(snapshot_path if os.path.exists(snapshot_path) else latest_path)
            cached = self._normalize_signal_frame(cached)
            if cached is None or cached.empty:
                return None
            return [
                MarketSignalRow(
                    code=row["code"],
                    name=row["name"],
                    industry=str(row["industry"]),
                    industry_crowding=float(row["industry_crowding"]),
                    industry_hot_level=str(row["industry_hot_level"]),
                    momentum_signal=row["momentum_signal"],
                    momentum_state=row["momentum_state"],
                    percent_b=float(row["percent_b"]),
                    squeeze=bool(row["squeeze"]),
                    volume_power=bool(row["volume_power"]),
                    energy_value=float(row["energy_value"]),
                    spectrum_strength=float(row["spectrum_strength"]),
                    holding_state=str(row["holding_state"]),
                    holding_days=int(row["holding_days"]),
                    holding_return=float(row["holding_return"]),
                    sell_hint=str(row["sell_hint"]),
                    entry_date=str(row["entry_date"]),
                    entry_price=float(row["entry_price"]),
                    max_return=float(row["max_return"]),
                    max_drawdown=float(row["max_drawdown"]),
                    last_signal=str(row["last_signal"]),
                    last_signal_date=str(row["last_signal_date"]),
                    max_return_date=str(row["max_return_date"]),
                    max_drawdown_date=str(row["max_drawdown_date"]),
                    peak_price=float(row["peak_price"]),
                    trough_price=float(row["trough_price"]),
                    drawdown_days=int(row["drawdown_days"]),
                    win_rate=float(row["win_rate"]),
                    industry_strength=float(row["industry_strength"]),
                    industry_hot=bool(row["industry_hot"]),
                    opportunity_hint=str(row["opportunity_hint"]),
                )
                for _, row in cached.iterrows()
            ]
        except Exception:
            return None

    def _save_signal_storage(self, rows: List[MarketSignalRow], latest_date: str) -> None:
        indicator_dir = os.path.join(self._root_dir, "data", "market_indicators")
        snapshot_dir = os.path.join(indicator_dir, "all_market_signal_snapshots")
        os.makedirs(snapshot_dir, exist_ok=True)
        latest_path = os.path.join(indicator_dir, "all_market_signal_latest.parquet")
        snapshot_path = os.path.join(snapshot_dir, f"{latest_date}.parquet")
        meta_path = os.path.join(indicator_dir, "all_market_signal_latest.json")
        df = pd.DataFrame([row.__dict__ for row in rows])
        df.to_parquet(latest_path, index=False)
        df.to_parquet(snapshot_path, index=False)
        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "latest_date": latest_date,
                    "rows": len(rows),
                    "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )

    def _normalize_signal_frame(self, data: pd.DataFrame) -> pd.DataFrame | None:
        expected = [
            "code",
            "name",
            "momentum_signal",
            "momentum_state",
            "percent_b",
            "squeeze",
            "volume_power",
            "energy_value",
            "spectrum_strength",
            "holding_state",
            "holding_days",
            "holding_return",
            "entry_date",
            "entry_price",
            "max_return",
            "max_drawdown",
            "last_signal",
            "last_signal_date",
            "max_return_date",
            "max_drawdown_date",
            "peak_price",
            "trough_price",
            "drawdown_days",
            "win_rate",
            "industry",
            "industry_crowding",
            "industry_hot_level",
            "industry_strength",
            "industry_hot",
            "opportunity_hint",
            "sell_hint",
        ]
        normalized = data.copy()
        defaults = {
            "holding_state": "-",
            "holding_days": 0,
            "holding_return": 0.0,
            "entry_date": "-",
            "entry_price": 0.0,
            "max_return": 0.0,
            "max_drawdown": 0.0,
            "max_return_date": "-",
            "max_drawdown_date": "-",
            "peak_price": 0.0,
            "trough_price": 0.0,
            "drawdown_days": 0,
            "win_rate": 0.0,
            "industry": "-",
            "industry_crowding": 0.0,
            "industry_hot_level": "-",
            "industry_strength": 0.0,
            "industry_hot": False,
            "opportunity_hint": "-",
            "last_signal": "-",
            "last_signal_date": "-",
            "sell_hint": "-",
        }
        for col in expected:
            if col not in normalized.columns:
                normalized[col] = defaults.get(col, "-")
        normalized = normalized[expected].copy()
        normalized["percent_b"] = pd.to_numeric(normalized["percent_b"], errors="coerce").fillna(0.0).clip(0, 1)
        normalized["energy_value"] = pd.to_numeric(normalized["energy_value"], errors="coerce").fillna(0.0).clip(0, 100)
        normalized["spectrum_strength"] = pd.to_numeric(
            normalized["spectrum_strength"], errors="coerce"
        ).fillna(0.0).clip(0, 1)
        normalized["squeeze"] = normalized["squeeze"].astype(bool)
        normalized["volume_power"] = normalized["volume_power"].astype(bool)
        normalized["holding_days"] = pd.to_numeric(normalized["holding_days"], errors="coerce").fillna(0).astype(int)
        normalized["holding_return"] = pd.to_numeric(normalized["holding_return"], errors="coerce").fillna(0.0)
        normalized["entry_price"] = pd.to_numeric(normalized["entry_price"], errors="coerce").fillna(0.0)
        normalized["max_return"] = pd.to_numeric(normalized["max_return"], errors="coerce").fillna(0.0)
        normalized["max_drawdown"] = pd.to_numeric(normalized["max_drawdown"], errors="coerce").fillna(0.0)
        normalized["peak_price"] = pd.to_numeric(normalized["peak_price"], errors="coerce").fillna(0.0)
        normalized["trough_price"] = pd.to_numeric(normalized["trough_price"], errors="coerce").fillna(0.0)
        normalized["drawdown_days"] = pd.to_numeric(normalized["drawdown_days"], errors="coerce").fillna(0).astype(int)
        normalized["win_rate"] = pd.to_numeric(normalized["win_rate"], errors="coerce").fillna(0.0)
        normalized["industry_strength"] = pd.to_numeric(normalized["industry_strength"], errors="coerce").fillna(0.0)
        normalized["industry_crowding"] = pd.to_numeric(normalized["industry_crowding"], errors="coerce").fillna(0.0)
        normalized["industry_hot"] = normalized["industry_hot"].astype(bool)
        normalized["industry_hot_level"] = normalized["industry_hot_level"].fillna("-")
        normalized["opportunity_hint"] = normalized["opportunity_hint"].fillna("-")
        normalized["momentum_signal"] = normalized["momentum_signal"].fillna("-")
        normalized["momentum_state"] = normalized["momentum_state"].fillna("-")
        normalized["holding_state"] = normalized["holding_state"].fillna("-")
        normalized["sell_hint"] = normalized["sell_hint"].fillna("-")
        normalized["entry_date"] = normalized["entry_date"].fillna("-")
        normalized["last_signal"] = normalized["last_signal"].fillna("-")
        normalized["last_signal_date"] = normalized["last_signal_date"].fillna("-")
        normalized["max_return_date"] = normalized["max_return_date"].fillna("-")
        normalized["max_drawdown_date"] = normalized["max_drawdown_date"].fillna("-")
        normalized["industry"] = normalized["industry"].fillna("-")
        normalized["name"] = normalized["name"].fillna("-")
        return normalized

    def _build_signals_from_daily(self, latest_date: str) -> List[MarketSignalRow]:
        daily_path = os.path.join(self._root_dir, "data", "market_data", "daily", "daily_qfq.parquet")
        stock_list_path = os.path.join(self._root_dir, "data", "market_data", "stock_list.parquet")
        if not os.path.exists(daily_path):
            return []
        try:
            name_map = self._load_stock_name_map(stock_list_path)
            columns = ["ts_code", "trade_date", "open_qfq", "high_qfq", "low_qfq", "close_qfq", "vol"]
            start_date = None
            try:
                latest_dt = datetime.strptime(latest_date, "%Y%m%d")
                start_date = (latest_dt - pd.Timedelta(days=240)).strftime("%Y%m%d")
            except Exception:
                start_date = None

            if start_date:
                daily = pd.read_parquet(daily_path, columns=columns, filters=[("trade_date", ">=", start_date)])
            else:
                daily = pd.read_parquet(daily_path, columns=columns)

            daily = daily[daily["trade_date"] <= latest_date]
            daily = daily.sort_values(["ts_code", "trade_date"])
            daily = daily.groupby("ts_code", sort=False).tail(140)

            rows: List[MarketSignalRow] = []
            for code, group in daily.groupby("ts_code", sort=False):
                group = group.dropna(subset=["close_qfq", "vol"])
                if len(group) < 90:
                    continue
                history = group.rename(
                    columns={
                        "open_qfq": "Open",
                        "high_qfq": "High",
                        "low_qfq": "Low",
                        "close_qfq": "Close",
                        "vol": "Volume",
                    }
                )
                signals = calculate_all_signals(history)
                last = signals.iloc[-1]
                if pd.isna(last["Buy_Line"]) or pd.isna(last["Sell_Line"]) or pd.isna(last["Close"]):
                    continue
                spectrum_strength = float(
                    np.clip(abs(last["Buy_Line"] - last["Sell_Line"]) / max(last["Close"], 1e-6), 0, 1)
                )
                rows.append(
                    MarketSignalRow(
                        code=code,
                        name=name_map.get(code, "-"),
                        industry="-",
                        industry_crowding=0.0,
                        industry_hot_level="-",
                        momentum_signal=str(last["Momentum_Signal"]),
                        momentum_state=str(last["Momentum_State"]),
                        percent_b=float(last["Percent_B"] if pd.notna(last["Percent_B"]) else 0),
                        squeeze=bool(last["Squeeze"]),
                        volume_power=bool(last["Volume_Power"]),
                        energy_value=float(last["Energy_Value"]),
                        spectrum_strength=spectrum_strength,
                        holding_state="-",
                        holding_days=0,
                        holding_return=0.0,
                        sell_hint="-",
                        entry_date="-",
                        entry_price=0.0,
                        max_return=0.0,
                        max_drawdown=0.0,
                        last_signal="-",
                        last_signal_date="-",
                        max_return_date="-",
                        max_drawdown_date="-",
                        peak_price=0.0,
                        trough_price=0.0,
                        drawdown_days=0,
                        win_rate=0.0,
                        industry_strength=0.0,
                        industry_hot=False,
                        opportunity_hint="-",
                    )
                )
            return rows
        except Exception:
            return []

    def _load_stock_name_map(self, path: str) -> Dict[str, str]:
        if not os.path.exists(path):
            return {}
        data = pd.read_parquet(path, columns=["ts_code", "name"])
        return dict(zip(data["ts_code"], data["name"]))

    def _load_history_for_code(self, code: str, latest_date: str) -> pd.DataFrame | None:
        daily_path = os.path.join(self._root_dir, "data", "market_data", "daily", "daily_qfq.parquet")
        if not os.path.exists(daily_path):
            return None
        try:
            history = pd.read_parquet(
                daily_path,
                columns=["ts_code", "trade_date", "open_qfq", "high_qfq", "low_qfq", "close_qfq", "vol"],
            )
            history = history[(history["ts_code"] == code) & (history["trade_date"] <= latest_date)]
            history = history.sort_values("trade_date").tail(120)
            history = history.rename(
                columns={
                    "open_qfq": "Open",
                    "high_qfq": "High",
                    "low_qfq": "Low",
                    "close_qfq": "Close",
                    "vol": "Volume",
                }
            )
            self._history_store[code] = history
            return history
        except Exception:
            return None


def generate_mock_market_data(count: int) -> Tuple[List[MarketSignalRow], Dict[str, pd.DataFrame]]:
    """Generate mock market data with signals."""
    symbols = [
        ("600519.SH", "贵州茅台"),
        ("000001.SZ", "平安银行"),
        ("300750.SZ", "宁德时代"),
        ("601318.SH", "中国平安"),
        ("000651.SZ", "格力电器"),
        ("002475.SZ", "立讯精密"),
        ("600036.SH", "招商银行"),
        ("600000.SH", "浦发银行"),
        ("000858.SZ", "五粮液"),
        ("601398.SH", "工商银行"),
        ("AAPL", "Apple"),
        ("MSFT", "Microsoft"),
        ("NVDA", "NVIDIA"),
        ("AMZN", "Amazon"),
        ("TSLA", "Tesla"),
        ("META", "Meta"),
        ("GOOGL", "Alphabet"),
        ("JPM", "JPMorgan"),
        ("BAC", "Bank of America"),
        ("AMD", "AMD"),
    ]

    rows: List[MarketSignalRow] = []
    history_store: Dict[str, pd.DataFrame] = {}

    rng = np.random.default_rng(20260126)
    for code, name in symbols[:count]:
        base_price = rng.uniform(20, 260)
        returns = rng.normal(0, 0.02, 60)
        close = base_price * (1 + returns).cumprod()
        open_price = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, 0.004, 60))
        high = np.maximum(open_price, close) * (1 + rng.uniform(0.001, 0.02, 60))
        low = np.minimum(open_price, close) * (1 - rng.uniform(0.001, 0.02, 60))
        volume = rng.integers(3_000_000, 30_000_000, 60)

        dates = pd.date_range(end=datetime.now().date(), periods=60, freq="B")
        history = pd.DataFrame(
            {
                "Date": dates,
                "Open": open_price,
                "High": high,
                "Low": low,
                "Close": close,
                "Volume": volume,
            }
        )
        history_store[code] = history

        signals = calculate_all_signals(history)
        last = signals.iloc[-1]
        spectrum_strength = float(
            np.clip(abs(last["Buy_Line"] - last["Sell_Line"]) / max(last["Close"], 1e-6), 0, 1)
        )

        rows.append(
            MarketSignalRow(
                code=code,
                name=name,
                industry="-",
                industry_crowding=0.0,
                industry_hot_level="-",
                momentum_signal=str(last["Momentum_Signal"]),
                momentum_state=str(last["Momentum_State"]),
                percent_b=float(last["Percent_B"] if pd.notna(last["Percent_B"]) else 0),
                squeeze=bool(last["Squeeze"]),
                volume_power=bool(last["Volume_Power"]),
                energy_value=float(last["Energy_Value"]),
                spectrum_strength=spectrum_strength,
                holding_state="-",
                holding_days=0,
                holding_return=0.0,
                sell_hint="-",
                entry_date="-",
                entry_price=0.0,
                max_return=0.0,
                max_drawdown=0.0,
                last_signal="-",
                last_signal_date="-",
                max_return_date="-",
                max_drawdown_date="-",
                peak_price=0.0,
                trough_price=0.0,
                drawdown_days=0,
                win_rate=0.0,
                industry_strength=0.0,
                industry_hot=False,
                opportunity_hint="-",
            )
        )

    return rows, history_store
