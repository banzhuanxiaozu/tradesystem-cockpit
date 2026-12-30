#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
POSITION 策略优化 UI（PyQt5）

功能：
- 一键运行：baseline 阈值优化 + “否定之否定”统一参数寻优（2019+）
- 加载/保存：读取 CLI 生成的 JSON 结果文件，复现同一回测状态
- 可视化：策略排行、分指数绩效、净值/回撤/仓位/评分曲线、参数解释、报告导出

运行：
  cd 指数策略
  python3 position_strategy_optimizer_ui.py
"""

from __future__ import annotations

import json
import os
import traceback
from datetime import datetime

import numpy as np
import pandas as pd

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QDate
from PyQt5.QtGui import QColor, QBrush
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDateEdit,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import matplotlib

matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# 设置中文字体
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "STHeiti", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

# 确保可从任意工作目录导入同目录模块
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
import sys
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from position_strategy_optimizer_core import (
    DEFAULT_INDEX_SPECS,
    StrategyParams,
    backtest_long_flat,
    compute_features,
    compute_optimized_score,
    generate_position_from_score,
    load_index_data,
    optimize_baseline_thresholds,
    optimize_universal,
    run_full_backtest_bundle,
    save_json,
    slice_by_date,
)


STYLE_SHEET = """
QMainWindow { background-color: #f8fafc; }
QGroupBox {
    font-weight: bold;
    font-size: 13px;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    margin-top: 12px;
    padding-top: 12px;
    background-color: #ffffff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 8px;
    color: #0f172a;
}
QPushButton {
    border: none;
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 600;
    font-size: 13px;
}
QPushButton#primaryBtn { background-color: #2563eb; color: white; }
QPushButton#primaryBtn:hover { background-color: #1d4ed8; }
QPushButton#successBtn { background-color: #10b981; color: white; }
QPushButton#successBtn:hover { background-color: #059669; }
QPushButton#defaultBtn { background-color: #ffffff; color: #334155; border: 1px solid #cbd5e1; }
QPushButton#defaultBtn:hover { background-color: #f1f5f9; }
QTableWidget {
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    background-color: #ffffff;
    gridline-color: #f1f5f9;
}
QHeaderView::section {
    background-color: #f8fafc;
    padding: 10px;
    border: none;
    border-bottom: 2px solid #e2e8f0;
    font-weight: 700;
    color: #475569;
}
QProgressBar {
    border: none;
    border-radius: 6px;
    background-color: #e2e8f0;
    height: 10px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 6px;
}
QTabWidget::pane {
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    background-color: #ffffff;
}
QTabBar::tab {
    background-color: #f1f5f9;
    border: none;
    padding: 10px 18px;
    margin-right: 4px;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #ffffff;
    color: #2563eb;
    border-bottom: 2px solid #2563eb;
}
QTextEdit {
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 10px;
    background-color: #ffffff;
    font-family: Menlo, Monaco, 'Courier New', monospace;
    font-size: 12px;
}
"""


class NumericTableItem(QTableWidgetItem):
    """确保数值排序正确（含正负、小数）。"""

    def __init__(self, value, text=None):
        super().__init__()
        self.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        if text is not None:
            self.setText(text)
        else:
            if isinstance(value, (int, float, np.number)):
                self.setText(f"{float(value):.4f}")
            else:
                self.setText(str(value))
        if isinstance(value, (int, float, np.number)):
            self.setData(Qt.EditRole, float(value))
        else:
            self.setData(Qt.EditRole, value)

    def __lt__(self, other):
        my_value = self.data(Qt.EditRole)
        other_value = other.data(Qt.EditRole) if isinstance(other, QTableWidgetItem) else None
        try:
            return float(my_value) < float(other_value)
        except Exception:
            return str(my_value) < str(other_value)


class LoadDataThread(QThread):
    finished = pyqtSignal(object)  # data_by_code
    progress = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, index_specs):
        super().__init__()
        self.index_specs = index_specs

    def run(self):
        try:
            data_by_code = {}
            for spec in self.index_specs:
                code = spec["code"]
                self.progress.emit(f"加载并计算特征: {spec['name']} ({code}) ...")
                raw = load_index_data(code)
                data_by_code[code] = compute_features(raw)
            self.finished.emit(data_by_code)
        except Exception as e:
            self.error.emit(f"加载数据失败: {e}\n{traceback.format_exc()}")


class OptimizeThread(QThread):
    finished = pyqtSignal(object)  # result_json
    progress = pyqtSignal(int, int, str)  # i,total,message
    error = pyqtSignal(str)

    def __init__(self, index_specs, start, train_end, end, capital, commission, top_n):
        super().__init__()
        self.index_specs = index_specs
        self.start = start
        self.train_end = train_end
        self.end = end
        self.capital = capital
        self.commission = commission
        self.top_n = top_n

    def run(self):
        try:
            data_by_code = {}
            for spec in self.index_specs:
                raw = load_index_data(spec["code"])
                data_by_code[spec["code"]] = compute_features(raw)

            self.progress.emit(0, 100, "baseline 阈值优化中...")
            baseline = optimize_baseline_thresholds(
                data_by_code,
                start_date=self.start,
                train_end=self.train_end,
                end_date=self.end,
                initial_capital=self.capital,
                commission_rate=self.commission,
            )

            def cb(i, total, last_score):
                pct = int(100 * i / max(total, 1))
                self.progress.emit(pct, 100, f"优化中 {i}/{total}  last_obj={last_score:+.4f}")

            optimized = optimize_universal(
                data_by_code,
                start_date=self.start,
                train_end=self.train_end,
                end_date=self.end,
                initial_capital=self.capital,
                commission_rate=self.commission,
                top_n=self.top_n,
                progress_cb=cb,
            )
            best = optimized.get("best")
            if not best:
                raise RuntimeError("优化未产生 best 结果")

            best_params = StrategyParams.from_dict(best["params"])
            bundles_best = run_full_backtest_bundle(
                data_by_code,
                params=best_params,
                start_date=self.start,
                end_date=self.end,
                initial_capital=self.capital,
                commission_rate=self.commission,
            )

            bundles_baseline = {}
            for code, data in data_by_code.items():
                score = data["POSITION_BASELINE"]
                pos = generate_position_from_score(score, baseline["enter_th"], baseline["exit_th"])
                sliced = slice_by_date(data, start_date=self.start, end_date=self.end)
                pos_s = pos.loc[sliced.index]
                r = backtest_long_flat(sliced, pos_s, initial_capital=self.capital, commission_rate=self.commission)
                curve = r.get("equity_curve", pd.DataFrame())
                curve["score"] = score.loc[sliced.index].values
                bundles_baseline[code] = {
                    "thresholds": {"enter_th": baseline["enter_th"], "exit_th": baseline["exit_th"]},
                    "metrics": {k: v for k, v in r.items() if k != "equity_curve"},
                    "equity_curve": curve,
                }

            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            result_json = {
                "meta": {
                    "timestamp": ts,
                    "start": self.start,
                    "train_end": self.train_end,
                    "end": self.end,
                    "capital": self.capital,
                    "commission": self.commission,
                    "indices": self.index_specs,
                },
                "baseline": baseline,
                "optimized": optimized,
                "bundles": {"baseline": bundles_baseline, "best": bundles_best},
            }
            self.finished.emit(result_json)
            self.progress.emit(100, 100, "完成")
        except Exception as e:
            self.error.emit(f"优化失败: {e}\n{traceback.format_exc()}")


class MatplotlibWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(7, 4))
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
        self.setLayout(layout)

    def clear(self):
        self.figure.clear()
        self.canvas.draw_idle()


class OptimizerUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("POSITION 策略优化（否定之否定）")
        self.resize(1400, 860)
        self.setStyleSheet(STYLE_SHEET)

        self.index_specs = DEFAULT_INDEX_SPECS
        self.index_name_by_code = {x["code"]: x["name"] for x in self.index_specs}

        self.data_by_code = None  # computed features
        self.result = None  # loaded or computed json

        self.load_thread = None
        self.opt_thread = None

        self._build_ui()
        self._wire_events()

        self._refresh_index_selector()
        self._set_default_dates()

    # ---------------- UI 构建 ----------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        splitter = QSplitter(Qt.Horizontal)

        # 左侧：参数与操作
        left = QWidget()
        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(10, 10, 10, 10)
        left.setLayout(left_layout)

        left_layout.addWidget(self._create_param_group())
        left_layout.addWidget(self._create_actions_group())
        left_layout.addWidget(self._create_progress_group())
        left_layout.addStretch()

        # 右侧：主视图
        self.tabs = QTabWidget()
        self.tabs.addTab(self._create_rank_tab(), "策略排行")
        self.tabs.addTab(self._create_detail_tab(), "指数详情")
        self.tabs.addTab(self._create_explain_tab(), "参数与逻辑")
        self.tabs.addTab(self._create_report_tab(), "报告")

        splitter.addWidget(left)
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([380, 1020])

        layout = QVBoxLayout()
        layout.addWidget(splitter)
        central.setLayout(layout)

    def _create_param_group(self) -> QGroupBox:
        g = QGroupBox("回测与优化参数")
        grid = QGridLayout()

        # 指数多选
        grid.addWidget(QLabel("指数选择:"), 0, 0)
        self.index_list = QListWidget()
        self.index_list.setSelectionMode(QListWidget.MultiSelection)
        self.index_list.setFixedHeight(110)
        grid.addWidget(self.index_list, 0, 1, 2, 2)

        # 日期
        grid.addWidget(QLabel("开始日期:"), 2, 0)
        self.start_edit = QDateEdit()
        self.start_edit.setCalendarPopup(True)
        grid.addWidget(self.start_edit, 2, 1)

        grid.addWidget(QLabel("训练结束:"), 3, 0)
        self.train_end_edit = QDateEdit()
        self.train_end_edit.setCalendarPopup(True)
        grid.addWidget(self.train_end_edit, 3, 1)

        grid.addWidget(QLabel("结束日期:"), 4, 0)
        self.end_edit = QDateEdit()
        self.end_edit.setCalendarPopup(True)
        self.end_edit.setSpecialValueText("数据最新")
        grid.addWidget(self.end_edit, 4, 1)

        # 资金/手续费/TopN
        grid.addWidget(QLabel("初始资金:"), 5, 0)
        self.capital_edit = QLineEdit("100000")
        grid.addWidget(self.capital_edit, 5, 1)

        grid.addWidget(QLabel("手续费:"), 6, 0)
        self.commission_edit = QLineEdit("0.001")
        grid.addWidget(self.commission_edit, 6, 1)

        grid.addWidget(QLabel("TopN:"), 7, 0)
        self.topn_edit = QLineEdit("30")
        grid.addWidget(self.topn_edit, 7, 1)

        g.setLayout(grid)
        return g

    def _create_actions_group(self) -> QGroupBox:
        g = QGroupBox("操作")
        layout = QVBoxLayout()

        self.btn_run = QPushButton("运行优化（含 baseline）")
        self.btn_run.setObjectName("primaryBtn")

        self.btn_load_json = QPushButton("加载 JSON 结果")
        self.btn_load_json.setObjectName("defaultBtn")

        self.btn_save_json = QPushButton("保存当前结果为 JSON")
        self.btn_save_json.setObjectName("successBtn")

        self.btn_preload = QPushButton("预加载数据（仅加速查看）")
        self.btn_preload.setObjectName("defaultBtn")

        layout.addWidget(self.btn_run)
        layout.addWidget(self.btn_preload)
        layout.addWidget(self.btn_load_json)
        layout.addWidget(self.btn_save_json)

        g.setLayout(layout)
        return g

    def _create_progress_group(self) -> QGroupBox:
        g = QGroupBox("进度与日志")
        layout = QVBoxLayout()

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(220)

        layout.addWidget(self.progress)
        layout.addWidget(self.log)
        g.setLayout(layout)
        return g

    def _create_rank_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout()

        self.rank_table = QTableWidget()
        self.rank_table.setColumnCount(7)
        self.rank_table.setHorizontalHeaderLabels(
            ["类型", "名称/参数", "objective", "test_mean", "test_min", "grid_size", "rank"]
        )
        self.rank_table.setSortingEnabled(True)
        self.rank_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.rank_table.setSelectionMode(QTableWidget.SingleSelection)

        layout.addWidget(self.rank_table)
        w.setLayout(layout)
        return w

    def _create_detail_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout()

        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("查看指数:"))
        self.detail_index_combo = QComboBox()
        top_bar.addWidget(self.detail_index_combo)
        top_bar.addStretch()

        layout.addLayout(top_bar)

        self.detail_metrics = QTextEdit()
        self.detail_metrics.setReadOnly(True)
        self.detail_metrics.setFixedHeight(180)

        self.plot = MatplotlibWidget()

        layout.addWidget(self.detail_metrics)
        layout.addWidget(self.plot)
        w.setLayout(layout)
        return w

    def _create_explain_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout()
        self.explain = QTextEdit()
        self.explain.setReadOnly(True)
        layout.addWidget(self.explain)
        w.setLayout(layout)
        return w

    def _create_report_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout()
        self.report = QTextEdit()
        self.report.setReadOnly(True)
        layout.addWidget(self.report)
        w.setLayout(layout)
        return w

    # ---------------- 事件绑定 ----------------
    def _wire_events(self):
        self.btn_preload.clicked.connect(self.on_preload_data)
        self.btn_run.clicked.connect(self.on_run_optimization)
        self.btn_load_json.clicked.connect(self.on_load_json)
        self.btn_save_json.clicked.connect(self.on_save_json)
        self.rank_table.itemSelectionChanged.connect(self.on_strategy_selected)
        self.detail_index_combo.currentIndexChanged.connect(self.on_detail_index_changed)

    # ---------------- 初始化 ----------------
    def _refresh_index_selector(self):
        self.index_list.clear()
        self.detail_index_combo.clear()
        for spec in self.index_specs:
            item = QListWidgetItem(f"{spec['name']} ({spec['code']})")
            item.setData(Qt.UserRole, spec)
            item.setSelected(True)
            self.index_list.addItem(item)
            self.detail_index_combo.addItem(spec["name"], spec["code"])

    def _set_default_dates(self):
        self.start_edit.setDate(QDate(2019, 1, 1))
        self.train_end_edit.setDate(QDate(2022, 12, 31))
        # end 默认用“今天”，但在逻辑里会允许为空代表“数据最新”
        today = QDate.currentDate()
        self.end_edit.setDate(today)

    # ---------------- 工具函数 ----------------
    def log_line(self, text: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log.append(f"[{ts}] {text}")

    def selected_index_specs(self):
        specs = []
        for i in range(self.index_list.count()):
            item = self.index_list.item(i)
            if item.isSelected():
                specs.append(item.data(Qt.UserRole))
        return specs or self.index_specs

    def get_params(self):
        start = self.start_edit.date().toString("yyyy-MM-dd")
        train_end = self.train_end_edit.date().toString("yyyy-MM-dd")
        end = self.end_edit.date().toString("yyyy-MM-dd")

        # 允许结束日期为空：把日期框内容当作“数据最新”时，在 UI 中用空字符串触发
        # 这里简单策略：如果 end 早于 start，则视为“数据最新”
        if pd.to_datetime(end) < pd.to_datetime(start):
            end = ""

        try:
            capital = float(self.capital_edit.text().strip())
            commission = float(self.commission_edit.text().strip())
            topn = int(float(self.topn_edit.text().strip()))
        except Exception:
            raise ValueError("资金/手续费/TopN 参数格式错误")
        return start, train_end, (end.strip() or None), capital, commission, topn

    def ensure_data_loaded(self):
        if self.data_by_code is None:
            raise RuntimeError("数据未加载，请先点击“预加载数据”或先运行优化/加载 JSON")

    # ---------------- 操作：预加载 ----------------
    def on_preload_data(self):
        if self.load_thread and self.load_thread.isRunning():
            QMessageBox.information(self, "提示", "正在加载中，请稍候")
            return

        specs = self.selected_index_specs()
        self.progress.setValue(0)
        self.log_line("开始预加载数据...")

        self.load_thread = LoadDataThread(specs)
        self.load_thread.progress.connect(self.log_line)
        self.load_thread.finished.connect(self.on_data_loaded)
        self.load_thread.error.connect(self.on_thread_error)
        self.load_thread.start()

    def on_data_loaded(self, data_by_code):
        self.data_by_code = data_by_code
        self.progress.setValue(100)
        self.log_line("数据预加载完成")

    # ---------------- 操作：运行优化 ----------------
    def on_run_optimization(self):
        if self.opt_thread and self.opt_thread.isRunning():
            QMessageBox.information(self, "提示", "优化正在运行，请稍候")
            return

        try:
            start, train_end, end, capital, commission, topn = self.get_params()
        except Exception as e:
            QMessageBox.warning(self, "参数错误", str(e))
            return

        specs = self.selected_index_specs()
        self.progress.setValue(0)
        self.log.clear()
        self.log_line("开始运行优化（含 baseline）...")

        self.opt_thread = OptimizeThread(specs, start, train_end, end, capital, commission, topn)
        self.opt_thread.progress.connect(self.on_opt_progress)
        self.opt_thread.finished.connect(self.on_opt_finished)
        self.opt_thread.error.connect(self.on_thread_error)
        self.opt_thread.start()

    def on_opt_progress(self, value, total, msg):
        self.progress.setValue(int(value))
        self.log_line(msg)

    def on_opt_finished(self, result_json):
        self.result = result_json
        self.log_line("优化完成：刷新视图")

        # 同时把数据缓存下来（用于复算/展示）
        try:
            specs = result_json.get("meta", {}).get("indices", self.index_specs)
            self.data_by_code = None
            self.load_thread = LoadDataThread(specs)
            self.load_thread.progress.connect(self.log_line)
            self.load_thread.finished.connect(self.on_data_loaded)
            self.load_thread.error.connect(self.on_thread_error)
            self.load_thread.start()
        except Exception:
            pass

        self.refresh_rank_table()
        self.refresh_explain_and_report()

    # ---------------- 操作：加载/保存 JSON ----------------
    def on_load_json(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 JSON 结果文件",
            _SCRIPT_DIR,
            "JSON Files (*.json);;All Files (*)",
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                self.result = json.load(f)
            self.log_line(f"已加载: {path}")
            self.refresh_rank_table()
            self.refresh_explain_and_report()
        except Exception as e:
            QMessageBox.critical(self, "加载失败", f"{e}\n{traceback.format_exc()}")

    def on_save_json(self):
        if not self.result:
            QMessageBox.information(self, "提示", "当前没有结果可保存")
            return
        default_name = f"position_strategy_optimization_ui_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存 JSON",
            os.path.join(_SCRIPT_DIR, default_name),
            "JSON Files (*.json)",
        )
        if not path:
            return
        try:
            save_json(self.result, path)
            self.log_line(f"已保存: {path}")
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"{e}\n{traceback.format_exc()}")

    # ---------------- 视图：排行 ----------------
    def refresh_rank_table(self):
        if not self.result:
            return

        baseline = self.result.get("baseline")
        optimized = self.result.get("optimized", {})
        top = optimized.get("top", [])
        grid_size = optimized.get("grid_size", None)

        rows = []
        if baseline:
            rows.append(
                {
                    "type": "BASELINE",
                    "name": f"enter={baseline.get('enter_th')} exit={baseline.get('exit_th')}",
                    "objective": baseline.get("aggregate", {}).get("objective", 0.0),
                    "test_mean": baseline.get("aggregate", {}).get("test_objective_mean", 0.0),
                    "test_min": baseline.get("aggregate", {}).get("test_objective_min", 0.0),
                    "grid_size": "-",
                    "rank": 0,
                    "_payload": {"kind": "baseline"},
                }
            )

        for i, item in enumerate(top, start=1):
            params = StrategyParams.from_dict(item["params"])
            rows.append(
                {
                    "type": "OPT",
                    "name": params.short_name(),
                    "objective": item.get("aggregate", {}).get("objective", 0.0),
                    "test_mean": item.get("aggregate", {}).get("test_objective_mean", 0.0),
                    "test_min": item.get("aggregate", {}).get("test_objective_min", 0.0),
                    "grid_size": grid_size if grid_size is not None else "-",
                    "rank": i,
                    "_payload": {"kind": "opt", "params": item["params"]},
                }
            )

        self.rank_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            self.rank_table.setItem(r, 0, QTableWidgetItem(row["type"]))
            self.rank_table.setItem(r, 1, QTableWidgetItem(row["name"]))
            self.rank_table.setItem(r, 2, NumericTableItem(row["objective"]))
            self.rank_table.setItem(r, 3, NumericTableItem(row["test_mean"]))
            self.rank_table.setItem(r, 4, NumericTableItem(row["test_min"]))
            self.rank_table.setItem(r, 5, QTableWidgetItem(str(row["grid_size"])))
            self.rank_table.setItem(r, 6, NumericTableItem(row["rank"]))

            # 颜色：objective 越大越绿
            val = float(row["objective"] or 0.0)
            if val > 0:
                color = QColor(16, 185, 129, 60)
            else:
                color = QColor(239, 68, 68, 50)
            for c in range(7):
                self.rank_table.item(r, c).setBackground(QBrush(color))
                self.rank_table.item(r, c).setData(Qt.UserRole, row["_payload"])

        self.rank_table.resizeColumnsToContents()
        if len(rows) > 0:
            self.rank_table.selectRow(0)

    def current_selected_payload(self):
        items = self.rank_table.selectedItems()
        if not items:
            return None
        return items[0].data(Qt.UserRole)

    def on_strategy_selected(self):
        self.refresh_detail_view()
        self.refresh_explain_and_report()

    def on_detail_index_changed(self):
        self.refresh_detail_view()

    # ---------------- 视图：详情 ----------------
    def refresh_detail_view(self):
        if not self.result:
            return

        payload = self.current_selected_payload()
        if not payload:
            return

        code = self.detail_index_combo.currentData()
        if not code:
            return

        try:
            curve, metrics, title = self.get_curve_and_metrics(payload, code)
            self.detail_metrics.setPlainText(self.format_metrics_text(metrics, title))
            self.draw_curve(curve, title)
        except Exception as e:
            self.detail_metrics.setPlainText(f"加载详情失败: {e}\n{traceback.format_exc()}")
            self.plot.clear()

    def get_curve_and_metrics(self, payload, code: str):
        kind = payload.get("kind")
        if kind == "baseline":
            bundle = self.result.get("bundles", {}).get("baseline", {}).get(code)
            if bundle:
                curve = pd.DataFrame(bundle.get("equity_curve", []))
                metrics = bundle.get("metrics", {})
                return curve, metrics, f"BASELINE - {self.index_name_by_code.get(code, code)}"

            # 若 JSON 无曲线，则复算
            self.ensure_data_loaded()
            data = self.data_by_code[code]
            score = data["POSITION_BASELINE"]
            enter = self.result["baseline"]["enter_th"]
            exit_ = self.result["baseline"]["exit_th"]
            pos = generate_position_from_score(score, enter, exit_)
            sliced = slice_by_date(data, start_date=self.result["meta"]["start"], end_date=self.result["meta"].get("end"))
            pos_s = pos.loc[sliced.index]
            r = backtest_long_flat(
                sliced,
                pos_s,
                initial_capital=float(self.result["meta"]["capital"]),
                commission_rate=float(self.result["meta"]["commission"]),
            )
            curve = r["equity_curve"].copy()
            curve["score"] = score.loc[sliced.index].values
            metrics = {k: v for k, v in r.items() if k != "equity_curve"}
            return curve, metrics, f"BASELINE - {self.index_name_by_code.get(code, code)}"

        if kind == "opt":
            params = StrategyParams.from_dict(payload["params"])
            # best bundle 优先用 JSON
            best_params = None
            try:
                best = self.result.get("optimized", {}).get("best")
                if best:
                    best_params = StrategyParams.from_dict(best["params"])
            except Exception:
                best_params = None

            if best_params and params == best_params:
                bundle = self.result.get("bundles", {}).get("best", {}).get(code)
                if bundle:
                    curve = pd.DataFrame(bundle.get("equity_curve", []))
                    metrics = bundle.get("metrics", {})
                    return curve, metrics, f"OPT(best) - {self.index_name_by_code.get(code, code)}"

            # 否则复算
            self.ensure_data_loaded()
            data = self.data_by_code[code]
            score = compute_optimized_score(data, params)
            pos = generate_position_from_score(score, params.enter_th, params.exit_th)
            sliced = slice_by_date(data, start_date=self.result["meta"]["start"], end_date=self.result["meta"].get("end"))
            pos_s = pos.loc[sliced.index]
            r = backtest_long_flat(
                sliced,
                pos_s,
                initial_capital=float(self.result["meta"]["capital"]),
                commission_rate=float(self.result["meta"]["commission"]),
            )
            curve = r["equity_curve"].copy()
            curve["score"] = score.loc[sliced.index].values
            metrics = {k: v for k, v in r.items() if k != "equity_curve"}
            return curve, metrics, f"OPT - {self.index_name_by_code.get(code, code)}"

        raise ValueError(f"未知策略类型: {kind}")

    def format_metrics_text(self, m: dict, title: str) -> str:
        def f_pct(x):
            if x is None:
                return "NA"
            try:
                return f"{float(x)*100:.2f}%"
            except Exception:
                return str(x)

        def f_num(x):
            try:
                return f"{float(x):.3f}"
            except Exception:
                return str(x)

        lines = [
            f"{title}",
            "-" * 60,
            f"总收益: {f_pct(m.get('total_return'))}",
            f"年化:   {f_pct(m.get('annual_return'))}",
            f"回撤:   {f_pct(m.get('max_drawdown'))}",
            f"夏普:   {f_num(m.get('sharpe'))}",
            f"索提诺: {f_num(m.get('sortino'))}",
            f"卡玛:   {f_num(m.get('calmar'))}",
            f"交易次数: {m.get('trades')}",
            f"平均仓位: {f_num(m.get('avg_exposure'))}",
            f"基准收益: {f_pct(m.get('benchmark_total_return'))}",
        ]
        return "\n".join(lines)

    def draw_curve(self, curve: pd.DataFrame, title: str):
        self.plot.figure.clear()
        if curve is None or curve.empty:
            self.plot.canvas.draw_idle()
            return

        # 2x1：上净值，下仓位+评分
        ax1 = self.plot.figure.add_subplot(2, 1, 1)
        ax2 = self.plot.figure.add_subplot(2, 1, 2, sharex=ax1)

        x = pd.to_datetime(curve["date"])
        ax1.plot(x, curve["equity"], label="策略净值", linewidth=2)
        if "benchmark" in curve.columns:
            ax1.plot(x, curve["benchmark"], label="基准净值", linewidth=1.5, alpha=0.85)
        ax1.set_title(title)
        ax1.grid(True, alpha=0.25)
        ax1.legend(loc="upper left")

        if "position" in curve.columns:
            ax2.plot(x, curve["position"], label="持仓(0/1)", linewidth=1.8)
        if "score" in curve.columns:
            ax2.plot(x, curve["score"] / 100.0, label="score/100", linewidth=1.2, alpha=0.85)
        ax2.set_ylim(-0.05, 1.05)
        ax2.grid(True, alpha=0.25)
        ax2.legend(loc="upper left")

        self.plot.figure.tight_layout()
        self.plot.canvas.draw_idle()

    # ---------------- 视图：解释/报告 ----------------
    def refresh_explain_and_report(self):
        if not self.result:
            return

        payload = self.current_selected_payload()
        if not payload:
            return

        meta = self.result.get("meta", {})
        kind = payload.get("kind")

        if kind == "baseline":
            enter = self.result.get("baseline", {}).get("enter_th")
            exit_ = self.result.get("baseline", {}).get("exit_th")
            text = [
                "BASELINE（原 POSITION）",
                "",
                "说明：直接使用 custom_indicators.calculate_position() 生成 0~100 的评分，",
                "再用迟滞阈值进行开平仓（score>=enter 开仓；score<=exit 平仓）。",
                "",
                f"回测区间: {meta.get('start')} ~ {meta.get('end') or '数据最新'}",
                f"手续费: {meta.get('commission')}",
                f"阈值: enter={enter}, exit={exit_}",
            ]
            self.explain.setPlainText("\n".join(text))
        else:
            params = StrategyParams.from_dict(payload.get("params", {}))
            text = [
                "否定之否定（状态门控）策略",
                "",
                "核心逻辑：",
                "1) 用 TREND_ON / MAADX_POS 给出“趋势框架”基础分；",
                "2) STDBIAS 的高位惩罚/低位机会并非永远有效：仅在 ADX 低的弱趋势/震荡状态下启用；",
                "3) 通过 enter/exit 迟滞阈值降低噪声交易。",
                "",
                f"回测区间: {meta.get('start')} ~ {meta.get('end') or '数据最新'}",
                f"手续费: {meta.get('commission')}",
                "",
                "参数：",
                json.dumps(params.to_dict(), ensure_ascii=False, indent=2),
                "",
                f"短名: {params.short_name()}",
            ]
            self.explain.setPlainText("\n".join(text))

        # 报告：给一个可复制的摘要（UI 内生成，避免依赖 CLI 生成的 md 文件）
        try:
            rep = []
            rep.append("# POSITION 策略优化（UI 摘要）")
            rep.append("")
            rep.append(f"- 生成时间: {meta.get('timestamp')}")
            rep.append(f"- 回测区间: {meta.get('start')} ~ {meta.get('end') or '数据最新'}")
            rep.append(f"- 训练结束: {meta.get('train_end')}")
            rep.append(f"- 手续费: {meta.get('commission')}")
            rep.append("")
            rep.append("## Baseline")
            b = self.result.get("baseline", {})
            rep.append(f"- enter={b.get('enter_th')} exit={b.get('exit_th')}")
            rep.append(
                f"- objective={b.get('aggregate', {}).get('objective', 0.0):+.4f} "
                f"(test_mean={b.get('aggregate', {}).get('test_objective_mean', 0.0):+.4f}, "
                f"test_min={b.get('aggregate', {}).get('test_objective_min', 0.0):+.4f})"
            )
            rep.append("")
            rep.append("## Optimized(best)")
            best = self.result.get("optimized", {}).get("best")
            if best:
                bp = StrategyParams.from_dict(best["params"])
                rep.append(f"- params: `{bp.short_name()}`")
                rep.append(
                    f"- objective={best.get('aggregate', {}).get('objective', 0.0):+.4f} "
                    f"(test_mean={best.get('aggregate', {}).get('test_objective_mean', 0.0):+.4f}, "
                    f"test_min={best.get('aggregate', {}).get('test_objective_min', 0.0):+.4f})"
                )
            rep.append("")
            rep.append("## 复现建议")
            rep.append("- 若想与 CLI 完全一致：先运行 `python3 position_strategy_optimizer.py` 生成 JSON，然后在此 UI 加载。")
            self.report.setPlainText("\n".join(rep))
        except Exception:
            self.report.setPlainText("报告生成失败")

    # ---------------- 错误处理 ----------------
    def on_thread_error(self, msg: str):
        self.log_line("ERROR: " + str(msg))
        QMessageBox.critical(self, "错误", str(msg))


def main():
    app = QApplication([])
    ui = OptimizerUI()
    ui.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
