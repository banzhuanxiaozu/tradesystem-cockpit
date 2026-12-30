"""
策略监控台（tradesystem Tab）

特点
- 严谨：读取 run artifacts（positions_daily/trades_executed），不在 UI 侧推断持仓
- 支持一键跑回测：后台线程生成新的 run_dir，并自动加载展示

依赖
- PyQt6
- matplotlib（与 multi_index_backtest_ui 同栈）
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from PyQt6.QtCore import Qt, QThread, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from strategy_run_artifacts import (
    DEFAULT_RUNS_ROOT,
    export_run_artifacts,
    export_weekly_switch_run_artifacts,
    export_weekly_three_state_run_artifacts,
    ensure_dir,
    _now_ts,
    _parse_fee_assumption_single_side_fee,
    list_runs,
    load_run,
)

import export_trade_details_from_processed_position as etp


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RunParams:
    mode: str
    base_params_path: str
    defense_params_path: str
    weekly_000905_path: str
    adx_th: float
    calendar_mode: str
    calendar_code: str
    trades_path: str
    rebuild_trades: bool
    rebuild_universe_from: str
    rebuild_universe_sheet: str
    processed_dir: str
    start: str
    end: str
    cash_annual_rate: float
    strategy_id: str
    run_id: str


class RunWorker(QThread):
    log = pyqtSignal(str)
    done = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, params: RunParams, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.params = params

    def _emit(self, msg: str) -> None:
        try:
            self.log.emit(str(msg))
        except Exception:
            pass

    def _rebuild_trades_into_run_dir(self) -> tuple[str, str]:
        """
        Build trades.xlsx from processed_data POSITION signal, into:
          results/strategy_runs/<strategy_id>/<run_id>/inputs/trades.xlsx
        Returns: (trades_path, end_date_iso)
        """
        p = self.params
        run_dir = Path(DEFAULT_RUNS_ROOT) / str(p.strategy_id) / str(p.run_id)
        inputs_dir = run_dir / "inputs"
        ensure_dir(inputs_dir)
        out_path = str((inputs_dir / "trades.xlsx").resolve())

        # effective end: allow empty => auto pick; clamp to latest available
        latest = etp._pick_end_date(str(p.processed_dir), "")
        if str(p.end).strip():
            try:
                end_ts = pd.to_datetime(str(p.end).strip())
            except Exception:
                end_ts = latest
        else:
            end_ts = latest
        if end_ts > latest:
            end_ts = latest
        # 注意：回测起点(start) != 重建交易明细起点。
        # 选池/有效性统计会用到回测起点之前的历史交易（lookback），因此重建 trades 需覆盖更早历史。
        backtest_start_ts = pd.to_datetime(str(p.start).strip())
        rebuild_floor = pd.to_datetime("2010-01-01")
        start_ts = min(backtest_start_ts, rebuild_floor)
        if start_ts >= end_ts:
            raise ValueError(f"rebuild_start({start_ts.date()}) must be < end({end_ts.date()})")

        # universe source (codes+names)
        uni_from = str(p.rebuild_universe_from).strip() or str(p.trades_path).strip()
        if not uni_from:
            raise ValueError("缺少 universe 来源（请在高级设置里填写 trades 路径）")
        if not Path(uni_from).exists():
            raise FileNotFoundError(f"universe 来源文件不存在: {uni_from}")

        universe, name_map = etp._load_universe_codes_and_names(str(uni_from), str(p.rebuild_universe_sheet or "trades"))
        if not universe:
            raise RuntimeError("universe 为空：请检查 universe 来源文件（需含 指数代码/指数名称）")

        # fee from params (keep consistent with selection features)
        fee_assumption = ""
        try:
            import json

            obj = json.loads(Path(str(p.base_params_path)).read_text(encoding="utf-8"))
            fee_assumption = str(obj.get("fee_assumption") or "")
        except Exception:
            fee_assumption = ""
        fee = float(_parse_fee_assumption_single_side_fee(fee_assumption, default=0.0001))

        buy_th = 20.0
        sell_th = 50.0
        require_buyday_ohlc = True

        kept_all: list[dict] = []
        removed_all: list[dict] = []
        missing_codes: list[str] = []

        self._emit(
            f"重建交易明细：codes={len(universe)}  rebuild_start={start_ts.date()}  backtest_start={backtest_start_ts.date()}  end={end_ts.date()}  fee={fee}"
        )
        for i, code in enumerate(universe):
            ind_path = etp._find_indicator_file(str(p.processed_dir), str(code))
            if not ind_path:
                missing_codes.append(str(code))
                continue
            kept, removed = etp.generate_trades_for_code(
                code=str(code),
                name=str(name_map.get(str(code), "")),
                indicator_path=str(ind_path),
                start=start_ts,
                end=end_ts,
                buy_th=float(buy_th),
                sell_th=float(sell_th),
                fee=float(fee),
                require_buyday_ohlc=bool(require_buyday_ohlc),
            )
            kept_all.extend(kept)
            removed_all.extend(removed)
            if (i + 1) % 30 == 0:
                self._emit(f"…进度 {i+1}/{len(universe)}")

        trades_df = pd.DataFrame(kept_all)
        removed_df = pd.DataFrame(removed_all)
        if not trades_df.empty:
            trades_df = trades_df.sort_values(["买入日期", "卖出日期", "指数代码"]).reset_index(drop=True)
        if not removed_df.empty:
            removed_df = removed_df.sort_values(["买入日期", "卖出日期", "指数代码"]).reset_index(drop=True)

        summary_rows = [
            {"metric": "processed_dir", "value": str(p.processed_dir)},
            {"metric": "universe_from", "value": str(uni_from)},
            {"metric": "universe_codes", "value": int(len(universe))},
            {"metric": "missing_indicator_codes", "value": int(len(missing_codes))},
            {"metric": "start", "value": start_ts.date().isoformat()},
            {"metric": "end", "value": end_ts.date().isoformat()},
            {"metric": "buy_th", "value": float(buy_th)},
            {"metric": "sell_th", "value": float(sell_th)},
            {"metric": "fee", "value": float(fee)},
            {"metric": "require_buyday_ohlc", "value": bool(require_buyday_ohlc)},
            {"metric": "trades_kept", "value": int(len(trades_df))},
            {"metric": "trades_removed", "value": int(len(removed_df))},
        ]
        summary_df = pd.DataFrame(summary_rows)
        missing_df = pd.DataFrame({"code": missing_codes})

        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            trades_df.to_excel(writer, sheet_name="trades", index=False)
            removed_df.to_excel(writer, sheet_name="removed", index=False)
            summary_df.to_excel(writer, sheet_name="summary", index=False)
            if not missing_df.empty:
                missing_df.to_excel(writer, sheet_name="missing_indicator_codes", index=False)

        self._emit(f"OK trades -> {out_path}")
        if missing_codes:
            self._emit(f"[WARN] missing indicator files: {len(missing_codes)} codes")
        return out_path, end_ts.date().isoformat()

    def run(self) -> None:  # noqa: D401
        try:
            mode = str(getattr(self.params, "mode", "single") or "single")
            trades_path = self.params.trades_path
            end_used = str(self.params.end)
            if bool(getattr(self.params, "rebuild_trades", False)):
                trades_path, end_used = self._rebuild_trades_into_run_dir()

            if mode == "weekly_switch_soft":
                run_dir = export_weekly_switch_run_artifacts(
                    attack_params_path=self.params.base_params_path,
                    defense_params_path=self.params.defense_params_path,
                    weekly_000905_path=self.params.weekly_000905_path,
                    trades_path=trades_path,
                    processed_dir=self.params.processed_dir,
                    start=self.params.start,
                    end=end_used,
                    cash_annual_rate=float(self.params.cash_annual_rate),
                    runs_root=DEFAULT_RUNS_ROOT,
                    strategy_id=str(self.params.strategy_id),
                    adx_th=float(self.params.adx_th),
                    calendar_mode=str(self.params.calendar_mode or "union"),
                    calendar_code=str(self.params.calendar_code or "000300"),
                    run_id=str(self.params.run_id) if str(self.params.run_id).strip() else None,
                    log=lambda s: self.log.emit(str(s)),
                )
            elif mode == "weekly_three_state_soft":
                # 当前版本：attack/balanced 共用同一套 params（差异来自 attack 的“双有效候选池”硬过滤）
                run_dir = export_weekly_three_state_run_artifacts(
                    attack_params_path=self.params.base_params_path,
                    balanced_params_path=self.params.base_params_path,
                    defense_params_path=self.params.defense_params_path,
                    weekly_000905_path=self.params.weekly_000905_path,
                    trades_path=trades_path,
                    processed_dir=self.params.processed_dir,
                    start=self.params.start,
                    end=end_used,
                    cash_annual_rate=float(self.params.cash_annual_rate),
                    runs_root=DEFAULT_RUNS_ROOT,
                    strategy_id=str(self.params.strategy_id),
                    weekly_adx_th=float(self.params.adx_th),
                    daily_gate_code="000852",
                    daily_adx_th=25.0,
                    daily_adx_up_days=1,
                    calendar_mode=str(self.params.calendar_mode or "union"),
                    calendar_code=str(self.params.calendar_code or "000300"),
                    run_id=str(self.params.run_id) if str(self.params.run_id).strip() else None,
                    log=lambda s: self.log.emit(str(s)),
                )
            else:
                run_dir = export_run_artifacts(
                    base_params_path=self.params.base_params_path,
                    trades_path=trades_path,
                    processed_dir=self.params.processed_dir,
                    start=self.params.start,
                    end=end_used,
                    cash_annual_rate=float(self.params.cash_annual_rate),
                    runs_root=DEFAULT_RUNS_ROOT,
                    strategy_id=str(self.params.strategy_id),
                    calendar_mode=str(self.params.calendar_mode or "union"),
                    calendar_code=str(self.params.calendar_code or "000300"),
                    run_id=str(self.params.run_id) if str(self.params.run_id).strip() else None,
                    log=lambda s: self.log.emit(str(s)),
                )
            self.done.emit(str(run_dir))
        except Exception as exc:
            self.failed.emit(str(exc))


class StrategyMonitorUI(QWidget):
    """
    tradesystem Tab：策略监控台（MVP）
    """

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("策略监控台")

        self._runs = []
        self._run_data: Optional[Dict[str, Any]] = None
        self._positions_daily: Optional[pd.DataFrame] = None
        self._trades: Optional[pd.DataFrame] = None
        self._selection: Optional[pd.DataFrame] = None
        self._equity: Optional[pd.DataFrame] = None
        self._rebalance: Optional[pd.DataFrame] = None
        self._weekly_gate: Optional[pd.DataFrame] = None
        self._positions_show_date: Optional[pd.Timestamp] = None

        self._worker: Optional[RunWorker] = None

        self._init_ui()
        self.refresh_runs()

    # ---------------- UI build ----------------
    def _init_ui(self) -> None:
        root = QSplitter()
        root.setStretchFactor(0, 0)
        root.setStretchFactor(1, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self._build_run_group())
        left_layout.addWidget(self._build_equity_list_group(), stretch=1)
        left_layout.addWidget(self._build_params_group())
        left_layout.addWidget(self._build_log_group())

        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_overview_tab(), "总览")
        self.tabs.addTab(self._build_trades_tab(), "交易明细")
        self.tabs.addTab(self._build_selection_tab(), "选池/调仓")
        self.tabs.addTab(self._build_weekly_gate_tab(), "周度开关")
        right_layout.addWidget(self.tabs)

        root.addWidget(left)
        root.addWidget(right)

        layout = QVBoxLayout(self)
        layout.addWidget(root)

    def _build_run_group(self) -> QWidget:
        box = QGroupBox("运行结果")
        form = QFormLayout(box)

        self.runs_combo = QComboBox()
        self.runs_combo.currentIndexChanged.connect(self._on_run_selected)
        form.addRow("Run", self.runs_combo)

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        btn_refresh = QPushButton("刷新")
        btn_refresh.clicked.connect(self.refresh_runs)
        btn_open_dir = QPushButton("打开目录")
        btn_open_dir.clicked.connect(self.open_current_run_dir)
        row_layout.addWidget(btn_refresh)
        row_layout.addWidget(btn_open_dir)
        form.addRow("", row)

        self.live_mode_check = QCheckBox("贴近实盘（忽略样本末端强平）")
        self.live_mode_check.setChecked(True)
        self.live_mode_check.stateChanged.connect(self._on_live_mode_changed)
        form.addRow("口径", self.live_mode_check)
        return box

    def _build_equity_list_group(self) -> QWidget:
        box = QGroupBox("每日净值（倒序）")
        layout = QVBoxLayout(box)

        self.equity_table = QTableWidget(0, 5)
        self.equity_table.setHorizontalHeaderLabels(["日期", "净值", "当日涨跌幅", "年初至今涨幅", "距离前高回撤"])
        self.equity_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.equity_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.equity_table.setAlternatingRowColors(True)
        self.equity_table.verticalHeader().setVisible(False)

        header = self.equity_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)

        layout.addWidget(self.equity_table, stretch=1)
        return box

    def _build_params_group(self) -> QWidget:
        box = QGroupBox("一键运行（生成产物）")
        layout = QVBoxLayout(box)
        form = QFormLayout()
        layout.addLayout(form)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("单策略（月度选池+月度等权再平衡）", "single")
        self.mode_combo.addItem("周度攻守切换（soft，000905周线gate）", "weekly_switch_soft")
        self.mode_combo.addItem("周度三态切换（soft，000905周线防守 + 000852日线进攻）", "weekly_three_state_soft")
        # 默认使用周度攻守切换（与当前主策略一致）
        self.mode_combo.setCurrentIndex(1)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow("模式", self.mode_combo)

        self.start_edit = QLineEdit("2022-01-01")
        self.end_edit = QLineEdit(datetime.now().date().isoformat())
        self.end_edit.setPlaceholderText("留空自动取最新交易日")
        form.addRow("开始日", self.start_edit)
        form.addRow("结束日", self.end_edit)

        self.calendar_combo = QComboBox()
        self.calendar_combo.addItem("并集日历（旧口径）", "union")
        self.calendar_combo.addItem("000300 日历（A股交易日）", "000300")
        # 默认使用 000300（日历口径更贴近A股实盘）
        self.calendar_combo.setCurrentIndex(1)
        form.addRow("日历口径", self.calendar_combo)

        self.btn_update_run = QPushButton("重建信号明细并生成产物")
        self.btn_update_run.clicked.connect(self.run_backtest_rebuild_trades)
        layout.addWidget(self.btn_update_run)

        self.btn_run = QPushButton("仅生成产物（不重建信号）")
        self.btn_run.clicked.connect(self.run_backtest)
        layout.addWidget(self.btn_run)

        self.advanced_toggle = QCheckBox("显示高级设置")
        self.advanced_toggle.setChecked(False)
        layout.addWidget(self.advanced_toggle)

        self.advanced_panel = QWidget()
        adv = QFormLayout(self.advanced_panel)

        self.base_params_edit = QLineEdit(
            str(REPO_ROOT / "归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
        )
        bp_btn = QPushButton("…")
        bp_btn.clicked.connect(lambda: self._browse_file(self.base_params_edit, "选择 attack params.json", "JSON (*.json)"))
        bp_row = self._line_with_btn(self.base_params_edit, bp_btn)
        adv.addRow("attack_params", bp_row)

        self.defense_params_edit = QLineEdit(
            str(
                REPO_ROOT
                / "归档_20260106_稳健版/params/u192_monthly_candidate50_valSelect_2019-01-01_2021-12-31_2022-01-01_2023-12-31_2024-01-01_2025-12-31_20260112_074848.json"
            )
        )
        dp_btn = QPushButton("…")
        dp_btn.clicked.connect(lambda: self._browse_file(self.defense_params_edit, "选择 defense params.json", "JSON (*.json)"))
        dp_row = self._line_with_btn(self.defense_params_edit, dp_btn)
        adv.addRow("defense_params", dp_row)

        self.weekly_000905_edit = QLineEdit(str(REPO_ROOT / "指数策略/processed_weekly/000905_weekly.csv"))
        w_btn = QPushButton("…")
        w_btn.clicked.connect(lambda: self._browse_file(self.weekly_000905_edit, "选择 000905_weekly.csv", "CSV (*.csv)"))
        w_row = self._line_with_btn(self.weekly_000905_edit, w_btn)
        adv.addRow("weekly_000905", w_row)

        self.adx_th_spin = QDoubleSpinBox()
        self.adx_th_spin.setDecimals(2)
        self.adx_th_spin.setSingleStep(1.0)
        self.adx_th_spin.setRange(0.0, 100.0)
        self.adx_th_spin.setValue(40.0)
        adv.addRow("weekly_adx_th", self.adx_th_spin)

        self.trades_edit = QLineEdit(
            str(REPO_ROOT / "归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
        )
        tr_btn = QPushButton("…")
        tr_btn.clicked.connect(lambda: self._browse_file(self.trades_edit, "选择 trades.xlsx", "Excel (*.xlsx)"))
        tr_row = self._line_with_btn(self.trades_edit, tr_btn)
        adv.addRow("trades", tr_row)

        self.processed_dir_edit = QLineEdit(str(REPO_ROOT / "指数策略/processed_data"))
        pd_btn = QPushButton("…")
        pd_btn.clicked.connect(lambda: self._browse_dir(self.processed_dir_edit, "选择 processed_data 目录"))
        pd_row = self._line_with_btn(self.processed_dir_edit, pd_btn)
        adv.addRow("processed_dir", pd_row)

        self.cash_rate_spin = QDoubleSpinBox()
        self.cash_rate_spin.setDecimals(4)
        self.cash_rate_spin.setSingleStep(0.001)
        self.cash_rate_spin.setRange(0.0, 0.2)
        self.cash_rate_spin.setValue(0.015)
        adv.addRow("cash_annual_rate", self.cash_rate_spin)

        self.strategy_id_edit = QLineEdit("u192_monthly_attack")
        adv.addRow("strategy_id", self.strategy_id_edit)

        self.advanced_panel.setVisible(False)
        self.advanced_toggle.toggled.connect(self.advanced_panel.setVisible)
        layout.addWidget(self.advanced_panel)

        self._on_mode_changed()
        return box

    def _build_log_group(self) -> QWidget:
        box = QGroupBox("日志")
        layout = QVBoxLayout(box)
        self.log_toggle = QCheckBox("显示日志")
        self.log_toggle.setChecked(False)
        layout.addWidget(self.log_toggle)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        layout.addWidget(self.log_text)
        self.log_text.setVisible(False)
        self.log_toggle.toggled.connect(self.log_text.setVisible)
        return box

    # ---------------- tabs ----------------
    def _build_overview_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)

        self.info_start_label = QLabel("开始日：-")
        self.info_end_label = QLabel("结束日：-")
        self.info_equity_label = QLabel("净值：-    当日：-")
        self.info_equity_label.setWordWrap(True)

        header_layout.addWidget(self.info_start_label)
        header_layout.addWidget(self.info_end_label)
        header_layout.addWidget(self.info_equity_label, stretch=1)
        layout.addWidget(header)

        splitter = QSplitter(Qt.Orientation.Vertical)

        chart = QWidget()
        chart_layout = QVBoxLayout(chart)
        fig = Figure(figsize=(7, 4), dpi=100, tight_layout=True)
        self.ax_equity = fig.add_subplot(2, 1, 1)
        self.ax_dd = fig.add_subplot(2, 1, 2, sharex=self.ax_equity)
        self.canvas = FigureCanvas(fig)
        chart_layout.addWidget(NavigationToolbar(self.canvas, chart))
        chart_layout.addWidget(self.canvas, stretch=1)
        splitter.addWidget(chart)

        holdings = QWidget()
        holdings_layout = QVBoxLayout(holdings)
        self.state_label = QLabel("当前策略状态：未加载")
        self.state_label.setWordWrap(True)
        holdings_layout.addWidget(self.state_label)

        self.pos_hint = QLabel("")
        self.pos_hint.setWordWrap(True)
        holdings_layout.addWidget(self.pos_hint)

        self.pos_table = QTableWidget(0, 9)
        self.pos_table.setHorizontalHeaderLabels(
            ["Slot", "核心", "目标代码", "目标名称", "状态", "权重(%)", "市值", "开仓日", "预计卖出日"]
        )
        self.pos_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.pos_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        holdings_layout.addWidget(self.pos_table, stretch=1)
        splitter.addWidget(holdings)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, stretch=1)
        return w

    def _build_trades_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        splitter = QSplitter(Qt.Orientation.Vertical)

        self.trades_table = QTableWidget(0, 9)
        self.trades_table.setHorizontalHeaderLabels(
            ["买入", "卖出", "代码", "名称", "Slot", "核心", "收益(%)", "持有(日历)", "持有(交易日)"]
        )
        self.trades_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.trades_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        splitter.addWidget(self.trades_table)

        self.reb_table = QTableWidget(0, 8)
        self.reb_table.setHorizontalHeaderLabels(
            ["日期", "权益(再平衡前)", "目标/slot", "卖出名义额", "买入花费", "卖操作数", "买操作数", "估算费用"]
        )
        self.reb_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.reb_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        splitter.addWidget(self.reb_table)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, stretch=1)
        return w

    def _build_selection_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        self.sel_table = QTableWidget(0, 6)
        self.sel_table.setHorizontalHeaderLabels(["生效日", "决策日", "标的1", "标的2", "标的3", "标的4"])
        self.sel_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.sel_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        layout.addWidget(self.sel_table, stretch=1)
        return w

    def _build_weekly_gate_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        self.weekly_gate_table = QTableWidget(0, 11)
        self.weekly_gate_table.setHorizontalHeaderLabels(
            [
                "week_start",
                "week_end",
                "decision_label",
                "weekly_date_used",
                "weekly_adx",
                "down_short",
                "daily_date_used",
                "daily_basictre",
                "daily_adx",
                "daily_adx_up",
                "state",
            ]
        )
        self.weekly_gate_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.weekly_gate_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        layout.addWidget(self.weekly_gate_table, stretch=1)
        return w

    # ---------------- actions ----------------
    def append_log(self, text: str) -> None:
        self.log_text.append(str(text))

    def refresh_runs(self) -> None:
        self.runs_combo.blockSignals(True)
        self.runs_combo.clear()
        self._runs = list_runs(DEFAULT_RUNS_ROOT)
        for r in self._runs:
            cal = str(getattr(r, "calendar_mode", "") or "union")
            label = f"{r.created_at} | {r.strategy_id}/{r.run_id} | {r.start}..{r.end} | cal={cal} | cash={r.cash_annual_rate:.3f}"
            self.runs_combo.addItem(label, r.run_dir)
        if self._runs:
            self.runs_combo.setCurrentIndex(0)
            self.load_current_run()
        self.runs_combo.blockSignals(False)

    def _on_run_selected(self, idx: int) -> None:
        if idx < 0:
            return
        # 轻量：切换就加载
        self.load_current_run()

    def open_current_run_dir(self) -> None:
        run_dir = self.runs_combo.currentData()
        if not run_dir:
            QMessageBox.information(self, "提示", "未选择 run")
            return
        url = QUrl.fromLocalFile(str(Path(str(run_dir)).resolve()))
        QDesktopServices.openUrl(url)

    def load_current_run(self) -> None:
        run_dir = self.runs_combo.currentData()
        if not run_dir:
            return
        try:
            self._run_data = load_run(str(run_dir))
        except Exception as exc:
            QMessageBox.critical(self, "加载失败", str(exc))
            return

        # sync UI to run meta (avoid confusing comparisons across calendar modes)
        meta = dict(self._run_data.get("meta") or {})
        if "calendar_mode" in meta:
            try:
                cal_mode = str(meta.get("calendar_mode") or "union").strip().lower()
                if cal_mode not in {"union", "000300"}:
                    cal_mode = "union"
                self.calendar_combo.blockSignals(True)
                for i in range(self.calendar_combo.count()):
                    if str(self.calendar_combo.itemData(i)) == cal_mode:
                        self.calendar_combo.setCurrentIndex(i)
                        break
            finally:
                self.calendar_combo.blockSignals(False)

        use_live = bool(getattr(self, "live_mode_check", None) and self.live_mode_check.isChecked())
        self._equity = (
            self._run_data.get("equity_live") if (use_live and self._run_data.get("equity_live") is not None) else self._run_data.get("equity")
        )
        self._positions_daily = (
            self._run_data.get("positions_daily_live")
            if (use_live and self._run_data.get("positions_daily_live") is not None)
            else self._run_data.get("positions_daily")
        )
        self._trades = self._run_data.get("trades_live") if (use_live and self._run_data.get("trades_live") is not None) else self._run_data.get("trades")
        self._selection = self._run_data.get("selection")
        self._rebalance = (
            self._run_data.get("rebalance_events_live")
            if (use_live and self._run_data.get("rebalance_events_live") is not None)
            else self._run_data.get("rebalance_events")
        )
        self._weekly_gate = self._run_data.get("weekly_gate")

        self._init_positions_date()
        self._refresh_overview()
        self._refresh_equity_list()
        self._refresh_trades_table()
        self._refresh_rebalance_table()
        self._refresh_selection_table()
        self._refresh_weekly_gate_table()
        self._refresh_strategy_state()
        self._refresh_positions_table()

    def run_backtest(self) -> None:
        self._start_run(rebuild_trades=False)

    def run_backtest_rebuild_trades(self) -> None:
        self._start_run(rebuild_trades=True)

    def _start_run(self, *, rebuild_trades: bool) -> None:
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "提示", "已有任务正在运行")
            return

        strategy_id = self.strategy_id_edit.text().strip() or "strategy"
        run_id = str(_now_ts()) if bool(rebuild_trades) else ""

        # rebuild_universe_from：默认用当前 trades 作为 universe 来源（需含 指数代码/指数名称）
        universe_from = self.trades_edit.text().strip()
        if not universe_from or not Path(universe_from).exists():
            fallback = str((REPO_ROOT / "交易明细_20260103_211114_clean_ohlc.xlsx").resolve())
            universe_from = fallback if Path(fallback).exists() else universe_from

        # end 允许留空：自动取 000300 最新日期（便于“每日监控”）
        end_text = self.end_edit.text().strip()
        processed_dir = self.processed_dir_edit.text().strip()
        latest = None
        try:
            latest = etp._pick_end_date(processed_dir, "")
        except Exception:
            latest = None

        if not end_text:
            if latest is not None:
                end_text = pd.to_datetime(latest).date().isoformat()
        else:
            try:
                end_ts = pd.to_datetime(end_text)
                if latest is not None and end_ts > pd.to_datetime(latest):
                    end_text = pd.to_datetime(latest).date().isoformat()
                    self.end_edit.setText(str(end_text))
            except Exception:
                if latest is not None:
                    end_text = pd.to_datetime(latest).date().isoformat()
                    self.end_edit.setText(str(end_text))
                else:
                    end_text = ""

        if not end_text:
            QMessageBox.critical(self, "参数错误", "结束日为空，且无法自动确定最新交易日（请填写结束日或检查 processed_dir）")
            return

        params = RunParams(
            mode=str(self.mode_combo.currentData() or "single"),
            base_params_path=self.base_params_edit.text().strip(),
            defense_params_path=self.defense_params_edit.text().strip(),
            weekly_000905_path=self.weekly_000905_edit.text().strip(),
            adx_th=float(self.adx_th_spin.value()),
            calendar_mode=str(self.calendar_combo.currentData() or "union"),
            calendar_code="000300",
            trades_path=self.trades_edit.text().strip(),
            rebuild_trades=bool(rebuild_trades),
            rebuild_universe_from=str(universe_from),
            rebuild_universe_sheet="trades",
            processed_dir=self.processed_dir_edit.text().strip(),
            start=self.start_edit.text().strip(),
            end=str(end_text),
            cash_annual_rate=float(self.cash_rate_spin.value()),
            strategy_id=str(strategy_id),
            run_id=str(run_id),
        )

        self.log_text.clear()
        self.append_log("开始运行…")
        self.btn_run.setEnabled(False)
        self.btn_update_run.setEnabled(False)

        self._worker = RunWorker(params, parent=self)
        self._worker.log.connect(self.append_log)
        self._worker.done.connect(self._on_run_done)
        self._worker.failed.connect(self._on_run_failed)
        self._worker.start()

    def _on_mode_changed(self) -> None:
        mode = str(self.mode_combo.currentData() or "single")
        is_weekly = mode in {"weekly_switch_soft", "weekly_three_state_soft"}
        for w in (self.defense_params_edit, self.weekly_000905_edit, self.adx_th_spin):
            w.setEnabled(bool(is_weekly))
        # helper: fill a sensible default strategy_id when user hasn't edited
        current = self.strategy_id_edit.text().strip()
        if is_weekly and current in {"", "u192_monthly_attack"}:
            if mode == "weekly_three_state_soft":
                self.strategy_id_edit.setText("u192_monthly_weekly_three_state_soft")
            else:
                self.strategy_id_edit.setText("u192_monthly_weekly_switch_soft")
        if (not is_weekly) and current in {"u192_monthly_weekly_switch_soft", "u192_monthly_weekly_three_state_soft"}:
            self.strategy_id_edit.setText("u192_monthly_attack")

    def _on_run_done(self, run_dir: str) -> None:
        self.append_log(f"完成: {run_dir}")
        self.btn_run.setEnabled(True)
        self.btn_update_run.setEnabled(True)
        # 若走了“重建信号明细”，把 trades 路径同步到本次 run_dir 的 inputs 里，方便后续复用
        try:
            if self._worker is not None and bool(getattr(self._worker.params, "rebuild_trades", False)):
                p = self._worker.params
                if str(getattr(p, "strategy_id", "")).strip() and str(getattr(p, "run_id", "")).strip():
                    trades_path = (
                        Path(DEFAULT_RUNS_ROOT) / str(p.strategy_id) / str(p.run_id) / "inputs" / "trades.xlsx"
                    ).resolve()
                    if trades_path.exists():
                        self.trades_edit.setText(str(trades_path))
        except Exception:
            pass
        self.refresh_runs()
        for i in range(self.runs_combo.count()):
            if str(self.runs_combo.itemData(i)) == str(run_dir):
                self.runs_combo.setCurrentIndex(i)
                break

    def _on_run_failed(self, msg: str) -> None:
        self.btn_run.setEnabled(True)
        self.btn_update_run.setEnabled(True)
        self.append_log(f"失败: {msg}")
        QMessageBox.critical(self, "回测失败", msg)

    # ---------------- render helpers ----------------
    @staticmethod
    def _fmt_num(x: object, digits: int = 4) -> str:
        try:
            return f"{float(x):.{digits}f}"
        except Exception:
            return "NA"

    def _refresh_overview(self) -> None:
        if not self._run_data:
            return
        meta = self._run_data.get("meta") or {}
        if getattr(self, "info_start_label", None) is not None:
            self.info_start_label.setText(f"开始日：{meta.get('start','')}")
        if getattr(self, "info_end_label", None) is not None:
            self.info_end_label.setText(f"结束日：{meta.get('end','')}")

        if self._equity is None or self._equity.empty:
            if getattr(self, "info_equity_label", None) is not None:
                self.info_equity_label.setText("净值：NA    当日：NA")
            return
        eq = self._equity.copy()
        eq["date"] = pd.to_datetime(eq["date"], errors="coerce")
        eq["equity"] = pd.to_numeric(eq.get("equity"), errors="coerce")
        eq = eq.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        # 若某些日期 equity 缺失：用上一交易日值填充，避免图上“断点直接连线”
        eq["equity"] = eq["equity"].ffill()
        if eq["equity"].isna().any():
            eq["equity"] = eq["equity"].fillna(1.0)

        # “按日期显示”：默认跟随当前展示的持仓日期；若不可用则回退到最后一日
        d_target = pd.to_datetime(self._positions_show_date) if self._positions_show_date is not None else None
        if d_target is None or eq.empty:
            idx = int(len(eq) - 1) if len(eq) else 0
        else:
            idx = int(eq["date"].searchsorted(d_target, side="right") - 1)
            idx = max(0, min(idx, int(len(eq) - 1)))

        if getattr(self, "info_equity_label", None) is not None and not eq.empty:
            try:
                d_used = pd.to_datetime(eq.loc[idx, "date"])
                last_equity = float(eq.loc[idx, "equity"])
                prev_equity = float(eq.loc[idx - 1, "equity"]) if idx >= 1 else float("nan")
                if pd.notna(prev_equity) and prev_equity > 0 and pd.notna(last_equity):
                    daily_ret = last_equity / prev_equity - 1.0
                    daily_txt = f"{daily_ret*100:+.2f}%"
                else:
                    daily_txt = "NA"
                self.info_equity_label.setText(f"日期：{d_used.date().isoformat()}    净值：{last_equity:.4f}    当日：{daily_txt}")
            except Exception:
                self.info_equity_label.setText("净值：NA    当日：NA")
        dd = eq["drawdown"] if "drawdown" in eq.columns else (eq["equity"] / eq["equity"].cummax() - 1.0)
        dd = pd.to_numeric(dd, errors="coerce").ffill().fillna(0.0)

        self.ax_equity.clear()
        self.ax_dd.clear()
        # 净值同样用 step-post：在非交易/缺失段保持上一日数值
        self.ax_equity.plot(eq["date"], eq["equity"], label="equity", drawstyle="steps-post")
        self.ax_equity.grid(True, alpha=0.3)
        self.ax_equity.legend(loc="upper left")
        # 回撤是“离散日度序列”，用 step-post 表达“没有变化就保持上一个交易日数值”
        self.ax_dd.plot(eq["date"], dd, color="tab:red", drawstyle="steps-post")
        self.ax_dd.grid(True, alpha=0.3)
        self.canvas.draw_idle()

    def _init_positions_date(self) -> None:
        if self._positions_daily is None or self._positions_daily.empty:
            self._positions_show_date = None
            return
        df = self._positions_daily.copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).copy()
        if df.empty:
            self._positions_show_date = None
            return

        # 默认展示“最新有持仓”的日期（避免被样本末端强制平仓导致的全现金迷惑）
        is_open = df["is_open"]
        if is_open.dtype != bool:
            is_open = is_open.astype(str).str.lower().isin(["1", "true", "yes"])
        df_open = df[is_open].copy()
        dmax = df["date"].max()
        d_show = df_open["date"].max() if not df_open.empty else dmax
        self._positions_show_date = pd.to_datetime(d_show)

    def _on_live_mode_changed(self) -> None:
        if not self._run_data:
            return
        use_live = bool(self.live_mode_check.isChecked())
        self._equity = (
            self._run_data.get("equity_live") if (use_live and self._run_data.get("equity_live") is not None) else self._run_data.get("equity")
        )
        self._positions_daily = (
            self._run_data.get("positions_daily_live")
            if (use_live and self._run_data.get("positions_daily_live") is not None)
            else self._run_data.get("positions_daily")
        )
        self._trades = (
            self._run_data.get("trades_live") if (use_live and self._run_data.get("trades_live") is not None) else self._run_data.get("trades")
        )
        self._rebalance = (
            self._run_data.get("rebalance_events_live")
            if (use_live and self._run_data.get("rebalance_events_live") is not None)
            else self._run_data.get("rebalance_events")
        )
        self._init_positions_date()
        self._refresh_overview()
        self._refresh_equity_list()
        self._refresh_strategy_state()
        self._refresh_positions_table()
        self._refresh_trades_table()
        self._refresh_rebalance_table()
        self._refresh_weekly_gate_table()

    def _refresh_rebalance_table(self) -> None:
        if self._rebalance is None or self._rebalance.empty:
            self.reb_table.setRowCount(0)
            return
        df = self._rebalance.copy().sort_values(["date"])
        cols = ["date", "equity_pre", "target_per_slot", "sell_notional", "buy_cash", "sell_ops", "buy_ops", "fee_est"]
        for c in cols:
            if c not in df.columns:
                df[c] = ""
        df = df[cols].copy()
        self.reb_table.setRowCount(len(df))
        for r, row in enumerate(df.itertuples(index=False)):
            vals = list(row)
            for c in range(len(cols)):
                v = vals[c]
                if isinstance(v, float):
                    self._set_item(self.reb_table, r, c, self._fmt_num(v, 6))
                else:
                    self._set_item(self.reb_table, r, c, str(v))

    def _refresh_positions_table(self) -> None:
        if self._positions_daily is None or self._positions_daily.empty:
            self.pos_table.setRowCount(0)
            self.pos_hint.setText("无持仓数据")
            return
        if self._positions_show_date is None:
            self.pos_table.setRowCount(0)
            self.pos_hint.setText("未找到可展示的持仓日期")
            return
        ds = pd.to_datetime(self._positions_show_date).date().isoformat()
        df = self._positions_daily.copy()
        df = df[df["date"].astype(str) == ds].sort_values("slot")
        if df.empty:
            self.pos_table.setRowCount(0)
            self.pos_hint.setText(f"日期={ds}（该日无持仓记录）")
            return

        cash_weight = float(df[df["holding_code"] == "CASH"]["weight"].sum())
        hint = f"日期={ds} | 现金权重≈{cash_weight*100:.2f}%"
        # 若该日全现金，提示用户可以切到“最新有持仓”的日期
        if cash_weight >= 0.999 and self._positions_daily is not None:
            all_df = self._positions_daily.copy()
            all_df["date"] = pd.to_datetime(all_df["date"], errors="coerce")
            all_df = all_df.dropna(subset=["date"]).copy()
            if not all_df.empty and "is_open" in all_df.columns:
                is_open = all_df["is_open"]
                if is_open.dtype != bool:
                    is_open = is_open.astype(str).str.lower().isin(["1", "true", "yes"])
                df_open = all_df[is_open].copy()
                if not df_open.empty:
                    d_last_hold = df_open["date"].max()
                    hint += f"（该日可能为样本末端强平；最新有持仓={d_last_hold.date()}）"
        self.pos_hint.setText(hint)

        self.pos_table.setRowCount(len(df))
        for r, row in enumerate(df.itertuples(index=False)):
            status = "持仓" if bool(getattr(row, "is_open")) else "空仓等待"
            self._set_item(self.pos_table, r, 0, str(getattr(row, "slot")))
            self._set_item(self.pos_table, r, 1, "是" if bool(getattr(row, "is_core")) else "")
            self._set_item(self.pos_table, r, 2, str(getattr(row, "target_code")))
            self._set_item(self.pos_table, r, 3, str(getattr(row, "target_name")))
            self._set_item(self.pos_table, r, 4, status)
            w = getattr(row, "weight")
            self._set_item(self.pos_table, r, 5, f"{float(w)*100:.2f}" if pd.notna(w) else "")
            self._set_item(self.pos_table, r, 6, f"{float(getattr(row, 'value')):.6f}")
            self._set_item(self.pos_table, r, 7, str(getattr(row, "open_buy_date")))
            self._set_item(self.pos_table, r, 8, str(getattr(row, "open_sell_date")))

    def _refresh_equity_list(self) -> None:
        if not getattr(self, "equity_table", None):
            return
        if self._equity is None or self._equity.empty:
            self.equity_table.setRowCount(0)
            return

        df = self._equity.copy()
        df["date"] = pd.to_datetime(df.get("date"), errors="coerce")
        df["equity"] = pd.to_numeric(df.get("equity"), errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        df["equity"] = df["equity"].ffill()
        if df["equity"].isna().any():
            df["equity"] = df["equity"].fillna(1.0)
        if df.empty:
            self.equity_table.setRowCount(0)
            return

        df["ret"] = df["equity"].pct_change()
        df["dd"] = df["equity"] / df["equity"].cummax() - 1.0
        df["year"] = df["date"].dt.year.astype(int)
        # 年初至今：以“上年最后一个交易日”的净值作为基准，确保“年初第一天涨跌幅”也计入YTD。
        # 若数据从某年开始没有上年末，则该年的基准退化为当年第一天（YTD=0）。
        is_year_first = df["year"].ne(df["year"].shift(1))
        ytd_base = df["equity"].shift(1).where(is_year_first)
        df["ytd_base"] = ytd_base.groupby(df["year"]).ffill()
        df["ytd_base"] = df["ytd_base"].fillna(df["equity"])
        df["ytd"] = df["equity"] / df["ytd_base"] - 1.0
        df = df.sort_values("date", ascending=False).reset_index(drop=True)

        self.equity_table.setRowCount(len(df))
        for i, r in enumerate(df.itertuples(index=False)):
            d = pd.to_datetime(getattr(r, "date")).date().isoformat()
            eq = float(getattr(r, "equity"))
            ret = getattr(r, "ret")
            ytd = getattr(r, "ytd")
            dd = getattr(r, "dd")
            ret_txt = "NA"
            try:
                if pd.notna(ret):
                    ret_txt = f"{float(ret)*100:+.2f}%"
            except Exception:
                ret_txt = "NA"
            ytd_txt = "NA"
            try:
                if pd.notna(ytd):
                    ytd_txt = f"{float(ytd)*100:+.2f}%"
            except Exception:
                ytd_txt = "NA"
            dd_txt = "NA"
            try:
                if pd.notna(dd):
                    dd_txt = f"{float(dd)*100:+.2f}%"
            except Exception:
                dd_txt = "NA"
            self._set_item(self.equity_table, i, 0, d)
            self._set_item(self.equity_table, i, 1, f"{eq:.4f}")
            self._set_item(self.equity_table, i, 2, ret_txt)
            self._set_item(self.equity_table, i, 3, ytd_txt)
            self._set_item(self.equity_table, i, 4, dd_txt)

    def _refresh_strategy_state(self) -> None:
        if not getattr(self, "state_label", None):
            return
        if self._positions_show_date is None:
            self.state_label.setText("当前策略状态：未加载")
            return

        d = pd.to_datetime(self._positions_show_date)
        summary = (self._run_data or {}).get("summary") or {}
        weekly_cfg = summary.get("weekly_switch") if isinstance(summary, dict) else None
        three_cfg = summary.get("three_state_switch") if isinstance(summary, dict) else None
        adx_th = ""
        if isinstance(weekly_cfg, dict):
            adx_th = weekly_cfg.get("adx_th", "")
        if isinstance(three_cfg, dict):
            adx_th = three_cfg.get("weekly_adx_th", adx_th)

        if self._weekly_gate is None or self._weekly_gate.empty:
            self.state_label.setText(f"当前策略状态：NA（非周度切换策略） | 日期={d.date().isoformat()}")
            return

        df = self._weekly_gate.copy()
        df["_ws"] = pd.to_datetime(df.get("week_start"), errors="coerce")
        df["_we"] = pd.to_datetime(df.get("week_end"), errors="coerce")
        m = df["_ws"].notna() & df["_we"].notna()
        df2 = df[m].copy()
        row = None
        if not df2.empty:
            hit = df2[(df2["_ws"] <= d) & (df2["_we"] >= d)].copy()
            if not hit.empty:
                row = hit.iloc[-1]
            else:
                hit2 = df2[df2["_ws"] <= d].copy()
                if not hit2.empty:
                    row = hit2.iloc[-1]
        if row is None and not df.empty:
            row = df.iloc[-1]

        if row is None:
            self.state_label.setText(f"当前策略状态：NA（weekly_gate 为空） | 日期={d.date().isoformat()}")
            return

        state = str(row.get("state", "")).strip() or "NA"
        down = row.get("BASICTREND_DOWN_SHORT", "")
        wadx = row.get("weekly_adx", "")
        decision_label = str(row.get("decision_label", "")).strip()
        weekly_date_used = str(row.get("weekly_date_used", "")).strip()
        daily_date_used = str(row.get("daily_date_used", "")).strip()
        daily_basictre = row.get("daily_basictre", "")
        daily_adx = row.get("daily_adx", "")
        daily_up = row.get("daily_adx_up", "")
        th_txt = f"{adx_th}" if str(adx_th).strip() else "NA"
        extra = ""
        if str(daily_date_used).strip():
            extra = f" | 000852日线：BASICTREND={daily_basictre} ADX={daily_adx} up={daily_up} 日线日期={daily_date_used}"
        self.state_label.setText(
            f"当前策略状态：{state} | 000905周线：down_short={down} ADX={wadx} (th={th_txt}) | 决策日={decision_label} 周线日期={weekly_date_used}{extra}"
        )

    def _refresh_trades_table(self) -> None:
        if self._trades is None or self._trades.empty:
            self.trades_table.setRowCount(0)
            return
        df = self._trades.copy().sort_values(["buy_date", "slot", "code"])
        self.trades_table.setRowCount(len(df))
        for r, row in enumerate(df.itertuples(index=False)):
            self._set_item(self.trades_table, r, 0, str(getattr(row, "buy_date")))
            self._set_item(self.trades_table, r, 1, str(getattr(row, "sell_date")))
            self._set_item(self.trades_table, r, 2, str(getattr(row, "code")))
            self._set_item(self.trades_table, r, 3, str(getattr(row, "name")))
            self._set_item(self.trades_table, r, 4, str(getattr(row, "slot")))
            self._set_item(self.trades_table, r, 5, "是" if bool(getattr(row, "is_core")) else "")
            self._set_item(self.trades_table, r, 6, self._fmt_num(getattr(row, "ret_pct"), 2))
            self._set_item(self.trades_table, r, 7, str(getattr(row, "hold_days_calendar")))
            self._set_item(self.trades_table, r, 8, str(getattr(row, "hold_days_trading")))

    def _refresh_selection_table(self) -> None:
        if self._selection is None or self._selection.empty:
            self.sel_table.setRowCount(0)
            return
        df = self._selection.copy()
        if "date" in df.columns and "effective_date" not in df.columns:
            df = df.rename(columns={"date": "effective_date"})
        for col in ("effective_date", "decision_date"):
            if col in df.columns:
                df[col] = df[col].astype(str)

        def _parse_names(named: object) -> list[str]:
            raw = str(named or "")
            out: list[str] = []
            for part in [p.strip() for p in raw.split(",") if p.strip()]:
                if ":" in part:
                    code, name = part.split(":", 1)
                    out.append(name.strip() or code.strip())
                else:
                    out.append(part.strip())
            return out

        rows: list[list[str]] = []
        for _, r in df.iterrows():
            eff = str(r.get("effective_date", ""))
            decision = str(r.get("decision_date", ""))
            if str(r.get("selected_named", "")).strip():
                names = _parse_names(r.get("selected_named"))
            elif str(r.get("selected", "")).strip():
                names = [s.strip() for s in str(r.get("selected", "")).split(",") if s.strip()]
            else:
                names = []
            names = (names + ["", "", "", ""])[:4]
            rows.append([eff, decision, names[0], names[1], names[2], names[3]])

        self.sel_table.setRowCount(len(rows))
        for i, vals in enumerate(rows):
            for j in range(6):
                self._set_item(self.sel_table, i, j, vals[j] if j < len(vals) else "")

    def _refresh_weekly_gate_table(self) -> None:
        if self._weekly_gate is None or self._weekly_gate.empty:
            self.weekly_gate_table.setRowCount(0)
            return
        df = self._weekly_gate.copy()
        cols = [
            "week_start",
            "week_end",
            "decision_label",
            "weekly_date_used",
            "weekly_adx",
            "BASICTREND_DOWN_SHORT",
            "daily_date_used",
            "daily_basictre",
            "daily_adx",
            "daily_adx_up",
            "state",
        ]
        for c in cols:
            if c not in df.columns:
                df[c] = ""
        df = df[cols].copy()
        self.weekly_gate_table.setRowCount(len(df))
        for r, row in enumerate(df.itertuples(index=False)):
            vals = list(row)
            for c in range(len(cols)):
                v = vals[c]
                self._set_item(self.weekly_gate_table, r, c, "" if pd.isna(v) else str(v))

    @staticmethod
    def _set_item(table: QTableWidget, row: int, col: int, text: str) -> None:
        table.setItem(row, col, QTableWidgetItem(str(text)))

    # ---------------- helpers ----------------
    @staticmethod
    def _line_with_btn(line: QLineEdit, btn: QPushButton) -> QWidget:
        w = QWidget()
        layout = QHBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(line, stretch=1)
        layout.addWidget(btn)
        return w

    def _browse_file(self, line: QLineEdit, title: str, filter_: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, title, str(REPO_ROOT), filter_)
        if path:
            line.setText(path)

    def _browse_dir(self, line: QLineEdit, title: str) -> None:
        path = QFileDialog.getExistingDirectory(self, title, str(REPO_ROOT))
        if path:
            line.setText(path)


def main() -> None:
    import sys

    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    w = StrategyMonitorUI()
    w.resize(1500, 900)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
