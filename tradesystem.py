#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import logging
import os
import sys
import time
import traceback
from typing import Callable, Dict, Optional

# High DPI related environment variables must be set before importing Qt
os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")

from PyQt6.QtCore import QCoreApplication, Qt
from PyQt6.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from font_config import ensure_chinese_font

ensure_chinese_font()

# ---- Compatibility helpers --------------------------------------------------
def install_numpy_pickle_compat() -> None:
    """兼容新旧 numpy 生成的 pickle (numpy._core.* -> numpy.core.*)。"""
    try:
        import numpy as np
        import types

        try:
            import numpy._core.numeric as numeric  # type: ignore[attr-defined]

            multiarray = np._core.multiarray  # type: ignore[attr-defined]
        except Exception:
            import numpy.core.numeric as numeric  # type: ignore[no-redef]

            multiarray = np.core.multiarray

        core_pkg = sys.modules.get("numpy._core")
        if core_pkg is None:
            core_pkg = types.ModuleType("numpy._core")
            core_pkg.__path__ = []  # treat as package for imports
            sys.modules["numpy._core"] = core_pkg

        sys.modules.setdefault("numpy._core.numeric", numeric)
        sys.modules.setdefault("numpy._core.multiarray", multiarray)
    except Exception:
        # 如果环境缺少 numpy，保持静默，后续导入会给出更具体的错误
        pass


install_numpy_pickle_compat()

# Record process start to measure UI startup latency
APP_START_TIME = time.perf_counter()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGS_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOGS_DIR, exist_ok=True)
TOTAL_STRATEGY_DIR = os.path.join(BASE_DIR, "总量策略")
INDEX_STRATEGY_DIR = os.path.join(BASE_DIR, "指数策略")
TRADING_DASHBOARD_DIR = os.path.join(BASE_DIR, "交易仪表盘")

TIMING_LOG_PATH = os.path.join(LOGS_DIR, "tradesystem_timing.log")
timing_logger = logging.getLogger("TradeSystemTiming")
if not timing_logger.handlers:
    handler = logging.FileHandler(TIMING_LOG_PATH, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
    timing_logger.addHandler(handler)
    timing_logger.setLevel(logging.INFO)


def configure_high_dpi() -> None:
    """Enable predictable high DPI behavior on macOS/Windows."""
    # These attributes must be set before QApplication is instantiated. They were
    # removed in newer Qt6 builds on macOS, so guard them defensively.
    for attr_name in ("AA_EnableHighDpiScaling", "AA_UseHighDpiPixmaps"):
        attr = getattr(Qt.ApplicationAttribute, attr_name, None)
        if attr is not None:
            QCoreApplication.setAttribute(attr, True)

    rounding_policy = getattr(Qt.HighDpiScaleFactorRoundingPolicy, "PassThrough", None)
    if rounding_policy is not None:
        QApplication.setHighDpiScaleFactorRoundingPolicy(rounding_policy)


def log_timing(message: str) -> None:
    """Log timing info to both stdout and the timing log."""
    log_line = f"[TIMING] {message}"
    print(log_line)
    timing_logger.info(message)

# Ensure module directories are discoverable
for path in (TOTAL_STRATEGY_DIR, INDEX_STRATEGY_DIR, TRADING_DASHBOARD_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

# Keep track of import failures so that the UI can show a friendly message
import_errors: Dict[str, str] = {
    "MarketStructureViewer": "",
    "TrendLiquidityHMMViewer": "",
    "IndexStateViewer": "",
    "MarketCrossSectionObservation": "",
    "IndustryStockViewer": "",
    "StockViewer": "",
    "ConditionalStockSelectionUI": "",
    "TradingDashboardUI": "",
    "AllMarketSignalMonitorUI": "",
    "MultiStockBacktestUI": "",
    "BacktestUI": "",
    "MultiIndexBacktestUI": "",
    "StrategyMonitorUI": "",
}


def safe_import(module_name: str, class_name: str, error_key: str) -> Optional[type]:
    """Import `class_name` from `module_name` and record errors in import_errors."""
    try:
        module = __import__(module_name, fromlist=[class_name])
        return getattr(module, class_name)
    except Exception as exc:  # pragma: no cover - defensive against missing deps
        import_errors[error_key] = f"{exc}"
        traceback.print_exc()
        return None


# Load UI components from 子模块
MarketStructureViewer = safe_import("market_structure_viewer", "MarketStructureViewer", "MarketStructureViewer")
TrendLiquidityHMMViewer = safe_import("trend_liquidity_hmm_viewer", "TrendLiquidityHMMViewer", "TrendLiquidityHMMViewer")
IndexStateViewer = safe_import("index_state_viewer", "IndexStateViewer", "IndexStateViewer")
MarketCrossSectionObservation = safe_import("market_cross_section_observation", "MarketCrossSectionObservation", "MarketCrossSectionObservation")
IndustryStockViewer = safe_import("industry_stock_viewer", "IndustryStockViewer", "IndustryStockViewer")
StockViewerUI = safe_import("utils.stock_viewer", "StockViewer", "StockViewer")
ConditionalStockSelectionUI = safe_import("conditional_stock_selection_ui", "ConditionalStockSelectionUI", "ConditionalStockSelectionUI")
MultiStockBacktestUI = safe_import("multi_stock_backtest_ui", "MultiStockBacktestUI", "MultiStockBacktestUI")
BacktestUI = safe_import("simple_backtest_ui", "BacktestUI", "BacktestUI")
MultiIndexBacktestUI = safe_import("multi_index_backtest_ui", "MultiIndexBacktestUI", "MultiIndexBacktestUI")
StrategyMonitorUI = safe_import("strategy_monitor_ui", "StrategyMonitorUI", "StrategyMonitorUI")
TradingDashboardUI = safe_import("trading_dashboard_ui", "TradingDashboardUI", "TradingDashboardUI")
AllMarketSignalMonitorUI = safe_import("all_market_signal_monitor_ui", "AllMarketSignalMonitorUI", "AllMarketSignalMonitorUI")
WebDashboardTab = safe_import("web_dashboard_tab", "WebDashboardTab", "WebDashboardTab")


def build_stock_viewer_factory() -> Optional[Callable[[], QWidget]]:
    """Create a no-arg factory that instantiates StockViewer with the default data path."""
    viewer_cls = StockViewerUI
    if viewer_cls is None:
        return None

    data_dir = os.path.join(TOTAL_STRATEGY_DIR, "data")

    def _factory() -> QWidget:
        return viewer_cls(data_dir)

    return _factory


StockViewerFactory = build_stock_viewer_factory()


class TradeSystemMain(QMainWindow):
    """主界面：聚合多个工具的选项卡式窗口。"""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("交易系统综合平台")
        self._apply_initial_geometry()

        self.tab_widget = QTabWidget()
        self.tab_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCentralWidget(self.tab_widget)

        self._current_tab_index: Optional[int] = None
        self._tab_timings: list[tuple[str, float, bool]] = []
        self._window_init_start = time.perf_counter()

        self.build_tabs()
        self.tab_widget.currentChanged.connect(self.on_tab_changed)

        tabs_built_duration = time.perf_counter() - self._window_init_start
        log_timing(f"Initialized {self.tab_widget.count()} tabs in {tabs_built_duration:.3f}s")
        total_since_start = time.perf_counter() - APP_START_TIME
        log_timing(f"TradeSystemMain ready {total_since_start:.3f}s after process start")

        initial_index = self.tab_widget.currentIndex()
        if initial_index >= 0:
            self.on_tab_changed(initial_index)

    # ------------------------------------------------------------------
    # Tab helpers
    # ------------------------------------------------------------------

    def build_tabs(self) -> None:
        """Add available views as tabs."""
        tab_specs: list[tuple[Optional[Callable[[], QWidget]], str, str]] = [
            (MarketStructureViewer, "市场结构查看器", "MarketStructureViewer"),
            (TrendLiquidityHMMViewer, "趋势流动性 HMM", "TrendLiquidityHMMViewer"),
            (IndexStateViewer, "指数状态查看器", "IndexStateViewer"),
            (MarketCrossSectionObservation, "市场横截面观察", "MarketCrossSectionObservation"),
            (IndustryStockViewer, "行业个股查看器", "IndustryStockViewer"),
            (StockViewerFactory, "Stock Viewer", "StockViewer"),
            (ConditionalStockSelectionUI, "条件选股", "ConditionalStockSelectionUI"),
            (TradingDashboardUI, "交易仪表盘", "TradingDashboardUI"),
            (AllMarketSignalMonitorUI, "全市场逢源信号监测", "AllMarketSignalMonitorUI"),
            (WebDashboardTab, "Web 看板", "WebDashboardTab"),
            (MultiStockBacktestUI, "多股票回测", "MultiStockBacktestUI"),
            (BacktestUI, "个股回测", "BacktestUI"),
            (MultiIndexBacktestUI, "多指数回测", "MultiIndexBacktestUI"),
            (StrategyMonitorUI, "策略监控台", "StrategyMonitorUI"),
        ]

        for factory, label, key in tab_specs:
            self._add_tab(factory, label, key)

    def _add_tab(self, widget_factory: Optional[Callable[[], QWidget]], label: str, error_key: str) -> None:
        """Instantiate `widget_factory` and add it; fall back to an error message tab."""
        start_time = time.perf_counter()
        if widget_factory is None:
            self.tab_widget.addTab(self._build_error_tab(label, import_errors.get(error_key, "未知错误")), f"{label} (加载失败)")
            duration = time.perf_counter() - start_time
            self._record_tab_timing(label, duration, success=False, extra="模块导入失败")
            return

        try:
            widget = widget_factory()
        except Exception as exc:  # pragma: no cover - defensive
            message = f"初始化失败：{exc}"
            traceback.print_exc()
            self.tab_widget.addTab(self._build_error_tab(label, message), f"{label} (初始化失败)")
            duration = time.perf_counter() - start_time
            self._record_tab_timing(label, duration, success=False, extra="初始化失败")
            return

        self.tab_widget.addTab(widget, label)
        duration = time.perf_counter() - start_time
        self._record_tab_timing(label, duration, success=True)

    def _record_tab_timing(self, label: str, duration: float, *, success: bool, extra: str | None = None) -> None:
        status = "完成" if success else "失败"
        message = f"标签《{label}》{status}，耗时 {duration:.3f}s"
        if extra:
            message = f"{message}（{extra}）"
        log_timing(message)
        self._tab_timings.append((label, duration, success))

    @staticmethod
    def _build_error_tab(label: str, message: str) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(40, 40, 40, 40)

        info = QLabel(f"{label}\n\n{message}")
        info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        info.setWordWrap(True)
        layout.addWidget(info)

        return container

    def on_tab_changed(self, index: int) -> None:
        """Notify tabs when their visibility changes."""
        if index == self._current_tab_index:
            return

        if self._current_tab_index is not None:
            old_widget = self.tab_widget.widget(self._current_tab_index)
            self._invoke_tab_hook(old_widget, "on_tab_hidden")

        new_widget = self.tab_widget.widget(index)
        self._invoke_tab_hook(new_widget, "on_tab_shown")

        self._current_tab_index = index

    @staticmethod
    def _invoke_tab_hook(widget: Optional[QWidget], hook_name: str) -> None:
        """Call hook on widget if it exists."""
        if widget is None:
            return

        hook = getattr(widget, hook_name, None)
        if callable(hook):
            try:
                hook()
            except Exception:
                traceback.print_exc()

    def _apply_initial_geometry(self) -> None:
        """Scale the main window according to the current screen."""
        screen = QApplication.primaryScreen()
        available = screen.availableGeometry() if screen else None

        min_width, min_height = 1280, 800
        if available:
            width = max(int(available.width() * 0.88), min_width)
            height = max(int(available.height() * 0.88), min_height)
            min_width = max(int(available.width() * 0.6), min_width)
            min_height = max(int(available.height() * 0.6), min_height)
        else:
            width, height = 1680, 960

        self.setMinimumSize(min_width, min_height)
        self.resize(width, height)


def main() -> None:
    configure_high_dpi()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = TradeSystemMain()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
