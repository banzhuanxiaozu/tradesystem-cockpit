#!/usr/bin/env python3
"""Quick smoke test for weekly data loading and caching."""

import os
import sys
from pathlib import Path
from unittest import mock

import pandas as pd
from PyQt6.QtWidgets import QApplication

# 让 Qt 在无显示环境下也能初始化
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent
INDEX_DIR = ROOT / "指数策略"
sys.path.insert(0, str(INDEX_DIR))

from weekly_data_manager import get_weekly_data_manager  # noqa: E402
from index_path_utils import resolve_data_dir  # noqa: E402
import multi_index_backtest_ui  # noqa: E402
from multi_index_backtest_ui import MultiIndexBacktestUI  # noqa: E402
from backtest_ui import BacktestUI  # noqa: E402


def main():
    # 参数：指数代码、开始日期、结束日期
    index_code = sys.argv[1] if len(sys.argv) > 1 else "000300"
    start_date = sys.argv[2] if len(sys.argv) > 2 else "2020-01-01"
    end_date = sys.argv[3] if len(sys.argv) > 3 else "2020-12-31"

    # 确保有 QApplication
    app = QApplication.instance() or QApplication([])
    _ = app  # 避免未使用警告

    # 1) 直接用周线管理器加载
    mgr = get_weekly_data_manager(str(INDEX_DIR))
    weekly = mgr.load_weekly_data(index_code, start_date=start_date, end_date=end_date)
    print(f"[weekly_data_manager] {index_code} rows:", 0 if weekly is None else len(weekly))
    if weekly is not None and not weekly.empty:
        print(weekly.head())

    # 2) 复用 _load_and_cache_index_data (周线模式) 确认非空
    with mock.patch.object(MultiIndexBacktestUI, "initUI", lambda self: None), \
         mock.patch.object(BacktestUI, "initUI", lambda self: None), \
         mock.patch.object(multi_index_backtest_ui, "apply_screen_scaling", lambda *args, **kwargs: None), \
         mock.patch.object(MultiIndexBacktestUI, "__del__", lambda self: None):
        ui = MultiIndexBacktestUI(data_dir=resolve_data_dir(str(INDEX_DIR / "csi_data")))
        index_name = ui.single_backtest_ui.get_index_name(index_code)
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        loaded = ui._load_and_cache_index_data(
            index_code, index_name, start_dt, end_dt, timeframe="weekly"
        )
        print(f"[_load_and_cache_index_data] {index_code} rows:", 0 if loaded is None else len(loaded))
        if loaded is not None and not loaded.empty:
            print(loaded.head())
        # 确保在补丁作用域内释放，避免析构时报错
        del ui


if __name__ == "__main__":
    main()
