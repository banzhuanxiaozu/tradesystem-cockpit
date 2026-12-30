"""统一路径管理。"""
from pathlib import Path
import os


COCKPIT_DIR = Path(os.environ.get("COCKPIT_DIR", "~/Desktop/TradeSystem_macOS20260119")).expanduser()
DATA_LAKE_DIR = COCKPIT_DIR / "data_lake"

RAW_DIR = DATA_LAKE_DIR / "raw"
ENRICHED_DIR = DATA_LAKE_DIR / "enriched"
SIGNALS_DIR = DATA_LAKE_DIR / "signals"
BACKTEST_DIR = DATA_LAKE_DIR / "backtest"
MONITOR_DIR = DATA_LAKE_DIR / "monitor"
META_DIR = DATA_LAKE_DIR / "meta"
EXPORT_DIR = DATA_LAKE_DIR / "export"
STOCK_CACHE_DIR = DATA_LAKE_DIR / "raw" / "stock_cache"

INDEX_STRATEGY_DIR = COCKPIT_DIR / "指数策略"
TOTAL_STRATEGY_DIR = COCKPIT_DIR / "总量策略"
TRADING_DASHBOARD_DIR = COCKPIT_DIR / "交易仪表盘"


def ensure_dirs() -> None:
    for d in (RAW_DIR, ENRICHED_DIR, SIGNALS_DIR, BACKTEST_DIR, MONITOR_DIR, META_DIR, EXPORT_DIR, STOCK_CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def index_csv_dir() -> Path:
    return INDEX_STRATEGY_DIR / "csi_data"


def index_indicators_csv_dir() -> Path:
    return INDEX_STRATEGY_DIR / "processed_data"


def index_enriched_parquet_path() -> Path:
    return ENRICHED_DIR / "index_daily.parquet"


def index_metadata_path() -> Path:
    return META_DIR / "index_catalog.json"
