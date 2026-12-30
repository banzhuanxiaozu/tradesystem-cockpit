import json
import logging
import os
from collections import Counter
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd


RAW_COLUMNS = [
    "开盘",
    "最高",
    "最低",
    "收盘",
    "成交量",
    "成交额",
    "涨跌幅",
    "涨跌额",
    "换手率",
    "总市值",
    "流通市值",
]


class RawDataStore:
    """Persist raw A-share daily data without derived indicators."""

    def __init__(self, data_path: str, logger: Optional[logging.Logger] = None) -> None:
        self.base_path = data_path
        self.processed_dir = os.path.join(self.base_path, "processed")
        os.makedirs(self.processed_dir, exist_ok=True)
        self.problem_log_path = os.path.join(self.base_path, "logs", "problematic_stocks.jsonl")
        os.makedirs(os.path.dirname(self.problem_log_path), exist_ok=True)
        self.logger = logger or logging.getLogger(__name__)

    def _path(self, symbol: str) -> str:
        return os.path.join(self.processed_dir, f"{symbol}_daily.pkl")

    def list_symbols(self) -> List[str]:
        return sorted(
            f.replace("_daily.pkl", "")
            for f in os.listdir(self.processed_dir)
            if f.endswith("_daily.pkl")
        )

    def exists(self, symbol: str) -> bool:
        return os.path.exists(self._path(symbol))

    def read(self, symbol: str) -> Optional[pd.DataFrame]:
        path = self._path(symbol)
        if not os.path.exists(path):
            return None
        data = pd.read_pickle(path)
        if data is None or data.empty:
            return None
        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index, errors="coerce")
        data = data[~data.index.isna()].sort_index()
        return data

    def write(self, symbol: str, frame: pd.DataFrame) -> None:
        if frame is None or frame.empty:
            raise ValueError(f"{symbol}: cannot write empty dataset")
        normalized = self._sanitize_frame(frame)
        normalized.to_pickle(self._path(symbol))
        self.logger.debug("wrote %s rows for %s", len(normalized), symbol)

    def append(self, symbol: str, frame: pd.DataFrame) -> Tuple[int, int]:
        """Merge new rows onto existing store. Returns (existing_rows, new_rows)."""
        if frame is None or frame.empty:
            return 0, 0
        new_data = self._sanitize_frame(frame)
        existing = self.read(symbol)
        if existing is None or existing.empty:
            self.write(symbol, new_data)
            return 0, len(new_data)

        combined = pd.concat([existing, new_data])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        self.write(symbol, combined)
        return len(existing), len(combined) - len(existing)

    def latest_timestamp(self, symbol: str) -> Optional[pd.Timestamp]:
        data = self.read(symbol)
        if data is None or data.empty:
            return None
        return data.index.max()

    def summary(self) -> Dict[str, object]:
        symbols = self.list_symbols()
        latest_per_symbol: Dict[str, Optional[pd.Timestamp]] = {
            symbol: self.latest_timestamp(symbol) for symbol in symbols
        }
        valid_dates = [
            ts.strftime("%Y-%m-%d")
            for ts in latest_per_symbol.values()
            if isinstance(ts, pd.Timestamp)
        ]
        counts = Counter(valid_dates)
        latest_date = max(valid_dates) if valid_dates else None
        return {
            "symbols": len(symbols),
            "latest_date": latest_date,
            "date_distribution": dict(counts),
            "missing_symbols": [
                symbol for symbol, ts in latest_per_symbol.items() if ts is None
            ],
        }

    def drop(self, symbols: Iterable[str]) -> List[str]:
        removed = []
        for symbol in symbols:
            path = self._path(symbol)
            if os.path.exists(path):
                os.remove(path)
                removed.append(symbol)
                self.logger.info("removed raw dataset for %s", symbol)
        return removed

    def record_problem(self, symbol: str, reason: str, metadata: Optional[Dict[str, object]] = None) -> None:
        payload = {
            "symbol": symbol,
            "reason": reason,
            "timestamp": datetime.now().isoformat(),
        }
        if metadata:
            payload["metadata"] = metadata
        with open(self.problem_log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.logger.warning("recorded problematic symbol %s: %s", symbol, reason)

    def _sanitize_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        data = frame.copy()
        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index, errors="coerce")
        data = data[~data.index.isna()].sort_index()
        missing_cols = [col for col in RAW_COLUMNS if col not in data.columns]
        for col in missing_cols:
            data[col] = pd.NA
        # Only keep expected columns, but preserve any extras at the end
        ordered_cols = RAW_COLUMNS + [col for col in data.columns if col not in RAW_COLUMNS]
        return data[ordered_cols]
