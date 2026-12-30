import logging
from dataclasses import dataclass
from typing import Iterable, List, Optional, Set

import akshare as ak
import pandas as pd

from .calendar import TradingCalendarService
from .store import RAW_COLUMNS, RawDataStore


SNAPSHOT_MAP = {
    "今开": "开盘",
    "最高": "最高",
    "最低": "最低",
    "最新价": "收盘",
    "成交量": "成交量",
    "成交额": "成交额",
    "涨跌幅": "涨跌幅",
    "涨跌额": "涨跌额",
    "换手率": "换手率",
    "总市值": "总市值",
    "流通市值": "流通市值",
}

NUMERIC_COLUMNS = list(SNAPSHOT_MAP.keys()) + ["昨收"]


@dataclass
class SnapshotUpdateResult:
    symbols_considered: int
    updated: int
    skipped_missing_snapshot: int
    mismatched_previous_close: List[str]
    new_symbols: List[str]
    refetch_candidates: List[str]


class SnapshotUpdater:
    """Applies intraday AkShare snapshot data to the raw store."""

    def __init__(
        self,
        store: RawDataStore,
        calendar: TradingCalendarService,
        *,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.store = store
        self.calendar = calendar
        self.logger = logger or logging.getLogger(__name__)

    def update(
        self,
        symbols: Optional[Iterable[str]] = None,
        *,
        allow_new_symbols: bool = False,
    ) -> SnapshotUpdateResult:
        snapshot_df = self._fetch_snapshot()
        if snapshot_df is None or snapshot_df.empty:
            self.logger.warning("snapshot fetch returned empty dataframe")
            return SnapshotUpdateResult(0, 0, 0, [], [], [])

        target_date = self._resolve_snapshot_date()
        previous_session = self.calendar.previous_trading_day(target_date)

        snapshot_df = self._prepare_snapshot(snapshot_df)

        available_codes: Set[str] = set(snapshot_df.index)
        store_symbols = set(self.store.list_symbols())

        if symbols:
            candidate_symbols = {code for code in symbols if code in store_symbols or allow_new_symbols}
        else:
            candidate_symbols = store_symbols.copy()
            if allow_new_symbols:
                candidate_symbols |= available_codes

        missing_snapshot = []
        mismatched_prev_close: List[str] = []
        updated = 0
        refetch_candidates: Set[str] = set()
        newly_detected: Set[str] = set()

        for symbol in sorted(candidate_symbols):
            if symbol not in available_codes:
                missing_snapshot.append(symbol)
                continue

            row = snapshot_df.loc[symbol]
            if pd.isna(row.get("最新价")) or row.get("最新价", 0) <= 0:
                self.logger.debug("%s: snapshot latest price invalid, skipping", symbol)
                continue

            if symbol not in store_symbols:
                newly_detected.add(symbol)
                if not allow_new_symbols:
                    continue

            if previous_session is not None and symbol in store_symbols:
                prev_data = self.store.read(symbol)
                if prev_data is not None and previous_session in prev_data.index:
                    prev_close = prev_data.loc[previous_session, "收盘"]
                    snapshot_prev_close = row.get("昨收")
                    if (
                        pd.notna(prev_close)
                        and pd.notna(snapshot_prev_close)
                        and abs(prev_close - snapshot_prev_close) > 0.01
                    ):
                        mismatched_prev_close.append(symbol)
                        refetch_candidates.add(symbol)
                        self.store.record_problem(
                            symbol,
                            "previous_close_mismatch",
                            {
                                "stored_close": float(prev_close),
                                "snapshot_prev_close": float(snapshot_prev_close),
                                "previous_session": previous_session.strftime("%Y-%m-%d"),
                            },
                        )
                        continue

            today_frame = self._row_to_frame(row, target_date)
            _, added = self.store.append(symbol, today_frame)
            if added:
                updated += 1
                self.logger.info("%s: snapshot row stored for %s", symbol, target_date.date())

        return SnapshotUpdateResult(
            symbols_considered=len(candidate_symbols),
            updated=updated,
            skipped_missing_snapshot=len(missing_snapshot),
            mismatched_previous_close=mismatched_prev_close,
            new_symbols=sorted(newly_detected),
            refetch_candidates=sorted(refetch_candidates),
        )

    def _fetch_snapshot(self) -> Optional[pd.DataFrame]:
        try:
            return ak.stock_zh_a_spot_em()
        except Exception as exc:
            self.logger.error("failed to fetch snapshot data: %s", exc)
            return None

    def _prepare_snapshot(self, frame: pd.DataFrame) -> pd.DataFrame:
        snapshot = frame.copy()
        if "代码" not in snapshot.columns:
            raise ValueError("snapshot data missing '代码' column")
        snapshot["代码"] = snapshot["代码"].astype(str).str.zfill(6)
        for col in NUMERIC_COLUMNS:
            if col in snapshot.columns:
                snapshot[col] = pd.to_numeric(snapshot[col], errors="coerce")
        snapshot = snapshot.dropna(subset=["代码"]).drop_duplicates(subset=["代码"])
        snapshot = snapshot.set_index("代码")
        return snapshot

    def _row_to_frame(self, row: pd.Series, target_date: pd.Timestamp) -> pd.DataFrame:
        values = {}
        for source, target in SNAPSHOT_MAP.items():
            if source in row:
                values[target] = row[source]
        # ensure all raw columns exist
        for col in RAW_COLUMNS:
            values.setdefault(col, pd.NA)
        frame = pd.DataFrame([values])
        frame.index = [pd.Timestamp(target_date).normalize()]
        return frame

    def _resolve_snapshot_date(self) -> pd.Timestamp:
        today = pd.Timestamp("today").normalize()
        if self.calendar.is_trading_day(today):
            return today
        latest = self.calendar.latest_trading_day()
        if latest is None:
            raise RuntimeError("unable to resolve snapshot date")
        return latest
