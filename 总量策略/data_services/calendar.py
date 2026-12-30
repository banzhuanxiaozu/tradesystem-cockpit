import logging
from datetime import datetime, date
from typing import Iterable, Optional
import threading

import akshare as ak
import pandas as pd


class TradingCalendarService:
    """Provides cached trading calendar utilities."""

    def __init__(self, logger: Optional[logging.Logger] = None) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self._lock = threading.RLock()
        self._calendar: Optional[pd.Index] = None

    def refresh(self) -> pd.Index:
        """Force refresh the trading calendar cache."""
        with self._lock:
            try:
                df = ak.tool_trade_date_hist_sina()
                if df is None or df.empty:
                    raise RuntimeError("empty trading calendar from akshare")
                calendar = (
                    pd.to_datetime(df["trade_date"], errors="coerce")
                    .dropna()
                    .dt.normalize()
                    .sort_values()
                    .unique()
                )
                self._calendar = pd.Index(calendar)
                self.logger.debug("trading calendar refreshed: %s entries", len(calendar))
            except Exception as exc:
                self.logger.error("failed to refresh trading calendar: %s", exc)
                if self._calendar is None:
                    raise
            return self._calendar

    def _ensure_calendar(self) -> pd.Index:
        with self._lock:
            if self._calendar is None:
                return self.refresh()
            return self._calendar

    def all_sessions(self) -> pd.Index:
        """Return all cached trading sessions as normalized timestamps."""
        return self._ensure_calendar()

    def is_trading_day(self, value: date) -> bool:
        ts = pd.Timestamp(value).normalize()
        calendar = self._ensure_calendar()
        return bool(ts in calendar)

    def latest_trading_day(self, reference: Optional[date] = None) -> Optional[pd.Timestamp]:
        """Return the latest trading day on or before the reference date."""
        calendar = self._ensure_calendar()
        ref_ts = pd.Timestamp(reference or datetime.now()).normalize()
        prior = calendar[calendar <= ref_ts]
        return prior[-1] if len(prior) else None

    def previous_trading_day(self, reference: Optional[date] = None) -> Optional[pd.Timestamp]:
        """Return the trading day immediately before the reference (defaults to latest)."""
        calendar = self._ensure_calendar()
        ref_ts = pd.Timestamp(reference or datetime.now()).normalize()
        prior = calendar[calendar < ref_ts]
        return prior[-1] if len(prior) else None

    def next_trading_day(self, reference: Optional[date] = None) -> Optional[pd.Timestamp]:
        """Return the trading day immediately after the reference date."""
        calendar = self._ensure_calendar()
        ref_ts = pd.Timestamp(reference or datetime.now()).normalize()
        future = calendar[calendar > ref_ts]
        return future[0] if len(future) else None

    def clamp_to_sessions(self, sessions: Iterable[pd.Timestamp]) -> pd.Index:
        """Return the subset of provided sessions that exist in the trading calendar."""
        calendar = self._ensure_calendar()
        normalized = pd.Index(pd.to_datetime(list(sessions)).normalize())
        return normalized[normalized.isin(calendar)]
