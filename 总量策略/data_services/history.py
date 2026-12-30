import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import math
import sys
import time
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback when tqdm not installed
    tqdm = None

from 总量策略.utils.data_loader import DataLoader

from .calendar import TradingCalendarService
from .store import RawDataStore


@dataclass
class HistoryUpdateResult:
    requested: int
    updated: int
    skipped: int
    failed: List[str]
    new_rows: int


class HistoryUpdater:
    """Incrementally updates raw daily data from AkShare."""

    def __init__(
        self,
        data_loader: DataLoader,
        store: RawDataStore,
        calendar: TradingCalendarService,
        *,
        logger: Optional[logging.Logger] = None,
        max_workers: int = 8,
        default_start: str = "20100101",
        retries: int = 2,
        show_progress: bool = True,
    ) -> None:
        self.data_loader = data_loader
        self.store = store
        self.calendar = calendar
        self.logger = logger or logging.getLogger(__name__)
        self.max_workers = max_workers
        self.default_start = default_start
        self.retries = retries
        self.show_progress = show_progress

    def update(
        self,
        symbols: Optional[Iterable[str]] = None,
        *,
        start_override: Optional[str] = None,
        force_full: bool = False,
        verbose: bool = False,
        batch_size: Optional[int] = None,
        batch_delay: float = 0.0,
        show_progress: Optional[bool] = None,
    ) -> HistoryUpdateResult:
        target_symbols = list(self._resolve_symbols(symbols))
        if not target_symbols:
            self.logger.info("no symbols to update")
            return HistoryUpdateResult(0, 0, 0, [], 0)

        end_session = self.calendar.latest_trading_day()
        if end_session is None:
            raise RuntimeError("unable to determine latest trading day")
        end_date = end_session.strftime("%Y%m%d")

        start_dates = self._determine_start_dates(
            target_symbols,
            start_override=start_override,
            force_full=force_full,
            end_session=end_session,
        )

        pending = {
            symbol: start for symbol, start in start_dates.items() if start is not None
        }
        skipped = len(target_symbols) - len(pending)
        if not pending:
            self.logger.info("all symbols already up to date through %s", end_date)
            return HistoryUpdateResult(len(target_symbols), 0, skipped, [], 0)

        batch_symbols = list(pending.keys())
        if batch_size is None or batch_size <= 0:
            batch_size = len(batch_symbols)
        batch_size = max(1, batch_size)
        total_batches = math.ceil(len(batch_symbols) / batch_size)

        use_progress = self._should_show_progress(show_progress, total_batches)
        progress_iterable = range(total_batches)
        progress_bar = None
        if use_progress:
            progress_bar = tqdm(
                progress_iterable,
                desc="历史批次",
                unit="batch",
                leave=False,
            )
            iterator = progress_bar
        else:
            iterator = progress_iterable

        updated_total = 0
        new_rows_total = 0
        failures_total: List[str] = []

        for idx in iterator:
            chunk_symbols = batch_symbols[idx * batch_size : (idx + 1) * batch_size]
            chunk_start_dates = {symbol: pending[symbol] for symbol in chunk_symbols}
            batch_result = self._run_batch(
                chunk_start_dates,
                end_date=end_date,
                verbose=verbose,
            )
            updated_total += batch_result.updated
            new_rows_total += batch_result.new_rows
            failures_total.extend(batch_result.failed)

            self.logger.info(
                "history batch %s/%s complete (updated=%s new_rows=%s failed=%s)",
                idx + 1,
                total_batches,
                batch_result.updated,
                batch_result.new_rows,
                len(batch_result.failed),
            )
            if progress_bar is not None:
                progress_bar.set_postfix(
                    updated=batch_result.updated,
                    new_rows=batch_result.new_rows,
                    failed=len(batch_result.failed),
                )
            if batch_delay > 0 and idx < total_batches - 1:
                time.sleep(batch_delay)

        if progress_bar is not None:
            progress_bar.close()

        # Remove duplicate failures while preserving order
        seen = set()
        unique_failures = []
        for symbol in failures_total:
            if symbol not in seen:
                seen.add(symbol)
                unique_failures.append(symbol)

        requested = len(target_symbols)
        return HistoryUpdateResult(
            requested=requested,
            updated=updated_total,
            skipped=skipped,
            failed=unique_failures,
            new_rows=new_rows_total,
        )

    def _should_show_progress(self, override: Optional[bool], total_batches: int) -> bool:
        if override is not None:
            desired = override
        else:
            desired = self.show_progress
        if not desired:
            return False
        if tqdm is None:
            return False
        if total_batches <= 1:
            return False
        return sys.stderr.isatty()

    def _run_batch(
        self,
        start_dates: Dict[str, str],
        *,
        end_date: str,
        verbose: bool,
    ) -> HistoryUpdateResult:
        fetched: Dict[str, pd.DataFrame] = {}
        failures: List[str] = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_map = {
                executor.submit(
                    self._fetch_with_retries,
                    symbol,
                    start,
                    end_date,
                    verbose=verbose,
                ): symbol
                for symbol, start in start_dates.items()
            }

            for future in as_completed(future_map):
                symbol = future_map[future]
                try:
                    data = future.result()
                    if data is None or data.empty:
                        self.logger.warning("%s: no data fetched", symbol)
                        continue
                    fetched[symbol] = data
                except Exception as exc:
                    failures.append(symbol)
                    self.logger.error("%s: fetch failed (%s)", symbol, exc)

        new_rows = 0
        updated_symbols = 0

        for symbol, frame in fetched.items():
            _, added = self.store.append(symbol, frame)
            if added:
                updated_symbols += 1
                new_rows += added
                self.logger.info("%s: appended %s rows", symbol, added)
            else:
                self.logger.debug("%s: no new rows to append", symbol)

        return HistoryUpdateResult(
            requested=len(start_dates),
            updated=updated_symbols,
            skipped=0,
            failed=failures,
            new_rows=new_rows,
        )

    def _resolve_symbols(self, symbols: Optional[Iterable[str]]) -> Iterable[str]:
        if symbols:
            return symbols
        existing = self.store.list_symbols()
        if existing:
            return existing

        stock_list = self.data_loader.get_stock_list()
        if stock_list is None or stock_list.empty:
            self.logger.warning("no local symbols and unable to fetch stock list")
            return []
        return stock_list["code"].astype(str).tolist()

    def _determine_start_dates(
        self,
        symbols: List[str],
        *,
        start_override: Optional[str],
        force_full: bool,
        end_session: pd.Timestamp,
    ) -> Dict[str, Optional[str]]:
        start_dates: Dict[str, Optional[str]] = {}
        end_ts = pd.Timestamp(end_session).normalize()
        for symbol in symbols:
            if force_full:
                candidate = start_override or self.default_start
                if pd.Timestamp(candidate) > end_ts:
                    start_dates[symbol] = None
                else:
                    start_dates[symbol] = candidate
                continue

            if start_override:
                candidate = start_override
                if pd.Timestamp(candidate) > end_ts:
                    start_dates[symbol] = None
                else:
                    start_dates[symbol] = candidate
                continue

            latest = self.store.latest_timestamp(symbol)
            if latest is None:
                candidate = self.default_start
                if pd.Timestamp(candidate) > end_ts:
                    start_dates[symbol] = None
                else:
                    start_dates[symbol] = candidate
                continue

            next_day = (latest + pd.Timedelta(days=1)).strftime("%Y%m%d")
            next_day_ts = pd.Timestamp(next_day).normalize()
            if next_day_ts > end_ts:
                start_dates[symbol] = None
            else:
                start_dates[symbol] = next_day
        return start_dates

    def _fetch_with_retries(
        self,
        symbol: str,
        start: str,
        end: str,
        *,
        verbose: bool,
    ) -> Optional[pd.DataFrame]:
        attempt = 0
        while attempt <= self.retries:
            data = self.data_loader.get_daily_data(
                symbol,
                start=start,
                end=end,
                verbose=verbose,
            )
            if data is not None and not data.empty:
                return data
            attempt += 1
        return None
