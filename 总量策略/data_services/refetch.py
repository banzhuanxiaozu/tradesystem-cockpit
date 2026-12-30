import logging
from typing import Iterable, Optional

from .history import HistoryUpdater, HistoryUpdateResult
from .store import RawDataStore


class FullHistoryRefetcher:
    """Force re-fetch full history for problematic symbols."""

    def __init__(
        self,
        history_updater: HistoryUpdater,
        store: RawDataStore,
        *,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.history_updater = history_updater
        self.store = store
        self.logger = logger or logging.getLogger(__name__)

    def refetch(
        self,
        symbols: Iterable[str],
        *,
        start_override: Optional[str] = None,
    ) -> HistoryUpdateResult:
        symbols = list(symbols)
        if not symbols:
            self.logger.info("no symbols provided for refetch")
            return HistoryUpdateResult(0, 0, 0, [], 0)

        self.logger.info("dropping %s symbols prior to refetch", len(symbols))
        removed = self.store.drop(symbols)
        if removed:
            self.logger.debug("removed symbols: %s", removed)

        result = self.history_updater.update(
            symbols,
            start_override=start_override,
            force_full=True,
        )
        return result
