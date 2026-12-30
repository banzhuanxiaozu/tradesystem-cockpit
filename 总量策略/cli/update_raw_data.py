import argparse
import json
import logging
import os
import pathlib
import sys
from datetime import datetime
from typing import List, Optional

if __package__ is None or __package__ == "":
    project_root = pathlib.Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from 总量策略.config.config import Config
from 总量策略.utils.data_loader import DataLoader

from 总量策略.data_services import (
    FullHistoryRefetcher,
    HistoryUpdater,
    RawDataStore,
    SnapshotUpdater,
    TradingCalendarService,
)


RUN_LOG = "raw_data_runs.jsonl"


def configure_logging(debug: bool) -> logging.Logger:
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("raw-data-cli")


def record_run(base_dir: str, mode: str, extra: Optional[dict] = None) -> None:
    logs_dir = os.path.join(base_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    payload = {"mode": mode, "ts": datetime.now().isoformat()}
    if extra:
        payload["meta"] = extra
    with open(os.path.join(logs_dir, RUN_LOG), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Raw A-share data maintenance CLI")
    parser.add_argument(
        "--mode",
        choices=["history", "snapshot", "full-refetch", "audit"],
        default="history",
        help="operation mode",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        help="optional list of stock codes to process (default: infer from store)",
    )
    parser.add_argument(
        "--start",
        help="override start date for history/full-refetch (YYYYMMDD)",
    )
    parser.add_argument(
        "--force-full",
        action="store_true",
        help="history mode: fetch full history from --start/default for provided symbols",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="history mode: number of symbols per batch to avoid AkShare rate limits",
    )
    parser.add_argument(
        "--batch-delay",
        type=float,
        default=0.0,
        help="history mode: seconds to sleep between batches",
    )
    parser.add_argument(
        "--allow-new",
        action="store_true",
        help="snapshot mode: allow new symbols not yet in the store",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="disable tqdm progress bars",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="enable debug logging",
    )
    parser.add_argument(
        "--verbose-fetch",
        action="store_true",
        help="enable verbose logging for akshare DataLoader calls",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    logger = configure_logging(args.debug)

    config = Config()
    data_loader = DataLoader(config, logger=logger)

    calendar = TradingCalendarService(logger=logger)
    calendar.refresh()

    store = RawDataStore(config.DATA_PATH, logger=logger)
    history_updater = HistoryUpdater(
        data_loader,
        store,
        calendar,
        logger=logger,
        max_workers=getattr(config, "MAX_WORKERS", 8),
        default_start=getattr(config, "START_DATE", "20100101"),
        show_progress=not args.no_progress,
    )
    snapshot_updater = SnapshotUpdater(store, calendar, logger=logger)
    refetcher = FullHistoryRefetcher(history_updater, store, logger=logger)

    symbols: Optional[List[str]] = None
    if args.symbols:
        symbols = [code.strip() for code in args.symbols if code.strip()]
        logger.info("processing %s symbol(s)", len(symbols))

    if args.mode == "history":
        result = history_updater.update(
            symbols,
            start_override=args.start,
            force_full=args.force_full,
            verbose=args.verbose_fetch,
            batch_size=args.batch_size,
            batch_delay=args.batch_delay,
        )
        logger.info(
            "history update complete | requested=%s updated=%s new_rows=%s skipped=%s failed=%s",
            result.requested,
            result.updated,
            result.new_rows,
            result.skipped,
            len(result.failed),
        )
        if result.failed:
            logger.warning("history update failures: %s", result.failed)
        record_run(config.BASE_DIR, "history", extra=result.__dict__)

    elif args.mode == "snapshot":
        result = snapshot_updater.update(
            symbols,
            allow_new_symbols=args.allow_new,
        )
        logger.info(
            "snapshot update complete | considered=%s updated=%s mismatched=%s new_symbols=%s",
            result.symbols_considered,
            result.updated,
            len(result.mismatched_previous_close),
            len(result.new_symbols),
        )
        if result.mismatched_previous_close:
            logger.warning(
                "snapshot mismatches detected (queued for refetch): %s",
                result.mismatched_previous_close,
            )
        if result.new_symbols:
            logger.info("snapshot detected new symbols: %s", result.new_symbols)
        if result.refetch_candidates:
            logger.info("refetch candidates: %s", result.refetch_candidates)
        record_run(
            config.BASE_DIR,
            "snapshot",
            extra={
                "updated": result.updated,
                "new_symbols": result.new_symbols,
                "refetch_candidates": result.refetch_candidates,
            },
        )

    elif args.mode == "full-refetch":
        if not symbols:
            raise SystemExit("full-refetch mode requires --symbols")
        result = refetcher.refetch(symbols, start_override=args.start)
        logger.info(
            "full refetch complete | requested=%s updated=%s failed=%s",
            result.requested,
            result.updated,
            len(result.failed),
        )
        if result.failed:
            logger.error("refetch failures: %s", result.failed)
        record_run(config.BASE_DIR, "full-refetch", extra=result.__dict__)

    elif args.mode == "audit":
        summary = store.summary()
        logger.info(
            "store audit | symbols=%s latest_session=%s",
            summary.get("symbols"),
            summary.get("latest_date"),
        )
        logger.debug("date distribution: %s", summary.get("date_distribution"))
        if summary.get("missing_symbols"):
            logger.warning("symbols with empty history: %s", summary["missing_symbols"])
        record_run(config.BASE_DIR, "audit", extra=summary)


if __name__ == "__main__":
    main()
