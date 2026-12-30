#!/usr/bin/env python3
"""Fetch futures main continuous contracts and save as PKL."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tushare import get_third_party_tushare
from tushare.market_data import TushareSettings

ts = get_third_party_tushare()

EXCHANGE_CODE_MAP = {
    "CFFEX": "CFX",
    "CZCE": "CZC",
    "SHFE": "SHF",
}


@dataclass
class FetchSettings:
    output_dir: Path
    start_date: str
    end_date: str
    min_interval: float
    force: bool
    exchanges: Optional[List[str]] = None
    limit: Optional[int] = None


class RateLimiter:
    def __init__(self, min_interval: float) -> None:
        self.min_interval = max(min_interval, 0.0)
        self._next_time = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        now = time.monotonic()
        if now < self._next_time:
            time.sleep(self._next_time - now)
        self._next_time = time.monotonic() + self.min_interval


def build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("fut_main_continuous")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def parse_args() -> FetchSettings:
    parser = argparse.ArgumentParser(
        description="Fetch futures main continuous data from TuShare and save as PKL."
    )
    parser.add_argument(
        "--output-dir",
        default="futures_main_continuous/data",
        help="Output directory for PKL files.",
    )
    parser.add_argument(
        "--start-date",
        default="19900101",
        help="Start date (YYYYMMDD) for history.",
    )
    parser.add_argument(
        "--end-date",
        default=datetime.now().strftime("%Y%m%d"),
        help="End date (YYYYMMDD) for history.",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=0.2,
        help="Minimum interval between TuShare calls (seconds).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Refetch full history even if output exists.",
    )
    parser.add_argument(
        "--exchanges",
        default="",
        help="Comma-separated exchanges to include (e.g. DCE,SHFE,CZCE).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of symbols for debug.",
    )
    args = parser.parse_args()

    exchanges = [x.strip().upper() for x in args.exchanges.split(",") if x.strip()]
    return FetchSettings(
        output_dir=Path(args.output_dir),
        start_date=args.start_date,
        end_date=args.end_date,
        min_interval=args.min_interval,
        force=args.force,
        exchanges=exchanges or None,
        limit=args.limit,
    )


def load_token() -> str:
    settings = TushareSettings.from_env()
    if not settings.token:
        raise RuntimeError(
            "TuShare token missing. Set TUSHARE_TOKEN or create .tushare_token."
        )
    return settings.token


def build_main_codes(pro, exchanges: Optional[List[str]] = None) -> List[str]:
    df = pro.fut_basic(exchange="", fut_type="", fields="exchange,fut_code")
    df = df.dropna(subset=["exchange", "fut_code"]).copy()
    df["exchange"] = df["exchange"].astype(str).str.upper()
    df["fut_code"] = df["fut_code"].astype(str).str.upper()
    df = df[df["fut_code"].str.strip().ne("")]
    if exchanges:
        df = df[df["exchange"].isin(exchanges)]
    df["exchange_code"] = df["exchange"].map(EXCHANGE_CODE_MAP).fillna(df["exchange"])
    codes = (
        df[["fut_code", "exchange_code"]]
        .drop_duplicates()
        .sort_values(["exchange_code", "fut_code"])
    )
    return [f"{row.fut_code}.{row.exchange_code}" for row in codes.itertuples(index=False)]


def _normalize_date(value: str) -> Optional[str]:
    try:
        dt = pd.to_datetime(str(value), errors="coerce")
    except Exception:
        return None
    if pd.isna(dt):
        return None
    return dt.strftime("%Y%m%d")


def next_trade_date(date_str: str) -> str:
    normalized = _normalize_date(date_str)
    if not normalized:
        return date_str
    dt = datetime.strptime(normalized, "%Y%m%d") + timedelta(days=1)
    return dt.strftime("%Y%m%d")


def prev_trade_date(date_str: str) -> str:
    normalized = _normalize_date(date_str)
    if not normalized:
        return date_str
    dt = datetime.strptime(normalized, "%Y%m%d") - timedelta(days=1)
    return dt.strftime("%Y%m%d")


def fetch_daily(
    pro,
    ts_code: str,
    start_date: Optional[str],
    end_date: Optional[str],
    logger: logging.Logger,
) -> pd.DataFrame:
    params = {"ts_code": ts_code}
    if start_date:
        params["start_date"] = start_date
    if end_date:
        params["end_date"] = end_date
    logger.info("fetch %s %s", ts_code, params)
    return pro.fut_daily(**params)


def fetch_history(
    pro,
    ts_code: str,
    start_date: str,
    end_date: str,
    logger: logging.Logger,
    limiter: RateLimiter,
) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    current_end = end_date
    last_end = None

    while True:
        limiter.wait()
        df = fetch_daily(pro, ts_code, start_date, current_end, logger)
        if df.empty:
            break

        parts.append(df)

        if "trade_date" not in df.columns:
            break

        oldest = _normalize_date(df["trade_date"].min())
        if not oldest:
            break

        if oldest <= start_date:
            break

        next_end = prev_trade_date(oldest)
        if next_end == current_end or next_end == last_end:
            logger.warning("stalled %s at %s", ts_code, current_end)
            break

        last_end = current_end
        current_end = next_end
        if current_end < start_date:
            break

    if not parts:
        return pd.DataFrame()

    merged = pd.concat(parts, ignore_index=True)
    merged = merged.drop_duplicates(subset=["ts_code", "trade_date"]).copy()
    merged = merged.sort_values("trade_date")
    return merged


def merge_data(existing: Optional[pd.DataFrame], new: pd.DataFrame) -> pd.DataFrame:
    if existing is None or existing.empty:
        merged = new
    else:
        merged = pd.concat([existing, new], ignore_index=True)
    if merged.empty:
        return merged
    merged = merged.drop_duplicates(subset=["ts_code", "trade_date"]).copy()
    merged = merged.sort_values("trade_date")
    return merged


def save_pkl(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)


def run(settings: FetchSettings) -> None:
    log_path = Path("futures_main_continuous/logs/fetch.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = build_logger(log_path)

    token = load_token()
    ts.set_token(token)
    pro = ts.pro_api()
    limiter = RateLimiter(settings.min_interval)

    codes = build_main_codes(pro, exchanges=settings.exchanges)
    if settings.limit:
        codes = codes[: settings.limit]

    logger.info("main continuous codes: %s", len(codes))

    output_dir = settings.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    success = 0
    failed: List[str] = []

    for idx, ts_code in enumerate(codes, start=1):
        path = output_dir / f"{ts_code}.pkl"
        existing = None
        start_date = settings.start_date

        if path.exists() and not settings.force:
            try:
                existing = pd.read_pickle(path)
            except Exception as exc:
                logger.warning("read existing failed %s: %s", path, exc)
                existing = None
        try:
            if existing is None or existing.empty or settings.force:
                df = fetch_history(
                    pro, ts_code, start_date, settings.end_date, logger, limiter
                )
                merged = merge_data(existing, df)
            else:
                if "trade_date" not in existing.columns:
                    logger.warning("missing trade_date in %s, refetching", ts_code)
                    df = fetch_history(
                        pro, ts_code, start_date, settings.end_date, logger, limiter
                    )
                    merged = merge_data(existing, df)
                else:
                    existing_dates = pd.to_datetime(existing["trade_date"], errors="coerce")
                    existing_min = _normalize_date(existing_dates.min())
                    existing_max = _normalize_date(existing_dates.max())

                    merged = existing.copy()

                    if existing_max:
                        forward_start = next_trade_date(existing_max)
                        if forward_start <= settings.end_date:
                            df_new = fetch_history(
                                pro, ts_code, forward_start, settings.end_date, logger, limiter
                            )
                            merged = merge_data(merged, df_new)

                    if existing_min:
                        backfill_end = prev_trade_date(existing_min)
                        if backfill_end >= start_date:
                            df_old = fetch_history(
                                pro, ts_code, start_date, backfill_end, logger, limiter
                            )
                            merged = merge_data(merged, df_old)
        except Exception as exc:
            logger.error("fetch failed %s: %s", ts_code, exc)
            failed.append(ts_code)
            continue

        if merged is None or merged.empty:
            logger.warning("no data %s", ts_code)
            failed.append(ts_code)
            continue

        if existing is not None and not settings.force and len(merged) == len(existing):
            logger.info("no new data %s", ts_code)
            success += 1
            continue

        merged = merged.drop_duplicates(subset=["ts_code", "trade_date"]).copy()
        merged = merged.sort_values("trade_date")
        if merged.empty:
            logger.warning("no data %s", ts_code)
            failed.append(ts_code)
            continue

        save_pkl(merged, path)
        logger.info(
            "saved %s rows=%s (%s/%s)", ts_code, len(merged), idx, len(codes)
        )
        success += 1

    logger.info("done success=%s failed=%s", success, len(failed))
    if failed:
        failed_path = output_dir.parent / "failed_symbols.txt"
        failed_path.write_text("\n".join(failed), encoding="utf-8")
        logger.info("failed list saved to %s", failed_path)


if __name__ == "__main__":
    run(parse_args())
