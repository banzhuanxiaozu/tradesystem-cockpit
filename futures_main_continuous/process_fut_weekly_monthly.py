#!/usr/bin/env python3
"""Generate weekly/monthly data from futures daily history."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pandas as pd

from fut_data_processor import FuturesDataProcessor
from fut_utils import data_paths, ensure_dirs, standardize_daily


@dataclass
class WeeklyMonthlySettings:
    input_dir: Path
    output_dir: Path
    log_path: Path
    force: bool = False
    limit: Optional[int] = None


def build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("fut_weekly_monthly")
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


def parse_args() -> WeeklyMonthlySettings:
    paths = data_paths()
    ensure_dirs(paths)

    parser = argparse.ArgumentParser(description="Generate weekly/monthly futures data from daily history.")
    parser.add_argument("--input-dir", default=str(paths["raw"]))
    parser.add_argument("--output-dir", default=str(paths["base"]))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    return WeeklyMonthlySettings(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        log_path=paths["logs"] / "weekly_monthly.log",
        force=args.force,
        limit=args.limit,
    )


def run(settings: WeeklyMonthlySettings) -> None:
    logger = build_logger(settings.log_path)
    processor = FuturesDataProcessor(output_dir=settings.output_dir)

    files = sorted(settings.input_dir.glob("*.pkl"))
    if settings.limit:
        files = files[: settings.limit]

    if not files:
        logger.info("no input files in %s", settings.input_dir)
        return

    success = 0
    failed: List[str] = []

    for idx, path in enumerate(files, start=1):
        code = path.stem

        weekly_path = processor.weekly_dir / f"{code}.pkl"
        monthly_path = processor.monthly_dir / f"{code}.pkl"
        if not settings.force and weekly_path.exists() and monthly_path.exists():
            logger.info("skip existing %s", code)
            success += 1
            continue

        try:
            raw = pd.read_pickle(path)
        except Exception as exc:
            logger.error("read failed %s: %s", path.name, exc)
            failed.append(code)
            continue

        daily = standardize_daily(raw)
        if daily.empty:
            logger.warning("empty daily %s", code)
            failed.append(code)
            continue

        try:
            weekly = processor.update_weekly_incremental(code, daily)
            monthly = processor.update_monthly_incremental(code, daily)
            if weekly is None or weekly.empty or monthly is None or monthly.empty:
                raise ValueError("weekly/monthly empty")

            processor.save_weekly_data(code, weekly)
            processor.save_monthly_data(code, monthly)
            logger.info("saved %s (%s/%s)", code, idx, len(files))
            success += 1
        except Exception as exc:
            logger.error("process failed %s: %s", code, exc)
            failed.append(code)

    logger.info("done success=%s failed=%s", success, len(failed))
    if failed:
        failed_path = settings.output_dir / "failed_weekly_monthly.txt"
        failed_path.write_text("\n".join(failed), encoding="utf-8")
        logger.info("failed list saved to %s", failed_path)


if __name__ == "__main__":
    run(parse_args())
