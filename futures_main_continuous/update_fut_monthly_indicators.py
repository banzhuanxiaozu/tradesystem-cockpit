#!/usr/bin/env python3
"""Update monthly indicators for futures main continuous data."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pandas as pd

from fut_indicator_utils import apply_periodic_indicators
from fut_utils import data_paths, ensure_dirs


@dataclass
class MonthlyIndicatorSettings:
    monthly_dir: Path
    log_path: Path
    force: bool = False
    limit: Optional[int] = None


def build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("fut_monthly_indicators")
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


def parse_args() -> MonthlyIndicatorSettings:
    paths = data_paths()
    ensure_dirs(paths)

    parser = argparse.ArgumentParser(description="Update monthly indicators for futures main continuous data.")
    parser.add_argument("--monthly-dir", default=str(paths["monthly"]))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    return MonthlyIndicatorSettings(
        monthly_dir=Path(args.monthly_dir),
        log_path=paths["logs"] / "monthly_indicators.log",
        force=args.force,
        limit=args.limit,
    )


def run(settings: MonthlyIndicatorSettings) -> None:
    logger = build_logger(settings.log_path)

    files = sorted(settings.monthly_dir.glob("*.pkl"))
    if settings.limit:
        files = files[: settings.limit]

    if not files:
        logger.info("no monthly files in %s", settings.monthly_dir)
        return

    success = 0
    failed: List[str] = []

    for idx, path in enumerate(files, start=1):
        try:
            df = pd.read_pickle(path)
        except Exception as exc:
            logger.error("read failed %s: %s", path.name, exc)
            failed.append(path.stem)
            continue

        if df is None or df.empty:
            logger.warning("empty monthly %s", path.name)
            failed.append(path.stem)
            continue

        try:
            updated = apply_periodic_indicators(df)
            updated.to_pickle(path)
            logger.info("updated %s (%s/%s)", path.name, idx, len(files))
            success += 1
        except Exception as exc:
            logger.error("update failed %s: %s", path.name, exc)
            failed.append(path.stem)

    logger.info("done success=%s failed=%s", success, len(failed))
    if failed:
        failed_path = settings.monthly_dir.parent / "failed_monthly_indicators.txt"
        failed_path.write_text("\n".join(failed), encoding="utf-8")
        logger.info("failed list saved to %s", failed_path)


if __name__ == "__main__":
    run(parse_args())
