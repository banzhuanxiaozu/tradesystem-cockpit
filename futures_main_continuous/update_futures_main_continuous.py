#!/usr/bin/env python3
"""End-to-end update for futures main continuous data."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime

from fetch_fut_main_continuous import FetchSettings, run as fetch_run
from process_fut_daily_indicators import DailyIndicatorSettings, run as daily_run
from process_fut_weekly_monthly import WeeklyMonthlySettings, run as weekly_monthly_run
from update_fut_weekly_indicators import WeeklyIndicatorSettings, run as weekly_ind_run
from update_fut_monthly_indicators import MonthlyIndicatorSettings, run as monthly_ind_run
from fut_utils import data_paths, ensure_dirs


@dataclass
class UpdateSettings:
    start_date: str
    end_date: str
    min_interval: float
    skip_fetch: bool
    skip_daily_indicators: bool
    skip_weekly_monthly: bool
    skip_weekly_indicators: bool
    skip_monthly_indicators: bool


def parse_args() -> UpdateSettings:
    parser = argparse.ArgumentParser(description="Update futures main continuous data and indicators.")
    parser.add_argument("--start-date", default="19900101")
    parser.add_argument("--end-date", default=datetime.now().strftime("%Y%m%d"))
    parser.add_argument("--min-interval", type=float, default=0.2)
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--skip-daily-indicators", action="store_true")
    parser.add_argument("--skip-weekly-monthly", action="store_true")
    parser.add_argument("--skip-weekly-indicators", action="store_true")
    parser.add_argument("--skip-monthly-indicators", action="store_true")
    args = parser.parse_args()

    return UpdateSettings(
        start_date=args.start_date,
        end_date=args.end_date,
        min_interval=args.min_interval,
        skip_fetch=args.skip_fetch,
        skip_daily_indicators=args.skip_daily_indicators,
        skip_weekly_monthly=args.skip_weekly_monthly,
        skip_weekly_indicators=args.skip_weekly_indicators,
        skip_monthly_indicators=args.skip_monthly_indicators,
    )


def main() -> None:
    settings = parse_args()
    paths = data_paths()
    ensure_dirs(paths)

    fetch_success = True
    if not settings.skip_fetch:
        fetch_settings = FetchSettings(
            output_dir=paths["raw"],
            start_date=settings.start_date,
            end_date=settings.end_date,
            min_interval=settings.min_interval,
            force=False,
            exchanges=None,
            limit=None,
        )
        fetch_run(fetch_settings)

    if not settings.skip_daily_indicators:
        daily_settings = DailyIndicatorSettings(
            input_dir=paths["raw"],
            output_dir=paths["processed_daily"],
            log_path=paths["logs"] / "daily_indicators.log",
            force=False,
            limit=None,
        )
        daily_run(daily_settings)

    if not settings.skip_weekly_monthly:
        weekly_monthly_settings = WeeklyMonthlySettings(
            input_dir=paths["raw"],
            output_dir=paths["base"],
            log_path=paths["logs"] / "weekly_monthly.log",
            force=False,
            limit=None,
        )
        weekly_monthly_run(weekly_monthly_settings)

    if not settings.skip_weekly_indicators:
        weekly_ind_settings = WeeklyIndicatorSettings(
            weekly_dir=paths["weekly"],
            log_path=paths["logs"] / "weekly_indicators.log",
            force=False,
            limit=None,
        )
        weekly_ind_run(weekly_ind_settings)

    if not settings.skip_monthly_indicators:
        monthly_ind_settings = MonthlyIndicatorSettings(
            monthly_dir=paths["monthly"],
            log_path=paths["logs"] / "monthly_indicators.log",
            force=False,
            limit=None,
        )
        monthly_ind_run(monthly_ind_settings)


if __name__ == "__main__":
    main()
