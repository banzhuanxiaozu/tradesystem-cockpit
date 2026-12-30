from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass
class FuturesDataProcessor:
    output_dir: Path

    def __post_init__(self) -> None:
        self.weekly_dir = self.output_dir / "weekly"
        self.monthly_dir = self.output_dir / "monthly"
        self.weekly_dir.mkdir(parents=True, exist_ok=True)
        self.monthly_dir.mkdir(parents=True, exist_ok=True)

    def load_weekly_data(self, code: str) -> Optional[pd.DataFrame]:
        path = self.weekly_dir / f"{code}.pkl"
        if not path.exists():
            return None
        return pd.read_pickle(path)

    def load_monthly_data(self, code: str) -> Optional[pd.DataFrame]:
        path = self.monthly_dir / f"{code}.pkl"
        if not path.exists():
            return None
        return pd.read_pickle(path)

    def save_weekly_data(self, code: str, data: pd.DataFrame) -> None:
        path = self.weekly_dir / f"{code}.pkl"
        data.to_pickle(path)

    def save_monthly_data(self, code: str, data: pd.DataFrame) -> None:
        path = self.monthly_dir / f"{code}.pkl"
        data.to_pickle(path)

    def update_weekly_incremental(self, code: str, daily_data: pd.DataFrame) -> pd.DataFrame:
        existing = self.load_weekly_data(code)
        if existing is not None and not existing.empty:
            last_date = pd.to_datetime(existing["date"].max())
            start_date = last_date - pd.Timedelta(days=7)
            new_daily = daily_data[daily_data["date"] >= start_date]
        else:
            new_daily = daily_data

        if new_daily.empty:
            return existing if existing is not None else pd.DataFrame()

        new_weekly = self.convert_to_weekly(new_daily)
        if existing is None or existing.empty:
            return new_weekly

        combined = pd.concat([existing, new_weekly], ignore_index=True)
        return self._remove_duplicate_weeks(combined)

    def update_monthly_incremental(self, code: str, daily_data: pd.DataFrame) -> pd.DataFrame:
        existing = self.load_monthly_data(code)
        if existing is not None and not existing.empty:
            last_date = pd.to_datetime(existing["date"].max())
            start_date = last_date - pd.Timedelta(days=40)
            new_daily = daily_data[daily_data["date"] >= start_date]
        else:
            new_daily = daily_data

        if new_daily.empty:
            return existing if existing is not None else pd.DataFrame()

        new_monthly = self.convert_to_monthly(new_daily)
        if existing is None or existing.empty:
            return new_monthly

        combined = pd.concat([existing, new_monthly], ignore_index=True)
        return self._remove_duplicate_months(combined)

    def convert_to_weekly(self, daily_data: pd.DataFrame) -> pd.DataFrame:
        if daily_data is None or daily_data.empty:
            return pd.DataFrame()

        data = daily_data.copy()
        data = self._to_datetime_index(data)

        agg_dict = {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "amount": "sum",
        }
        agg_dict = {k: v for k, v in agg_dict.items() if k in data.columns}

        weekly = data.resample("W-FRI").agg(agg_dict)
        weekly = weekly.dropna()

        if not weekly.empty:
            weekly = self._adjust_current_week_date(weekly, data)

        if "close" in weekly.columns:
            weekly["pct_change"] = weekly["close"].pct_change(fill_method=None) * 100
            if "high" in weekly.columns and "low" in weekly.columns:
                weekly["amplitude"] = (
                    (weekly["high"] - weekly["low"]) / weekly["close"].shift(1) * 100
                )

        if "ts_code" in daily_data.columns:
            weekly["ts_code"] = daily_data["ts_code"].iloc[0]

        weekly.index.name = "date"
        return weekly.reset_index()

    def convert_to_monthly(self, daily_data: pd.DataFrame) -> pd.DataFrame:
        if daily_data is None or daily_data.empty:
            return pd.DataFrame()

        data = daily_data.copy()
        data = self._to_datetime_index(data)
        data = data.sort_index()

        records = []
        month_end_dates = []

        try:
            month_groups = data.groupby(pd.Grouper(freq="ME"))
        except ValueError:
            month_groups = data.groupby(pd.Grouper(freq="M"))

        for _, month_df in month_groups:
            if month_df.empty:
                continue
            last_trade_date = month_df.index.max()

            record = {}
            if "open" in month_df.columns:
                record["open"] = month_df["open"].iloc[0]
            if "high" in month_df.columns:
                record["high"] = month_df["high"].max()
            if "low" in month_df.columns:
                record["low"] = month_df["low"].min()
            if "close" in month_df.columns:
                record["close"] = month_df["close"].iloc[-1]
            if "volume" in month_df.columns:
                record["volume"] = month_df["volume"].sum()
            if "amount" in month_df.columns:
                record["amount"] = month_df["amount"].sum()
            if "ts_code" in month_df.columns:
                record["ts_code"] = month_df["ts_code"].iloc[0]

            records.append(record)
            month_end_dates.append(last_trade_date)

        if not records:
            return pd.DataFrame()

        monthly = pd.DataFrame(records, index=month_end_dates)
        monthly = monthly.sort_index()
        monthly.index.name = "date"

        if "close" in monthly.columns:
            monthly["pct_change"] = monthly["close"].pct_change(fill_method=None) * 100
            if "high" in monthly.columns and "low" in monthly.columns:
                monthly["amplitude"] = (
                    (monthly["high"] - monthly["low"]) / monthly["close"].shift(1) * 100
                )

        return monthly.reset_index()

    def _to_datetime_index(self, data: pd.DataFrame) -> pd.DataFrame:
        result = data.copy()
        if "date" in result.columns:
            result["date"] = pd.to_datetime(result["date"], errors="coerce")
            result = result.dropna(subset=["date"]).sort_values("date")
            result = result.drop_duplicates(subset=["date"], keep="last")
            result = result.set_index("date")
        elif not isinstance(result.index, pd.DatetimeIndex):
            result.index = pd.to_datetime(result.index, errors="coerce")
            result = result.dropna().sort_index()
        else:
            result = result.sort_index()
        return result

    def _adjust_current_week_date(self, weekly_data: pd.DataFrame, daily_data: pd.DataFrame) -> pd.DataFrame:
        try:
            if weekly_data.empty:
                return weekly_data

            today = pd.Timestamp.now().normalize()
            current_weekday = today.weekday()
            last_weekly_date = weekly_data.index[-1]
            last_daily_date = daily_data.index[-1]

            current_week_monday = today - pd.Timedelta(days=current_weekday)
            current_week_friday = current_week_monday + pd.Timedelta(days=4)

            is_current_week = current_week_monday <= last_weekly_date <= current_week_friday
            has_current_week_data = current_week_monday <= last_daily_date <= today

            if is_current_week and has_current_week_data:
                target_date = current_week_friday
                if today < current_week_friday:
                    target_date = min(last_daily_date, current_week_friday)

                new_index = weekly_data.index[:-1].tolist() + [target_date]
                weekly_data.index = new_index

            return weekly_data
        except Exception:
            return weekly_data

    def _remove_duplicate_weeks(self, weekly_data: pd.DataFrame) -> pd.DataFrame:
        if weekly_data.empty:
            return weekly_data

        data = weekly_data.copy()
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data = data.dropna(subset=["date"]).sort_values("date")
        data = data.drop_duplicates(subset=["date"], keep="last")

        week_records = {}
        for _, row in data.iterrows():
            date = row["date"]
            key = (date.year, date.isocalendar()[1])
            if key not in week_records or date > week_records[key]["date"]:
                week_records[key] = row

        if not week_records:
            return data

        dedup = pd.DataFrame(list(week_records.values()))
        dedup = dedup.sort_values("date")
        return dedup.reset_index(drop=True)

    def _remove_duplicate_months(self, monthly_data: pd.DataFrame) -> pd.DataFrame:
        if monthly_data.empty:
            return monthly_data

        data = monthly_data.copy()
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data = data.dropna(subset=["date"]).sort_values("date")
        data = data.drop_duplicates(subset=["date"], keep="last")

        month_records = {}
        for _, row in data.iterrows():
            date = row["date"]
            key = (date.year, date.month)
            if key not in month_records or date > month_records[key]["date"]:
                month_records[key] = row

        if not month_records:
            return data

        dedup = pd.DataFrame(list(month_records.values()))
        dedup = dedup.sort_values("date")
        return dedup.reset_index(drop=True)
