#!/usr/bin/env python3
"""Compute daily indicators for futures main continuous data."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pandas as pd

from fut_utils import data_paths, ensure_dirs, standardize_daily

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
INDEX_STRATEGY_DIR = PROJECT_ROOT / "指数策略"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
if str(INDEX_STRATEGY_DIR) not in sys.path:
    sys.path.append(str(INDEX_STRATEGY_DIR))

from custom_indicators import (  # noqa: E402
    sma,
    ma,
    stdbias,
    adx,
    calculate_trend_signals,
    calculate_trend,
    calculate_trend_state,
    calculate_maadx,
    calculate_maadx_state,
    calculate_liquidity_score,
    calculate_volume_signals,
    calculate_position,
    calculate_position_test,
    calculate_position_optimized,
    calculate_position_optimized_hold,
    calculate_pct_change,
)

try:
    from 总量策略.utils.technical_indicators import (  # type: ignore  # noqa: E402
        TechnicalIndicators as StockTechnicalIndicators,
    )

    HAS_STOCK_TI = True
except Exception:
    HAS_STOCK_TI = False


@dataclass
class DailyIndicatorSettings:
    input_dir: Path
    output_dir: Path
    log_path: Path
    force: bool = False
    limit: Optional[int] = None


def build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("fut_daily_indicators")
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


def parse_args() -> DailyIndicatorSettings:
    paths = data_paths()
    ensure_dirs(paths)

    parser = argparse.ArgumentParser(description="Compute daily indicators for futures main continuous data.")
    parser.add_argument("--input-dir", default=str(paths["raw"]))
    parser.add_argument("--output-dir", default=str(paths["processed_daily"]))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    return DailyIndicatorSettings(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        log_path=paths["logs"] / "daily_indicators.log",
        force=args.force,
        limit=args.limit,
    )


def _calculate_position_components(data: pd.DataFrame) -> pd.DataFrame:
    def get_position_a1(df: pd.DataFrame) -> pd.Series:
        return pd.Series(50.0, index=df.index)

    def get_position_a2(df: pd.DataFrame) -> pd.Series:
        liquidity_score = calculate_liquidity_score(df)
        return liquidity_score * 10

    def get_position_a3(df: pd.DataFrame) -> pd.Series:
        state = calculate_trend_state(df)
        result = (pd.Series(state, index=df.index).isin([1, -1]).astype(int) * 2 - 1) * 10
        return result

    def get_position_a4(df: pd.DataFrame) -> pd.Series:
        return pd.Series(20.0, index=df.index)

    def get_position_a51(df: pd.DataFrame) -> pd.Series:
        trend = calculate_trend(df)
        return trend * 5

    def get_position_a52(df: pd.DataFrame) -> pd.Series:
        maadx_state = calculate_maadx_state(df)
        return maadx_state * 10

    def get_position_a53(df: pd.DataFrame) -> pd.Series:
        stdbias_val = stdbias(df)
        return stdbias_val

    def get_position_a_total(df: pd.DataFrame) -> pd.Series:
        return (
            get_position_a1(df)
            + get_position_a2(df)
            + get_position_a3(df)
            + get_position_a4(df)
            + get_position_a51(df)
            + get_position_a52(df)
            + get_position_a53(df)
        )

    def get_position_aa(df: pd.DataFrame) -> pd.Series:
        a_total = get_position_a_total(df)
        result = a_total.where(a_total > 65, a_total - 5)
        result = result.where(a_total <= 65, a_total + 5)
        return result

    def get_position_aa1(df: pd.DataFrame) -> pd.Series:
        return get_position_aa(df).clip(upper=100)

    def get_position_aa2(df: pd.DataFrame) -> pd.Series:
        return get_position_aa1(df).clip(lower=0)

    def get_position_aa3(df: pd.DataFrame) -> pd.Series:
        aa2 = get_position_aa2(df)
        aa2_avg = (aa2 + aa2.shift(1)) / 2
        result = aa2_avg.where((aa2_avg >= 50) | (aa2_avg <= 20), 0)
        return result

    def get_position_aa4(df: pd.DataFrame) -> pd.Series:
        aa2 = get_position_aa2(df)
        aa2_avg = (aa2 + aa2.shift(1)) / 2
        result = aa2_avg.where((aa2_avg > 20) & (aa2_avg < 50), 20)
        return result

    data["POSITION_A1"] = get_position_a1(data)
    data["POSITION_A2"] = get_position_a2(data)
    data["POSITION_A3"] = get_position_a3(data)
    data["POSITION_A4"] = get_position_a4(data)
    data["POSITION_A51"] = get_position_a51(data)
    data["POSITION_A52"] = get_position_a52(data)
    data["POSITION_A53"] = get_position_a53(data)
    data["POSITION_A_TOTAL"] = get_position_a_total(data)
    data["POSITION_AA"] = get_position_aa(data)
    data["POSITION_AA1"] = get_position_aa1(data)
    data["POSITION_AA2"] = get_position_aa2(data)
    data["POSITION_AA3"] = get_position_aa3(data)
    data["POSITION_AA4"] = get_position_aa4(data)

    return data


def calculate_daily_indicators(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()

    if "date" in data.columns:
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data = data.dropna(subset=["date"]).sort_values("date")

    for window in [5, 10, 20, 30, 60]:
        data[f"MA{window}"] = data["close"].rolling(window=window).mean()

    adx_values = adx(data, n=14, m=1)
    if isinstance(adx_values, pd.Series):
        data["ADX"] = adx_values
    else:
        for col in adx_values.columns:
            data[col] = adx_values[col]

    data["SMA5"] = sma(data, N=5, M=1, price_col="close")
    data["SMA10"] = sma(data, N=10, M=1, price_col="close")
    data["SMA20"] = sma(data, N=20, M=1, price_col="close")
    data["SMA60"] = sma(data, N=60, M=1, price_col="close")
    data["MA200"] = ma(data, N=200, price_col="close")
    data["STDBIAS"] = stdbias(data)

    signals = calculate_trend_signals(data)
    data["BUY1"] = signals["BUY1"]
    data["BUY2"] = signals["BUY2"]
    data["BUY3"] = signals["BUY3"]
    data["SELL1"] = signals["SELL1"]
    data["SELL2"] = signals["SELL2"]

    data["TREND"] = calculate_trend(data)
    data["STATE"] = calculate_trend_state(data)
    data["MAADX"] = calculate_maadx(data)
    data["MAADXSTATE"] = calculate_maadx_state(data)
    data["LIQUIDITY_SCORE"] = calculate_liquidity_score(data)

    volume_signals = calculate_volume_signals(data)
    if isinstance(volume_signals, pd.DataFrame):
        for col in volume_signals.columns:
            data[f"VOLUME_SIGNALS_{col}"] = volume_signals[col]

    data["POSITION"] = calculate_position(data)
    data["POSITIONTEST"] = calculate_position_test(data)
    data["POSITION_OPT"] = calculate_position_optimized(data)
    data["POSITION_OPT_HOLD"] = calculate_position_optimized_hold(data)

    data = _calculate_position_components(data)
    data["PCT_CHANGE"] = calculate_pct_change(data, price_col="close")

    if HAS_STOCK_TI:
        try:
            ti_input = data.copy()
            if "date" in ti_input.columns:
                ti_input["date"] = pd.to_datetime(ti_input["date"], errors="coerce")
                ti_input = ti_input.dropna(subset=["date"]).set_index("date")

            column_map = {
                "open": "开盘",
                "high": "最高",
                "low": "最低",
                "close": "收盘",
                "volume": "成交量",
                "amount": "成交额",
            }
            ti_input = ti_input.rename(columns=column_map)

            ti_result = StockTechnicalIndicators.calculate_all(ti_input)
            ti_result_reset = ti_result.reset_index()

            if "index" in ti_result_reset.columns and "date" not in ti_result_reset.columns:
                ti_result_reset = ti_result_reset.rename(columns={"index": "date"})

            if "date" in ti_result_reset.columns:
                new_cols = [c for c in ti_result_reset.columns if c not in data.columns and c != "date"]
                if new_cols:
                    data = data.merge(ti_result_reset[["date"] + new_cols], on="date", how="left")
        except Exception:
            pass

    return data


def run(settings: DailyIndicatorSettings) -> None:
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    logger = build_logger(settings.log_path)

    files = sorted(settings.input_dir.glob("*.pkl"))
    if settings.limit:
        files = files[: settings.limit]

    if not files:
        logger.info("no input files in %s", settings.input_dir)
        return

    success = 0
    failed: List[str] = []

    for idx, path in enumerate(files, start=1):
        out_path = settings.output_dir / path.name
        if out_path.exists() and not settings.force:
            logger.info("skip existing %s", out_path.name)
            success += 1
            continue

        try:
            raw = pd.read_pickle(path)
        except Exception as exc:
            logger.error("read failed %s: %s", path.name, exc)
            failed.append(path.stem)
            continue

        data = standardize_daily(raw)
        missing_cols = [col for col in ["open", "high", "low", "close"] if col not in data.columns]
        if missing_cols:
            logger.error("missing columns %s in %s", missing_cols, path.name)
            failed.append(path.stem)
            continue

        try:
            processed = calculate_daily_indicators(data)
            processed.to_pickle(out_path)
            logger.info("saved %s (%s/%s)", out_path.name, idx, len(files))
            success += 1
        except Exception as exc:
            logger.error("process failed %s: %s", path.name, exc)
            failed.append(path.stem)

    logger.info("done success=%s failed=%s", success, len(failed))
    if failed:
        failed_path = settings.output_dir.parent / "failed_daily_indicators.txt"
        failed_path.write_text("\n".join(failed), encoding="utf-8")
        logger.info("failed list saved to %s", failed_path)


if __name__ == "__main__":
    run(parse_args())
