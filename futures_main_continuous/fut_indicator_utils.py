from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

try:
    from 总量策略.utils.technical_indicators import TechnicalIndicators  # type: ignore
except Exception as exc:  # pragma: no cover
    raise ImportError("failed to import TechnicalIndicators") from exc


def calculate_future_max_gains(close_prices: np.ndarray) -> np.ndarray:
    length = len(close_prices)
    future_max_gains = np.zeros(length)
    max_prices = np.zeros(length)
    shifted = np.zeros(length)

    for i in range(1, 61):
        np.copyto(shifted, close_prices)
        shifted = np.roll(shifted, -i)
        shifted[-i:] = -np.inf
        np.maximum(max_prices, shifted, out=max_prices)

    np.divide(max_prices - close_prices, close_prices, out=future_max_gains, where=close_prices > 0)
    future_max_gains *= 100
    if length:
        future_max_gains[-1] = 0

    return future_max_gains


def apply_periodic_indicators(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    if "date" in data.columns:
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data = data.dropna(subset=["date"]).set_index("date")
    elif not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index, errors="coerce")
        data = data.dropna().sort_index()

    if data.empty:
        return data

    if "close" in data.columns:
        data["FUTURE_MAX_GAIN"] = calculate_future_max_gains(data["close"].values)

    if "amount" in data.columns:
        data["AMOUNT_CHANGE"] = data["amount"].pct_change() * 100
        data["AMOUNT_CHANGE_MA5"] = data["AMOUNT_CHANGE"].rolling(window=5).mean()

    column_map = {
        "open": "开盘",
        "high": "最高",
        "low": "最低",
        "close": "收盘",
        "volume": "成交量",
        "amount": "成交额",
    }
    calc_df = data.rename(columns=column_map)

    ti = TechnicalIndicators()
    result_df = ti.calculate_all(calc_df)

    base_cols = set(list(column_map.keys()) + list(column_map.values()))
    for col in result_df.columns:
        if col in base_cols:
            continue
        data[col] = result_df[col]

    for col in ["ADX", "DMP", "DMN", "TR"]:
        if col not in data.columns:
            data[col] = 0

    data = data.reset_index()
    return data
