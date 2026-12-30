from __future__ import annotations

import numpy as np
import pandas as pd


def _ema(series: pd.Series, span: int) -> pd.Series:
    """Calculate EMA for the given series."""
    return series.ewm(span=span, adjust=False).mean()


def _rolling_slope(series: pd.Series, window: int) -> pd.Series:
    """Calculate rolling linear regression slope."""
    def _slope(values: np.ndarray) -> float:
        x = np.arange(len(values), dtype=float)
        if len(values) == 0:
            return np.nan
        return float(np.polyfit(x, values, 1)[0])

    return series.rolling(window, min_periods=window).apply(_slope, raw=True)


def calculate_all_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate momentum, volatility, and volume confirmation signals."""
    if "Close" not in df.columns or "Volume" not in df.columns:
        raise ValueError("df must include Close and Volume columns.")

    data = df.copy()
    close = data["Close"].astype(float)
    volume = data["Volume"].astype(float)

    buy_line = _ema(close, 3)
    slope = _rolling_slope(close, 13)
    sell_line = _ema(slope * 21 + close, 89)

    buy_prev = buy_line.shift(1)
    sell_prev = sell_line.shift(1)
    momentum_signal = np.where(
        (buy_prev < sell_prev) & (buy_line >= sell_line),
        "B",
        np.where((sell_prev < buy_prev) & (sell_line >= buy_line), "S", "-"),
    )
    momentum_state = np.where(buy_line >= sell_line, "多头", "空头")

    middle = close.rolling(20).mean()
    std = close.rolling(20).std(ddof=0)
    upper = middle + 2 * std
    lower = middle - 2 * std
    band_width = (upper - lower) / middle.replace(0, np.nan)
    percent_b = (close - lower) / (upper - lower).replace(0, np.nan)
    squeeze = band_width <= band_width.rolling(30).min()

    direction = np.sign(close.diff()).fillna(0)
    obv = (direction * volume).cumsum()
    obv_ma10 = obv.rolling(10).mean()
    volume_ma5 = volume.rolling(5).mean()
    volume_power = (obv > obv_ma10) & (volume > volume_ma5 * 1.5)

    energy_value = (percent_b.fillna(0).clip(0, 1) * 60 + volume_power.astype(int) * 40).clip(0, 100)

    data["Buy_Line"] = buy_line
    data["Sell_Line"] = sell_line
    data["Momentum_Signal"] = momentum_signal
    data["Momentum_State"] = momentum_state
    data["BB_Upper"] = upper
    data["BB_Middle"] = middle
    data["BB_Lower"] = lower
    data["Percent_B"] = percent_b
    data["Band_Width"] = band_width
    data["Squeeze"] = squeeze
    data["OBV"] = obv
    data["OBV_MA10"] = obv_ma10
    data["Volume_MA5"] = volume_ma5
    data["Volume_Power"] = volume_power
    data["Energy_Value"] = energy_value

    return data
