#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
股票策略库。

输入：单只股票日 K DataFrame，含 close/open/high/low/volume
输出：触发的策略名列表与详情 dict
"""
from __future__ import annotations

from typing import Tuple, List, Dict

import pandas as pd
import numpy as np


def _safe_series(df: pd.DataFrame, col: str) -> pd.Series:
    """安全获取列，如果不存在返回 NaN series"""
    return df[col] if col in df.columns else pd.Series([np.nan] * len(df), index=df.index)


def ma_bull(df: pd.DataFrame, fast: int = 5, slow: int = 20) -> bool:
    """均线多头：短期均线在长期均线之上"""
    if len(df) < slow + 5:
        return False
    close = df["close"]
    ma_fast = close.rolling(fast).mean()
    ma_slow = close.rolling(slow).mean()
    return bool(ma_fast.iloc[-1] > ma_slow.iloc[-1] and close.iloc[-1] > ma_fast.iloc[-1])


def macd_golden_cross(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> bool:
    """MACD 金叉"""
    if len(df) < slow + signal + 5:
        return False
    close = df["close"]
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    macd = dif - dea
    return bool(macd.iloc[-1] > 0 and macd.iloc[-2] <= 0)


def pull_back_to_ma20(df: pd.DataFrame) -> bool:
    """回踏 MA20：前一天价格低于 MA20，当天收回上方"""
    if len(df) < 25:
        return False
    close = df["close"]
    ma20 = close.rolling(20).mean()
    low = df["low"]
    return bool(
        low.iloc[-2] < ma20.iloc[-2]
        and close.iloc[-1] > ma20.iloc[-1]
        and close.iloc[-1] > close.iloc[-2]
    )


def volume_price_rise(df: pd.DataFrame, window: int = 5) -> bool:
    """量价齐升：当日价格创近 window 日高点，成交量高于均量"""
    if len(df) < window + 5:
        return False
    close = df["close"]
    volume = df["volume"]
    vol_ma = volume.rolling(window).mean()
    return bool(
        close.iloc[-1] >= close.iloc[-window:].max()
        and volume.iloc[-1] > vol_ma.iloc[-1] * 1.2
    )


def rsi_oversold_reversal(df: pd.DataFrame, period: int = 14, oversold: int = 30) -> bool:
    """RSI 超卖反转"""
    if len(df) < period + 5:
        return False
    close = df["close"]
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return bool(rsi.iloc[-2] < oversold and rsi.iloc[-1] > rsi.iloc[-2])


def profit_protect_signal(df: pd.DataFrame, cost: float = None) -> bool:
    """保证盈利价触发：当日价格穿越成本价上方 5%"""
    if cost is None or np.isnan(cost):
        return False
    close = df["close"].iloc[-1]
    return bool(close >= cost * 1.05)


def apply_all_stock_strategies(df: pd.DataFrame, cost: float = None) -> Tuple[List[str], Dict]:
    """
    应用所有股票策略，返回触发策略名列表和详情。
    """
    signals = []
    details = {}

    checks = [
        ("均线多头", ma_bull),
        ("MACD金叉", macd_golden_cross),
        ("回踏MA20", pull_back_to_ma20),
        ("量价齐升", volume_price_rise),
        ("RSI超卖反转", rsi_oversold_reversal),
    ]

    for name, fn in checks:
        try:
            triggered = fn(df)
        except Exception:
            triggered = False
        details[name] = bool(triggered)
        if triggered:
            signals.append(name)

    # 持仓/成本相关策略
    if profit_protect_signal(df, cost):
        signals.append("保证盈利")
        details["保证盈利"] = True
    else:
        details["保证盈利"] = False

    return signals, details
