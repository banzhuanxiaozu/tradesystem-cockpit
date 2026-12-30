#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
内置指数/行业策略库。
引用 TickFlow 设计思路，针对中证/申万行业指数设计的简洁策略。

每个策略都是一个独立函数，输入为 DataFrame，输出为 Series[bool]。
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

StrategyFunc = Callable[[pd.DataFrame], pd.Series]


def _ensure_ma(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["ma5", "ma10", "ma20", "ma60"]:
        if col not in df.columns:
            df[col] = None
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def ma_bullish(df: pd.DataFrame) -> pd.Series:
    """均线多头：MA5 > MA10 > MA20 > MA60，且价格在 MA5 之上。"""
    df = _ensure_ma(df)
    cond = (
        (df["ma5"] > df["ma10"])
        & (df["ma10"] > df["ma20"])
        & (df["ma20"] > df["ma60"])
        & (df["close"] > df["ma5"])
    )
    return cond


def trend_breakout(df: pd.DataFrame) -> pd.Series:
    """趋势突破：价格创新高且收盘站上 MA20，ADX > 25 较为强趋势。"""
    df = _ensure_ma(df)
    adx = pd.to_numeric(df.get("adx"), errors="coerce") if "adx" in df.columns else pd.Series(index=df.index, dtype=float)
    high_20 = df["high"].rolling(20, min_periods=1).max()
    cond = (df["close"] > df["ma20"]) & (df["high"] >= high_20 * 0.998)
    if adx.notna().any():
        cond = cond & (adx > 25)
    return cond


def macd_golden_cross(df: pd.DataFrame) -> pd.Series:
    """模糊 MACD 金叉：基于 MA5/MA20 差值的估算，当差值从负转正时触发。"""
    df = _ensure_ma(df)
    diff = df["ma5"] - df["ma20"]
    prev_diff = diff.shift(1)
    cond = (diff > 0) & (prev_diff <= 0)
    return cond


def pullback_to_ma20(df: pd.DataFrame) -> pd.Series:
    """回踊 MA20：价格在 MA20 附近（±2%），且比前低点高，ADX > 20。"""
    df = _ensure_ma(df)
    adx = pd.to_numeric(df.get("adx"), errors="coerce") if "adx" in df.columns else pd.Series(index=df.index, dtype=float)
    ma20 = df["ma20"]
    close_to_ma20 = (df["close"] - ma20).abs() / ma20
    low_higher = df["low"] > df["low"].shift(1)
    cond = (close_to_ma20 <= 0.02) & (df["close"] > ma20) & low_higher
    if adx.notna().any():
        cond = cond & (adx > 20)
    return cond


def volume_price_surge(df: pd.DataFrame) -> pd.Series:
    """量价齐升：涨幅 > 2%，成交量 > MA5 均量的 1.5 倍，且收盘价接近当日最高价。"""
    volume = pd.to_numeric(df.get("volume"), errors="coerce") if "volume" in df.columns else pd.Series(index=df.index, dtype=float)
    vol_ma5 = volume.rolling(5, min_periods=1).mean()
    pct = pd.to_numeric(df.get("pct_change"), errors="coerce")
    cond = (
        (pct > 2)
        & (volume > vol_ma5 * 1.5)
        & (df["close"] > df["high"] * 0.98)
    )
    return cond


def oversold_reversal(df: pd.DataFrame) -> pd.Series:
    """超卖反转：连续 3 日下跌后出现上涨，且收盘在 MA5 之上。"""
    pct = pd.to_numeric(df.get("pct_change"), errors="coerce")
    prev_down_3 = (pct.shift(1) < 0) & (pct.shift(2) < 0) & (pct.shift(3) < 0)
    cond = prev_down_3 & (pct > 0) & (df["close"] > df["ma5"])
    return cond


# 策略注册表
BUILTIN_STRATEGIES: dict[str, StrategyFunc] = {
    "ma_bullish": ma_bullish,
    "trend_breakout": trend_breakout,
    "macd_golden_cross": macd_golden_cross,
    "pullback_to_ma20": pullback_to_ma20,
    "volume_price_surge": volume_price_surge,
    "oversold_reversal": oversold_reversal,
}


def scan_signals(df: pd.DataFrame, strategy_names: list[str] | None = None) -> pd.DataFrame:
    """
    对整个 DataFrame 扫描策略信号，返回带信号列的 DataFrame。
    """
    if strategy_names is None:
        strategy_names = list(BUILTIN_STRATEGIES.keys())

    df = df.copy()
    for name in strategy_names:
        func = BUILTIN_STRATEGIES[name]
        df[f"signal_{name}"] = func(df).astype(int)
    return df


def aggregate_latest_signals(df: pd.DataFrame, strategy_names: list[str] | None = None) -> pd.DataFrame:
    """
    统计最新交易日各策略的触发指数。
    """
    if strategy_names is None:
        strategy_names = [c for c in df.columns if c.startswith("signal_")]

    latest = df.groupby("index_code").tail(1).copy()
    latest["trade_date"] = pd.to_datetime(latest["trade_date"])
    rows = []
    for name in strategy_names:
        if name not in latest.columns:
            continue
        triggered = latest[latest[name] == 1]
        for _, row in triggered.iterrows():
            rows.append({
                "trade_date": row["trade_date"].strftime("%Y-%m-%d"),
                "index_code": row["index_code"],
                "index_name": row.get("index_name", ""),
                "close": row.get("close"),
                "pct_change": row.get("pct_change"),
                "strategy": name,
            })
    return pd.DataFrame(rows)
