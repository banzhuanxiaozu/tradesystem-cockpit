#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
导出「周线趋势段策略」交易明细（低内存，逐指数处理）。

策略（周线级别）：
- 买入信号：BASICTREND_SHORT == 1 且 ADX > 阈值
- 卖出信号：BASICTREND_SHORT != 1 或 ADX <= 阈值
- 成交：默认按“信号K线收盘价”；可加 `--use-next-open` 改为“信号下一根K线开盘价”

输出：
- 根目录 Excel：交易明细 + Top10 + ADX(15-30,步长1)统计 + 持仓天数异常检测

前置：
- 先运行 `指数策略/rebuild_weekly_indicators_from_daily.py --overwrite` 生成/更新 `指数策略/processed_weekly/*_weekly.csv`
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


def _iter_indices_from_daily_filenames(data_dir: Path) -> list[tuple[str, str]]:
    indices: list[tuple[str, str]] = []
    for p in sorted(data_dir.glob("*.csv")):
        if p.name == "index_names_mapping.csv":
            continue
        if p.name.startswith("all_"):
            continue
        stem = p.stem
        if "-" in stem:
            code, name = stem.split("-", 1)
        else:
            code, name = stem, stem
        indices.append((code.strip(), name.strip() or code.strip()))
    return indices


def _load_weekly_processed(
    weekly_path: Path,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    require_next_open: bool,
    require_weekly_ohlc: bool,
) -> Optional[pd.DataFrame]:
    usecols = ["date", "open", "high", "low", "close", "ADX", "BASICTREND_SHORT"]
    extra = ["DMP", "DMN", "MA30", "MA60", "ADX_CHANGE", "TREND_STATE"]
    for c in extra:
        usecols.append(c)

    df: pd.DataFrame
    try:
        df = pd.read_csv(weekly_path, encoding="utf-8-sig", usecols=usecols)
    except ValueError:
        df = pd.read_csv(weekly_path, encoding="utf-8-sig")
        missing = [c for c in usecols if c not in df.columns]
        if missing:
            # 最少需要的列
            required = ["date", "close", "ADX", "BASICTREND_SHORT"]
            if require_next_open:
                required.append("open")
            missing_req = [c for c in required if c not in df.columns]
            if missing_req:
                return None
            df = df[[c for c in usecols if c in df.columns]].copy()

    if "date" not in df.columns:
        return None

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].reset_index(drop=True)
    if df.empty:
        return None

    # 数值化
    numeric_cols = [c for c in df.columns if c != "date"]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if require_weekly_ohlc:
        needed = ["open", "high", "low", "close"]
        has = [c for c in needed if c in df.columns]
        if len(has) == 4:
            df = df.dropna(subset=has)
            df = df[(df[has] > 0).all(axis=1)].reset_index(drop=True)
            if df.empty:
                return None

    return df


def _get_exec_idx_and_price(df: pd.DataFrame, signal_idx: int, use_next_open: bool) -> Optional[tuple[int, float]]:
    """
    计算成交位置与成交价：
    - use_next_open=False：信号K线收盘成交（idx=signal_idx）
    - use_next_open=True：信号下一根K线开盘成交（idx=signal_idx+1）
      若下一根K线 open 不可用，则回退为信号K线收盘成交（idx=signal_idx）
    """
    if df is None or df.empty:
        return None

    if signal_idx < 0 or signal_idx >= len(df):
        return None

    row = df.iloc[signal_idx]
    close_price = row.get("close")
    if not use_next_open:
        if close_price is None or pd.isna(close_price) or float(close_price) <= 0:
            return None
        return signal_idx, float(close_price)

    next_idx = signal_idx + 1
    if next_idx >= len(df):
        return None

    next_row = df.iloc[next_idx]
    open_price = next_row.get("open")
    if open_price is not None and pd.notna(open_price) and float(open_price) > 0:
        return next_idx, float(open_price)

    if close_price is None or pd.isna(close_price) or float(close_price) <= 0:
        return None
    return signal_idx, float(close_price)


def backtest_weekly_trend_segment(
    df: pd.DataFrame,
    adx_threshold: float,
    use_next_open: bool,
    gap_days_limit: int,
) -> list[dict]:
    if df is None or df.empty:
        return []

    # 下行趋势标记（与 BASICTREND_SHORT 对称，不含 MA200）
    adx_series = df["ADX"] if "ADX" in df.columns else pd.Series(np.nan, index=df.index)
    dmp_series = df["DMP"] if "DMP" in df.columns else pd.Series(np.nan, index=df.index)
    dmn_series = df["DMN"] if "DMN" in df.columns else pd.Series(np.nan, index=df.index)
    ma30_series = df["MA30"] if "MA30" in df.columns else pd.Series(np.nan, index=df.index)
    ma60_series = df["MA60"] if "MA60" in df.columns else pd.Series(np.nan, index=df.index)
    ma60_slope = ma60_series.diff()

    downtrend = ((dmn_series > dmp_series) & (adx_series > dmp_series) & (df["close"] < ma30_series) & (ma60_slope < 0)).fillna(
        False
    )

    in_pos = False
    entry_exec_idx: Optional[int] = None
    entry_signal_idx: Optional[int] = None
    entry_price: Optional[float] = None
    max_price: Optional[float] = None

    trades: list[dict] = []

    for i in range(len(df) - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        gap_days = int((next_row["date"] - row["date"]).days) if pd.notna(next_row.get("date")) and pd.notna(row.get("date")) else 0

        # 先更新 max_price（持仓期间按 high 追踪）
        if in_pos and entry_exec_idx is not None:
            cur_high = row.get("high")
            cur_close = row.get("close")
            candidate = None
            if cur_high is not None and pd.notna(cur_high):
                candidate = float(cur_high)
            elif cur_close is not None and pd.notna(cur_close):
                candidate = float(cur_close)
            if candidate is not None:
                max_price = candidate if max_price is None else max(max_price, candidate)

        # 日期缺口：强制平仓并跳过缺口（避免“跨多年持仓”的假象/不可交易区间）
        if gap_days_limit and gap_days > int(gap_days_limit):
            if in_pos and entry_signal_idx is not None and entry_exec_idx is not None and entry_price is not None:
                exit_close = row.get("close")
                exit_exec_price = (
                    float(exit_close)
                    if exit_close is not None and pd.notna(exit_close) and float(exit_close) > 0
                    else float("nan")
                )
                if not np.isfinite(exit_exec_price):
                    in_pos = False
                    entry_signal_idx = None
                    entry_exec_idx = None
                    entry_price = None
                    max_price = None
                    continue

                entry_row = df.iloc[entry_signal_idx]
                buy_signal_date = df.iloc[entry_signal_idx]["date"]
                buy_exec_date = df.iloc[entry_exec_idx]["date"]
                sell_signal_date = row["date"]
                sell_exec_date = row["date"]

                ret = float(exit_exec_price) / float(entry_price) - 1.0
                max_ret = None
                if max_price is not None and float(entry_price) > 0:
                    max_ret = float(max_price) / float(entry_price) - 1.0

                trades.append(
                    {
                        "买入信号日期": buy_signal_date,
                        "买入日期": buy_exec_date,
                        "卖出信号日期": sell_signal_date,
                        "卖出日期": sell_exec_date,
                        "买入价": float(entry_price),
                        "卖出价": float(exit_exec_price),
                        "收益率(%)": ret * 100,
                        "最大收益率(%)": (max_ret * 100) if max_ret is not None else np.nan,
                        "持仓天数": int((sell_exec_date - buy_exec_date).days),
                        "买入周线ADX": float(entry_row.get("ADX")) if pd.notna(entry_row.get("ADX")) else np.nan,
                        "买入周线趋势状态": float(entry_row.get("TREND_STATE")) if "TREND_STATE" in df.columns and pd.notna(entry_row.get("TREND_STATE")) else np.nan,
                        "买入周线ADX_CHANGE": float(entry_row.get("ADX_CHANGE")) if "ADX_CHANGE" in df.columns and pd.notna(entry_row.get("ADX_CHANGE")) else np.nan,
                        "买入周线下行趋势": int(bool(downtrend.iloc[entry_signal_idx])),
                        "是否缺口强制平仓": 1,
                        "缺口天数": gap_days,
                        "是否期末平仓": 0,
                    }
                )

            in_pos = False
            entry_signal_idx = None
            entry_exec_idx = None
            entry_price = None
            max_price = None
            continue

        trend_short = row.get("BASICTREND_SHORT")
        adx = row.get("ADX")

        buy_signal = (trend_short == 1) and (adx is not None) and pd.notna(adx) and (float(adx) > adx_threshold)
        sell_signal = (trend_short != 1) or (adx is not None and pd.notna(adx) and float(adx) <= adx_threshold)

        if (not in_pos) and bool(buy_signal):
            # 下一根K线如果跨度过大，不按 next_open 执行（视为不可交易）
            if gap_days_limit and gap_days > int(gap_days_limit):
                continue
            exec_info = _get_exec_idx_and_price(df, i, use_next_open=use_next_open)
            if exec_info is None:
                continue
            entry_exec_idx, entry_price = exec_info
            if entry_price is None or pd.isna(entry_price) or float(entry_price) <= 0:
                continue

            entry_signal_idx = i
            if entry_exec_idx is None:
                entry_signal_idx = None
                entry_exec_idx = None
                entry_price = None
                continue

            max_price = None  # 等下一轮更新（从执行周开始统计）
            in_pos = True

        elif in_pos and bool(sell_signal):
            if entry_signal_idx is None or entry_exec_idx is None or entry_price is None:
                in_pos = False
                entry_signal_idx = None
                entry_exec_idx = None
                entry_price = None
                max_price = None
                continue

            exit_info = _get_exec_idx_and_price(df, i, use_next_open=use_next_open)
            if exit_info is None:
                continue
            exit_exec_idx, exit_exec_price = exit_info
            if exit_exec_price is None or pd.isna(exit_exec_price) or float(exit_exec_price) <= 0:
                continue

            entry_row = df.iloc[entry_signal_idx]
            buy_signal_date = df.iloc[entry_signal_idx]["date"]
            buy_exec_date = df.iloc[entry_exec_idx]["date"]
            sell_signal_date = row["date"]
            sell_exec_date = df.iloc[exit_exec_idx]["date"]

            ret = float(exit_exec_price) / float(entry_price) - 1.0
            max_ret = None
            if max_price is not None and float(entry_price) > 0:
                max_ret = float(max_price) / float(entry_price) - 1.0

            trades.append(
                {
                    "买入信号日期": buy_signal_date,
                    "买入日期": buy_exec_date,
                    "卖出信号日期": sell_signal_date,
                    "卖出日期": sell_exec_date,
                    "买入价": float(entry_price),
                    "卖出价": float(exit_exec_price),
                    "收益率(%)": ret * 100,
                    "最大收益率(%)": (max_ret * 100) if max_ret is not None else np.nan,
                    "持仓天数": int((sell_exec_date - buy_exec_date).days),
                    "买入周线ADX": float(entry_row.get("ADX")) if pd.notna(entry_row.get("ADX")) else np.nan,
                    "买入周线趋势状态": float(entry_row.get("TREND_STATE")) if "TREND_STATE" in df.columns and pd.notna(entry_row.get("TREND_STATE")) else np.nan,
                    "买入周线ADX_CHANGE": float(entry_row.get("ADX_CHANGE")) if "ADX_CHANGE" in df.columns and pd.notna(entry_row.get("ADX_CHANGE")) else np.nan,
                    "买入周线下行趋势": int(bool(downtrend.iloc[entry_signal_idx])) if entry_signal_idx is not None else 0,
                    "是否缺口强制平仓": 0,
                    "缺口天数": 0,
                    "是否期末平仓": 0,
                }
            )

            in_pos = False
            entry_signal_idx = None
            entry_exec_idx = None
            entry_price = None
            max_price = None

    # 期末仍持仓：按最后一根K线收盘价强制平仓
    if in_pos and entry_signal_idx is not None and entry_exec_idx is not None and entry_price is not None:
        last_row = df.iloc[-1]
        exit_close = last_row.get("close")
        exit_exec_price = (
            float(exit_close)
            if exit_close is not None and pd.notna(exit_close) and float(exit_close) > 0
            else float("nan")
        )
        if not np.isfinite(exit_exec_price):
            return trades

        entry_row = df.iloc[entry_signal_idx]
        buy_signal_date = df.iloc[entry_signal_idx]["date"]
        buy_exec_date = df.iloc[entry_exec_idx]["date"]
        sell_signal_date = last_row["date"]
        sell_exec_date = last_row["date"]

        ret = float(exit_exec_price) / float(entry_price) - 1.0
        max_ret = None
        if max_price is not None and float(entry_price) > 0:
            max_ret = float(max_price) / float(entry_price) - 1.0

        trades.append(
            {
                "买入信号日期": buy_signal_date,
                "买入日期": buy_exec_date,
                "卖出信号日期": sell_signal_date,
                "卖出日期": sell_exec_date,
                "买入价": float(entry_price),
                "卖出价": float(exit_exec_price),
                "收益率(%)": ret * 100,
                "最大收益率(%)": (max_ret * 100) if max_ret is not None else np.nan,
                "持仓天数": int((sell_exec_date - buy_exec_date).days),
                "买入周线ADX": float(entry_row.get("ADX")) if pd.notna(entry_row.get("ADX")) else np.nan,
                "买入周线趋势状态": float(entry_row.get("TREND_STATE")) if "TREND_STATE" in df.columns and pd.notna(entry_row.get("TREND_STATE")) else np.nan,
                "买入周线ADX_CHANGE": float(entry_row.get("ADX_CHANGE")) if "ADX_CHANGE" in df.columns and pd.notna(entry_row.get("ADX_CHANGE")) else np.nan,
                "买入周线下行趋势": int(bool(downtrend.iloc[entry_signal_idx])),
                "是否缺口强制平仓": 0,
                "缺口天数": 0,
                "是否期末平仓": 1,
            }
        )

    return trades


def _adx_bin_report(
    trades: pd.DataFrame,
    adx_col: str,
    start: int,
    end: int,
) -> pd.DataFrame:
    if trades.empty or adx_col not in trades.columns:
        return pd.DataFrame()

    df = trades.copy()
    df[adx_col] = pd.to_numeric(df[adx_col], errors="coerce")
    df["盈利"] = pd.to_numeric(df["收益率(%)"], errors="coerce") > 0
    df["收益率"] = pd.to_numeric(df["收益率(%)"], errors="coerce") / 100.0

    rows = []
    total = len(df)
    for a in range(start, end + 1):
        sub = df[(df[adx_col] >= a) & (df[adx_col] < (a + 1))]
        if sub.empty:
            rows.append(
                {
                    "ADX区间": f"{a}-{a+1}",
                    "交易次数": 0,
                    "交易占比": 0.0,
                    "胜率(%)": np.nan,
                    "盈利均值(%)": np.nan,
                    "亏损均值(%)": np.nan,
                    "盈利预期(%)": np.nan,
                }
            )
            continue

        win = sub[sub["收益率"] > 0]
        lose = sub[sub["收益率"] <= 0]
        win_rate = float((sub["收益率"] > 0).mean())
        avg_win = float(win["收益率"].mean()) if not win.empty else 0.0
        avg_lose = float(lose["收益率"].mean()) if not lose.empty else 0.0
        expectancy = win_rate * avg_win + (1 - win_rate) * avg_lose

        rows.append(
            {
                "ADX区间": f"{a}-{a+1}",
                "交易次数": int(len(sub)),
                "交易占比": float(len(sub) / total),
                "胜率(%)": win_rate * 100,
                "盈利均值(%)": avg_win * 100,
                "亏损均值(%)": avg_lose * 100,
                "盈利预期(%)": expectancy * 100,
            }
        )

    return pd.DataFrame(rows)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    parser.add_argument("--adx-threshold", type=float, default=15.0)
    parser.add_argument("--use-next-open", action="store_true", help="信号下一根K线开盘成交")
    parser.add_argument("--weekly-dir", default="", help="周线(带指标)目录，默认使用 指数策略/processed_weekly")
    parser.add_argument("--require-weekly-ohlc", action="store_true", help="仅使用 open/high/low/close 都齐全的周线bar")
    parser.add_argument("--gap-days", type=int, default=21, help="周线日期间隔超过该天数视为数据缺口，持仓强制平仓")
    parser.add_argument("--output", default="", help="输出 Excel 路径（默认写根目录）")
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = Path(__file__).resolve().parents[1]
    index_dir = Path(__file__).resolve().parent
    daily_dir = index_dir / "csi_data"
    weekly_dir = Path(args.weekly_dir).expanduser().resolve() if args.weekly_dir else (index_dir / "processed_weekly")

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)

    indices = _iter_indices_from_daily_filenames(daily_dir)
    if not indices:
        raise SystemExit(f"未找到日线数据: {daily_dir}")

    all_trades: list[dict] = []

    for code, name in indices:
        weekly_path = weekly_dir / f"{code}_weekly.csv"
        if not weekly_path.exists():
            continue

        df = _load_weekly_processed(
            weekly_path,
            start,
            end,
            require_next_open=bool(args.use_next_open),
            require_weekly_ohlc=bool(args.require_weekly_ohlc),
        )
        if df is None or df.empty:
            continue

        trades = backtest_weekly_trend_segment(
            df,
            adx_threshold=float(args.adx_threshold),
            use_next_open=bool(args.use_next_open),
            gap_days_limit=int(args.gap_days),
        )
        for t in trades:
            t["指数代码"] = code
            t["指数名称"] = name
            all_trades.append(t)

    if not all_trades:
        print("没有产生任何交易。")
        return 0

    out_path = args.output.strip()
    if not out_path:
        end_tag = pd.to_datetime(args.end).strftime("%Y%m%d")
        tag = "ohlc_only" if "ohlc" in weekly_dir.name.lower() or bool(args.require_weekly_ohlc) else "fixed"
        exec_tag = "nextopen" if bool(args.use_next_open) else "close"
        out_path = str(
            root
            / f"weekly_trend_segment_trades_all_{args.start.replace('-','')}_to_{end_tag}_{exec_tag}_adx{int(float(args.adx_threshold))}_{tag}.xlsx"
        )
    if not out_path.lower().endswith(".xlsx"):
        out_path = f"{out_path}.xlsx"

    trades_df = pd.DataFrame(all_trades)
    date_cols = ["买入信号日期", "买入日期", "卖出信号日期", "卖出日期"]
    for c in date_cols:
        if c in trades_df.columns:
            trades_df[c] = pd.to_datetime(trades_df[c], errors="coerce")

    # 排序：按收益率/最大收益率
    if "收益率(%)" in trades_df.columns:
        trades_df = trades_df.sort_values("收益率(%)", ascending=False).reset_index(drop=True)

    top10 = trades_df.head(10).copy()
    long_holds = trades_df[trades_df.get("持仓天数", 0) >= 1000].copy()

    adx_report = _adx_bin_report(trades_df, adx_col="买入周线ADX", start=15, end=30)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        trades_df.to_excel(writer, sheet_name="trades", index=False)
        top10.to_excel(writer, sheet_name="top10_return", index=False)
        adx_report.to_excel(writer, sheet_name="adx_1pt_15_30", index=False)
        long_holds.to_excel(writer, sheet_name="long_holds_ge1000d", index=False)

    print(f"导出完成: {out_path} (trades={len(trades_df)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
