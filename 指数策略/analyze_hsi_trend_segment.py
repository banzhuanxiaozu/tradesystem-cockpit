#!/usr/bin/env python3
# coding: utf-8
"""
在恒生指数(HSI)上验证 MultiIndexBacktestUI 的「趋势段策略」：

- 买入：BASICTREND_SHORT == 1 且 ADX > 20（AND）
- 卖出：BASICTREND_SHORT != 1 或 ADX < 20 或 ADX == 20（OR，等价于 ADX <= 20）

同时给出「一直持有」对照，并分别输出：
- 全区间（默认 2010-01-01 ~ 最新）
- 2018-01-01 以后子区间

数据来源：
需要先运行 hkdata/fetch_tushare_global_index_daily.py 生成：
    hkdata/processed/HSI_index_global_daily.pkl
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from 总量策略.utils.technical_indicators import TechnicalIndicators


HSI_PKL = Path("hkdata/processed/HSI_index_global_daily.pkl")


@dataclass(frozen=True)
class BacktestResult:
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    total_return: float
    annual_return: float
    max_drawdown: float
    total_trades: int
    win_rate: float
    in_market_ratio: float


def _annual_return(
    total_return: float,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    freq: Literal["daily", "weekly"],
    periods: int | None = None,
) -> float:
    if total_return <= -1:
        return float("nan")
    if start >= end:
        return 0.0
    if freq == "weekly":
        resolved_periods = max(1, int(periods) if periods is not None else int((end - start).days / 7))
        return (1.0 + total_return) ** (52.0 / resolved_periods) - 1.0
    days = max(1, int((end - start).days))
    return (1.0 + total_return) ** (365.0 / days) - 1.0


def _max_drawdown(values: pd.Series) -> float:
    if values.empty:
        return 0.0
    peak = values.iloc[0]
    mdd = 0.0
    for v in values:
        if v > peak:
            peak = v
        dd = (peak - v) / peak if peak > 0 else 0.0
        if dd > mdd:
            mdd = dd
    return float(mdd)


def _yearly_returns(equity: pd.Series) -> pd.Series:
    if equity.empty:
        return pd.Series(dtype=float)
    s = equity.dropna()
    if s.empty:
        return pd.Series(dtype=float)
    out = {}
    for y, sub in s.groupby(s.index.year):
        if len(sub) < 2:
            out[int(y)] = 0.0
        else:
            out[int(y)] = float(sub.iloc[-1] / sub.iloc[0] - 1.0)
    return pd.Series(out).sort_index()


def load_hsi_daily() -> pd.DataFrame:
    if not HSI_PKL.exists():
        raise FileNotFoundError(f"缺少数据文件: {HSI_PKL}（先运行 hkdata/fetch_tushare_global_index_daily.py）")

    df = pd.read_pickle(HSI_PKL)
    df = df.reset_index().rename(columns={"日期": "date"})
    if "date" not in df.columns:
        raise ValueError("HSI 数据缺少 date 列")

    rename_map = {"开盘": "open", "最高": "high", "最低": "low", "收盘": "close"}
    for src, dst in rename_map.items():
        if src in df.columns and dst not in df.columns:
            df.rename(columns={src: dst}, inplace=True)

    needed = ["date", "open", "high", "low", "close"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"HSI 数据缺少列: {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 部分早期数据缺失开盘价：用收盘价兜底，避免周线聚合时 open=NaN
    df["open"] = df["open"].fillna(df["close"])

    return df.reset_index(drop=True)


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy()
    df = df.set_index("date").sort_index()
    rule = "W-FRI"
    weekly = pd.DataFrame(
        {
            "open": df["open"].resample(rule).first(),
            "high": df["high"].resample(rule).max(),
            "low": df["low"].resample(rule).min(),
            "close": df["close"].resample(rule).last(),
        }
    )
    weekly = weekly.dropna(subset=["close"]).reset_index()
    weekly["open"] = weekly["open"].fillna(weekly["close"])
    return weekly


def add_trend_segment_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    zh = out.rename(columns={"open": "开盘", "high": "最高", "low": "最低", "close": "收盘"}).copy()

    zh = TechnicalIndicators.calculate_adx(zh)
    zh = TechnicalIndicators.calculate_basictrend_short(zh)

    out["ADX"] = pd.to_numeric(zh.get("ADX"), errors="coerce")
    out["BASICTREND_SHORT"] = pd.to_numeric(zh.get("BASICTREND_SHORT"), errors="coerce")
    return out


def backtest_trend_segment(
    df: pd.DataFrame,
    *,
    initial_capital: float,
    commission_rate: float,
    freq: Literal["daily", "weekly"],
) -> BacktestResult:
    data = df.copy().sort_values("date").reset_index(drop=True)
    if len(data) < 2:
        raise ValueError("数据不足（至少2行）")

    cash = float(initial_capital)
    position = 0  # shares

    equity_rows = []
    trades = []

    buy_price = None
    buy_cost = None
    buy_date = None

    for i in range(1, len(data)):
        row = data.iloc[i]
        date = pd.to_datetime(row["date"])
        close = float(row["close"])

        portfolio_value = cash + position * close
        prev_value = equity_rows[-1]["portfolio_value"] if equity_rows else initial_capital
        period_ret = portfolio_value / prev_value - 1.0 if prev_value > 0 else 0.0

        equity_rows.append(
            {
                "date": date,
                "portfolio_value": portfolio_value,
                "period_return": period_ret,
                "position": position,
            }
        )

        basictrend_short = row.get("BASICTREND_SHORT", np.nan)
        adx = row.get("ADX", np.nan)

        def _is_num(x) -> bool:
            return x is not None and not pd.isna(x)

        # 先卖后买：与 backtest_ui.py 的顺序保持一致
        if position > 0:
            sell_signal = False
            if _is_num(basictrend_short) and float(basictrend_short) != 1.0:
                sell_signal = True
            if _is_num(adx):
                adx_f = float(adx)
                if adx_f < 20.0 or abs(adx_f - 20.0) < 1e-10:
                    sell_signal = True

            if sell_signal:
                sell_value = position * close
                commission = sell_value * commission_rate
                cash += sell_value - commission

                if buy_cost and buy_price and buy_date is not None:
                    profit = sell_value - commission - buy_cost
                    trade_ret = profit / buy_cost if buy_cost != 0 else 0.0
                    trades.append(
                        {
                            "buy_date": buy_date,
                            "sell_date": date,
                            "buy_price": buy_price,
                            "sell_price": close,
                            "return": trade_ret,
                        }
                    )

                position = 0
                buy_price = buy_cost = buy_date = None
                continue

        if position == 0:
            buy_signal = False
            if _is_num(basictrend_short) and _is_num(adx):
                buy_signal = float(basictrend_short) == 1.0 and float(adx) > 20.0
            if buy_signal:
                max_shares = int(cash * 0.99 / close) if close > 0 else 0
                if max_shares > 0:
                    position = max_shares
                    value = position * close
                    commission = value * commission_rate
                    cash -= value + commission
                    buy_price = close
                    buy_cost = value + commission
                    buy_date = date

    # 回测结束：如果仍持仓，按最后一根K收盘价平仓
    if position > 0:
        last = data.iloc[-1]
        last_date = pd.to_datetime(last["date"])
        last_close = float(last["close"])
        sell_value = position * last_close
        commission = sell_value * commission_rate
        cash += sell_value - commission

        if buy_cost and buy_price and buy_date is not None:
            profit = sell_value - commission - buy_cost
            trade_ret = profit / buy_cost if buy_cost != 0 else 0.0
            trades.append(
                {
                    "buy_date": buy_date,
                    "sell_date": last_date,
                    "buy_price": buy_price,
                    "sell_price": last_close,
                    "return": trade_ret,
                }
            )

        position = 0

    equity = pd.DataFrame(equity_rows).set_index("date")
    final_portfolio = float(cash)
    total_return = final_portfolio / float(initial_capital) - 1.0
    ann = (
        _annual_return(total_return, start=equity.index.min(), end=equity.index.max(), freq=freq, periods=len(equity))
        if not equity.empty
        else 0.0
    )
    mdd = _max_drawdown(equity["portfolio_value"]) if not equity.empty else 0.0

    trades_df = pd.DataFrame(trades)
    total_trades = int(len(trades_df))
    win_rate = float((trades_df["return"] > 0).mean()) if total_trades > 0 else 0.0
    in_market_ratio = float((equity["position"] > 0).mean()) if not equity.empty else 0.0

    return BacktestResult(
        equity_curve=equity,
        trades=trades_df,
        total_return=float(total_return),
        annual_return=float(ann),
        max_drawdown=float(mdd),
        total_trades=total_trades,
        win_rate=win_rate,
        in_market_ratio=in_market_ratio,
    )


def backtest_buy_hold(
    df: pd.DataFrame,
    *,
    initial_capital: float,
    commission_rate: float,
    freq: Literal["daily", "weekly"],
) -> BacktestResult:
    data = df.copy().sort_values("date").reset_index(drop=True)
    if len(data) < 2:
        raise ValueError("数据不足（至少2行）")

    cash = float(initial_capital)
    position = 0
    equity_rows = []

    # 在第一根可用bar（第2行对应 backtest_ui 的起点）买入
    first = data.iloc[1]
    first_date = pd.to_datetime(first["date"])
    first_close = float(first["close"])
    max_shares = int(cash * 0.99 / first_close) if first_close > 0 else 0
    if max_shares > 0:
        position = max_shares
        value = position * first_close
        commission = value * commission_rate
        cash -= value + commission

    for i in range(1, len(data)):
        row = data.iloc[i]
        date = pd.to_datetime(row["date"])
        close = float(row["close"])
        portfolio_value = cash + position * close
        prev_value = equity_rows[-1]["portfolio_value"] if equity_rows else initial_capital
        period_ret = portfolio_value / prev_value - 1.0 if prev_value > 0 else 0.0
        equity_rows.append(
            {"date": date, "portfolio_value": portfolio_value, "period_return": period_ret, "position": position}
        )

    # 期末平仓
    last = data.iloc[-1]
    last_close = float(last["close"])
    sell_value = position * last_close
    commission = sell_value * commission_rate
    final_cash = cash + sell_value - commission

    equity = pd.DataFrame(equity_rows).set_index("date")
    total_return = final_cash / float(initial_capital) - 1.0
    ann = (
        _annual_return(total_return, start=equity.index.min(), end=equity.index.max(), freq=freq, periods=len(equity))
        if not equity.empty
        else 0.0
    )
    mdd = _max_drawdown(equity["portfolio_value"]) if not equity.empty else 0.0

    return BacktestResult(
        equity_curve=equity,
        trades=pd.DataFrame(),
        total_return=float(total_return),
        annual_return=float(ann),
        max_drawdown=float(mdd),
        total_trades=1,
        win_rate=1.0 if total_return > 0 else 0.0,
        in_market_ratio=float((equity["position"] > 0).mean()) if not equity.empty else 0.0,
    )


def _fmt_pct(x: float) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "nan"
    return f"{x * 100:.2f}%"


def print_summary(title: str, *, strat: BacktestResult, hold: BacktestResult) -> None:
    print(f"\n== {title} ==")
    rows = [
        ("总收益", _fmt_pct(strat.total_return), _fmt_pct(hold.total_return)),
        ("年化", _fmt_pct(strat.annual_return), _fmt_pct(hold.annual_return)),
        ("最大回撤", _fmt_pct(strat.max_drawdown), _fmt_pct(hold.max_drawdown)),
        ("交易次数", str(strat.total_trades), str(hold.total_trades)),
        ("胜率", _fmt_pct(strat.win_rate), _fmt_pct(hold.win_rate)),
        ("持仓占比", _fmt_pct(strat.in_market_ratio), _fmt_pct(hold.in_market_ratio)),
    ]
    df = pd.DataFrame(rows, columns=["指标", "趋势段策略", "一直持有"]).set_index("指标")
    print(df.to_string())


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--sub-start", default="2018-01-01", help="子区间起点（默认 2018-01-01）")
    ap.add_argument("--initial-capital", type=float, default=10_000_000)
    ap.add_argument("--commission-pct", type=float, default=0.02, help="手续费率(%)，默认 0.02 表示 0.02%")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    daily = load_hsi_daily()

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end) if args.end else daily["date"].max()
    sub_start = pd.to_datetime(args.sub_start)

    commission_rate = float(args.commission_pct) / 100.0

    # 日线
    daily_slice = daily[(daily["date"] >= start) & (daily["date"] <= end)].copy()
    daily_slice = add_trend_segment_indicators(daily_slice)
    daily_strat = backtest_trend_segment(daily_slice, initial_capital=args.initial_capital, commission_rate=commission_rate, freq="daily")
    daily_hold = backtest_buy_hold(daily_slice, initial_capital=args.initial_capital, commission_rate=commission_rate, freq="daily")
    print_summary(f"HSI 日线 {start.date()} ~ {end.date()}", strat=daily_strat, hold=daily_hold)

    # 日线子区间（2018+）
    daily_sub = daily[(daily["date"] >= sub_start) & (daily["date"] <= end)].copy()
    daily_sub = add_trend_segment_indicators(daily_sub)
    daily_sub_strat = backtest_trend_segment(daily_sub, initial_capital=args.initial_capital, commission_rate=commission_rate, freq="daily")
    daily_sub_hold = backtest_buy_hold(daily_sub, initial_capital=args.initial_capital, commission_rate=commission_rate, freq="daily")
    print_summary(f"HSI 日线 {sub_start.date()} ~ {end.date()}（子区间）", strat=daily_sub_strat, hold=daily_sub_hold)

    # 周线
    weekly_all = to_weekly(daily)
    weekly_slice = weekly_all[(weekly_all["date"] >= start) & (weekly_all["date"] <= end)].copy()
    weekly_slice = add_trend_segment_indicators(weekly_slice)
    weekly_strat = backtest_trend_segment(
        weekly_slice, initial_capital=args.initial_capital, commission_rate=commission_rate, freq="weekly"
    )
    weekly_hold = backtest_buy_hold(
        weekly_slice, initial_capital=args.initial_capital, commission_rate=commission_rate, freq="weekly"
    )
    print_summary(f"HSI 周线 {start.date()} ~ {end.date()}", strat=weekly_strat, hold=weekly_hold)

    # 周线子区间（2018+）
    weekly_sub = weekly_all[(weekly_all["date"] >= sub_start) & (weekly_all["date"] <= end)].copy()
    weekly_sub = add_trend_segment_indicators(weekly_sub)
    weekly_sub_strat = backtest_trend_segment(
        weekly_sub, initial_capital=args.initial_capital, commission_rate=commission_rate, freq="weekly"
    )
    weekly_sub_hold = backtest_buy_hold(
        weekly_sub, initial_capital=args.initial_capital, commission_rate=commission_rate, freq="weekly"
    )
    print_summary(f"HSI 周线 {sub_start.date()} ~ {end.date()}（子区间）", strat=weekly_sub_strat, hold=weekly_sub_hold)

    # 额外：打印 2018+ 年度收益（便于拆解行情）
    print("\n== 子区间年度收益（按组合净值年初到年末） ==")
    yr_daily_strat = _yearly_returns(daily_sub_strat.equity_curve["portfolio_value"])
    yr_daily_hold = _yearly_returns(daily_sub_hold.equity_curve["portfolio_value"])
    yr_weekly_strat = _yearly_returns(weekly_sub_strat.equity_curve["portfolio_value"])
    yr_weekly_hold = _yearly_returns(weekly_sub_hold.equity_curve["portfolio_value"])

    yearly = pd.DataFrame(
        {
            "日线_趋势段": yr_daily_strat,
            "日线_持有": yr_daily_hold,
            "周线_趋势段": yr_weekly_strat,
            "周线_持有": yr_weekly_hold,
        }
    ).sort_index()
    # 百分比展示
    print((yearly * 100).round(2).to_string())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
