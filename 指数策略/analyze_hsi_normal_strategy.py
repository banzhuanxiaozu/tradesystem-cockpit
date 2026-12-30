#!/usr/bin/env python3
# coding: utf-8
"""
在恒生指数(HSI)上验证 MultiIndexBacktestUI 的「普通策略」：

- 买入：POSITION > 20
- 卖出：POSITION < 50

并给出「一直持有」对照；分别输出全区间与 2018-01-01 以后子区间，
覆盖日线与周线（周线用 W-FRI 聚合）。

也支持 MultiIndexBacktestUI 的「优化POSITION策略」：
- 买入：POSITION_OPT > 70
- 卖出：POSITION_OPT < 45

数据来源：
需要先运行 hkdata/fetch_tushare_global_index_daily.py 生成：
    hkdata/processed/HSI_index_global_daily.pkl
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from 指数策略.custom_indicators import calculate_position, calculate_position_optimized  # noqa: E402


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
    peak = float(values.iloc[0])
    mdd = 0.0
    for v in values.astype(float):
        if v > peak:
            peak = float(v)
        dd = (peak - float(v)) / peak if peak > 0 else 0.0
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
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")

    rename_map = {
        "开盘": "open",
        "最高": "high",
        "最低": "low",
        "收盘": "close",
        "成交量": "volume",
    }
    for src, dst in rename_map.items():
        if src in df.columns and dst not in df.columns:
            df.rename(columns={src: dst}, inplace=True)

    needed = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"HSI 数据缺少列: {missing}")

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 早期数据可能缺失开盘价：用收盘价兜底，避免聚合/回测异常
    df["open"] = df["open"].fillna(df["close"])
    df["high"] = df["high"].fillna(df["close"])
    df["low"] = df["low"].fillna(df["close"])

    # POSITION 公式需要 amount：HSI 的 TuShare 指数数据不含成交额。
    # 这里先创建占位列，具体策略在 main() 中按参数决定用 volume 近似或全置0。
    df["amount"] = np.nan

    return df.reset_index(drop=True)


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy().set_index("date").sort_index()
    rule = "W-FRI"
    weekly = pd.DataFrame(
        {
            "open": df["open"].resample(rule).first(),
            "high": df["high"].resample(rule).max(),
            "low": df["low"].resample(rule).min(),
            "close": df["close"].resample(rule).last(),
            "volume": df["volume"].resample(rule).sum(),
            "amount": df["amount"].resample(rule).sum(),
        }
    )
    weekly = weekly.dropna(subset=["close"]).reset_index()
    weekly["open"] = weekly["open"].fillna(weekly["close"])
    weekly["high"] = weekly["high"].fillna(weekly["close"])
    weekly["low"] = weekly["low"].fillna(weekly["close"])
    weekly["volume"] = weekly["volume"].fillna(0.0)
    weekly["amount"] = weekly["amount"].fillna(0.0)
    return weekly


def add_position_indicator(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["POSITION"] = pd.to_numeric(calculate_position(out), errors="coerce")
    return out


def add_position_opt_indicator(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["POSITION_OPT"] = pd.to_numeric(calculate_position_optimized(out), errors="coerce")
    return out


def backtest_normal_strategy(
    df: pd.DataFrame,
    *,
    initial_capital: float,
    commission_rate: float,
    buy_threshold: float = 20.0,
    sell_threshold: float = 50.0,
    threshold_mode: bool = False,
    freq: Literal["daily", "weekly"],
    signal_col: str = "POSITION",
) -> BacktestResult:
    data = df.copy().sort_values("date").reset_index(drop=True)
    if len(data) < 2:
        raise ValueError("数据不足（至少2行）")

    cash = float(initial_capital)
    position = 0
    equity_rows = []
    trades = []

    buy_price: Optional[float] = None
    buy_cost: Optional[float] = None
    buy_date: Optional[pd.Timestamp] = None

    for i in range(1, len(data)):
        row = data.iloc[i]
        date = pd.to_datetime(row["date"])
        close = float(row["close"])
        pos_signal = row.get(signal_col, np.nan)

        portfolio_value = cash + position * close
        prev_value = equity_rows[-1]["portfolio_value"] if equity_rows else initial_capital
        period_ret = portfolio_value / prev_value - 1.0 if prev_value > 0 else 0.0
        equity_rows.append({"date": date, "portfolio_value": portfolio_value, "period_return": period_ret, "position": position})

        if pd.isna(pos_signal):
            continue

        pos_val = float(pos_signal)

        # 先卖后买（与 backtest_ui.py 保持一致）
        if position > 0:
            # threshold_mode: 持仓当且仅当 POSITION > buy_threshold
            if threshold_mode:
                should_exit = pos_val <= float(buy_threshold)
            else:
                should_exit = pos_val < float(sell_threshold)

            if should_exit:
                sell_value = position * close
                commission = sell_value * commission_rate
                cash += sell_value - commission

                if buy_cost is not None and buy_date is not None and buy_price is not None:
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
            if pos_val > float(buy_threshold):
                max_shares = int(cash * 0.99 / close) if close > 0 else 0
                if max_shares > 0:
                    position = max_shares
                    value = position * close
                    commission = value * commission_rate
                    cash -= value + commission
                    buy_price = close
                    buy_cost = value + commission
                    buy_date = date

    # 期末平仓
    if position > 0:
        last = data.iloc[-1]
        last_date = pd.to_datetime(last["date"])
        last_close = float(last["close"])
        sell_value = position * last_close
        commission = sell_value * commission_rate
        cash += sell_value - commission

        if buy_cost is not None and buy_date is not None and buy_price is not None:
            profit = sell_value - commission - buy_cost
            trade_ret = profit / buy_cost if buy_cost != 0 else 0.0
            trades.append(
                {"buy_date": buy_date, "sell_date": last_date, "buy_price": buy_price, "sell_price": last_close, "return": trade_ret}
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

    first = data.iloc[1]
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
        equity_rows.append({"date": date, "portfolio_value": portfolio_value, "period_return": period_ret, "position": position})

    last_close = float(data.iloc[-1]["close"])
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
    df = pd.DataFrame(rows, columns=["指标", "普通策略", "一直持有"]).set_index("指标")
    print(df.to_string())


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--indicator",
        choices=["POSITION", "POSITION_OPT"],
        default="POSITION",
        help="信号指标：POSITION=普通策略；POSITION_OPT=优化POSITION策略（默认 buy=70 sell=45）",
    )
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--sub-start", default="2018-01-01", help="子区间起点（默认 2018-01-01）")
    ap.add_argument("--initial-capital", type=float, default=10_000_000)
    ap.add_argument("--commission-pct", type=float, default=0.02, help="手续费率(%)，默认 0.02 表示 0.02%")
    ap.add_argument("--buy-threshold", type=float, default=None, help="买入阈值：signal > buy_threshold（默认随 --indicator 变化）")
    ap.add_argument("--sell-threshold", type=float, default=None, help="卖出阈值（band模式）：signal < sell_threshold（默认随 --indicator 变化）")
    ap.add_argument(
        "--mode",
        choices=["band", "threshold"],
        default="band",
        help="band: buy>buy_threshold 且 sell<sell_threshold；threshold: 持仓当且仅当 POSITION>buy_threshold（卖出为<=buy_threshold）",
    )
    ap.add_argument(
        "--amount-mode",
        choices=["volume", "zero"],
        default="volume",
        help="POSITION 需要 amount：volume=用成交量近似；zero=成交额全置0（LIQUIDITY_SCORE≈0，不影响POSITION）",
    )
    ap.add_argument("--export-xlsx", default="", help="导出 2018+ 周线净值到 xlsx（含图表）")
    ap.add_argument("--export-png", default="", help="导出 2018+ 周线净值曲线到 png")
    return ap.parse_args()


def export_weekly_2018plus(
    *,
    weekly_data: pd.DataFrame,
    weekly_strat: BacktestResult,
    weekly_hold: BacktestResult,
    initial_capital: float,
    output_xlsx: str,
    output_png: str,
) -> pd.DataFrame:
    close = weekly_data.set_index("date")["close"].rename("close")

    strat_equity = weekly_strat.equity_curve.copy()
    hold_equity = weekly_hold.equity_curve.copy()

    df = (
        strat_equity[["portfolio_value", "position"]]
        .rename(columns={"portfolio_value": "strategy_portfolio_value"})
        .join(hold_equity[["portfolio_value"]].rename(columns={"portfolio_value": "hold_portfolio_value"}), how="inner")
        .join(close, how="left")
    )

    df["strategy_nav"] = df["strategy_portfolio_value"] / float(initial_capital)
    df["hold_nav"] = df["hold_portfolio_value"] / float(initial_capital)
    df["in_market"] = (pd.to_numeric(df["position"], errors="coerce").fillna(0) > 0).astype(int)

    out = df.reset_index().rename(columns={"date": "date"})[
        ["date", "close", "strategy_nav", "hold_nav", "in_market", "position"]
    ]

    if output_xlsx:
        from openpyxl import load_workbook
        from openpyxl.chart import LineChart, Reference

        path = Path(output_xlsx).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)

        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            out.to_excel(writer, sheet_name="weekly_2018plus", index=False)

        wb = load_workbook(path)
        ws = wb["weekly_2018plus"]
        ws.freeze_panes = "A2"

        chart = LineChart()
        chart.title = "HSI 周线净值（2018+）"
        chart.y_axis.title = "净值"
        chart.x_axis.title = "日期"
        chart.height = 12
        chart.width = 24

        # 数据列：C=strategy_nav, D=hold_nav（包含表头）
        data_ref = Reference(ws, min_col=3, max_col=4, min_row=1, max_row=ws.max_row)
        chart.add_data(data_ref, titles_from_data=True)

        cats = Reference(ws, min_col=1, min_row=2, max_row=ws.max_row)
        chart.set_categories(cats)

        ws.add_chart(chart, "H2")
        wb.save(path)

    if output_png:
        import matplotlib.pyplot as plt

        png_path = Path(output_png).expanduser().resolve()
        png_path.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(out["date"], out["strategy_nav"], label="Strategy (POSITION>threshold)")
        ax.plot(out["date"], out["hold_nav"], label="Buy&Hold", alpha=0.8)
        ax.set_title("HSI Weekly NAV (2018+)")
        ax.set_xlabel("Date")
        ax.set_ylabel("NAV")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(png_path, dpi=200)
        plt.close(fig)

    return out


def main() -> int:
    args = parse_args()
    daily = load_hsi_daily()

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end) if args.end else daily["date"].max()
    sub_start = pd.to_datetime(args.sub_start)
    commission_rate = float(args.commission_pct) / 100.0
    threshold_mode = args.mode == "threshold"
    indicator = args.indicator

    buy_th = float(args.buy_threshold) if args.buy_threshold is not None else None
    sell_th = float(args.sell_threshold) if args.sell_threshold is not None else None
    if buy_th is None:
        buy_th = 70.0 if indicator == "POSITION_OPT" else 20.0
    if sell_th is None:
        sell_th = 45.0 if indicator == "POSITION_OPT" else 50.0

    # 设置 amount 列
    if args.amount_mode == "zero":
        daily["amount"] = 0.0
    else:
        daily["amount"] = daily["volume"].astype(float)

    # 日线
    daily_slice = daily[(daily["date"] >= start) & (daily["date"] <= end)].copy()
    if indicator == "POSITION_OPT":
        daily_slice = add_position_opt_indicator(daily_slice)
        signal_col = "POSITION_OPT"
    else:
        daily_slice = add_position_indicator(daily_slice)
        signal_col = "POSITION"
    daily_strat = backtest_normal_strategy(
        daily_slice,
        initial_capital=args.initial_capital,
        commission_rate=commission_rate,
        buy_threshold=buy_th,
        sell_threshold=sell_th,
        threshold_mode=threshold_mode,
        freq="daily",
        signal_col=signal_col,
    )
    daily_hold = backtest_buy_hold(daily_slice, initial_capital=args.initial_capital, commission_rate=commission_rate, freq="daily")
    print_summary(f"HSI 日线 {start.date()} ~ {end.date()}", strat=daily_strat, hold=daily_hold)

    # 日线子区间（2018+）
    daily_sub = daily[(daily["date"] >= sub_start) & (daily["date"] <= end)].copy()
    if indicator == "POSITION_OPT":
        daily_sub = add_position_opt_indicator(daily_sub)
        signal_col_sub = "POSITION_OPT"
    else:
        daily_sub = add_position_indicator(daily_sub)
        signal_col_sub = "POSITION"
    daily_sub_strat = backtest_normal_strategy(
        daily_sub,
        initial_capital=args.initial_capital,
        commission_rate=commission_rate,
        buy_threshold=buy_th,
        sell_threshold=sell_th,
        threshold_mode=threshold_mode,
        freq="daily",
        signal_col=signal_col_sub,
    )
    daily_sub_hold = backtest_buy_hold(daily_sub, initial_capital=args.initial_capital, commission_rate=commission_rate, freq="daily")
    print_summary(f"HSI 日线 {sub_start.date()} ~ {end.date()}（子区间）", strat=daily_sub_strat, hold=daily_sub_hold)

    # 周线
    weekly_all = to_weekly(daily)
    weekly_slice = weekly_all[(weekly_all["date"] >= start) & (weekly_all["date"] <= end)].copy()
    if indicator == "POSITION_OPT":
        weekly_slice = add_position_opt_indicator(weekly_slice)
        weekly_signal_col = "POSITION_OPT"
    else:
        weekly_slice = add_position_indicator(weekly_slice)
        weekly_signal_col = "POSITION"
    weekly_strat = backtest_normal_strategy(
        weekly_slice,
        initial_capital=args.initial_capital,
        commission_rate=commission_rate,
        buy_threshold=buy_th,
        sell_threshold=sell_th,
        threshold_mode=threshold_mode,
        freq="weekly",
        signal_col=weekly_signal_col,
    )
    weekly_hold = backtest_buy_hold(weekly_slice, initial_capital=args.initial_capital, commission_rate=commission_rate, freq="weekly")
    print_summary(f"HSI 周线 {start.date()} ~ {end.date()}", strat=weekly_strat, hold=weekly_hold)

    # 周线子区间（2018+）
    weekly_sub = weekly_all[(weekly_all["date"] >= sub_start) & (weekly_all["date"] <= end)].copy()
    if indicator == "POSITION_OPT":
        weekly_sub = add_position_opt_indicator(weekly_sub)
        weekly_signal_col_sub = "POSITION_OPT"
    else:
        weekly_sub = add_position_indicator(weekly_sub)
        weekly_signal_col_sub = "POSITION"
    weekly_sub_strat = backtest_normal_strategy(
        weekly_sub,
        initial_capital=args.initial_capital,
        commission_rate=commission_rate,
        buy_threshold=buy_th,
        sell_threshold=sell_th,
        threshold_mode=threshold_mode,
        freq="weekly",
        signal_col=weekly_signal_col_sub,
    )
    weekly_sub_hold = backtest_buy_hold(weekly_sub, initial_capital=args.initial_capital, commission_rate=commission_rate, freq="weekly")
    print_summary(f"HSI 周线 {sub_start.date()} ~ {end.date()}（子区间）", strat=weekly_sub_strat, hold=weekly_sub_hold)

    # 子区间年度收益（便于拆解行情）
    print("\n== 子区间年度收益（按组合净值年初到年末） ==")
    yearly = pd.DataFrame(
        {
            "日线_普通": _yearly_returns(daily_sub_strat.equity_curve["portfolio_value"]),
            "日线_持有": _yearly_returns(daily_sub_hold.equity_curve["portfolio_value"]),
            "周线_普通": _yearly_returns(weekly_sub_strat.equity_curve["portfolio_value"]),
            "周线_持有": _yearly_returns(weekly_sub_hold.equity_curve["portfolio_value"]),
        }
    ).sort_index()
    print((yearly * 100).round(2).to_string())

    exported = export_weekly_2018plus(
        weekly_data=weekly_sub,
        weekly_strat=weekly_sub_strat,
        weekly_hold=weekly_sub_hold,
        initial_capital=args.initial_capital,
        output_xlsx=args.export_xlsx,
        output_png=args.export_png,
    )
    if args.export_xlsx:
        last_row = exported.iloc[-1]
        print(
            f"\n已导出 2018+ 周线净值到: {Path(args.export_xlsx).expanduser().resolve()}\n"
            f"最后日期={pd.to_datetime(last_row['date']).date()} 策略净值={last_row['strategy_nav']:.4f} 持有净值={last_row['hold_nav']:.4f}"
        )
    if args.export_png:
        print(f"已导出 2018+ 周线净值图到: {Path(args.export_png).expanduser().resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
