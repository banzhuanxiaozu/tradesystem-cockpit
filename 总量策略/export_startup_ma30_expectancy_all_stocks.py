#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全市场（全股票）回测扫描：宏观四态(趋势流动性比例×KAMA) + 主线行业(Top10且趋势流动性>=100亿)
在该门控下，统计“启动突破+MA30”策略的胜率/赔率/期望，并输出分股汇总表。

口径（trade）：
- 一笔 trade 定义为：一次开仓（启动突破信号触发）到最终清仓（可能包含一次50%保盈卖出）。
- trade_return = (总净卖出收入 - 买入总成本) / 买入总成本（含手续费/滑点/印花税）。

输出：
- summary：全市场汇总（按 trade 聚合）
- per_stock：每只股票的 trades/win_rate/payoff/expectancy 等
- trades：逐笔交易（用于做月度/季度等切片分析）
- by_entry_month：按开仓月份(YYYY-MM)聚合
- by_exit_month：按平仓月份(YYYY-MM)聚合
- by_entry_moy：按开仓月份(1-12)聚合（跨年季节性）
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from utils.numpy_pickle_compat import install_numpy_pickle_compat

install_numpy_pickle_compat()

MACRO_SPRING = "spring"  # spread<=0 & slope>0
MACRO_SUMMER = "summer"  # spread>0  & slope>0
MACRO_AUTUMN = "autumn"  # spread>0  & slope<=0
MACRO_WINTER = "winter"  # spread<=0 & slope<=0


def _load_series(path: Path) -> pd.Series:
    s = pd.read_pickle(path)
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce")
    s.index = pd.to_datetime(pd.Index(s.index), errors="coerce")
    return s.dropna().sort_index()


def build_macro_4state_series(*, ratio: pd.Series, kama: pd.Series, slope_days: int = 20) -> pd.Series:
    ratio = ratio.sort_index()
    kama = kama.sort_index().reindex(ratio.index).ffill()

    spread = (ratio - kama).astype(float)
    slope = kama.diff(int(slope_days)).astype(float)

    regime = pd.Series(MACRO_WINTER, index=ratio.index, dtype=object)
    up = slope > 0
    above = spread > 0

    regime.loc[~above & up] = MACRO_SPRING
    regime.loc[above & up] = MACRO_SUMMER
    regime.loc[above & ~up] = MACRO_AUTUMN
    regime.loc[~above & ~up] = MACRO_WINTER
    regime.loc[spread.isna() | slope.isna()] = MACRO_WINTER
    return regime


def _to_float_array(s: pd.Series) -> np.ndarray:
    arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    arr[np.isinf(arr)] = np.nan
    return arr


def _pick_close_col(df: pd.DataFrame) -> Optional[str]:
    for c in ("收盘", "收盘价", "close"):
        if c in df.columns:
            return c
    return None


def _pick_high_col(df: pd.DataFrame) -> Optional[str]:
    for c in ("最高", "最高价", "high"):
        if c in df.columns:
            return c
    return None


def _last_finite(arr: np.ndarray) -> Optional[float]:
    for v in arr[::-1]:
        if np.isfinite(v):
            return float(v)
    return None


def _last_finite_index(arr: np.ndarray) -> Optional[int]:
    for i in range(int(len(arr)) - 1, -1, -1):
        v = arr[i]
        if np.isfinite(v):
            return i
    return None


def _dt64_to_date_str(dt64: np.datetime64) -> str:
    try:
        return str(np.datetime_as_string(dt64, unit="D"))
    except Exception:
        return ""


def compute_trades_startup_ma30(
    *,
    dates: np.ndarray,
    close: np.ndarray,
    high: np.ndarray,
    ma30: np.ndarray,
    momentum_stop: np.ndarray,
    buy_signal: np.ndarray,
    commission_rate: float,
    slippage: float,
    stamp_duty_rate: float,
) -> List[Dict[str, object]]:
    """返回逐笔 trade 记录（含一次可能的50%保盈卖出）。"""

    n = int(len(close))
    if n == 0:
        return []

    trades: List[Dict[str, object]] = []

    in_pos = False
    shares = 0.0
    buy_price = 0.0  # 含滑点
    buy_cost = 0.0  # 含买入手续费
    proceeds = 0.0  # 净卖出收入
    profit_triggered = False
    entry_i = -1

    net_sell_mult = float(1.0 - commission_rate - stamp_duty_rate)

    for i in range(n):
        c = float(close[i]) if np.isfinite(close[i]) else math.nan
        if not in_pos:
            if bool(buy_signal[i]) and np.isfinite(c) and c > 0:
                buy_px = c * (1.0 + float(slippage))
                buy_price = float(buy_px)
                buy_cost = float(buy_px) * (1.0 + float(commission_rate))  # 以1股为基准
                proceeds = 0.0
                shares = 1.0
                profit_triggered = False
                entry_i = int(i)
                in_pos = True
            continue

        # in_pos
        if not np.isfinite(c) or c <= 0:
            continue

        h = float(high[i]) if np.isfinite(high[i]) else c
        ma = float(ma30[i]) if np.isfinite(ma30[i]) else math.nan
        mom = float(momentum_stop[i]) if np.isfinite(momentum_stop[i]) else math.nan

        if not profit_triggered:
            if np.isfinite(ma) and ma > 0:
                profit_price = max(2.0 * buy_price - ma * 0.98, buy_price * 1.01)
            else:
                profit_price = buy_price * 1.02

            if h >= profit_price:
                sell_px = c * (1.0 - float(slippage))
                proceeds += 0.5 * sell_px * net_sell_mult
                shares -= 0.5
                profit_triggered = True
                continue

            if np.isfinite(mom) and c < mom:
                sell_px = c * (1.0 - float(slippage))
                proceeds += shares * sell_px * net_sell_mult
                tr = (proceeds - buy_cost) / buy_cost if buy_cost > 0 else 0.0
                exit_i = int(i)
                trades.append(
                    {
                        "entry_date": _dt64_to_date_str(dates[entry_i]),
                        "exit_date": _dt64_to_date_str(dates[exit_i]),
                        "return": float(tr),
                        "profit_triggered": bool(profit_triggered),
                        "holding_bars": int(exit_i - entry_i + 1) if entry_i >= 0 else 0,
                        "exit_type": "stop_loss",
                    }
                )
                in_pos = False
                shares = 0.0
                continue

        else:
            if np.isfinite(ma) and ma > 0 and c < ma * 0.98:
                sell_px = c * (1.0 - float(slippage))
                proceeds += shares * sell_px * net_sell_mult
                tr = (proceeds - buy_cost) / buy_cost if buy_cost > 0 else 0.0
                exit_i = int(i)
                trades.append(
                    {
                        "entry_date": _dt64_to_date_str(dates[entry_i]),
                        "exit_date": _dt64_to_date_str(dates[exit_i]),
                        "return": float(tr),
                        "profit_triggered": bool(profit_triggered),
                        "holding_bars": int(exit_i - entry_i + 1) if entry_i >= 0 else 0,
                        "exit_type": "trailing_stop",
                    }
                )
                in_pos = False
                shares = 0.0
                continue

    if in_pos and shares > 0:
        last_i = _last_finite_index(close)
        if last_i is not None:
            last_c = float(close[last_i])
            if np.isfinite(last_c) and last_c > 0:
                sell_px = float(last_c) * (1.0 - float(slippage))
                proceeds += shares * sell_px * net_sell_mult
                tr = (proceeds - buy_cost) / buy_cost if buy_cost > 0 else 0.0
                exit_i = int(last_i)
                trades.append(
                    {
                        "entry_date": _dt64_to_date_str(dates[entry_i]),
                        "exit_date": _dt64_to_date_str(dates[exit_i]),
                        "return": float(tr),
                        "profit_triggered": bool(profit_triggered),
                        "holding_bars": int(exit_i - entry_i + 1) if entry_i >= 0 else 0,
                        "exit_type": "force_close",
                    }
                )

    return trades


def compute_trade_returns_startup_ma30(
    *,
    dates: np.ndarray,
    close: np.ndarray,
    high: np.ndarray,
    ma30: np.ndarray,
    momentum_stop: np.ndarray,
    buy_signal: np.ndarray,
    commission_rate: float,
    slippage: float,
    stamp_duty_rate: float,
) -> List[float]:
    trades = compute_trades_startup_ma30(
        dates=dates,
        close=close,
        high=high,
        ma30=ma30,
        momentum_stop=momentum_stop,
        buy_signal=buy_signal,
        commission_rate=commission_rate,
        slippage=slippage,
        stamp_duty_rate=stamp_duty_rate,
    )
    return [float(t.get("return", 0.0) or 0.0) for t in trades]


def compute_trade_stats(trade_returns: List[float]) -> Dict[str, float]:
    n = int(len(trade_returns))
    if n == 0:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "payoff": 0.0,
            "expectancy": 0.0,
        }

    arr = np.asarray(trade_returns, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr < 0]

    win_n = int(len(wins))
    loss_n = int(len(losses))

    win_rate = float(win_n / n) if n > 0 else 0.0
    avg_win = float(wins.mean()) if win_n > 0 else 0.0
    avg_loss = float(np.abs(losses).mean()) if loss_n > 0 else 0.0

    payoff = float(avg_win / avg_loss) if avg_loss > 0 else 0.0
    expectancy = float(win_rate * avg_win - (1.0 - win_rate) * avg_loss)

    return {
        "trades": int(n),
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff": payoff,
        "expectancy": expectancy,
    }


def _mean_ci95(arr: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (mean, std, ci_low, ci_high) using normal approx on mean."""
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        return 0.0, float("nan"), float("nan"), float("nan")
    mean = float(arr.mean())
    if n < 2:
        return mean, float("nan"), float("nan"), float("nan")
    std = float(arr.std(ddof=1))
    se = std / math.sqrt(n) if np.isfinite(std) else float("nan")
    if not np.isfinite(se):
        return mean, std, float("nan"), float("nan")
    z = 1.96
    return mean, std, float(mean - z * se), float(mean + z * se)


def build_industry_breakdown(
    trades_df: pd.DataFrame,
    *,
    min_trades_for_bucket: int = 100,
) -> pd.DataFrame:
    if trades_df is None or trades_df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, object]] = []
    for industry, g in trades_df.groupby("industry"):
        rets = pd.to_numeric(g["return"], errors="coerce").to_numpy(dtype=float)
        rets = rets[np.isfinite(rets)]
        stats = compute_trade_stats(rets.tolist())
        mean_ret, std_ret, ci_low, ci_high = _mean_ci95(rets)

        n = int(stats.get("trades", 0) or 0)
        if n < int(min_trades_for_bucket):
            bucket = "不好说"
            bucket_reason = f"样本不足<{int(min_trades_for_bucket)}"
        else:
            if np.isfinite(ci_low) and ci_low > 0:
                bucket = "盈利"
                bucket_reason = "均值CI95%>0"
            elif np.isfinite(ci_high) and ci_high < 0:
                bucket = "亏损"
                bucket_reason = "均值CI95%<0"
            else:
                bucket = "不好说"
                bucket_reason = "均值CI95%跨0"

        rows.append(
            {
                "industry": industry,
                "stocks": int(g["code"].nunique()) if "code" in g.columns else 0,
                **stats,
                "mean_return": float(mean_ret),
                "std_return": float(std_ret) if np.isfinite(std_ret) else np.nan,
                "ci95_low": float(ci_low) if np.isfinite(ci_low) else np.nan,
                "ci95_high": float(ci_high) if np.isfinite(ci_high) else np.nan,
                "bucket": bucket,
                "bucket_reason": bucket_reason,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["bucket"] = out["bucket"].astype(str)
    out = out.sort_values(["bucket", "expectancy"], ascending=[True, False]).reset_index(drop=True)
    return out


def build_mainline_industry_dates(
    ms: pd.DataFrame,
    *,
    top_n: int,
    trend_amount_threshold: float,
    trend_amount_threshold_pct_market: float = 0.0,
) -> Dict[str, np.ndarray]:
    ms = ms.copy()
    ms["date"] = pd.to_datetime(ms["date"])
    ms = ms.sort_values("date")

    ind_to_dates: Dict[str, List[np.datetime64]] = defaultdict(list)
    for _, row in ms.iterrows():
        date = pd.to_datetime(row["date"]).to_datetime64()
        industry_amounts = row.get("industry_amounts", {})
        if not isinstance(industry_amounts, dict) or not industry_amounts:
            continue

        pct_market = float(trend_amount_threshold_pct_market or 0.0)
        if pct_market > 0:
            total_amounts = row.get("industry_total_amounts", {})
            if isinstance(total_amounts, dict) and total_amounts:
                try:
                    total_vals = np.asarray(list(total_amounts.values()), dtype=float)
                    total_vals = total_vals[np.isfinite(total_vals)]
                    market_total_amount = float(total_vals.sum()) if len(total_vals) else math.nan
                except Exception:
                    market_total_amount = math.nan
            else:
                market_total_amount = math.nan

            if np.isfinite(market_total_amount) and market_total_amount > 0:
                threshold = market_total_amount * pct_market
            else:
                threshold = float(trend_amount_threshold)
        else:
            threshold = float(trend_amount_threshold)

        for rank, (industry, amount) in enumerate(industry_amounts.items(), start=1):
            if rank > int(top_n):
                break
            try:
                amt = float(amount)
            except Exception:
                continue
            if not np.isfinite(amt):
                continue
            if amt >= float(threshold):
                ind_to_dates[str(industry)].append(date)

    return {k: np.array(v, dtype="datetime64[ns]") for k, v in ind_to_dates.items()}


def build_macro_allow_series(
    ms_dates: pd.DatetimeIndex,
    *,
    ratio_path: Path,
    kama_path: Path,
    slope_days: int,
    allow_regimes: Tuple[str, ...],
) -> pd.Series:
    ratio = _load_series(ratio_path)
    kama = _load_series(kama_path)
    regime = build_macro_4state_series(ratio=ratio, kama=kama, slope_days=int(slope_days))
    regime = regime.reindex(ms_dates).ffill().fillna(MACRO_WINTER)
    allow = regime.isin(set(allow_regimes))
    allow.name = "macro_allow"
    return allow.astype(bool)


def build_macro_feature_df(
    ms_dates: pd.DatetimeIndex,
    *,
    ratio_path: Path,
    kama_path: Path,
    slope_days: int,
) -> pd.DataFrame:
    ratio = _load_series(ratio_path).reindex(ms_dates).ffill()
    kama = _load_series(kama_path).reindex(ms_dates).ffill()
    regime = build_macro_4state_series(ratio=ratio, kama=kama, slope_days=int(slope_days))
    regime = regime.reindex(ms_dates).ffill().fillna(MACRO_WINTER)

    spread = (ratio - kama).astype(float)
    slope = kama.diff(int(slope_days)).astype(float)
    out = pd.DataFrame(
        {
            "tlr_ratio": ratio.astype(float),
            "tlr_kama": kama.astype(float),
            "tlr_spread": spread,
            "tlr_kama_slope": slope,
            "macro_regime": regime.astype(object),
        }
    )
    return out


# ---- multiprocessing globals ----
_G_PROCESSED_DIR: Optional[Path] = None
_G_CODE_TO_INDUSTRY: Optional[Dict[str, str]] = None
_G_INDUSTRY_ALLOWED_DATES: Optional[Dict[str, np.ndarray]] = None
_G_MACRO_ALLOW: Optional[pd.Series] = None
_G_START_TS: Optional[pd.Timestamp] = None
_G_END_TS: Optional[pd.Timestamp] = None
_G_COMMISSION: float = 0.0003
_G_SLIPPAGE: float = 0.001
_G_STAMP: float = 0.001


def _init_worker(
    processed_dir: str,
    code_to_industry: Dict[str, str],
    industry_allowed_dates: Dict[str, np.ndarray],
    macro_allow: pd.Series,
    start_date: str,
    end_date: str,
    commission_rate: float,
    slippage: float,
    stamp_duty_rate: float,
) -> None:
    global _G_PROCESSED_DIR, _G_CODE_TO_INDUSTRY, _G_INDUSTRY_ALLOWED_DATES, _G_MACRO_ALLOW
    global _G_START_TS, _G_END_TS, _G_COMMISSION, _G_SLIPPAGE, _G_STAMP

    _G_PROCESSED_DIR = Path(processed_dir)
    _G_CODE_TO_INDUSTRY = code_to_industry
    _G_INDUSTRY_ALLOWED_DATES = industry_allowed_dates
    _G_MACRO_ALLOW = macro_allow
    _G_START_TS = pd.to_datetime(start_date)
    _G_END_TS = pd.to_datetime(end_date)
    _G_COMMISSION = float(commission_rate)
    _G_SLIPPAGE = float(slippage)
    _G_STAMP = float(stamp_duty_rate)


def _process_one_stock(code6: str) -> Dict[str, object]:
    code6 = str(code6).zfill(6)

    processed_dir = _G_PROCESSED_DIR
    code_to_industry = _G_CODE_TO_INDUSTRY or {}
    industry_allowed_dates = _G_INDUSTRY_ALLOWED_DATES or {}
    macro_allow = _G_MACRO_ALLOW

    if processed_dir is None or macro_allow is None:
        return {"code": code6, "status": "error", "reason": "worker not initialized"}

    path = processed_dir / f"{code6}_daily.pkl"
    if not path.exists():
        return {"code": code6, "status": "skip", "reason": "missing_file"}

    try:
        df = pd.read_pickle(path)
    except Exception as e:
        return {"code": code6, "status": "skip", "reason": f"read_fail:{type(e).__name__}"}

    if df is None or df.empty:
        return {"code": code6, "status": "skip", "reason": "empty_df"}

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce")
    df = df.sort_index()

    start_ts = _G_START_TS
    end_ts = _G_END_TS
    if start_ts is not None and end_ts is not None:
        df = df.loc[(df.index >= start_ts) & (df.index <= end_ts)]
    if df.empty:
        return {"code": code6, "status": "skip", "reason": "no_data_in_range"}

    close_col = _pick_close_col(df)
    if close_col is None:
        return {"code": code6, "status": "skip", "reason": "missing_close"}

    high_col = _pick_high_col(df)
    if high_col is None:
        high_col = close_col

    need_cols = {"MA30", "BREAKTHROUGH_MOMENTUM_STOP", "启动突破信号", close_col, high_col}
    if any(c not in df.columns for c in need_cols):
        missing = [c for c in sorted(need_cols) if c not in df.columns]
        return {"code": code6, "status": "skip", "reason": f"missing_cols:{','.join(missing)}"}

    industry = code_to_industry.get(code6)
    if not industry:
        return {"code": code6, "status": "skip", "reason": "missing_industry"}

    # buy mask = startup signal & macro allow & industry mainline allow
    startup = (pd.to_numeric(df["启动突破信号"], errors="coerce").fillna(0.0) > 0).to_numpy(dtype=bool)
    macro_mask = macro_allow.reindex(df.index, fill_value=False).to_numpy(dtype=bool)
    ind_dates = industry_allowed_dates.get(industry)
    if ind_dates is None or len(ind_dates) == 0:
        return {
            "code": code6,
            "industry": industry,
            "status": "ok",
            **compute_trade_stats([]),
        }
    industry_mask = np.isin(df.index.to_numpy(dtype="datetime64[ns]"), ind_dates)
    buy_mask = startup & macro_mask & industry_mask

    close = _to_float_array(df[close_col])
    high = _to_float_array(df[high_col])
    ma30 = _to_float_array(df["MA30"])
    mom = _to_float_array(df["BREAKTHROUGH_MOMENTUM_STOP"])
    dates = df.index.to_numpy(dtype="datetime64[ns]")

    trade_records = compute_trades_startup_ma30(
        dates=dates,
        close=close,
        high=high,
        ma30=ma30,
        momentum_stop=mom,
        buy_signal=buy_mask,
        commission_rate=_G_COMMISSION,
        slippage=_G_SLIPPAGE,
        stamp_duty_rate=_G_STAMP,
    )
    trade_returns = [float(t.get("return", 0.0) or 0.0) for t in trade_records]
    stats = compute_trade_stats(trade_returns)

    return {
        "code": code6,
        "industry": industry,
        "status": "ok",
        "trade_records": trade_records,
        **stats,
    }


def _iter_stock_codes(processed_dir: Path) -> List[str]:
    codes: List[str] = []
    for p in processed_dir.glob("*_daily.pkl"):
        name = p.name
        if not name.endswith("_daily.pkl"):
            continue
        code = name[: -len("_daily.pkl")]
        if code.isdigit():
            codes.append(code.zfill(6))
    return sorted(set(codes))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start-date", type=str, default=None)
    p.add_argument("--end-date", type=str, default=None)
    p.add_argument("--slope-days", type=int, default=20)
    p.add_argument("--allow-regimes", type=str, default="spring,summer")
    p.add_argument("--top-n-industries", type=int, default=10)
    p.add_argument("--trend-amount-threshold", type=float, default=100e8)
    p.add_argument(
        "--trend-amount-threshold-pct-market",
        type=float,
        default=0.0,
        help="用当日市场总成交额(Σ行业总成交额)的比例作为阈值，例如0.005表示0.5%；>0时优先生效。",
    )
    p.add_argument("--commission-rate", type=float, default=0.0003)
    p.add_argument("--slippage", type=float, default=0.001)
    p.add_argument("--stamp-duty-rate", type=float, default=0.001)
    p.add_argument("--max-workers", type=int, default=0)
    p.add_argument("--out", type=str, default="results/startup_ma30_expectancy_all_stocks.xlsx")
    args = p.parse_args()

    data_dir = BASE_DIR / "data"
    processed_dir = data_dir / "processed"
    market_structure_path = data_dir / "market_structure" / "daily_market_structure.pkl"
    industry_map_path = data_dir / "industry" / "sw_industry_stocks.pkl"
    ratio_path = data_dir / "market_indicators" / "trend_liquidity_ratio_latest.pkl"
    kama_path = data_dir / "market_indicators" / "trend_liquidity_ratio_kama_latest.pkl"

    ms = pd.read_pickle(market_structure_path)
    ms_dates = pd.to_datetime(ms["date"]).sort_values()
    default_start = ms_dates.min().date().isoformat()
    default_end = ms_dates.max().date().isoformat()

    start_date = args.start_date or default_start
    end_date = args.end_date or default_end

    ms = ms.copy()
    ms["date"] = pd.to_datetime(ms["date"])
    ms = ms.sort_values("date")
    ms = ms.loc[(ms["date"] >= pd.to_datetime(start_date)) & (ms["date"] <= pd.to_datetime(end_date))]
    if ms.empty:
        raise SystemExit("market_structure empty in date range")

    allow_regimes = tuple([s.strip() for s in str(args.allow_regimes).split(",") if s.strip()])
    macro_allow = build_macro_allow_series(
        pd.DatetimeIndex(ms["date"].unique()).sort_values(),
        ratio_path=ratio_path,
        kama_path=kama_path,
        slope_days=int(args.slope_days),
        allow_regimes=allow_regimes,
    )

    industry_allowed_dates = build_mainline_industry_dates(
        ms,
        top_n=int(args.top_n_industries),
        trend_amount_threshold=float(args.trend_amount_threshold),
        trend_amount_threshold_pct_market=float(args.trend_amount_threshold_pct_market),
    )

    industry_df = pd.read_pickle(industry_map_path)
    industry_df = industry_df.copy()
    industry_df["代码"] = industry_df["代码"].astype(str).str.zfill(6)
    industry_df["行业"] = industry_df["行业"].astype(str)
    code_to_industry = dict(zip(industry_df["代码"], industry_df["行业"]))

    codes = _iter_stock_codes(processed_dir)
    if not codes:
        raise SystemExit(f"no stock files found in {processed_dir}")

    max_workers = int(args.max_workers)
    if max_workers <= 0:
        max_workers = min(8, os.cpu_count() or 4)

    started = time.time()
    rows: List[Dict[str, object]] = []
    trade_rows: List[Dict[str, object]] = []

    agg_trade_returns: List[float] = []

    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_worker,
        initargs=(
            str(processed_dir),
            code_to_industry,
            industry_allowed_dates,
            macro_allow,
            start_date,
            end_date,
            float(args.commission_rate),
            float(args.slippage),
            float(args.stamp_duty_rate),
        ),
    ) as ex:
        futures = {ex.submit(_process_one_stock, c): c for c in codes}
        done = 0
        for fut in as_completed(futures):
            done += 1
            res = fut.result()
            trade_records = res.pop("trade_records", None)
            rows.append(res)

            if isinstance(trade_records, list) and trade_records:
                code = str(res.get("code", "") or "")
                industry = str(res.get("industry", "") or "")
                for tr in trade_records:
                    try:
                        r = float(tr.get("return", 0.0) or 0.0)
                    except Exception:
                        r = 0.0
                    agg_trade_returns.append(r)
                    trade_rows.append(
                        {
                            "code": code,
                            "industry": industry,
                            "entry_date": tr.get("entry_date", ""),
                            "exit_date": tr.get("exit_date", ""),
                            "return": r,
                            "profit_triggered": bool(tr.get("profit_triggered", False)),
                            "holding_bars": int(tr.get("holding_bars", 0) or 0),
                            "exit_type": str(tr.get("exit_type", "") or ""),
                        }
                    )

            if done % 200 == 0 or done == len(codes):
                elapsed = time.time() - started
                rate = done / elapsed if elapsed > 0 else 0.0
                eta = (len(codes) - done) / rate if rate > 0 else 0.0
                print(f"progress: {done}/{len(codes)} ({rate:.1f} stocks/s, eta {eta/60:.1f}m)")

    per_stock = pd.DataFrame(rows)
    per_stock = per_stock.sort_values(["status", "code"]).reset_index(drop=True)

    agg_stats = compute_trade_stats(agg_trade_returns)
    total_trades = int(agg_stats.get("trades", 0) or 0)
    agg_win_rate = float(agg_stats.get("win_rate", 0.0) or 0.0)
    agg_avg_win = float(agg_stats.get("avg_win", 0.0) or 0.0)
    agg_avg_loss = float(agg_stats.get("avg_loss", 0.0) or 0.0)
    agg_payoff = float(agg_stats.get("payoff", 0.0) or 0.0)
    agg_expectancy = float(agg_stats.get("expectancy", 0.0) or 0.0)

    trades_df = pd.DataFrame(trade_rows)
    if not trades_df.empty:
        trades_df["entry_date"] = pd.to_datetime(trades_df["entry_date"], errors="coerce")
        trades_df["exit_date"] = pd.to_datetime(trades_df["exit_date"], errors="coerce")
        trades_df = trades_df.sort_values(["entry_date", "code"]).reset_index(drop=True)
        trades_df["entry_month"] = trades_df["entry_date"].dt.strftime("%Y-%m")
        trades_df["exit_month"] = trades_df["exit_date"].dt.strftime("%Y-%m")
        trades_df["entry_moy"] = trades_df["entry_date"].dt.month

        macro_features = build_macro_feature_df(
            pd.DatetimeIndex(ms["date"].unique()).sort_values(),
            ratio_path=ratio_path,
            kama_path=kama_path,
            slope_days=int(args.slope_days),
        )
        trades_df = trades_df.join(
            macro_features.rename(
                columns={
                    "tlr_ratio": "tlr_ratio_entry",
                    "tlr_kama": "tlr_kama_entry",
                    "tlr_spread": "tlr_spread_entry",
                    "tlr_kama_slope": "tlr_kama_slope_entry",
                    "macro_regime": "macro_regime_entry",
                }
            ),
            on="entry_date",
        )
        trades_df["macro_regime_entry"] = trades_df["macro_regime_entry"].fillna(MACRO_WINTER)

        def _group_stats(df: pd.DataFrame, key: str) -> pd.DataFrame:
            rows: List[Dict[str, object]] = []
            for k, g in df.groupby(key):
                stats = compute_trade_stats(g["return"].astype(float).tolist())
                rows.append({"group": k, **stats})
            out = pd.DataFrame(rows)
            if out.empty:
                return out
            return out.sort_values("group").reset_index(drop=True)

        def _group_stats_multi(df: pd.DataFrame, keys: Tuple[str, ...]) -> pd.DataFrame:
            rows: List[Dict[str, object]] = []
            for key_vals, g in df.groupby(list(keys)):
                if not isinstance(key_vals, tuple):
                    key_vals = (key_vals,)
                row: Dict[str, object] = {k: v for k, v in zip(keys, key_vals)}
                row.update(compute_trade_stats(g["return"].astype(float).tolist()))
                rows.append(row)
            out = pd.DataFrame(rows)
            if out.empty:
                return out
            return out.sort_values(list(keys)).reset_index(drop=True)

        by_entry_month = _group_stats(trades_df.dropna(subset=["entry_month"]), "entry_month")
        by_exit_month = _group_stats(trades_df.dropna(subset=["exit_month"]), "exit_month")
        by_entry_moy = _group_stats(trades_df.dropna(subset=["entry_moy"]), "entry_moy")
        by_entry_regime = _group_stats(trades_df.dropna(subset=["macro_regime_entry"]), "macro_regime_entry")
        by_entry_month_regime = _group_stats_multi(
            trades_df.dropna(subset=["entry_month", "macro_regime_entry"]),
            ("entry_month", "macro_regime_entry"),
        )
        by_industry = build_industry_breakdown(trades_df, min_trades_for_bucket=100)
    else:
        by_entry_month = pd.DataFrame()
        by_exit_month = pd.DataFrame()
        by_entry_moy = pd.DataFrame()
        by_entry_regime = pd.DataFrame()
        by_entry_month_regime = pd.DataFrame()
        by_industry = pd.DataFrame()

    summary = pd.DataFrame(
        [
            {
                "start_date": start_date,
                "end_date": end_date,
                "allow_regimes": ",".join(allow_regimes),
                "top_n_industries": int(args.top_n_industries),
                "trend_amount_threshold": float(args.trend_amount_threshold),
                "trend_amount_threshold_pct_market": float(args.trend_amount_threshold_pct_market),
                "commission_rate": float(args.commission_rate),
                "slippage": float(args.slippage),
                "stamp_duty_rate": float(args.stamp_duty_rate),
                "stocks_total": int(len(codes)),
                "stocks_ok": int((per_stock["status"] == "ok").sum()) if "status" in per_stock.columns else 0,
                "stocks_with_trades": int(((per_stock["status"] == "ok") & (per_stock["trades"] > 0)).sum())
                if "trades" in per_stock.columns
                else 0,
                "trades_total": int(total_trades),
                "win_rate": float(agg_win_rate),
                "avg_win": float(agg_avg_win),
                "avg_loss": float(agg_avg_loss),
                "payoff": float(agg_payoff),
                "expectancy": float(agg_expectancy),
            }
        ]
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path) as writer:
        summary.to_excel(writer, index=False, sheet_name="summary")
        per_stock.to_excel(writer, index=False, sheet_name="per_stock")
        trades_df.to_excel(writer, index=False, sheet_name="trades")
        by_entry_month.to_excel(writer, index=False, sheet_name="by_entry_month")
        by_exit_month.to_excel(writer, index=False, sheet_name="by_exit_month")
        by_entry_moy.to_excel(writer, index=False, sheet_name="by_entry_moy")
        by_entry_regime.to_excel(writer, index=False, sheet_name="by_entry_regime")
        by_entry_month_regime.to_excel(writer, index=False, sheet_name="by_entry_month_regime")
        by_industry.to_excel(writer, index=False, sheet_name="by_industry")

    elapsed = time.time() - started
    print(f"saved: {out_path} ({elapsed/60:.1f}m)")
    print(
        "aggregate:",
        f"trades={total_trades}",
        f"win_rate={agg_win_rate:.2%}",
        f"payoff={agg_payoff:.2f}",
        f"expectancy={agg_expectancy:.4f}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
