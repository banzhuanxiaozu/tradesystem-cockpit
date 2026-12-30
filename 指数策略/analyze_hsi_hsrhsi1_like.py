#!/usr/bin/env python3
# coding: utf-8
"""
在恒生指数(HSI)上做一个「HSRHSI1 (HSI 20%)」风格的风险控制指数回测（日频）。

核心逻辑（按 Strategy Index Methodology General Guide 第8章）：
- 资产：HSI（这里用 TuShare 的 price index close 近似；非 Net Total Return） + 现金（3M HIBOR）
- 目标：年化波动率 target_vol（默认 20%）
- 暴露：E_t = clip(target_vol / sigma_hat_{t-d}, floor, cap)，其中 realized vol 采用双EWMA并取 Max
- 指数递推：RAI_t = RAI_{t-1} * (1 + E_t * (UI_t/UI_{t-1}-1) + (1-E_t) * IR_{t-1} * D/365)

数据：
- HSI：需要先运行 hkdata/fetch_tushare_global_index_daily.py 生成
    hkdata/processed/HSI_index_global_daily.pkl
- 3M HIBOR：
  - TuShare `hibor` 仅到 2020-06-24
  - 2020-06-24 之后使用 HKAB 公布的 HKD Interest Settlement Rates 接口补齐（按需抓取并缓存）

输出：
- 策略净值、KAMA（默认 period=10）、总收益、CAGR、最大回撤
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    import requests
except ImportError as exc:  # pragma: no cover
    raise SystemExit("未安装 requests，请先执行 `pip install requests`.") from exc

try:
    import tushare as ts
except ImportError as exc:  # pragma: no cover
    raise SystemExit("未安装 tushare，请先执行 `pip install tushare`.") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from 总量策略.utils.market_indicators import MarketIndicators  # noqa: E402


HSI_PKL = Path("hkdata/processed/HSI_index_global_daily.pkl")
HIBOR_CACHE_PKL = Path("hkdata/processed/HIBOR_3M_daily.pkl")
TOKEN_FILE = PROJECT_ROOT / ".tushare_token"


@dataclass(frozen=True)
class StrategyStats:
    start: pd.Timestamp
    end: pd.Timestamp
    total_return: float
    cagr: float
    max_drawdown: float
    kama_last: float
    nav_last: float


def _normalize_date(value: str) -> pd.Timestamp:
    cleaned = value.strip().replace("-", "")
    if len(cleaned) != 8 or not cleaned.isdigit():
        raise ValueError(f"日期格式错误: {value}，请使用 YYYYMMDD。")
    return pd.to_datetime(cleaned, format="%Y%m%d")


def _annual_return(total_return: float, *, start: pd.Timestamp, end: pd.Timestamp) -> float:
    if total_return <= -1:
        return float("nan")
    if start >= end:
        return 0.0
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


def load_token(passed: Optional[str]) -> str:
    if passed:
        return passed.strip()
    env = os.getenv("TUSHARE_TOKEN")
    if env:
        return env.strip()
    if TOKEN_FILE.exists():
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
        if token:
            return token
    raise SystemExit("未找到 Tushare token，请通过 --token 或环境变量/根目录 .tushare_token 提供。")


def load_hsi_daily() -> pd.DataFrame:
    if not HSI_PKL.exists():
        raise FileNotFoundError(f"缺少数据文件: {HSI_PKL}（先运行 hkdata/fetch_tushare_global_index_daily.py）")

    df = pd.read_pickle(HSI_PKL).reset_index().rename(columns={"日期": "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")

    if "收盘" not in df.columns:
        raise ValueError("HSI 数据缺少列: 收盘")
    df["close"] = pd.to_numeric(df["收盘"], errors="coerce")
    df = df.dropna(subset=["close"])

    return df[["date", "close"]].reset_index(drop=True)


def _fetch_tushare_hibor_3m(token: str) -> pd.Series:
    ts.set_token(token)
    pro = ts.pro_api()
    df = pro.query("hibor", start_date="20000101", end_date=datetime.now().strftime("%Y%m%d"))
    df = pd.DataFrame(df)
    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    df["3m"] = pd.to_numeric(df.get("3m"), errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    s = df.set_index("date")["3m"].astype(float)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _fetch_hkab_hibor_3m_for_date(dt: pd.Timestamp, *, timeout: float = 20.0, max_retries: int = 3) -> float | None:
    thread_local = _fetch_hkab_hibor_3m_for_date.__dict__.setdefault("_thread_local", threading.local())

    def get_session() -> requests.Session:
        session = getattr(thread_local, "session", None)
        if session is None:
            session = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
            session.mount("https://", adapter)
            session.headers.update(
                {
                    "User-Agent": "Mozilla/5.0 (compatible; tradesystem/1.0; +https://www.hkab.org.hk)",
                    "Accept": "application/json,text/plain,*/*",
                }
            )
            thread_local.session = session
        return session

    url = "https://www.hkab.org.hk/api/hibor"
    params = {"year": int(dt.year), "month": f"{int(dt.month):02d}", "day": f"{int(dt.day):02d}"}
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            session = get_session()
            # timeout 可以是 float 或 (connect, read)
            effective_timeout = timeout if isinstance(timeout, tuple) else (5.0, float(timeout))
            resp = session.get(url, params=params, timeout=effective_timeout)
            resp.raise_for_status()
            payload = resp.json()
            year = payload.get("year")
            month = payload.get("month")
            day = payload.get("day")

            # API 在超出可用日期范围时会返回“当前”数据，这里必须校验回传日期
            if year is None or month is None or day is None:
                return None
            if int(year) != int(dt.year) or int(month) != int(dt.month) or int(day) != int(dt.day):
                return None
            if payload.get("isHoliday") is True:
                return None

            value = payload.get("3 Months")
            if value is None:
                return None
            return float(value)
        except Exception as exc:  # pragma: no cover
            last_exc = exc
            if attempt < max_retries:
                time.sleep(0.4 * attempt)
                continue
            raise RuntimeError(f"HKAB HIBOR 拉取失败: {dt.date()}") from last_exc
    return None


def _ensure_hibor_3m(
    *,
    needed_dates: pd.DatetimeIndex,
    token: str,
    workers: int,
    force_refresh: bool,
) -> pd.Series:
    cached = pd.Series(dtype=float)
    if HIBOR_CACHE_PKL.exists() and not force_refresh:
        try:
            cached_df = pd.read_pickle(HIBOR_CACHE_PKL)
            if isinstance(cached_df, pd.DataFrame) and "hibor_3m" in cached_df.columns:
                cached = cached_df["hibor_3m"].copy()
            elif isinstance(cached_df, pd.Series):
                cached = cached_df.copy()
        except Exception:
            cached = pd.Series(dtype=float)

    cached.index = pd.to_datetime(cached.index, errors="coerce")
    cached = cached[~cached.index.isna()]
    cached = cached[~cached.index.duplicated(keep="last")].sort_index()

    needed_dates = pd.to_datetime(needed_dates).sort_values()
    missing = needed_dates.difference(cached.index)
    if missing.empty:
        return cached.reindex(needed_dates)

    # 先用 TuShare 一次性补齐（能拿到的 2002-12-02~2020-06-24）
    tushare_series = _fetch_tushare_hibor_3m(token)
    if not tushare_series.empty:
        fillable = missing.intersection(tushare_series.index)
        if not fillable.empty:
            cached = pd.concat([cached, tushare_series.reindex(fillable)]).sort_index()
            cached = cached[~cached.index.duplicated(keep="last")]
            missing = needed_dates.difference(cached.index)

    if missing.empty:
        _save_hibor_cache(cached)
        return cached.reindex(needed_dates)

    # 再用 HKAB API 按需补齐（主要是 2020-06-24 之后）
    missing_list = [pd.Timestamp(x) for x in missing]
    results: dict[pd.Timestamp, float] = {}
    if workers < 1:
        workers = 1
    with ThreadPoolExecutor(max_workers=workers) as ex:
        future_map = {ex.submit(_fetch_hkab_hibor_3m_for_date, dt): dt for dt in missing_list}
        done = 0
        total = len(future_map)
        for fut in as_completed(future_map):
            dt = future_map[fut]
            val = fut.result()
            done += 1
            if val is not None:
                results[dt] = float(val)
            if done % 100 == 0 or done == total:
                print(f"[hibor] HKAB 补齐进度: {done}/{total}")

    # 将“缺失但无法取到”的日期也写入 NaN，避免每次运行都重复请求（后续会在使用端 ffill/bfill）
    hk_series = pd.Series(index=pd.DatetimeIndex(missing_list), dtype=float)
    for dt, val in results.items():
        hk_series.loc[pd.Timestamp(dt)] = float(val)

    cached = pd.concat([cached, hk_series]).sort_index()
    cached = cached[~cached.index.duplicated(keep="last")]
    _save_hibor_cache(cached)

    return cached.reindex(needed_dates)


def _save_hibor_cache(series: pd.Series) -> None:
    HIBOR_CACHE_PKL.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"hibor_3m": series.sort_index().astype(float)})
    df.index.name = "date"
    df.to_pickle(HIBOR_CACHE_PKL)


def build_hsrhsi1_like_nav(
    *,
    hsi_close: pd.Series,
    hibor_3m_pct: pd.Series,
    target_vol: float,
    d_lag: int,
    floor: float,
    cap: float,
    lambda_s: float,
    lambda_l: float,
    annualization_days: int,
    var_init_window: int,
    var_base_date: pd.Timestamp,
) -> pd.DataFrame:
    close_all = hsi_close.astype(float).dropna()
    if close_all.empty:
        return pd.DataFrame()

    # Realized Volatility：双EWMA方差并取 Max；使用 ln(UI_t/UI_{t-1}) 的平方
    log_ret_all = np.log(close_all / close_all.shift(1))
    log_ret_sq_all = (log_ret_all.replace([np.inf, -np.inf], np.nan).fillna(0.0) ** 2).astype(float)

    def compute_ewma_var(x: pd.Series, *, lam: float, init_window: int, base_date: pd.Timestamp) -> pd.Series:
        lam = float(lam)
        init_window = int(init_window)
        if init_window < 1:
            raise ValueError("init_window 必须 >= 1")
        values = x.to_numpy(dtype=float)
        n = len(values)
        out = np.full(n, np.nan, dtype=float)
        if n < init_window + 1:
            return pd.Series(out, index=x.index, dtype=float)

        weights = (lam ** np.arange(0, init_window, dtype=float)).astype(float)
        denom = float(weights.sum()) if weights.size > 0 else float("nan")

        # 指数方法论的“0”默认为 base_date（HSRHSI1: 2000-06-01）
        x_index = pd.DatetimeIndex(x.index)
        base_date = pd.to_datetime(base_date)
        base_pos = int(x_index.searchsorted(base_date))
        if base_pos >= n:
            base_pos = n - 1
        start = max(base_pos, init_window)  # 确保有足够历史用于初始方差

        window_vals = values[start - init_window + 1 : start + 1][::-1]  # x[start], x[start-1], ..., x[start-99]
        if window_vals.size != init_window or denom <= 0 or not np.isfinite(denom):
            out[start] = np.nan
        else:
            out[start] = float(np.nansum(weights * window_vals) / denom)

        for i in range(start + 1, n):
            prev = out[i - 1]
            xi = values[i]
            if not np.isfinite(prev):
                out[i] = prev
                continue
            out[i] = lam * prev + (1.0 - lam) * (0.0 if not np.isfinite(xi) else float(xi))

        return pd.Series(out, index=x.index, dtype=float)

    var_s = compute_ewma_var(log_ret_sq_all, lam=lambda_s, init_window=var_init_window, base_date=var_base_date)
    var_l = compute_ewma_var(log_ret_sq_all, lam=lambda_l, init_window=var_init_window, base_date=var_base_date)
    sigma_s = np.sqrt(float(annualization_days) * var_s)
    sigma_l = np.sqrt(float(annualization_days) * var_l)
    sigma_hat = pd.concat([sigma_s.rename("S"), sigma_l.rename("L")], axis=1).max(axis=1).rename("realized_vol")

    sigma_lag = sigma_hat.shift(int(d_lag))
    exposure = (float(target_vol) / sigma_lag).replace([np.inf, -np.inf], np.nan)
    exposure = exposure.clip(lower=float(floor), upper=float(cap)).fillna(float(cap))

    # 将 exposure/vol 对齐到 close 的日期索引
    close = close_all
    ret_hsi = close.pct_change()
    exposure = exposure.reindex(close.index).ffill()
    sigma_hat = sigma_hat.reindex(close.index)

    hibor = hibor_3m_pct.reindex(close.index).astype(float).ffill().bfill()

    # 现金腿：IR_{t-1} * Act(t,t-1) / 365
    dates = pd.DatetimeIndex(close.index)
    day_count = dates.to_series().diff().dt.days.reindex(dates).fillna(0.0).astype(float)
    ir_prev = hibor.shift(1).ffill().bfill() / 100.0
    cash_r = ir_prev * (day_count / 365.0)

    strat_ret = exposure * ret_hsi.fillna(0.0) + (1.0 - exposure) * cash_r.fillna(0.0)
    nav = (1.0 + strat_ret).cumprod().astype(float)

    out = pd.DataFrame(
        {
            "close": close,
            "ret_hsi": ret_hsi,
            "hibor_3m": hibor,
            "day_count": day_count,
            "cash_ret": cash_r,
            "realized_vol": sigma_hat,
            "exposure": exposure,
            "strategy_ret": strat_ret,
            "nav": nav,
        }
    )
    return out


def calc_stats(nav: pd.Series, *, kama_period: int, kama_fast: float, kama_slow: float) -> StrategyStats:
    nav = nav.dropna()
    if nav.empty:
        raise ValueError("nav 为空")
    start = pd.Timestamp(nav.index.min())
    end = pd.Timestamp(nav.index.max())
    total_ret = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
    cagr = float(_annual_return(total_ret, start=start, end=end))
    mdd = float(_max_drawdown(nav.astype(float)))

    kama = MarketIndicators.calculate_kama(nav.astype(float), period=int(kama_period), fast_sc=float(kama_fast), slow_sc=float(kama_slow))
    kama_last = float(kama.dropna().iloc[-1]) if not kama.dropna().empty else float("nan")
    nav_last = float(nav.iloc[-1])

    return StrategyStats(start=start, end=end, total_return=total_ret, cagr=cagr, max_drawdown=mdd, kama_last=kama_last, nav_last=nav_last)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="HSI 上回测 HSRHSI1-like 风险控制指数（日频）")
    ap.add_argument("--start", default="20021202", help="开始日期 YYYYMMDD（默认 20021202）")
    ap.add_argument("--end", default="", help="结束日期 YYYYMMDD（默认用 HSI 最新）")
    ap.add_argument("--sub-start", default="20180101", help="额外输出子区间（默认 20180101）")
    ap.add_argument("--target-vol", type=float, default=0.20, help="目标年化波动（默认 0.20）")
    ap.add_argument("--d-lag", type=int, default=2, help="波动率滞后天数 d（默认 2，见方法论）")
    ap.add_argument("--floor", type=float, default=0.10, help="HSI 权重下限（默认 0.10）")
    ap.add_argument("--cap", type=float, default=1.00, help="HSI 权重上限（默认 1.00）")
    ap.add_argument("--lambda-s", type=float, default=0.95, help="短期EWMA衰减因子 λS（默认 0.95）")
    ap.add_argument("--lambda-l", type=float, default=0.99, help="长期EWMA衰减因子 λL（默认 0.99）")
    ap.add_argument("--annualization-days", type=int, default=246, help="年化天数（默认 246，见方法论）")
    ap.add_argument("--var-init-window", type=int, default=100, help="初始方差回看窗口（默认 100，见方法论）")
    ap.add_argument("--var-base-date", default="20000601", help="方差初始化基准日 YYYYMMDD（默认 20000601）")
    ap.add_argument("--kama-period", type=int, default=10, help="KAMA period（默认 10）")
    ap.add_argument("--kama-fast", type=float, default=2.0, help="KAMA fast_sc（默认 2，对应 2日EMA）")
    ap.add_argument("--kama-slow", type=float, default=30.0, help="KAMA slow_sc（默认 30，对应 30日EMA）")
    ap.add_argument("--token", default="", help="覆盖 Tushare token（默认从 .tushare_token / env 读取）")
    ap.add_argument("--hibor-workers", type=int, default=8, help="HKAB HIBOR 补齐并发数（默认 8）")
    ap.add_argument("--hibor-refresh", action="store_true", help="忽略本地 hibor 缓存，强制重拉")
    return ap.parse_args(argv)


def _print_stats(title: str, stats: StrategyStats) -> None:
    print(
        f"{title}\n"
        f"  period: {stats.start.date()} ~ {stats.end.date()}\n"
        f"  total_return: {stats.total_return*100:.2f}%\n"
        f"  cagr: {stats.cagr*100:.2f}%\n"
        f"  max_drawdown: {stats.max_drawdown*100:.2f}%\n"
        f"  kama(last): {stats.kama_last:.4f} | nav(last): {stats.nav_last:.4f}\n"
    )


def main() -> int:
    args = parse_args()
    token = load_token(args.token)
    daily_all = load_hsi_daily()

    start = _normalize_date(args.start)
    end = _normalize_date(args.end) if args.end else pd.to_datetime(daily_all["date"].max())
    sub_start = _normalize_date(args.sub_start)
    var_base_date = _normalize_date(args.var_base_date)

    daily_all = daily_all[daily_all["date"] <= end].copy()
    if daily_all.empty:
        raise SystemExit("HSI 数据区间为空，请检查 --start/--end")

    daily_all = daily_all.sort_values("date").drop_duplicates("date", keep="last")
    close_all = daily_all.set_index("date")["close"]
    close_range = close_all[(close_all.index >= start) & (close_all.index <= end)]
    if close_range.empty:
        raise SystemExit("HSI 数据区间为空，请检查 --start/--end")

    needed_dates = pd.DatetimeIndex(close_range.index)

    hibor = _ensure_hibor_3m(
        needed_dates=needed_dates,
        token=token,
        workers=int(args.hibor_workers),
        force_refresh=bool(args.hibor_refresh),
    )

    bt_full = build_hsrhsi1_like_nav(
        hsi_close=close_all,
        hibor_3m_pct=hibor,
        target_vol=float(args.target_vol),
        d_lag=int(args.d_lag),
        floor=float(args.floor),
        cap=float(args.cap),
        lambda_s=float(args.lambda_s),
        lambda_l=float(args.lambda_l),
        annualization_days=int(args.annualization_days),
        var_init_window=int(args.var_init_window),
        var_base_date=var_base_date,
    )
    bt = bt_full.reindex(close_range.index)
    if not bt.empty:
        bt["nav"] = bt["nav"] / float(bt["nav"].iloc[0])

    stats_all = calc_stats(bt["nav"], kama_period=int(args.kama_period), kama_fast=float(args.kama_fast), kama_slow=float(args.kama_slow))
    _print_stats(
        f"HSRHSI1-like (target vol {args.target_vol:.0%}, d={args.d_lag}, λS={args.lambda_s}, λL={args.lambda_l}, floor={args.floor:.0%}, cap={args.cap:.0%})",
        stats_all,
    )

    bt_sub = bt[bt.index >= sub_start]
    if not bt_sub.empty:
        stats_sub = calc_stats(
            bt_sub["nav"], kama_period=int(args.kama_period), kama_fast=float(args.kama_fast), kama_slow=float(args.kama_slow)
        )
        _print_stats(f"HSRHSI1-like 子区间（{sub_start.date()}+）", stats_sub)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
