#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
组合回测：趋势流动性比例×KAMA（四态） + 市场结构主线(Top10且趋势流动性>=100亿)
        + 启动突破 + MA30（单股执行逻辑） + 最大持仓N只（默认100）

设计目标（对齐用户策略直觉）：
1) 宏观：用 ratio 与其 KAMA 的相对位置与斜率划分四态（不使用 compass/hmm）。
2) 行业：支持两种口径
   - 绝对阈值：趋势流动性>=100亿 → 行业具备“贝塔”；TopN → 市场关注点；越靠前越关注。
   - 相对阈值：行业趋势成交额 / 全市场总成交额 >= p（与市场总量联动）。
3) 个股：只在满足(宏观允许开仓 & 行业主线过滤)时，对当日触发“启动突破信号”的个股，
         以“成交额更大 + 行业拥挤度更低”为优先，填满最多N个持仓。
4) 出场：沿用 multi_stock_backtest_ui.py 的“启动突破+MA30”单股风控/止盈逻辑（不做宏观强平）。

新增（用于组合选股约束）：
- 全市场成交额排名门槛：仅考虑 AMOUNT_RANK <= K（例如 300）
- 行业内成交额TopK：在“全市场TopK集合”里，每个行业仅保留成交额TopN（例如 5）
- 单行业最大持仓：默认最多2只
- 不做满仓替换：只有空仓位才开新仓
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

# 兼容 numpy 2.x pickle 在 numpy 1.x 环境下的加载
from utils.numpy_pickle_compat import install_numpy_pickle_compat

install_numpy_pickle_compat()


MACRO_SPRING = "spring"  # spread<=0 & slope>0
MACRO_SUMMER = "summer"  # spread>0  & slope>0
MACRO_AUTUMN = "autumn"  # spread>0  & slope<=0
MACRO_WINTER = "winter"  # spread<=0 & slope<=0


@dataclass
class Position:
    code: str
    industry: str
    shares: int
    buy_date: pd.Timestamp
    buy_price: float
    profit_guarantee_triggered: bool = False
    reached_top_amount_rank: bool = False  # 持仓期间是否曾进入全市场成交额TopN（用于豁免流动性动量退出）


@dataclass
class Trade:
    date: pd.Timestamp
    code: str
    action: str  # buy/sell
    shares: int
    price: float
    reason: str
    industry: str
    industry_rank: int
    industry_crowding: float
    stock_amount: float
    cash_after: float
    equity_after: float


class StockDataCache:
    def __init__(self, processed_dir: Path, *, max_items: int = 256):
        self.processed_dir = processed_dir
        self.max_items = int(max_items)
        self._cache: Dict[str, pd.DataFrame] = {}
        self._lru: List[str] = []

    def get(self, code: str) -> Optional[pd.DataFrame]:
        code6 = str(code).zfill(6)
        if code6 in self._cache:
            self._touch(code6)
            return self._cache[code6]

        path = self.processed_dir / f"{code6}_daily.pkl"
        if not path.exists():
            return None

        try:
            df = pd.read_pickle(path)
        except Exception:
            return None

        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, errors="coerce")
        df = df.sort_index()

        # 仅保留回测所需列，降低内存占用（注意：read_pickle 仍会读入全量列，这里只做驻留裁剪）
        keep_cols = [
            "收盘",
            "收盘价",
            "close",
            "最高",
            "最高价",
            "high",
            "MA30",
            "BREAKTHROUGH_MOMENTUM_STOP",
            "启动突破信号",
            "成交额",
            "AMOUNT_RANK",
        ]
        cols = [c for c in keep_cols if c in df.columns]
        if cols:
            df = df.loc[:, cols].copy()

        self._cache[code6] = df
        self._lru.append(code6)
        self._evict_if_needed()
        return df

    def _touch(self, code6: str) -> None:
        try:
            self._lru.remove(code6)
        except ValueError:
            return
        self._lru.append(code6)

    def _evict_if_needed(self) -> None:
        while self.max_items > 0 and len(self._lru) > self.max_items:
            victim = self._lru.pop(0)
            self._cache.pop(victim, None)


def _load_series(path: Path) -> pd.Series:
    s = pd.read_pickle(path)
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce")
    s.index = pd.to_datetime(pd.Index(s.index), errors="coerce")
    return s.dropna().sort_index()


def build_macro_4state_series(
    *,
    ratio: pd.Series,
    kama: pd.Series,
    slope_days: int = 20,
) -> pd.Series:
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

    # 对缺失值：默认 winter（更保守）
    regime.loc[spread.isna() | slope.isna()] = MACRO_WINTER
    return regime


def _safe_float(x, default: float = 0.0) -> float:
    try:
        if x is None:
            return float(default)
        v = float(x)
        if not np.isfinite(v):
            return float(default)
        return v
    except Exception:
        return float(default)


def _get_scalar_at(s: pd.Series, date: pd.Timestamp) -> float:
    if s is None or s.empty or date not in s.index:
        return float(np.nan)
    v = s.loc[date]
    if isinstance(v, pd.Series):
        v = v.iloc[-1]
    return _safe_float(v, default=np.nan)


def _get_price_row(df: pd.DataFrame, date: pd.Timestamp) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    if date not in df.index:
        return None
    row = df.loc[date]
    # 避免 MultiIndex / 重复索引导致的 DataFrame 返回
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    return row


def _get_close(row: pd.Series) -> Optional[float]:
    if row is None:
        return None
    if "收盘" in row:
        return _safe_float(row.get("收盘"), default=np.nan)
    if "收盘价" in row:
        return _safe_float(row.get("收盘价"), default=np.nan)
    if "close" in row:
        return _safe_float(row.get("close"), default=np.nan)
    return None


def _get_high(row: pd.Series) -> Optional[float]:
    if row is None:
        return None
    if "最高" in row:
        return _safe_float(row.get("最高"), default=np.nan)
    if "最高价" in row:
        return _safe_float(row.get("最高价"), default=np.nan)
    if "high" in row:
        return _safe_float(row.get("high"), default=np.nan)
    return None


def _compute_candidate_industries(
    ms_row: pd.Series,
    *,
    trend_amount_threshold: float,
    trend_amount_threshold_pct_market: float,
    top_n: int,
) -> Dict[str, Dict[str, float]]:
    industry_amounts = ms_row.get("industry_amounts", {})
    if not isinstance(industry_amounts, dict) or not industry_amounts:
        return {}

    pct_market = float(trend_amount_threshold_pct_market or 0.0)
    if pct_market > 0:
        total_amounts = ms_row.get("industry_total_amounts", {})
        if isinstance(total_amounts, dict) and total_amounts:
            try:
                total_vals = np.asarray(list(total_amounts.values()), dtype=float)
                total_vals = total_vals[np.isfinite(total_vals)]
                market_total_amount = float(total_vals.sum()) if len(total_vals) else np.nan
            except Exception:
                market_total_amount = np.nan
        else:
            market_total_amount = np.nan

        if np.isfinite(market_total_amount) and market_total_amount > 0:
            threshold = float(market_total_amount) * pct_market
        else:
            threshold = float(trend_amount_threshold)
    else:
        market_total_amount = np.nan
        threshold = float(trend_amount_threshold)

    # 明确按成交额排序，避免 dict 顺序不稳定
    try:
        sorted_industries = sorted(industry_amounts.items(), key=lambda x: float(x[1]), reverse=True)
    except Exception:
        sorted_industries = list(industry_amounts.items())

    out: Dict[str, Dict[str, float]] = {}
    for rank, (industry, amount) in enumerate(sorted_industries, start=1):
        if rank > int(top_n):
            break
        amt = _safe_float(amount, default=0.0)
        if amt >= float(threshold):
            share = float(amt / market_total_amount) if np.isfinite(market_total_amount) and market_total_amount > 0 else np.nan
            out[str(industry)] = {
                "rank": float(rank),
                "trend_amount": float(amt),
                "market_total_amount": float(market_total_amount) if np.isfinite(market_total_amount) else np.nan,
                "share": float(share) if np.isfinite(share) else np.nan,
                "threshold": float(threshold),
            }
    return out


def _industry_attention_weight(industry_rank: int) -> float:
    r = int(industry_rank)
    if r <= 0:
        return 0.0
    if r > 10:
        return 0.0
    return float((11 - r) / 10.0)  # 1.0..0.1


def _portfolio_equity(cash: float, positions: Dict[str, Position], *, date: pd.Timestamp, cache: StockDataCache) -> float:
    equity = float(cash)
    for pos in positions.values():
        df = cache.get(pos.code)
        row = _get_price_row(df, date)
        if row is None:
            continue
        close = _get_close(row)
        if close is None or not np.isfinite(close):
            continue
        equity += float(pos.shares) * float(close)
    return float(equity)


def build_daily_industry_top_universe(
    *,
    processed_dir: Path,
    code_to_industry: Dict[str, str],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    max_market_amount_rank: int,
    top_n_per_industry: int,
    cache_path: Optional[Path] = None,
) -> Dict[pd.Timestamp, Dict[str, List[Tuple[int, str, bool]]]]:
    """构建每日行业Top池：
    - 先限制全市场成交额排名 AMOUNT_RANK <= max_market_amount_rank
    - 在该集合内，每个行业仅保留成交额TopN（通过最小 AMOUNT_RANK 近似等价于成交额排序）
    - 记录是否当日触发 启动突破信号（便于直接做入场候选筛选）
    """

    if cache_path is not None and cache_path.exists():
        try:
            obj = pd.read_pickle(cache_path)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    files = sorted(processed_dir.glob("*_daily.pkl"))
    by_date: Dict[pd.Timestamp, Dict[str, List[Tuple[int, str, bool]]]] = defaultdict(lambda: defaultdict(list))

    max_rank = int(max_market_amount_rank)
    top_n = int(top_n_per_industry)

    for i, p in enumerate(files, start=1):
        code = p.name[: -len("_daily.pkl")]
        if not code.isdigit():
            continue
        code6 = code.zfill(6)
        industry = code_to_industry.get(code6)
        if not industry:
            continue

        try:
            df = pd.read_pickle(p)
        except Exception:
            continue
        if df is None or df.empty:
            continue
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, errors="coerce")
        df = df.sort_index()

        df = df.loc[(df.index >= start_ts) & (df.index <= end_ts)]
        if df.empty:
            continue
        if "AMOUNT_RANK" not in df.columns:
            continue
        if "启动突破信号" not in df.columns:
            continue

        ranks = pd.to_numeric(df["AMOUNT_RANK"], errors="coerce").astype(float)
        mask = (ranks > 0) & (ranks <= float(max_rank))
        if not bool(mask.any()):
            continue

        sub = df.loc[mask, ["AMOUNT_RANK", "启动突破信号"]].copy()
        sub["AMOUNT_RANK"] = pd.to_numeric(sub["AMOUNT_RANK"], errors="coerce").astype(float)
        sub["启动突破信号"] = pd.to_numeric(sub["启动突破信号"], errors="coerce").fillna(0.0).astype(float)

        # 将当日全市场TopK（按AMOUNT_RANK）流入各行业桶里，每行业只保留TopN
        for date, row in sub.iterrows():
            r = _safe_float(row.get("AMOUNT_RANK"), default=np.nan)
            if not np.isfinite(r):
                continue
            rank_int = int(r)
            startup_flag = _safe_float(row.get("启动突破信号"), default=0.0) > 0

            d = pd.Timestamp(date).normalize()
            bucket = by_date[d][industry]
            bucket.append((rank_int, code6, bool(startup_flag)))
            if len(bucket) > top_n:
                bucket.sort(key=lambda x: (x[0], x[1]))
                del bucket[top_n:]

        if i % 500 == 0:
            print(f"building universe: {i}/{len(files)} files")

    # 固化排序
    for d, ind_map in by_date.items():
        for ind, lst in ind_map.items():
            lst.sort(key=lambda x: (x[0], x[1]))
            ind_map[ind] = lst

    out = dict(by_date)
    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            pd.to_pickle(out, cache_path)
        except Exception:
            pass
    return out


def run_backtest(
    *,
    start_date: str,
    end_date: str,
    initial_capital: float,
    max_positions: int = 100,
    max_positions_per_industry: int = 2,
    slope_days: int = 20,
    allow_entry_regimes: Tuple[str, ...] = (MACRO_SPRING, MACRO_SUMMER),
    top_n_industries: int = 10,
    industry_trend_amount_threshold: float = 100e8,
    industry_trend_amount_threshold_pct_market: float = 0.0,
    max_market_amount_rank: int = 300,
    top_n_stocks_per_industry_in_universe: int = 5,
    amount_rank_ma_days: int = 5,
    amount_rank_top_exempt: int = 30,
    commission_rate: float = 0.0003,
    slippage: float = 0.001,
    stamp_duty_rate: float = 0.001,
    stock_cache_items: int = 256,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = BASE_DIR / "data"
    market_structure_path = data_dir / "market_structure" / "daily_market_structure.pkl"
    industry_map_path = data_dir / "industry" / "sw_industry_stocks.pkl"
    ratio_path = data_dir / "market_indicators" / "trend_liquidity_ratio_latest.pkl"
    kama_path = data_dir / "market_indicators" / "trend_liquidity_ratio_kama_latest.pkl"
    processed_dir = data_dir / "processed"

    if not market_structure_path.exists():
        raise FileNotFoundError(f"missing market structure: {market_structure_path}")
    if not industry_map_path.exists():
        raise FileNotFoundError(f"missing industry mapping: {industry_map_path}")
    if not ratio_path.exists():
        raise FileNotFoundError(f"missing trend_liquidity_ratio: {ratio_path}")
    if not kama_path.exists():
        raise FileNotFoundError(f"missing trend_liquidity_ratio_kama: {kama_path}")

    ms = pd.read_pickle(market_structure_path)
    ms = ms.copy()
    ms["date"] = pd.to_datetime(ms["date"])
    ms = ms.sort_values("date").set_index("date")

    start_ts = pd.to_datetime(start_date)
    end_ts = pd.to_datetime(end_date)
    ms = ms.loc[(ms.index >= start_ts) & (ms.index <= end_ts)]
    if ms.empty:
        raise ValueError("market_structure has no rows in given date range")

    industry_df = pd.read_pickle(industry_map_path)
    industry_df = industry_df.copy()
    industry_df["代码"] = industry_df["代码"].astype(str).str.zfill(6)
    industry_df["行业"] = industry_df["行业"].astype(str)
    code_to_industry = dict(zip(industry_df["代码"], industry_df["行业"]))
    industry_to_codes: Dict[str, List[str]] = (
        industry_df.groupby("行业")["代码"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )

    ratio = _load_series(ratio_path)
    kama = _load_series(kama_path)
    macro_regime = build_macro_4state_series(ratio=ratio, kama=kama, slope_days=int(slope_days))
    macro_regime = macro_regime.reindex(ms.index).ffill().fillna(MACRO_WINTER)

    cache = StockDataCache(processed_dir, max_items=int(stock_cache_items))

    cache_key = (
        f"universe_amountrank_le{int(max_market_amount_rank)}_top{int(top_n_stocks_per_industry_in_universe)}"
        f"_{pd.to_datetime(start_date).strftime('%Y%m%d')}_{pd.to_datetime(end_date).strftime('%Y%m%d')}.pkl"
    )
    universe_cache_path = data_dir / "cache" / cache_key
    daily_universe = build_daily_industry_top_universe(
        processed_dir=processed_dir,
        code_to_industry=code_to_industry,
        start_ts=start_ts,
        end_ts=end_ts,
        max_market_amount_rank=int(max_market_amount_rank),
        top_n_per_industry=int(top_n_stocks_per_industry_in_universe),
        cache_path=universe_cache_path,
    )

    positions: Dict[str, Position] = {}
    cash = float(initial_capital)
    trades: List[Trade] = []
    curve_rows: List[Dict[str, object]] = []

    for date in ms.index:
        ms_row = ms.loc[date]
        if isinstance(ms_row, pd.DataFrame):
            ms_row = ms_row.iloc[-1]

        regime = str(macro_regime.loc[date]) if date in macro_regime.index else MACRO_WINTER
        allow_entry = regime in set(allow_entry_regimes)

        # --- 1) 先处理卖出（不受宏观约束） ---
        for code in list(positions.keys()):
            pos = positions.get(code)
            if pos is None:
                continue
            df = cache.get(code)
            if df is not None and int(amount_rank_ma_days) > 0 and "AMOUNT_RANK" in df.columns:
                col = f"_AMOUNT_RANK_MA{int(amount_rank_ma_days)}"
                if col not in df.columns:
                    try:
                        ranks = pd.to_numeric(df["AMOUNT_RANK"], errors="coerce").astype(float)
                        df[col] = ranks.rolling(int(amount_rank_ma_days), min_periods=int(amount_rank_ma_days)).mean()
                    except Exception:
                        pass
            row = _get_price_row(df, date)
            if row is None:
                continue

            close = _get_close(row)
            high = _get_high(row)
            ma30 = _safe_float(row.get("MA30"), default=np.nan)
            momentum_stop = _safe_float(row.get("BREAKTHROUGH_MOMENTUM_STOP"), default=np.nan)
            amount_rank_today = _safe_float(row.get("AMOUNT_RANK"), default=np.nan)

            if (
                np.isfinite(amount_rank_today)
                and amount_rank_today > 0
                and int(amount_rank_today) <= int(amount_rank_top_exempt)
            ):
                pos.reached_top_amount_rank = True

            if close is None or not np.isfinite(close):
                continue
            if high is None or not np.isfinite(high):
                high = float(close)

            profit_guarantee_price = float(pos.buy_price) * 1.01
            if np.isfinite(ma30) and ma30 > 0:
                profit_guarantee_price = max(2 * float(pos.buy_price) - float(ma30) * 0.98, float(pos.buy_price) * 1.01)

            should_sell = False
            sell_ratio = 1.0
            sell_reason = ""

            # 顺序：止损 → 跟踪止盈 → 流动性动量退出 → 保盈触发（半仓）
            # 注：流动性动量退出用于“平仓切换”，优先级高于保盈半仓
            if (not pos.profit_guarantee_triggered) and np.isfinite(momentum_stop) and close < momentum_stop:
                should_sell = True
                sell_ratio = 1.0
                sell_reason = f"stop_loss(close<{momentum_stop:.2f})"
            elif pos.profit_guarantee_triggered and np.isfinite(ma30) and ma30 > 0 and close < ma30 * 0.98:
                should_sell = True
                sell_ratio = 1.0
                sell_reason = f"trailing_stop(close<MA30*0.98={ma30*0.98:.2f})"
            elif int(amount_rank_ma_days) > 0 and (not pos.reached_top_amount_rank):
                # 持仓管理：成交额排名(AMOUNT_RANK) 的 N 日均值需持续改善（均值下降）
                col = f"_AMOUNT_RANK_MA{int(amount_rank_ma_days)}"
                try:
                    ma_series = df[col] if df is not None and col in df.columns else None
                except Exception:
                    ma_series = None
                if isinstance(ma_series, pd.Series):
                    ma_today = _get_scalar_at(ma_series, date)
                    ma_prev = _get_scalar_at(ma_series.shift(1), date)
                    if np.isfinite(ma_today) and np.isfinite(ma_prev) and ma_today >= ma_prev - 1e-12:
                        should_sell = True
                        sell_ratio = 1.0
                        sell_reason = (
                            f"amount_rank_ma{int(amount_rank_ma_days)}_not_improving({ma_prev:.2f}->{ma_today:.2f})"
                        )
            elif not pos.profit_guarantee_triggered and high >= profit_guarantee_price:
                should_sell = True
                sell_ratio = 0.5
                sell_reason = f"profit_guarantee(high>={profit_guarantee_price:.2f})"
                pos.profit_guarantee_triggered = True

            if not should_sell:
                continue

            shares_to_sell = int(pos.shares * sell_ratio)
            if shares_to_sell <= 0:
                shares_to_sell = 1
            shares_to_sell = min(shares_to_sell, pos.shares)

            sell_px = float(close) * (1 - float(slippage))
            sell_value = float(shares_to_sell) * sell_px
            commission = sell_value * float(commission_rate)
            stamp = sell_value * float(stamp_duty_rate)
            cash += sell_value - commission - stamp
            pos.shares -= shares_to_sell

            if pos.shares <= 0:
                positions.pop(code, None)

            equity_after = _portfolio_equity(cash, positions, date=date, cache=cache)
            trades.append(
                Trade(
                    date=date,
                    code=code,
                    action="sell",
                    shares=shares_to_sell,
                    price=float(close),
                    reason=sell_reason,
                    industry=pos.industry,
                    industry_rank=0,
                    industry_crowding=np.nan,
                    stock_amount=np.nan,
                    cash_after=float(cash),
                    equity_after=float(equity_after),
                )
            )

        # --- 2) 计算当日主线行业集合 ---
        industry_meta = _compute_candidate_industries(
            ms_row,
            trend_amount_threshold=float(industry_trend_amount_threshold),
            trend_amount_threshold_pct_market=float(industry_trend_amount_threshold_pct_market),
            top_n=int(top_n_industries),
        )

        industry_crowding_dict = ms_row.get("industry_crowding", {})
        if not isinstance(industry_crowding_dict, dict):
            industry_crowding_dict = {}

        # --- 3) 买入（受宏观门控+行业门控） ---
        slots = int(max_positions) - len(positions)
        if allow_entry and slots > 0 and industry_meta:
            # 当前持仓行业计数
            held_industry_counts = Counter([p.industry for p in positions.values()])

            # 当日可选 universe（全市场TopK内，每行业TopN）
            universe_today = daily_universe.get(pd.Timestamp(date).normalize(), {})

            candidates: List[Tuple[Tuple[float, int, float, int, str], Dict[str, object]]] = []
            for industry, meta in industry_meta.items():
                # 行业持仓上限（不替换，只在有空槽位时开仓）
                if held_industry_counts.get(industry, 0) >= int(max_positions_per_industry):
                    continue

                top_list = universe_today.get(industry, [])
                if not top_list:
                    continue

                crowding = _safe_float(industry_crowding_dict.get(industry), default=1.0)
                share = _safe_float(meta.get("share"), default=np.nan)
                ind_rank = int(_safe_float(meta.get("rank"), default=0.0))

                for amount_rank, code, has_startup in top_list:
                    if not has_startup:
                        continue
                    code6 = str(code).zfill(6)
                    if code6 in positions:
                        continue

                    df = cache.get(code6)
                    row = _get_price_row(df, date)
                    if row is None:
                        continue
                    if _safe_float(row.get("启动突破信号"), default=0.0) <= 0:
                        continue

                    mr = int(_safe_float(row.get("AMOUNT_RANK"), default=np.inf))
                    if mr <= 0 or mr > int(max_market_amount_rank):
                        continue

                    close = _get_close(row)
                    if close is None or not np.isfinite(close) or close <= 0:
                        continue
                    amount = _safe_float(row.get("成交额"), default=0.0)

                    # 排序：行业份额(越大越好) -> 全市场成交额排名(越小越好) -> 行业拥挤度(越小越好) -> 行业排名(越小越好) -> code
                    sort_key = (-float(share) if np.isfinite(share) else 0.0, int(mr), float(crowding), int(ind_rank), code6)
                    candidates.append(
                        (
                            sort_key,
                            {
                                "code": code6,
                                "industry": str(industry),
                                "industry_rank": int(ind_rank),
                                "industry_share": float(share) if np.isfinite(share) else np.nan,
                                "industry_crowding": float(crowding),
                                "amount_rank": int(mr),
                                "amount": float(amount),
                                "close": float(close),
                            },
                        )
                    )

            candidates.sort(key=lambda x: x[0])

            # 等权目标：每个仓位目标市值约为 equity/max_positions
            equity_before_buys = _portfolio_equity(cash, positions, date=date, cache=cache)
            target_value = float(equity_before_buys) / float(max_positions) if max_positions > 0 else float(cash)
            target_value = max(0.0, target_value)

            # 分两阶段：先每行业最多补1只，再允许补到 max_positions_per_industry
            new_buys_by_industry: Counter = Counter()
            for stage_limit in (1, int(max_positions_per_industry)):
                for _, meta in candidates:
                    if slots <= 0 or len(positions) >= int(max_positions) or cash <= 0:
                        break

                    industry = str(meta["industry"])
                    if held_industry_counts.get(industry, 0) >= int(max_positions_per_industry):
                        continue
                    if new_buys_by_industry.get(industry, 0) >= int(stage_limit):
                        continue

                    close = float(meta["close"])
                    invest_amount = min(float(cash), float(target_value))
                    if invest_amount <= 0:
                        continue

                    cost_per_share = close * (1 + float(slippage)) * (1 + float(commission_rate))
                    if cost_per_share <= 0:
                        continue
                    shares = int(invest_amount / cost_per_share)
                    if shares <= 0:
                        continue

                    buy_px = close * (1 + float(slippage))
                    buy_value = float(shares) * float(buy_px)
                    commission = buy_value * float(commission_rate)
                    cash -= buy_value + commission
                    if cash < -1e-6:
                        cash += buy_value + commission
                        continue

                    code = str(meta["code"]).zfill(6)
                    if code in positions:
                        cash += buy_value + commission
                        continue

                    positions[code] = Position(
                        code=code,
                        industry=industry,
                        shares=int(shares),
                        buy_date=date,
                        buy_price=float(close),
                        profit_guarantee_triggered=False,
                        reached_top_amount_rank=bool(
                            int(_safe_float(meta.get("amount_rank"), default=1e9)) <= int(amount_rank_top_exempt)
                        ),
                    )
                    held_industry_counts[industry] += 1
                    new_buys_by_industry[industry] += 1
                    slots -= 1

                    equity_after = _portfolio_equity(cash, positions, date=date, cache=cache)
                    trades.append(
                        Trade(
                            date=date,
                            code=code,
                            action="buy",
                            shares=int(shares),
                            price=float(close),
                            reason="startup_breakthrough",
                            industry=industry,
                            industry_rank=int(meta.get("industry_rank", 0)),
                            industry_crowding=float(meta.get("industry_crowding", np.nan)),
                            stock_amount=float(meta.get("amount", np.nan)),
                            cash_after=float(cash),
                            equity_after=float(equity_after),
                        )
                    )

                if slots <= 0 or len(positions) >= int(max_positions) or cash <= 0:
                    break

        equity = _portfolio_equity(cash, positions, date=date, cache=cache)
        curve_rows.append(
            {
                "date": date,
                "equity": float(equity),
                "cash": float(cash),
                "positions": int(len(positions)),
                "macro_regime": regime,
                "mainline_industries": int(len(industry_meta)),
            }
        )

    curve_df = pd.DataFrame(curve_rows)
    trades_df = pd.DataFrame([t.__dict__ for t in trades])
    return curve_df, trades_df


def compute_metrics(curve_df: pd.DataFrame, trades_df: pd.DataFrame) -> pd.DataFrame:
    curve = curve_df.copy()
    curve["date"] = pd.to_datetime(curve["date"])
    curve = curve.sort_values("date").reset_index(drop=True)

    equity = pd.to_numeric(curve["equity"], errors="coerce").astype(float)
    equity = equity.replace([np.inf, -np.inf], np.nan).dropna()
    if equity.empty:
        return pd.DataFrame([{"error": "empty equity curve"}])

    dates = pd.to_datetime(curve["date"])
    start_date = dates.iloc[0]
    end_date = dates.iloc[-1]
    calendar_days = int((end_date - start_date).days)
    years = float(calendar_days / 365.0) if calendar_days > 0 else 0.0

    start_equity = float(equity.iloc[0])
    end_equity = float(equity.iloc[-1])
    total_return = float(end_equity / start_equity - 1.0) if start_equity > 0 else np.nan

    cagr = float((end_equity / start_equity) ** (1.0 / years) - 1.0) if years > 0 and start_equity > 0 else np.nan

    ret = equity.pct_change().fillna(0.0)
    cummax = equity.cummax()
    dd = equity / cummax - 1.0
    max_dd = float(dd.min()) if not dd.empty else np.nan
    calmar = float(cagr / abs(max_dd)) if np.isfinite(cagr) and np.isfinite(max_dd) and max_dd < 0 else np.nan

    vol = float(ret.std())
    sharpe = float(ret.mean() / vol * np.sqrt(252)) if vol > 0 else np.nan

    buys = int((trades_df.get("action") == "buy").sum()) if isinstance(trades_df, pd.DataFrame) and not trades_df.empty else 0
    sells = int((trades_df.get("action") == "sell").sum()) if isinstance(trades_df, pd.DataFrame) and not trades_df.empty else 0

    return pd.DataFrame(
        [
            {
                "start_date": start_date.date().isoformat(),
                "end_date": end_date.date().isoformat(),
                "trading_days": int(len(curve)),
                "calendar_days": calendar_days,
                "start_equity": start_equity,
                "end_equity": end_equity,
                "total_return": total_return,
                "cagr": cagr,
                "max_drawdown": max_dd,
                "calmar": calmar,
                "sharpe": sharpe,
                "trades": int(len(trades_df)) if isinstance(trades_df, pd.DataFrame) else 0,
                "buys": buys,
                "sells": sells,
            }
        ]
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start-date", required=True)
    p.add_argument("--end-date", required=True)
    p.add_argument("--initial-capital", type=float, default=1_000_000)
    p.add_argument("--max-positions", type=int, default=100)
    p.add_argument("--max-positions-per-industry", type=int, default=2)
    p.add_argument("--slope-days", type=int, default=20)
    p.add_argument("--allow-entry-regimes", type=str, default="spring,summer")
    p.add_argument("--top-n-industries", type=int, default=10)
    p.add_argument("--industry-trend-amount-threshold", type=float, default=100e8)
    p.add_argument("--industry-trend-amount-threshold-pct-market", type=float, default=0.0)
    p.add_argument("--max-market-amount-rank", type=int, default=300)
    p.add_argument("--top-n-stocks-per-industry-in-universe", type=int, default=5)
    p.add_argument(
        "--amount-rank-ma-days",
        type=int,
        default=5,
        help="持仓管理：成交额排名(AMOUNT_RANK) 的N日均值需持续改善（均值下降）；<=0关闭。",
    )
    p.add_argument(
        "--amount-rank-top-exempt",
        type=int,
        default=30,
        help="豁免阈值：持仓期间若曾进入全市场成交额TopN（AMOUNT_RANK<=N），则不再受均值改善退出约束。",
    )
    p.add_argument("--commission-rate", type=float, default=0.0003)
    p.add_argument("--slippage", type=float, default=0.001)
    p.add_argument("--stamp-duty-rate", type=float, default=0.001)
    p.add_argument("--stock-cache-items", type=int, default=256)
    p.add_argument("--out", type=str, default="results/portfolio_tlr_kama_mainline_startup_ma30.xlsx")
    args = p.parse_args()

    allow_entry_regimes = tuple([s.strip() for s in str(args.allow_entry_regimes).split(",") if s.strip()])

    curve_df, trades_df = run_backtest(
        start_date=args.start_date,
        end_date=args.end_date,
        initial_capital=float(args.initial_capital),
        max_positions=int(args.max_positions),
        max_positions_per_industry=int(args.max_positions_per_industry),
        slope_days=int(args.slope_days),
        allow_entry_regimes=allow_entry_regimes,
        top_n_industries=int(args.top_n_industries),
        industry_trend_amount_threshold=float(args.industry_trend_amount_threshold),
        industry_trend_amount_threshold_pct_market=float(args.industry_trend_amount_threshold_pct_market),
        max_market_amount_rank=int(args.max_market_amount_rank),
        top_n_stocks_per_industry_in_universe=int(args.top_n_stocks_per_industry_in_universe),
        amount_rank_ma_days=int(args.amount_rank_ma_days),
        amount_rank_top_exempt=int(args.amount_rank_top_exempt),
        commission_rate=float(args.commission_rate),
        slippage=float(args.slippage),
        stamp_duty_rate=float(args.stamp_duty_rate),
        stock_cache_items=int(args.stock_cache_items),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df = compute_metrics(curve_df, trades_df)
    with pd.ExcelWriter(out_path) as writer:
        metrics_df.to_excel(writer, index=False, sheet_name="summary")
        curve_df.to_excel(writer, index=False, sheet_name="equity_curve")
        trades_df.to_excel(writer, index=False, sheet_name="trades")

    if "error" not in metrics_df.columns:
        m = metrics_df.iloc[0].to_dict()
        print(
            "summary:",
            f"{m['start_date']}→{m['end_date']}",
            f"CAGR={m['cagr']:.2%}" if isinstance(m.get("cagr"), (int, float)) and np.isfinite(m.get("cagr")) else "CAGR=NA",
            f"MaxDD={m['max_drawdown']:.2%}" if isinstance(m.get("max_drawdown"), (int, float)) and np.isfinite(m.get("max_drawdown")) else "MaxDD=NA",
            f"Calmar={m['calmar']:.2f}" if isinstance(m.get("calmar"), (int, float)) and np.isfinite(m.get("calmar")) else "Calmar=NA",
            f"Sharpe={m['sharpe']:.2f}" if isinstance(m.get("sharpe"), (int, float)) and np.isfinite(m.get("sharpe")) else "Sharpe=NA",
            f"Trades={int(m.get('trades', 0))}",
        )
    print(f"saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
