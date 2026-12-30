#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统计：按“出信号当天(入场日) AMOUNT_RANK”分桶后的单笔期望收益。

默认读取 export_startup_ma30_expectancy_all_stocks.py 导出的 trades 表：
  - columns: code, entry_date, return, ...
并从 data/processed/{code}_daily.pkl 中取 entry_date 当天的 AMOUNT_RANK。

输出：Excel（每个分桶的 trades / win_rate / avg_win / avg_loss / payoff / expectancy / mean / median）。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _safe_float(x, default: float = np.nan) -> float:
    try:
        v = float(x)
        if not np.isfinite(v):
            return float(default)
        return v
    except Exception:
        return float(default)


def compute_trade_stats(arr: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        return {
            "trades": 0,
            "win_rate": np.nan,
            "avg_win": np.nan,
            "avg_loss": np.nan,
            "payoff": np.nan,
            "expectancy": np.nan,
            "mean": np.nan,
            "median": np.nan,
        }

    wins = arr[arr > 0]
    losses = arr[arr < 0]
    win_rate = float(len(wins) / n)
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(np.abs(losses).mean()) if len(losses) else 0.0
    payoff = float(avg_win / avg_loss) if avg_loss > 0 else np.nan
    expectancy = float(win_rate * avg_win - (1.0 - win_rate) * avg_loss)

    return {
        "trades": int(n),
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff": payoff,
        "expectancy": expectancy,
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
    }


def _build_bucket_labels(edges: List[float]) -> Tuple[List[float], List[str]]:
    if len(edges) < 3:
        raise ValueError("edges must have >=3 items, e.g. 0,30,100,inf")
    if edges[0] != 0:
        raise ValueError("edges must start with 0 (represents rank>=1)")
    if not np.isinf(edges[-1]):
        raise ValueError("edges must end with inf")

    labels: List[str] = []
    for i in range(1, len(edges)):
        lo = int(edges[i - 1]) + 1
        hi = edges[i]
        if np.isinf(hi):
            labels.append(f"{lo}+")
        else:
            labels.append(f"{lo}-{int(hi)}")
    return edges, labels


def annotate_entry_amount_rank(trades_df: pd.DataFrame, *, processed_dir: Path) -> pd.DataFrame:
    trades_df = trades_df.copy()
    trades_df["code"] = trades_df["code"].astype(str).str.zfill(6)
    trades_df["entry_date"] = pd.to_datetime(trades_df["entry_date"], errors="coerce")
    trades_df["entry_date_norm"] = trades_df["entry_date"].dt.normalize()
    trades_df["entry_amount_rank"] = np.nan

    # group by code to avoid repeated pickle reads
    for code, g in trades_df.groupby("code", sort=False):
        p = processed_dir / f"{code}_daily.pkl"
        if not p.exists():
            continue
        try:
            df = pd.read_pickle(p)
        except Exception:
            continue
        if df is None or df.empty or "AMOUNT_RANK" not in df.columns:
            continue
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, errors="coerce")
        df = df.sort_index()
        df.index = df.index.normalize()
        df = df.loc[~df.index.duplicated(keep="last")]

        s = pd.to_numeric(df["AMOUNT_RANK"], errors="coerce").astype(float)
        entry_dates = pd.DatetimeIndex(g["entry_date_norm"].tolist())
        ranks = s.reindex(entry_dates).to_numpy(dtype=float)
        trades_df.loc[g.index, "entry_amount_rank"] = ranks

    return trades_df


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--trades-xlsx",
        type=str,
        default="results/startup_ma30_expectancy_all_stocks_2010_2026_summer_pct0p7_allind_slope3_industry.xlsx",
    )
    p.add_argument("--processed-dir", type=str, default="总量策略/data/processed")
    p.add_argument("--out", type=str, default="results/expectancy_by_entry_amount_rank.xlsx")
    p.add_argument(
        "--bucket-edges",
        type=str,
        default="0,30,50,100,200,300,500,1000,2000,5000,inf",
        help="逗号分隔的分桶边界（左开右闭），需以0开头，以inf结尾；例如 0,30,100,inf。",
    )
    args = p.parse_args()

    trades_xlsx = Path(args.trades_xlsx)
    processed_dir = Path(args.processed_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    trades = pd.read_excel(trades_xlsx, sheet_name="trades")
    if trades is None or trades.empty:
        raise SystemExit(f"empty trades sheet: {trades_xlsx}")
    need_cols = {"code", "entry_date", "return"}
    if any(c not in trades.columns for c in need_cols):
        raise SystemExit(f"missing columns in trades: {sorted(need_cols)}")

    trades["return"] = pd.to_numeric(trades["return"], errors="coerce").astype(float)
    trades = annotate_entry_amount_rank(trades, processed_dir=processed_dir)

    # bucketize
    raw_edges: List[float] = []
    for s in str(args.bucket_edges).split(","):
        s = s.strip().lower()
        if not s:
            continue
        if s == "inf":
            raw_edges.append(float("inf"))
        else:
            raw_edges.append(float(s))
    edges, labels = _build_bucket_labels(raw_edges)

    rank = pd.to_numeric(trades["entry_amount_rank"], errors="coerce").astype(float)
    # 保护：部分数据中 AMOUNT_RANK 可能为0/负数（无效），统一按缺失处理
    rank = rank.where(rank > 0, other=np.nan)
    trades["rank_bucket"] = pd.cut(rank, bins=edges, labels=labels, right=True, include_lowest=False)
    trades["rank_bucket"] = trades["rank_bucket"].astype(object).where(rank.notna(), other="missing")

    rows: List[Dict[str, object]] = []
    total = int(len(trades))
    for bucket, g in trades.groupby("rank_bucket", dropna=False):
        arr = pd.to_numeric(g["return"], errors="coerce").to_numpy(dtype=float)
        st = compute_trade_stats(arr)
        rows.append(
            {
                "rank_bucket": str(bucket),
                "ratio_of_all": float(len(g) / total) if total > 0 else np.nan,
                **st,
            }
        )

    out = pd.DataFrame(rows)
    # sort buckets: numeric order then missing
    def _sort_key(x: str) -> Tuple[int, int]:
        if x == "missing":
            return (10**9, 0)
        # "1-30" or "2001+"
        try:
            left = int(str(x).split("-", 1)[0].split("+", 1)[0])
        except Exception:
            left = 10**8
        return (left, 0)

    out = out.sort_values("rank_bucket", key=lambda s: s.map(_sort_key)).reset_index(drop=True)

    with pd.ExcelWriter(out_path) as w:
        out.to_excel(w, index=False, sheet_name="by_entry_amount_rank")

    print(f"saved: {out_path}")
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
