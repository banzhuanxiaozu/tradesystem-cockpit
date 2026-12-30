#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
季度行业筛选（周线指标）有效性回测

目标：验证“用周线趋势/强度/量能指标在季度初筛选行业”是否相较于纯动量更有增益。

默认配置：
- 行业候选池：申万二级行业指数（来自 指数策略/代码清单/申万指数.xlsx）
- 宽基固定：000300、000905、000852、399673
- 轮动频率：季度（每季度第一个周线 bar 开盘换仓）
- 对比策略：
  1) momentum: 仅按过去 N 周收益率选行业
  2) weekly_filter_momentum: 先用 BASICTREND_SHORT/ADX/成交额分位数 过滤，再按动量排序（不足则用动量补齐）

说明：
- 回测使用周线数据：指数策略/processed_weekly_ohlc/*_weekly.csv
- 为避免未来函数：信号用“季度首周”前一周的周线数据；交易在“季度首周”的周线 open 价执行。
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DEFAULT_WEEKLY_DIR = os.path.join(os.path.dirname(__file__), "processed_weekly_ohlc")
DEFAULT_SW_XLSX = os.path.join(os.path.dirname(__file__), "代码清单", "申万指数.xlsx")
DEFAULT_ETF_XLSX = os.path.join(os.path.dirname(__file__), "代码清单", "ETF代码.xlsx")


@dataclass(frozen=True)
class StrategyConfig:
    name: str
    lookback_weeks: int
    k_industries: int
    adx_threshold: Optional[float] = None
    liq_quantile_threshold: Optional[float] = None


def _read_weekly_file(path: str, usecols: Sequence[str]) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", usecols=list(usecols))
    if "date" not in df.columns:
        raise ValueError(f"weekly file missing date: {path}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def load_weekly_index_data(weekly_dir: str, code: str) -> Optional[pd.DataFrame]:
    path = os.path.join(weekly_dir, f"{code}_weekly.csv")
    if not os.path.exists(path):
        return None
    usecols = [
        "date",
        "open",
        "close",
        "ADX",
        "BASICTREND_SHORT",
        "成交额MA5分位数",
    ]
    df = _read_weekly_file(path, usecols)
    # 统一成数值类型
    for col in ["open", "close", "ADX", "BASICTREND_SHORT", "成交额MA5分位数"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "close"])
    if df.empty:
        return None
    df = df.set_index("date", drop=True)
    return df


def load_sw_industry_codes(sw_xlsx: str, weekly_dir: str) -> List[str]:
    if not os.path.exists(sw_xlsx):
        raise FileNotFoundError(f"申万指数.xlsx not found: {sw_xlsx}")

    raw = pd.read_excel(sw_xlsx)
    if "证券代码" not in raw.columns:
        raise ValueError(f"unexpected columns in {sw_xlsx}: {raw.columns.tolist()}")

    codes = (
        raw["证券代码"]
        .astype(str)
        .str.strip()
        .str.replace(".SL", "", regex=False)
        .tolist()
    )
    # 只保留有周线文件的行业
    existing = []
    for code in codes:
        if os.path.exists(os.path.join(weekly_dir, f"{code}_weekly.csv")):
            existing.append(code)
    # 去重保序
    seen = set()
    out = []
    for code in existing:
        if code not in seen:
            out.append(code)
            seen.add(code)
    return out


def load_theme_industry_codes(
    etf_xlsx: str,
    weekly_dir: str,
    *,
    name_regex: str = r"主题|行业|半导体|芯片",
) -> Tuple[List[str], Dict[str, str]]:
    if not os.path.exists(etf_xlsx):
        raise FileNotFoundError(f"ETF代码.xlsx not found: {etf_xlsx}")

    df = pd.read_excel(etf_xlsx)
    if "指数代码" not in df.columns or "名称" not in df.columns:
        raise ValueError(f"unexpected columns in {etf_xlsx}: {df.columns.tolist()}")

    df["指数代码"] = df["指数代码"].astype(str).str.strip()
    df["名称"] = df["名称"].astype(str)

    name_map = dict(zip(df["指数代码"], df["名称"]))
    mask = df["名称"].str.contains(name_regex, regex=True, na=False)
    codes = df.loc[mask, "指数代码"].tolist()

    # 只保留有周线文件的指数
    codes = [c for c in codes if os.path.exists(os.path.join(weekly_dir, f"{c}_weekly.csv"))]

    # 去重保序
    seen = set()
    out = []
    for c in codes:
        if c not in seen:
            out.append(c)
            seen.add(c)

    return out, name_map


def quarter_rebalance_dates(master_dates: pd.DatetimeIndex) -> List[pd.Timestamp]:
    if master_dates.empty:
        return []
    # 每季度第一个周线bar作为调仓日（周线bar的 open）
    quarters = master_dates.to_period("Q")
    df = pd.DataFrame({"date": master_dates, "q": quarters})
    reb = df.groupby("q", as_index=False)["date"].min()
    return [pd.Timestamp(x) for x in reb["date"].tolist()]


def compute_features_at_signal(
    df: pd.DataFrame, signal_date: pd.Timestamp, lookback_weeks: int
) -> Optional[dict]:
    """
    df: index=date 的周线数据
    """
    if signal_date not in df.index:
        return None
    loc = df.index.get_indexer([signal_date])[0]
    if loc < lookback_weeks:
        return None
    close_now = df["close"].iloc[loc]
    close_prev = df["close"].iloc[loc - lookback_weeks]
    if pd.isna(close_now) or pd.isna(close_prev) or close_prev <= 0:
        return None
    momentum = float(close_now / close_prev - 1.0)
    adx = float(df["ADX"].iloc[loc]) if "ADX" in df.columns else np.nan
    trend_short = float(df["BASICTREND_SHORT"].iloc[loc]) if "BASICTREND_SHORT" in df.columns else np.nan
    liq_q = float(df["成交额MA5分位数"].iloc[loc]) if "成交额MA5分位数" in df.columns else np.nan
    return {
        "momentum": momentum,
        "ADX": adx,
        "BASICTREND_SHORT": trend_short,
        "liq_q": liq_q,
    }


def select_industries(
    candidates: pd.DataFrame, cfg: StrategyConfig
) -> Tuple[List[str], dict]:
    """
    candidates columns:
    - code
    - momentum
    - ADX
    - BASICTREND_SHORT
    - liq_q
    """
    k = cfg.k_industries
    if candidates.empty:
        return [], {"pass_count": 0, "candidate_count": 0}

    candidates = candidates.sort_values("momentum", ascending=False).reset_index(drop=True)

    if cfg.name == "momentum":
        selected = candidates["code"].head(k).tolist()
        return selected, {"pass_count": len(selected), "candidate_count": len(candidates)}

    if cfg.name != "weekly_filter_momentum":
        raise ValueError(f"unknown strategy: {cfg.name}")

    mask = pd.Series(True, index=candidates.index)
    if cfg.adx_threshold is not None:
        mask &= candidates["ADX"].fillna(-np.inf) >= float(cfg.adx_threshold)
    if cfg.liq_quantile_threshold is not None:
        mask &= candidates["liq_q"].fillna(-np.inf) >= float(cfg.liq_quantile_threshold)
    # 趋势：BASICTREND_SHORT == 1
    mask &= candidates["BASICTREND_SHORT"].fillna(0).astype(int) == 1

    passed = candidates[mask].copy()
    selected = passed["code"].head(k).tolist()
    pass_count = len(passed)

    if len(selected) < k:
        # 不足则用动量补齐，保证每季始终有 k 个行业仓位
        remaining = candidates[~candidates["code"].isin(selected)]
        selected += remaining["code"].head(k - len(selected)).tolist()

    return selected, {"pass_count": pass_count, "candidate_count": len(candidates)}


def _calc_max_drawdown(values: pd.Series) -> float:
    if values.empty:
        return float("nan")
    running_max = values.cummax()
    drawdown = values / running_max - 1.0
    return float(drawdown.min())


def _calc_cagr(values: pd.Series) -> float:
    if len(values) < 2:
        return float("nan")
    start = values.index[0]
    end = values.index[-1]
    years = (end - start).days / 365.0
    if years <= 0:
        return float("nan")
    total = values.iloc[-1] / values.iloc[0]
    return float(total ** (1.0 / years) - 1.0)


def _calc_sharpe(returns: pd.Series, periods_per_year: int = 52) -> float:
    r = returns.dropna()
    if r.empty:
        return float("nan")
    vol = float(r.std(ddof=0))
    if vol == 0:
        return float("nan")
    return float(r.mean() / vol * np.sqrt(periods_per_year))


def run_backtest(
    weekly_dir: str,
    master_code: str,
    broad_codes: Sequence[str],
    industry_codes: Sequence[str],
    cfg: StrategyConfig,
    start: Optional[str],
    end: Optional[str],
    commission_rate: float,
    weight_scheme: str,
) -> Tuple[pd.DataFrame, dict]:
    # 载入 master（用于交易日历 & 季度切分）
    master = load_weekly_index_data(weekly_dir, master_code)
    if master is None:
        raise RuntimeError(f"failed to load master weekly data: {master_code}")

    master_dates = master.index
    if start:
        master_dates = master_dates[master_dates >= pd.to_datetime(start)]
    if end:
        master_dates = master_dates[master_dates <= pd.to_datetime(end)]
    master_dates = pd.DatetimeIndex(master_dates)

    rebalance_dates = quarter_rebalance_dates(master_dates)
    # 至少要有上一周作为信号
    rebalance_dates = [d for d in rebalance_dates if d in master_dates]
    if len(rebalance_dates) < 2:
        raise RuntimeError("not enough rebalance dates in range")

    # 预加载数据（减少I/O）
    all_codes = set(broad_codes) | set(industry_codes)
    data_map: Dict[str, pd.DataFrame] = {}
    for code in sorted(all_codes):
        df = load_weekly_index_data(weekly_dir, code)
        if df is not None:
            data_map[code] = df

    # broad 必须存在
    for code in broad_codes:
        if code not in data_map:
            raise RuntimeError(f"missing broad weekly data: {code}")

    # 回测状态
    portfolio_value = 1.0
    holdings_shares: Dict[str, float] = {}
    selected_history: List[dict] = []
    curve_rows: List[dict] = []

    # 找到第一个可选出 k 个行业的季度（避免早期样本不足导致“缺仓”干扰判断）
    start_rebalance_idx = None
    for i in range(1, len(rebalance_dates)):
        reb_date = rebalance_dates[i]
        prev_date = rebalance_dates[i - 1]
        # 使用“季度首周”前一周作为信号
        # 信号周：reb_date 在 master_dates 中的前一个周线bar
        prev_idx = master_dates.get_indexer([reb_date])[0] - 1
        if prev_idx < 0:
            continue
        signal_date = master_dates[prev_idx]

        candidates_rows = []
        for code in industry_codes:
            df = data_map.get(code)
            if df is None:
                continue
            # 必须能在 rebalance_date 成交（open存在），且信号日可算指标/动量
            if reb_date not in df.index:
                continue
            feat = compute_features_at_signal(df, signal_date, cfg.lookback_weeks)
            if feat is None:
                continue
            candidates_rows.append({"code": code, **feat})

        candidates = pd.DataFrame(candidates_rows)
        selected, _meta = select_industries(candidates, cfg)
        if len(selected) >= cfg.k_industries:
            start_rebalance_idx = i
            break

    if start_rebalance_idx is None:
        raise RuntimeError("no quarter has enough industry candidates with required history")

    # 从第一个有效季度开始执行
    for step in range(start_rebalance_idx, len(rebalance_dates)):
        reb_date = rebalance_dates[step]
        next_reb_date = rebalance_dates[step + 1] if step + 1 < len(rebalance_dates) else None

        reb_pos = master_dates.get_indexer([reb_date])[0]
        if reb_pos <= 0:
            continue
        signal_date = master_dates[reb_pos - 1]

        # ===== 选行业（只对行业部分动态） =====
        candidates_rows = []
        for code in industry_codes:
            df = data_map.get(code)
            if df is None:
                continue
            if reb_date not in df.index:
                continue
            feat = compute_features_at_signal(df, signal_date, cfg.lookback_weeks)
            if feat is None:
                continue
            candidates_rows.append({"code": code, **feat})
        candidates = pd.DataFrame(candidates_rows)
        selected_industries, sel_meta = select_industries(candidates, cfg)
        selected_industries = selected_industries[: cfg.k_industries]

        # 组合持仓（宽基固定 + 行业动态）
        held_codes = list(broad_codes) + list(selected_industries)

        if weight_scheme == "equal":
            w_each = 1.0 / len(held_codes)
            target_weights = {c: w_each for c in held_codes}
        elif weight_scheme == "broad60":
            # 宽基60%，行业40%
            w_broad_each = 0.60 / len(broad_codes)
            w_ind_each = 0.40 / max(1, len(selected_industries))
            target_weights = {c: w_broad_each for c in broad_codes}
            for c in selected_industries:
                target_weights[c] = w_ind_each
        else:
            raise ValueError(f"unknown weight scheme: {weight_scheme}")

        # ===== 在 reb_date 的 open 价调仓（含交易成本） =====
        # 先按 reb_date open 估值旧仓位
        if holdings_shares:
            current_values = {}
            for code, shares in holdings_shares.items():
                df = data_map.get(code)
                if df is None or reb_date not in df.index:
                    continue
                px = df.loc[reb_date, "open"]
                if pd.isna(px) or px <= 0:
                    continue
                current_values[code] = float(shares) * float(px)
            portfolio_value = float(sum(current_values.values())) if current_values else portfolio_value
        else:
            current_values = {}

        # 目标价值
        target_values = {code: portfolio_value * w for code, w in target_weights.items()}
        universe = set(current_values.keys()) | set(target_values.keys())
        if portfolio_value > 0:
            turnover = sum(abs(target_values.get(c, 0.0) - current_values.get(c, 0.0)) for c in universe) / portfolio_value
        else:
            turnover = 0.0
        cost = commission_rate * turnover
        portfolio_value *= max(0.0, 1.0 - cost)

        # 生成新仓位 shares
        new_holdings: Dict[str, float] = {}
        for code, w in target_weights.items():
            df = data_map.get(code)
            if df is None or reb_date not in df.index:
                continue
            px = df.loc[reb_date, "open"]
            if pd.isna(px) or px <= 0:
                continue
            new_holdings[code] = (portfolio_value * w) / float(px)
        holdings_shares = new_holdings

        selected_history.append(
            {
                "rebalance_date": reb_date,
                "signal_date": signal_date,
                "industries": selected_industries,
                "pass_count": sel_meta.get("pass_count", np.nan),
                "candidate_count": sel_meta.get("candidate_count", np.nan),
                "turnover": turnover,
                "cost": cost,
            }
        )

        # ===== 记录组合净值（周线 open 估值） =====
        # 从 reb_date（含）到 next_reb_date（不含）逐周估值
        if next_reb_date is not None:
            segment_dates = master_dates[(master_dates >= reb_date) & (master_dates < next_reb_date)]
        else:
            segment_dates = master_dates[master_dates >= reb_date]

        for d in segment_dates:
            pv = 0.0
            missing = 0
            for code, shares in holdings_shares.items():
                df = data_map.get(code)
                if df is None or d not in df.index:
                    missing += 1
                    continue
                px = df.loc[d, "open"]
                if pd.isna(px) or px <= 0:
                    missing += 1
                    continue
                pv += float(shares) * float(px)
            if pv <= 0:
                continue
            curve_rows.append(
                {
                    "date": d,
                    "portfolio_value": pv,
                    "missing_legs": missing,
                    "rebalance": d == reb_date,
                }
            )

        # 更新 portfolio_value 为 segment 末值（用于下一次调仓估值的基准）
        if curve_rows:
            portfolio_value = curve_rows[-1]["portfolio_value"]

    curve = pd.DataFrame(curve_rows).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    curve["date"] = pd.to_datetime(curve["date"])
    curve = curve.set_index("date")
    curve["returns"] = curve["portfolio_value"].pct_change()

    stats = {
        "name": cfg.name,
        "lookback_weeks": cfg.lookback_weeks,
        "k_industries": cfg.k_industries,
        "adx_threshold": cfg.adx_threshold,
        "liq_quantile_threshold": cfg.liq_quantile_threshold,
        "weight_scheme": weight_scheme,
        "commission_rate": commission_rate,
        "start": curve.index.min(),
        "end": curve.index.max(),
        "final_value": float(curve["portfolio_value"].iloc[-1]) if not curve.empty else float("nan"),
        "cagr": _calc_cagr(curve["portfolio_value"]) if not curve.empty else float("nan"),
        "max_drawdown": _calc_max_drawdown(curve["portfolio_value"]) if not curve.empty else float("nan"),
        "sharpe_weekly": _calc_sharpe(curve["returns"]),
        "weeks": int(len(curve)),
        "avg_missing_legs": float(curve["missing_legs"].mean()) if "missing_legs" in curve.columns and not curve.empty else float("nan"),
        "avg_pass_count": float(np.nanmean([x.get("pass_count", np.nan) for x in selected_history])) if selected_history else float("nan"),
        "avg_candidate_count": float(np.nanmean([x.get("candidate_count", np.nan) for x in selected_history])) if selected_history else float("nan"),
        "avg_turnover": float(np.nanmean([x.get("turnover", np.nan) for x in selected_history])) if selected_history else float("nan"),
    }

    meta = {"selected_history": selected_history}
    return curve, {"stats": stats, **meta}


def format_stats_table(stats_list: List[dict]) -> str:
    df = pd.DataFrame(stats_list)
    cols = [
        "name",
        "lookback_weeks",
        "adx_threshold",
        "liq_quantile_threshold",
        "weight_scheme",
        "commission_rate",
        "start",
        "end",
        "final_value",
        "cagr",
        "max_drawdown",
        "sharpe_weekly",
        "avg_pass_count",
        "avg_candidate_count",
        "avg_turnover",
        "weeks",
    ]
    df = df[cols]
    # 美化显示
    def _pct(x):
        return f"{x:.2%}" if pd.notna(x) else ""

    def _num(x):
        return f"{x:.2f}" if pd.notna(x) else ""

    out = df.copy()
    out["final_value"] = out["final_value"].map(_num)
    out["cagr"] = out["cagr"].map(_pct)
    out["max_drawdown"] = out["max_drawdown"].map(_pct)
    out["sharpe_weekly"] = out["sharpe_weekly"].map(_num)
    out["avg_turnover"] = out["avg_turnover"].map(_pct)
    out["avg_pass_count"] = out["avg_pass_count"].map(_num)
    out["avg_candidate_count"] = out["avg_candidate_count"].map(_num)
    return out.to_string(index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weekly-dir", default=DEFAULT_WEEKLY_DIR)
    parser.add_argument("--sw-xlsx", default=DEFAULT_SW_XLSX)
    parser.add_argument("--etf-xlsx", default=DEFAULT_ETF_XLSX)
    parser.add_argument("--universe", choices=["sw2", "theme"], default="sw2")
    parser.add_argument("--theme-regex", default=r"主题|行业|半导体|芯片")
    parser.add_argument("--start", default="2013-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--commission", type=float, default=0.0015)
    parser.add_argument("--weight-scheme", choices=["equal", "broad60"], default="equal")
    parser.add_argument("--master-code", default="000300")
    args = parser.parse_args()

    broad_codes = ["000300", "000905", "000852", "399673"]
    name_map: Dict[str, str] = {}
    if args.universe == "sw2":
        industry_codes = load_sw_industry_codes(args.sw_xlsx, args.weekly_dir)
    else:
        industry_codes, name_map = load_theme_industry_codes(
            args.etf_xlsx, args.weekly_dir, name_regex=args.theme_regex
        )
        # 把宽基从候选池剔除
        industry_codes = [c for c in industry_codes if c not in set(broad_codes)]

    # 默认跑两个：纯动量 vs 周线过滤+动量
    experiments = [
        StrategyConfig(name="momentum", lookback_weeks=12, k_industries=args.k),
        StrategyConfig(
            name="weekly_filter_momentum",
            lookback_weeks=12,
            k_industries=args.k,
            adx_threshold=20,
            liq_quantile_threshold=0.60,
        ),
        # 再跑一个更宽松的阈值，便于观察敏感性
        StrategyConfig(
            name="weekly_filter_momentum",
            lookback_weeks=12,
            k_industries=args.k,
            adx_threshold=15,
            liq_quantile_threshold=0.50,
        ),
        # 一个更短窗口（1个月）对照
        StrategyConfig(name="momentum", lookback_weeks=4, k_industries=args.k),
        StrategyConfig(
            name="weekly_filter_momentum",
            lookback_weeks=4,
            k_industries=args.k,
            adx_threshold=20,
            liq_quantile_threshold=0.60,
        ),
    ]

    results = []
    curves = {}
    meta_map = {}
    for cfg in experiments:
        curve, meta = run_backtest(
            weekly_dir=args.weekly_dir,
            master_code=args.master_code,
            broad_codes=broad_codes,
            industry_codes=industry_codes,
            cfg=cfg,
            start=args.start,
            end=args.end,
            commission_rate=args.commission,
            weight_scheme=args.weight_scheme,
        )
        results.append(meta["stats"])
        curves[f"{cfg.name}_lb{cfg.lookback_weeks}_adx{cfg.adx_threshold}_liq{cfg.liq_quantile_threshold}"] = curve
        meta_map[f"{cfg.name}_lb{cfg.lookback_weeks}_adx{cfg.adx_threshold}_liq{cfg.liq_quantile_threshold}"] = meta

    print(f"\n=== 季度行业筛选回测：核心指标对比（universe={args.universe}, candidates={len(industry_codes)}） ===")
    print(format_stats_table(results))

    # 输出最近 8 个季度的选股示例（用第一个 weekly_filter_momentum 配置）
    key = "weekly_filter_momentum_lb12_adx20_liq0.6"
    # key 可能不存在（字符串格式化差异），做一个更稳健的寻找
    pick_key = None
    for k in meta_map.keys():
        if k.startswith("weekly_filter_momentum_lb12") and "adx20" in k and "liq0.6" in k:
            pick_key = k
            break
    if pick_key and meta_map[pick_key]["selected_history"]:
        hist = meta_map[pick_key]["selected_history"][-8:]
        print("\n=== 最近 8 次调仓（示例） ===")
        for item in hist:
            d = pd.to_datetime(item["rebalance_date"]).strftime("%Y-%m-%d")
            s = pd.to_datetime(item["signal_date"]).strftime("%Y-%m-%d")
            if name_map:
                inds = ", ".join([f"{c}({name_map.get(c, c)})" for c in item["industries"]])
            else:
                inds = ",".join(item["industries"])
            print(
                f"{d} (signal {s}) -> {inds} | pass={item['pass_count']}/{item['candidate_count']} | turnover={item['turnover']:.2%}"
            )


if __name__ == "__main__":
    main()
