"""
周度切换（A 方案）：月度选池不变，周五收盘后决定“下周运行进攻/防守”。

用户意图
- 两套策略各自按“月度(period_end)选池 + 月度等权再平衡”运行：
  - attack：进攻权重（baseline）
  - defense：防守权重（retrained/val更优）
- 每周五收盘后，用 000905(中证500) 的“周线下行趋势 + 周线ADX”决定下周跑哪套：
    若 BASICTREND_DOWN_SHORT=1 且 ADX<40 -> defense
    否则 -> attack（包含强熊：down_short=1 且 ADX>=40 仍走进攻）

实现两种组合切换口径（都输出对比）：
1) soft：不强平，只切“新开仓/空槽填充时所用的 targets”（持仓继续按原信号卖出）
2) hard：在“每周首个交易日收盘”强制平仓后，再按新 regime 的 targets 开仓（会增加换手/可能砍掉大赢家）

重要口径说明（避免未来信息）
- weekly 数据 date 使用 W-FRI 标签（即使周五休市也会是该周Friday标签）。
- 对于某个交易周（week_start..week_end），本周 regime 使用“上周Friday标签”的周线指标：
    decision_label = week_start - Week(weekday=4)  # 上周五
  这等价于“上周五收盘后决定本周”。

输出：一个 Excel（summary / weekly_gate / equity_* / monthly / quarterly / selection_*）
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.tseries.offsets import Week

import optimize_rotation_score as ors
import portfolio_rebalance_sim as prs
import walk_forward_overfit_check as wf


def _parse_range(s: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    parts = str(s).split("..")
    if len(parts) != 2:
        raise ValueError(f"--eval-window 格式应为 'YYYY-MM-DD..YYYY-MM-DD'，但收到: {s}")
    return pd.to_datetime(parts[0].strip()), pd.to_datetime(parts[1].strip())


def _load_weights_and_sel(path: str) -> Tuple[Dict[str, float], dict, dict]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    sel = obj.get("selection") or {}
    if not isinstance(sel, dict):
        raise ValueError("params.selection 格式不正确（应为dict）")
    weights = sel.get("weights") or {}
    if not isinstance(weights, dict) or not weights:
        raise ValueError("params.selection.weights 为空或格式不正确")
    weights = ors.normalize_weights({str(k): float(v) for k, v in weights.items()})
    return weights, obj, sel


def _load_universe_and_names(trades_xlsx: str) -> Tuple[List[str], Dict[str, str]]:
    df = pd.read_excel(trades_xlsx, usecols=["指数代码", "指数名称"])
    df = df.dropna(subset=["指数代码"]).copy()
    df["code"] = df["指数代码"].map(ors.normalize_index_code)
    df["name"] = df["指数名称"].astype(str)
    df = df[df["code"].astype(str).str.strip().astype(bool)]
    codes = sorted(dict.fromkeys(df["code"].astype(str).tolist()))
    name_map: Dict[str, str] = {}
    for c, g in df.groupby("code"):
        vc = g["name"].value_counts()
        if not vc.empty:
            name_map[str(c)] = str(vc.index[0])
    return codes, name_map


def _merge_eligibility(
    *,
    base: Dict[pd.Timestamp, set[str]],
    extra: Dict[pd.Timestamp, set[str]],
    min_needed: int,
) -> Dict[pd.Timestamp, set[str]]:
    if not base:
        return extra
    out: Dict[pd.Timestamp, set[str]] = {}
    for d, s in extra.items():
        d = pd.to_datetime(d)
        s2 = set(s)
        b = base.get(d)
        if b:
            inter = set(b).intersection(s2)
            out[d] = inter if len(inter) >= int(min_needed) else s2
        else:
            out[d] = s2
    return out


@dataclass(frozen=True)
class WeeklyGateRow:
    decision_label: pd.Timestamp
    weekly_date: pd.Timestamp
    adx: float
    down_short: int
    state: str  # "attack" | "defense"


def _load_weekly_gate_series(weekly_csv: str) -> pd.DataFrame:
    df = pd.read_csv(weekly_csv)
    if "date" not in df.columns:
        raise ValueError(f"weekly file missing 'date': {weekly_csv}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if df.empty:
        raise ValueError(f"weekly file empty after date parse: {weekly_csv}")

    required = {"DMP", "DMN", "ADX", "MA30", "MA60", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"weekly file missing columns {sorted(missing)}: {weekly_csv}")

    dmp = pd.to_numeric(df["DMP"], errors="coerce")
    dmn = pd.to_numeric(df["DMN"], errors="coerce")
    adx = pd.to_numeric(df["ADX"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")
    ma30 = pd.to_numeric(df["MA30"], errors="coerce")
    ma60 = pd.to_numeric(df["MA60"], errors="coerce")
    ma60_slope = ma60.diff()

    down = (dmn > dmp) & (adx > dmp) & (close < ma30) & (ma60_slope < 0)
    df["BASICTREND_DOWN_SHORT"] = down.fillna(False).astype(int)
    df["ADX"] = adx
    return df[["date", "ADX", "BASICTREND_DOWN_SHORT"]].copy()


def _asof_pick_weekly_row(weekly: pd.DataFrame, asof: pd.Timestamp) -> Optional[pd.Series]:
    if weekly.empty:
        return None
    w = weekly
    pos = int(w["date"].searchsorted(pd.to_datetime(asof), side="right") - 1)
    if pos < 0:
        return None
    return w.iloc[pos]


def _gate_state_from_weekly_row(row: Optional[pd.Series], *, adx_th: float) -> str:
    if row is None:
        return "attack"
    down = int(pd.to_numeric(row.get("BASICTREND_DOWN_SHORT", 0), errors="coerce") or 0)
    adx = float(pd.to_numeric(row.get("ADX", np.nan), errors="coerce"))
    if down == 1 and np.isfinite(adx) and float(adx) < float(adx_th):
        return "defense"
    return "attack"


def _build_weekly_regime_by_date(
    *,
    trading_dates: List[pd.Timestamp],
    weekly_000905: pd.DataFrame,
    adx_th: float,
) -> Tuple[Dict[pd.Timestamp, str], pd.DataFrame]:
    dates = pd.to_datetime(pd.Index(trading_dates)).sort_values()
    if dates.empty:
        return {}, pd.DataFrame()

    # group by ISO week (year, week)
    iso = dates.isocalendar()
    keys = list(zip(iso["year"].astype(int).tolist(), iso["week"].astype(int).tolist()))

    regime_by_date: Dict[pd.Timestamp, str] = {}
    rows: List[dict] = []

    # iterate week blocks
    start = 0
    while start < len(dates):
        y, w = keys[start]
        end = start
        while end < len(dates) and keys[end] == (y, w):
            end += 1
        block = dates[start:end]
        week_start = pd.to_datetime(block[0])
        week_end = pd.to_datetime(block[-1])

        # 上周五标签（上周五收盘后决定本周）
        decision_label = pd.to_datetime(week_start - Week(weekday=4))
        wrow = _asof_pick_weekly_row(weekly_000905, decision_label)
        if wrow is None:
            weekly_date = pd.NaT
            adx = np.nan
            down_short = 0
            state = "attack"
        else:
            weekly_date = pd.to_datetime(wrow["date"])
            adx = float(pd.to_numeric(wrow.get("ADX", np.nan), errors="coerce"))
            down_short = int(pd.to_numeric(wrow.get("BASICTREND_DOWN_SHORT", 0), errors="coerce") or 0)
            state = _gate_state_from_weekly_row(wrow, adx_th=float(adx_th))

        for d in block:
            regime_by_date[pd.to_datetime(d)] = state

        rows.append(
            {
                "week_start": week_start,
                "week_end": week_end,
                "decision_label": decision_label,
                "weekly_date_used": weekly_date,
                "weekly_adx": adx,
                "BASICTREND_DOWN_SHORT": down_short,
                "state": state,
            }
        )

        start = end

    gate_df = pd.DataFrame(rows).sort_values("week_start").reset_index(drop=True)
    return regime_by_date, gate_df


def _bench_equity_from_close(close: pd.Series) -> pd.Series:
    s = pd.to_numeric(close, errors="coerce").dropna()
    if s.empty:
        return pd.Series(dtype=float)
    s = s.sort_index()
    return (s / float(s.iloc[0])).astype(float)


def _period_returns(equity: pd.Series, freq: str) -> pd.Series:
    eq = pd.to_numeric(equity, errors="coerce").dropna()
    if eq.empty:
        return pd.Series(dtype=float)
    grp = eq.groupby(eq.index.to_period(freq))
    out = grp.apply(lambda s: float(s.iloc[-1] / s.iloc[0] - 1.0) if len(s) >= 2 else np.nan)
    out.index = out.index.to_timestamp(how="end")
    return out.dropna().sort_index()


def _win_rate(a: pd.Series, b: pd.Series) -> float:
    df = pd.DataFrame({"a": a, "b": b}).dropna()
    if df.empty:
        return float("nan")
    return float((df["a"] > df["b"]).mean())


def _simulate_selection(
    *,
    prep: wf.WindowPrep,
    weights: Dict[str, float],
    eligible_by_decision: Dict[pd.Timestamp, set[str]],
    pool_size: int,
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
    score_keep_delta: float,
    min_hold_rebalances: int,
) -> Tuple[pd.DataFrame, float]:
    _eq0, sel, _met0, _executed0, turnover, _by_year = ors.simulate_periodic_pool_mtm(
        trades=prep.trades_eval,
        indicators=prep.indicators,
        trading_dates=prep.calendar,
        rebalance_dates=prep.rebalance_dates,
        universe=prep.universe,
        pool_size=int(pool_size),
        weights=weights,
        corr_lookback=int(corr_lookback),
        corr_threshold=float(corr_threshold),
        buffer=int(buffer),
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        ranked_by_rebalance=prep.ranked_by_decision,
        corr_by_rebalance=prep.corr_by_decision,
        eligible_by_rebalance=eligible_by_decision,
        core_codes=[],
        core_slots=int(core_slots),
        corr_skip_core=(not bool(corr_with_core)) if int(core_slots) > 0 else False,
        rebalance_map=prep.rebalance_map,
        score_keep_delta=float(score_keep_delta),
        min_hold_rebalances=int(min_hold_rebalances),
        cash_annual_rate=0.0,
    )
    return sel, float(turnover)


def _simulate_portfolio(
    *,
    prep: wf.WindowPrep,
    targets_by_date: Dict[pd.Timestamp, List[str]],
    pool_size: int,
    core_slots: int,
    cash_annual_rate: float,
    single_side_fee: float,
    catchup_entry: bool,
) -> Tuple[pd.Series, int, pd.Series, Dict[str, float]]:
    return prs.simulate_eqw_rebalance_equity(
        trading_dates=prep.calendar,
        targets_by_date=targets_by_date,
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        pool_size=int(pool_size),
        core_slots=int(core_slots),
        cash_annual_rate=float(cash_annual_rate),
        single_side_fee=float(single_side_fee),
        rebalance_dates=prep.rebalance_dates,
        force_close_end_keys=set(),
        catchup_entry=bool(catchup_entry),
    )


def _simulate_portfolio_hard_switch(
    *,
    prep: wf.WindowPrep,
    targets_by_date: Dict[pd.Timestamp, List[str]],
    force_liquidate_dates: set[pd.Timestamp],
    pool_size: int,
    core_slots: int,
    cash_annual_rate: float,
    single_side_fee: float,
    catchup_entry: bool,
) -> Tuple[pd.Series, int, pd.Series, Dict[str, float]]:
    return prs.simulate_eqw_rebalance_equity_with_forced_liquidation(
        trading_dates=prep.calendar,
        targets_by_date=targets_by_date,
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        pool_size=int(pool_size),
        core_slots=int(core_slots),
        cash_annual_rate=float(cash_annual_rate),
        single_side_fee=float(single_side_fee),
        rebalance_dates=prep.rebalance_dates,
        force_close_end_keys=set(),
        catchup_entry=bool(catchup_entry),
        force_liquidate_dates=set(force_liquidate_dates),
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Weekly switch eval: monthly pool selection + weekly regime gate")
    p.add_argument("--attack-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument(
        "--defense-params",
        default="归档_20260106_稳健版/params/u192_monthly_candidate50_valSelect_2019-01-01_2021-12-31_2022-01-01_2023-12-31_2024-01-01_2025-12-31_20260112_074848.json",
    )
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--weekly-000905", default="指数策略/processed_weekly/000905_weekly.csv")
    p.add_argument("--adx-th", type=float, default=40.0)
    p.add_argument("--eval-window", default="2022-01-01..2026-01-09")
    p.add_argument("--cash-annual-rate", type=float, default=0.015)
    p.add_argument("--single-side-fee", type=float, default=0.0001)
    p.add_argument("--no-catchup-entry", action="store_true", help="关闭 catch-up entry（默认开启）")
    p.add_argument("--out", default="")
    args = p.parse_args()

    w_attack, obj_attack, sel_attack = _load_weights_and_sel(str(args.attack_params))
    w_def, _obj_def, _sel_def = _load_weights_and_sel(str(args.defense_params))

    # selection params: use attack as canonical
    frequency = str(obj_attack.get("frequency", "monthly"))
    rebalance_timing = str(obj_attack.get("rebalance_timing", "period_end"))
    pool_size = int(obj_attack.get("pool_size", 4))
    core_slots = int(sel_attack.get("core_slots", 0))
    corr_with_core = bool(sel_attack.get("corr_with_core", True))
    corr_lookback = int(sel_attack.get("corr_lookback", 120))
    corr_threshold = float(sel_attack.get("corr_threshold", 0.98))
    buffer = int(sel_attack.get("buffer", 6))
    score_keep_delta = float(sel_attack.get("score_keep_delta", 0.0))
    min_hold_rebalances = int(sel_attack.get("min_hold_rebalances", 2))
    smooth_window = int(sel_attack.get("smooth_window", 20))
    poshold_source = str(sel_attack.get("poshold_source", "position_opt_hold"))
    position_hold_threshold = float(sel_attack.get("position_hold_threshold", 50.0))

    strat = sel_attack.get("strategy_features", {}) if isinstance(sel_attack.get("strategy_features", {}), dict) else {}
    str_lookback_days = int(strat.get("str_lookback_days", 1095))
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades_tstat = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    # candidate pool
    cp = sel_attack.get("candidate_pool", {}) if isinstance(sel_attack.get("candidate_pool", {}), dict) else {}
    cand_topk = int(cp.get("pool_size", 50))
    cand_min_trades = int(cp.get("min_trades", 10))
    cand_max_stale = int(cp.get("max_stale_days", 10))
    cand_min_close_obs = int(cp.get("min_close_obs", 252))
    eff_w = cp.get("effectiveness_rank_weights", {}) if isinstance(cp.get("effectiveness_rank_weights", {}), dict) else {}
    cand_w_mean = float(eff_w.get("str_mean", 0.4))
    cand_w_tstat = float(eff_w.get("str_tstat", 0.3))
    cand_w_win = float(eff_w.get("str_win", 0.2))
    cand_w_n = float(eff_w.get("str_n", 0.1))

    start_cut, end_cut = _parse_range(str(args.eval_window))
    universe, _code_to_name = _load_universe_and_names(str(args.trades))
    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    if not trades_all_global:
        raise RuntimeError("未加载到交易记录（trades为空）")

    indicators = ors.load_indicators(str(args.processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=smooth_window,
        poshold_source=poshold_source,
        position_hold_threshold=position_hold_threshold,
    )

    prep = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=start_cut,
        end_cut=end_cut,
        frequency=frequency,
        rebalance_timing=rebalance_timing,
        corr_lookback=corr_lookback,
        smooth_window=smooth_window,
        str_lookback_days=str_lookback_days,
        str_shrink_k=str_shrink_k,
        str_min_trades=str_min_trades_tstat,
        elig_min_trades=elig_min_trades,
    )

    # candidate eligibility (TopK effectiveness_rank) merged with base eligibility
    cand_base = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
        indicators=prep.indicators,
        strat_feats_by_rebalance=prep.strat_feats_by_decision,
        universe=prep.universe,
        topk=int(cand_topk),
        min_trades=int(cand_min_trades),
        w_mean=float(cand_w_mean),
        w_tstat=float(cand_w_tstat),
        w_win=float(cand_w_win),
        w_n=float(cand_w_n),
        max_stale_days=int(cand_max_stale),
        min_close_obs=int(cand_min_close_obs),
    )
    eligible = _merge_eligibility(base=prep.eligible_by_decision, extra=cand_base, min_needed=int(pool_size))

    # selections for both strategies
    sel_attack_df, turnover_attack = _simulate_selection(
        prep=prep,
        weights=w_attack,
        eligible_by_decision=eligible,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
    )
    sel_def_df, turnover_def = _simulate_selection(
        prep=prep,
        weights=w_def,
        eligible_by_decision=eligible,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
    )

    targets_attack = prs.build_targets_by_date(trading_dates=prep.calendar, selection_df=sel_attack_df, pool_size=int(pool_size))
    targets_def = prs.build_targets_by_date(trading_dates=prep.calendar, selection_df=sel_def_df, pool_size=int(pool_size))

    # weekly regime schedule
    weekly_series = _load_weekly_gate_series(str(args.weekly_000905))
    regime_by_date, weekly_gate_df = _build_weekly_regime_by_date(
        trading_dates=prep.calendar,
        weekly_000905=weekly_series,
        adx_th=float(args.adx_th),
    )

    # combined targets (soft/hard share the same per-day target codes)
    combined_targets: Dict[pd.Timestamp, List[str]] = {}
    for d in pd.to_datetime(prep.calendar):
        st = str(regime_by_date.get(pd.to_datetime(d), "attack"))
        combined_targets[pd.to_datetime(d)] = list(targets_def[pd.to_datetime(d)] if st == "defense" else targets_attack[pd.to_datetime(d)])

    # hard switch dates: week_start dates where state differs from previous week
    force_liquidate_dates: set[pd.Timestamp] = set()
    if not weekly_gate_df.empty:
        prev_state: Optional[str] = None
        for _, r in weekly_gate_df.iterrows():
            ws = pd.to_datetime(r["week_start"])
            st = str(r.get("state", "attack"))
            if prev_state is not None and st != prev_state:
                force_liquidate_dates.add(ws)
            prev_state = st

    catchup_entry = not bool(args.no_catchup_entry)

    # simulate base portfolios
    eq_attack, _exec_a, _by_year_a, stats_a = _simulate_portfolio(
        prep=prep,
        targets_by_date=targets_attack,
        pool_size=pool_size,
        core_slots=core_slots,
        cash_annual_rate=float(args.cash_annual_rate),
        single_side_fee=float(args.single_side_fee),
        catchup_entry=catchup_entry,
    )
    met_attack = ors.compute_mtm_metrics(eq_attack)

    eq_defense, _exec_d, _by_year_d, stats_d = _simulate_portfolio(
        prep=prep,
        targets_by_date=targets_def,
        pool_size=pool_size,
        core_slots=core_slots,
        cash_annual_rate=float(args.cash_annual_rate),
        single_side_fee=float(args.single_side_fee),
        catchup_entry=catchup_entry,
    )
    met_defense = ors.compute_mtm_metrics(eq_defense)

    # weekly switch variants
    eq_soft, _exec_s, _by_year_s, stats_s = _simulate_portfolio(
        prep=prep,
        targets_by_date=combined_targets,
        pool_size=pool_size,
        core_slots=core_slots,
        cash_annual_rate=float(args.cash_annual_rate),
        single_side_fee=float(args.single_side_fee),
        catchup_entry=catchup_entry,
    )
    met_soft = ors.compute_mtm_metrics(eq_soft)

    eq_hard, _exec_h, _by_year_h, stats_h = _simulate_portfolio_hard_switch(
        prep=prep,
        targets_by_date=combined_targets,
        force_liquidate_dates=force_liquidate_dates,
        pool_size=pool_size,
        core_slots=core_slots,
        cash_annual_rate=float(args.cash_annual_rate),
        single_side_fee=float(args.single_side_fee),
        catchup_entry=catchup_entry,
    )
    met_hard = ors.compute_mtm_metrics(eq_hard)

    # benchmark: HS300
    hs300 = ors.load_indicators(str(args.processed_dir), ["000300"]).get("000300")
    hs300_eq = pd.Series(dtype=float)
    if hs300 is not None and not hs300.empty and "close" in hs300.columns:
        hs300_eq = _bench_equity_from_close(pd.to_numeric(hs300["close"], errors="coerce"))
        hs300_eq = hs300_eq.reindex(eq_attack.index).ffill().dropna()

    # period tables
    monthly = pd.DataFrame(
        {
            "attack": _period_returns(eq_attack, "M"),
            "defense": _period_returns(eq_defense, "M"),
            "weekly_soft": _period_returns(eq_soft, "M"),
            "weekly_hard": _period_returns(eq_hard, "M"),
            "hs300": _period_returns(hs300_eq, "M") if not hs300_eq.empty else pd.Series(dtype=float),
        }
    ).sort_index()
    for c in ["weekly_soft", "weekly_hard", "defense"]:
        monthly[f"{c}_minus_attack"] = monthly[c] - monthly["attack"]

    quarterly = pd.DataFrame(
        {
            "attack": _period_returns(eq_attack, "Q"),
            "defense": _period_returns(eq_defense, "Q"),
            "weekly_soft": _period_returns(eq_soft, "Q"),
            "weekly_hard": _period_returns(eq_hard, "Q"),
            "hs300": _period_returns(hs300_eq, "Q") if not hs300_eq.empty else pd.Series(dtype=float),
        }
    ).sort_index()
    for c in ["weekly_soft", "weekly_hard", "defense"]:
        quarterly[f"{c}_minus_attack"] = quarterly[c] - quarterly["attack"]

    # summary
    def _summary_row(name: str, met: dict, stats: dict, turnover: float) -> dict:
        return {
            "variant": name,
            "cagr": float(met.get("cagr", np.nan)),
            "max_drawdown": float(met.get("max_drawdown", np.nan)),
            "calmar": float(met.get("calmar", np.nan)),
            "ulcer_index": float(met.get("ulcer_index", np.nan)),
            "entries_total": float(stats.get("signal_entries", 0.0)) + float(stats.get("catchup_entries", 0.0)),
            "signal_entries": float(stats.get("signal_entries", 0.0)),
            "catchup_entries": float(stats.get("catchup_entries", 0.0)),
            "forced_liquidation_events": float(stats.get("forced_liquidation_events", 0.0)),
            "forced_liquidation_positions": float(stats.get("forced_liquidation_positions", 0.0)),
            "forced_liquidation_notional": float(stats.get("forced_liquidation_notional", 0.0)),
            "rebalance_events": float(stats.get("rebalance_events", 0.0)),
            "turnover_per_rebalance_avg": float(turnover),
            "monthly_winrate_vs_hs300": _win_rate(monthly[name], monthly["hs300"]) if ("hs300" in monthly.columns and name in monthly.columns) else np.nan,
            "quarterly_winrate_vs_hs300": _win_rate(quarterly[name], quarterly["hs300"]) if ("hs300" in quarterly.columns and name in quarterly.columns) else np.nan,
        }

    summary = pd.DataFrame(
        [
            _summary_row("attack", met_attack, stats_a, turnover_attack),
            _summary_row("defense", met_defense, stats_d, turnover_def),
            _summary_row("weekly_soft", met_soft, stats_s, turnover_attack),
            _summary_row("weekly_hard", met_hard, stats_h, turnover_attack),
        ]
    )

    # output
    out_path = str(args.out).strip()
    if not out_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"weekly_switch_attack_defense_eval_{ts}.xlsx"
    out_path = str(Path(out_path).resolve())

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        weekly_gate_df.to_excel(writer, sheet_name="weekly_gate", index=False)

        eq_attack.reset_index().rename(columns={"index": "date", 0: "equity"}).to_excel(writer, sheet_name="equity_attack", index=False)
        eq_defense.reset_index().rename(columns={"index": "date", 0: "equity"}).to_excel(writer, sheet_name="equity_defense", index=False)
        eq_soft.reset_index().rename(columns={"index": "date", 0: "equity"}).to_excel(writer, sheet_name="equity_weekly_soft", index=False)
        eq_hard.reset_index().rename(columns={"index": "date", 0: "equity"}).to_excel(writer, sheet_name="equity_weekly_hard", index=False)

        sel_attack_df.to_excel(writer, sheet_name="selection_attack", index=False)
        sel_def_df.to_excel(writer, sheet_name="selection_defense", index=False)

        monthly.reset_index().rename(columns={"index": "month_end"}).to_excel(writer, sheet_name="monthly", index=False)
        quarterly.reset_index().rename(columns={"index": "quarter_end"}).to_excel(writer, sheet_name="quarterly", index=False)

        cfg = pd.DataFrame(
            [
                {"key": "attack_params", "value": str(args.attack_params)},
                {"key": "defense_params", "value": str(args.defense_params)},
                {"key": "trades", "value": str(args.trades)},
                {"key": "processed_dir", "value": str(args.processed_dir)},
                {"key": "weekly_000905", "value": str(args.weekly_000905)},
                {"key": "eval_window", "value": str(args.eval_window)},
                {"key": "frequency", "value": frequency},
                {"key": "rebalance_timing", "value": rebalance_timing},
                {"key": "pool_size", "value": pool_size},
                {"key": "core_slots", "value": core_slots},
                {"key": "corr_threshold", "value": corr_threshold},
                {"key": "corr_lookback", "value": corr_lookback},
                {"key": "buffer", "value": buffer},
                {"key": "score_keep_delta", "value": score_keep_delta},
                {"key": "min_hold_rebalances", "value": min_hold_rebalances},
                {"key": "cash_annual_rate", "value": float(args.cash_annual_rate)},
                {"key": "single_side_fee", "value": float(args.single_side_fee)},
                {"key": "catchup_entry", "value": bool(catchup_entry)},
                {"key": "adx_th", "value": float(args.adx_th)},
                {"key": "candidate_topk", "value": int(cand_topk)},
                {"key": "candidate_min_trades", "value": int(cand_min_trades)},
                {"key": "candidate_max_stale_days", "value": int(cand_max_stale)},
                {"key": "candidate_min_close_obs", "value": int(cand_min_close_obs)},
                {"key": "hard_switch_force_liquidate_dates", "value": ",".join(sorted([d.strftime("%Y-%m-%d") for d in force_liquidate_dates]))},
            ]
        )
        cfg.to_excel(writer, sheet_name="config", index=False)

    print(f"已写入: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

