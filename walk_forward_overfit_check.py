"""
Walk-forward 过拟合检验（第一步）

目标：
- 训练窗：2019-01-01 ~ 2021-12-31（只在训练窗内搜索权重）
- 测试窗：2022-01-01 ~ 2025-12-31（冻结权重，OOS验证）

对比两组配置（与你当前讨论一致）：
1) min_trades：在满足 CAGR 不低于基准 & 回撤不恶化太多 的约束下，优先最少交易数
2) no_sac_cagr：在满足 CAGR 不低于基准 & 回撤不恶化 的约束下，且 trades<=max_trades 时优先最大 CAGR

说明：
- 只做“选池叠加层”：不改原策略信号；交易进出由交易明细 buy/sell 决定
- 默认 eval=mtm（用于最大回撤/修复等风控口径）
"""

from __future__ import annotations

import argparse
import math
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import optimize_rotation_score as ors
import portfolio_rebalance_sim as prs


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    cagr_tol: float
    dd_worse: float
    max_trades: int
    pick_mode: str  # "min_trades" | "max_cagr" | "max_calmar"


@dataclass(frozen=True)
class WindowPrep:
    universe: List[str]
    trades_all: List[ors.Trade]
    trades_eval: List[ors.Trade]
    indicators: Dict[str, pd.DataFrame]
    calendar: List[pd.Timestamp]
    date_to_idx: Dict[pd.Timestamp, int]
    close_matrix: Dict[str, np.ndarray]
    trade_lookup_idx: Dict[Tuple[str, int], Tuple[int, float]]
    rebalance_map: Dict[pd.Timestamp, pd.Timestamp]
    rebalance_dates: List[pd.Timestamp]
    decision_dates: List[pd.Timestamp]
    ranked_by_decision: Dict[pd.Timestamp, pd.DataFrame]
    corr_by_decision: Dict[pd.Timestamp, Optional[pd.DataFrame]]
    eligible_by_decision: Dict[pd.Timestamp, set[str]]
    strat_feats_by_decision: Dict[pd.Timestamp, pd.DataFrame]
    base_metrics: Dict[str, float]
    base_trades: int
    base_equity: pd.DataFrame


def _build_calendar_from_code(
    *,
    indicators: Dict[str, pd.DataFrame],
    code: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> List[pd.Timestamp]:
    df = indicators.get(str(code))
    if df is None or df.empty:
        return []
    idx = pd.to_datetime(df.index, errors="coerce")
    idx = idx[pd.notna(idx)]
    idx = idx[(idx >= pd.to_datetime(start)) & (idx <= pd.to_datetime(end))]
    if len(idx) == 0:
        return []
    return sorted(pd.to_datetime(pd.Index(idx).unique()).tolist())


def _next_trading_date(calendar: List[pd.Timestamp], dt: pd.Timestamp) -> Optional[pd.Timestamp]:
    if not calendar:
        return None
    cal = pd.to_datetime(calendar)
    j = int(bisect_left(list(cal), pd.to_datetime(dt)))
    if j < 0 or j >= len(cal):
        return None
    return pd.to_datetime(cal[j])


def _infer_single_side_fee_from_trade(
    *,
    trade: ors.Trade,
    close_series: pd.Series,
    default_fee: float = 0.0001,
) -> float:
    """
    从 Trade.factor 反推单边手续费（假设 factor = (sell/buy) * (1-fee)^2）。
    若反推失败则回退到 default_fee。
    """
    try:
        buy_px = float(close_series.loc[pd.to_datetime(trade.buy)])
        sell_px = float(close_series.loc[pd.to_datetime(trade.sell)])
        if not (np.isfinite(buy_px) and np.isfinite(sell_px) and buy_px > 0 and sell_px > 0):
            return float(default_fee)
        gross = float(sell_px) / float(buy_px)
        if not (np.isfinite(gross) and gross > 0):
            return float(default_fee)
        fee_factor = float(trade.factor) / float(gross)
        if not (np.isfinite(fee_factor) and 0 < fee_factor <= 1.0):
            return float(default_fee)
        fee = 1.0 - math.sqrt(float(fee_factor))
        # clamp to sane range
        if not np.isfinite(fee):
            return float(default_fee)
        return float(min(max(fee, 0.0), 0.01))
    except Exception:
        return float(default_fee)


def _close_asof(close_series: pd.Series, dt: pd.Timestamp) -> float:
    """
    返回 dt 当天（若不存在则取 <=dt 的最后一个）close。
    若无可用值返回 NaN。
    """
    dt = pd.to_datetime(dt)
    if dt in close_series.index:
        try:
            return float(close_series.loc[dt])
        except Exception:
            return float("nan")
    sub = close_series.loc[:dt]
    if sub.empty:
        return float("nan")
    try:
        return float(sub.iloc[-1])
    except Exception:
        return float("nan")


def _align_trades_to_calendar(
    *,
    trades: List[ors.Trade],
    calendar: List[pd.Timestamp],
    indicators: Dict[str, pd.DataFrame],
    default_fee: float = 0.0001,
) -> List[ors.Trade]:
    """
    将 trades 的 buy/sell 对齐到给定 calendar（取 >= 原日期的下一交易日），并用对齐后的 close 重新计算 factor。
    """
    if not trades or not calendar:
        return []

    out: List[ors.Trade] = []
    cal = list(pd.to_datetime(calendar))
    for t in trades:
        code = str(t.code)
        df = indicators.get(code)
        if df is None or df.empty or "close" not in df.columns:
            continue
        close = pd.to_numeric(df["close"], errors="coerce").dropna()
        if close.empty:
            continue

        buy2 = _next_trading_date(cal, pd.to_datetime(t.buy))
        sell2 = _next_trading_date(cal, pd.to_datetime(t.sell))
        if buy2 is None or sell2 is None:
            continue
        if pd.to_datetime(sell2) <= pd.to_datetime(buy2):
            continue

        fee = _infer_single_side_fee_from_trade(trade=t, close_series=close, default_fee=float(default_fee))

        buy_px2 = _close_asof(close, buy2)
        sell_px2 = _close_asof(close, sell2)
        if not (np.isfinite(buy_px2) and np.isfinite(sell_px2) and buy_px2 > 0 and sell_px2 > 0):
            continue
        factor2 = float(sell_px2) / float(buy_px2) * float(1.0 - fee) * float(1.0 - fee)
        if not np.isfinite(factor2) or factor2 <= 0:
            continue

        out.append(ors.Trade(code=str(code), buy=pd.to_datetime(buy2), sell=pd.to_datetime(sell2), factor=float(factor2)))

    out.sort(key=lambda x: (x.buy, x.sell, x.code))
    return out


def _make_rebalance_map(
    master_dates: List[pd.Timestamp],
    sim_calendar: List[pd.Timestamp],
    frequency: str,
    timing: str,
) -> Tuple[Dict[pd.Timestamp, pd.Timestamp], List[pd.Timestamp]]:
    start_to_decision = ors.build_period_start_to_decision(master_dates=master_dates, frequency=frequency, timing=timing)
    if not start_to_decision:
        raise RuntimeError("无法构造调仓周期（检查frequency/timing/processed_data覆盖）")

    sim_start = pd.to_datetime(sim_calendar[0])
    sim_end = pd.to_datetime(sim_calendar[-1])

    period_starts = sorted([d for d in start_to_decision.keys() if sim_start <= d <= sim_end])
    init_candidates = [d for d in start_to_decision.keys() if d <= sim_start]
    if not init_candidates:
        raise RuntimeError("找不到回测起始日前的周期起始日（检查processed_data覆盖）")
    init_period_start = max(init_candidates)

    rebalance_map: Dict[pd.Timestamp, pd.Timestamp] = {sim_start: start_to_decision[init_period_start]}
    for d in period_starts:
        rebalance_map[pd.to_datetime(d)] = start_to_decision[pd.to_datetime(d)]

    decision_dates = sorted(pd.to_datetime(pd.Index(list(rebalance_map.values())).unique()).tolist())
    return rebalance_map, decision_dates


def prepare_window(
    *,
    trades_all_global: List[ors.Trade],
    indicators: Dict[str, pd.DataFrame],
    universe: List[str],
    indicator_features: Optional[List[str]] = None,
    start_cut: pd.Timestamp,
    end_cut: pd.Timestamp,
    frequency: str,
    rebalance_timing: str,
    corr_lookback: int,
    smooth_window: int,
    str_lookback_days: int,
    str_shrink_k: float,
    str_min_trades: int,
    elig_min_trades: int,
    calendar_mode: str = "union",  # "union" | "000300"
    calendar_code: str = "000300",
) -> WindowPrep:
    # 用于滚动策略因子（按卖出日滚动）：只需要保证不穿透 end_cut
    trades_all_raw = [t for t in trades_all_global if t.sell <= end_cut]
    if not trades_all_raw:
        raise RuntimeError("按 end_cut 过滤后无交易记录（请检查交易明细/时间范围）")

    trades_eval_raw = [t for t in trades_all_raw if (t.buy >= start_cut) and (t.sell <= end_cut)]
    if not trades_eval_raw:
        raise RuntimeError("该窗口内无可评估交易（请检查start/end）")

    mode = str(calendar_mode or "union").strip().lower()
    if mode not in {"union", "000300"}:
        raise ValueError("calendar_mode 必须为 'union' 或 '000300'")

    if mode == "union":
        # 旧口径：交易日历取 universe 的日期并集（可能包含港股开市但A股休市的日期）
        trades_all = trades_all_raw
        trades_eval = trades_eval_raw

        # 注意：回测/监控的时间范围应由 start_cut/end_cut 决定，而不是被“最后一笔交易卖出日”截断；
        # 否则会出现 meta.end 已到最新，但 equity/positions 只到更早日期的现象。
        start = pd.to_datetime(start_cut)
        end = pd.to_datetime(end_cut)

        all_dates = set()
        for code in universe:
            all_dates.update([d for d in indicators[code].index if start <= d <= end])
        calendar = sorted(pd.to_datetime(list(all_dates)).unique().tolist())
        if not calendar:
            raise RuntimeError("交易日历为空（processed_data 未覆盖该窗口）")

        # 主日历（用于 period_end 决策）：旧口径同样取并集
        master_dates: List[pd.Timestamp] = []
        for code in universe:
            master_dates.extend(pd.to_datetime(indicators[code].index).tolist())
        master_dates = sorted(pd.to_datetime(pd.Index(master_dates).unique()).tolist())
        if not master_dates:
            raise RuntimeError("主日历为空（processed_data）")
    else:
        # A股实盘口径：用 000300 作为主交易日历，并将 buy/sell 对齐到该日历（避免“非A股交易日”）。
        #
        # 重要：对齐 trades_all 不能只用回测窗口内的日历，否则会把窗口前的历史交易（用于滚动str_*特征）
        # “挤压”到窗口起点附近，导致 2022 开局 str_* 全部冷启动为默认值，从而选池/净值路径完全不同。
        cal_sim = _build_calendar_from_code(indicators=indicators, code=str(calendar_code), start=start_cut, end=end_cut)
        cal_all = _build_calendar_from_code(indicators=indicators, code=str(calendar_code), start=pd.Timestamp.min, end=end_cut)

        cal_fallback: List[pd.Timestamp] = []
        if not cal_sim or not cal_all:
            # fallback: 并集（尽量不中断）
            all_dates = set()
            for code in universe:
                all_dates.update([d for d in indicators[code].index if start_cut <= d <= end_cut])
            cal_fallback = sorted(pd.to_datetime(list(all_dates)).unique().tolist())

        if cal_sim and cal_all:
            calendar = cal_sim
            align_calendar = cal_all
        else:
            calendar = cal_fallback
            align_calendar = cal_fallback

        if not calendar:
            raise RuntimeError("交易日历为空（processed_data 未覆盖该窗口）")

        trades_all = _align_trades_to_calendar(trades=trades_all_raw, calendar=align_calendar, indicators=indicators)
        trades_eval = [t for t in trades_all if (t.buy >= start_cut) and (t.sell <= end_cut)]
        if not trades_eval:
            raise RuntimeError("该窗口内无可评估交易（请检查start/end/交易明细覆盖）")

        master_dates = _build_calendar_from_code(
            indicators=indicators, code=str(calendar_code), start=pd.Timestamp.min, end=pd.Timestamp.max
        )
        if not master_dates:
            # fallback：并集
            master_dates = []
            for code in universe:
                master_dates.extend(pd.to_datetime(indicators[code].index).tolist())
            master_dates = sorted(pd.to_datetime(pd.Index(master_dates).unique()).tolist())
        if not master_dates:
            raise RuntimeError("主日历为空（processed_data）")

    date_to_idx = {pd.to_datetime(d): i for i, d in enumerate(calendar)}
    close_matrix = ors.build_close_matrix(indicators, calendar, universe)
    trade_lookup_idx = ors.build_trade_lookup_idx(trades_eval, date_to_idx)

    rebalance_map, decision_dates = _make_rebalance_map(
        master_dates=master_dates, sim_calendar=calendar, frequency=frequency, timing=rebalance_timing
    )
    rebalance_dates = sorted(rebalance_map.keys())

    # 预计算：每个决策日横截面 rank + 相关性
    if indicator_features is None:
        indicator_features = [f for f in ors.FEATURES if not f.startswith("str_")]
    indicator_features = [str(f) for f in (indicator_features or []) if str(f).strip()]
    strat_feats_by_date = ors.compute_strategy_features_by_rebalance(
        trades=trades_all,
        rebalance_dates=decision_dates,
        universe=universe,
        lookback_days=str_lookback_days,
        shrink_k=str_shrink_k,
        min_trades=str_min_trades,
    )
    eligible_by_decision = ors.build_eligibility_by_rebalance(
        strat_feats_by_date=strat_feats_by_date,
        universe=universe,
        min_trades=int(elig_min_trades),
    )

    ranked_by_decision: Dict[pd.Timestamp, pd.DataFrame] = {}
    corr_by_decision: Dict[pd.Timestamp, Optional[pd.DataFrame]] = {}
    for d in decision_dates:
        snap_all = ors.snapshot_features(indicators, d, universe, features=indicator_features)
        strat = strat_feats_by_date.get(pd.to_datetime(d))
        if strat is not None and not strat.empty:
            snap_all = snap_all.join(strat, how="left")
        ranked_by_decision[d] = ors.rank_cross_section(snap_all, ors.FEATURE_DIRECTIONS)
        corr_by_decision[d] = ors.compute_corr_matrix(indicators, d, lookback=corr_lookback, codes=universe)

    base_equity, base_metrics, base_trades = ors.simulate_baseline_all_mtm(
        trades=trades_eval,
        trading_dates=calendar,
        universe=universe,
        close_matrix=close_matrix,
        trade_lookup_idx=trade_lookup_idx,
        date_to_idx=date_to_idx,
    )

    return WindowPrep(
        universe=universe,
        trades_all=trades_all,
        trades_eval=trades_eval,
        indicators=indicators,
        calendar=calendar,
        date_to_idx=date_to_idx,
        close_matrix=close_matrix,
        trade_lookup_idx=trade_lookup_idx,
        rebalance_map=rebalance_map,
        rebalance_dates=rebalance_dates,
        decision_dates=decision_dates,
        ranked_by_decision=ranked_by_decision,
        corr_by_decision=corr_by_decision,
        eligible_by_decision=eligible_by_decision,
        strat_feats_by_decision=strat_feats_by_date,
        base_metrics=base_metrics,
        base_trades=base_trades,
        base_equity=base_equity,
    )


def search_weights(
    *,
    prep: WindowPrep,
    scenario: Scenario,
    trials: int,
    alpha: float,
    seed: int,
    pool_size: int,
    core_codes: List[str],
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
    score_keep_delta: float = 0.0,
    min_hold_rebalances: int = 0,
    eligible_by_rebalance_override: Optional[Dict[pd.Timestamp, set[str]]] = None,
    portfolio_mode: str = "slot_mtm",  # "slot_mtm" | "eqw_rebalance"
    cash_annual_rate: float = 0.0,
    single_side_fee: float = 0.0001,
    catchup_entry: bool = True,
) -> Tuple[Dict[str, float], pd.DataFrame, Dict[str, float], int, float]:
    rng = np.random.default_rng(int(seed))

    rows = []
    base_cagr = float(prep.base_metrics["cagr"])
    base_dd = float(prep.base_metrics["max_drawdown"])

    for i in range(int(trials)):
        w = ors.normalize_weights(ors.dirichlet_weights(rng, ors.FEATURES, alpha=float(alpha)))
        eligible = eligible_by_rebalance_override if eligible_by_rebalance_override is not None else prep.eligible_by_decision
        _eq0, sel, _met0, _executed0, turnover, _by_year0 = ors.simulate_periodic_pool_mtm(
            trades=prep.trades_eval,
            indicators=prep.indicators,
            trading_dates=prep.calendar,
            rebalance_dates=prep.rebalance_dates,
            universe=prep.universe,
            pool_size=int(pool_size),
            weights=w,
            corr_lookback=int(corr_lookback),
            corr_threshold=float(corr_threshold),
            buffer=int(buffer),
            close_matrix=prep.close_matrix,
            trade_lookup_idx=prep.trade_lookup_idx,
            date_to_idx=prep.date_to_idx,
            ranked_by_rebalance=prep.ranked_by_decision,
            corr_by_rebalance=prep.corr_by_decision,
            eligible_by_rebalance=eligible,
            core_codes=list(core_codes) if core_codes else [],
            core_slots=int(core_slots),
            corr_skip_core=(not bool(corr_with_core)) if int(core_slots) > 0 else False,
            rebalance_map=prep.rebalance_map,
            score_keep_delta=float(score_keep_delta),
            min_hold_rebalances=int(min_hold_rebalances),
            cash_annual_rate=0.0,
        )
        if str(portfolio_mode) == "eqw_rebalance":
            targets_by_date = prs.build_targets_by_date(trading_dates=prep.calendar, selection_df=sel, pool_size=int(pool_size))
            eq_s, executed, _by_year, _stats = prs.simulate_eqw_rebalance_equity(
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
            met = ors.compute_mtm_metrics(eq_s)
        else:
            met = _met0
            executed = int(_executed0)
        row = {
            "trial": i,
            "trades": int(executed),
            "turnover_per_rebalance": float(turnover),
            "cagr": float(met.get("cagr", np.nan)),
            "max_drawdown": float(met.get("max_drawdown", np.nan)),
            "calmar": float(met.get("calmar", np.nan)),
            "ulcer_index": float(met.get("ulcer_index", np.nan)),
            "max_tuw_days": float(met.get("max_tuw_days", np.nan)),
            "recovery_days_from_trough": float(met.get("recovery_days_from_trough", np.nan))
            if pd.notna(met.get("recovery_days_from_trough", np.nan))
            else np.nan,
            **{f"w_{k}": float(w.get(k, 0.0)) for k in ors.FEATURES},
        }
        rows.append(row)

    results = pd.DataFrame(rows)
    results = results[np.isfinite(results["cagr"]) & np.isfinite(results["max_drawdown"])].copy()
    results = results.sort_values(["cagr", "trades"], ascending=[False, True]).reset_index(drop=True)

    feasible = results[
        (results["cagr"] >= base_cagr - float(scenario.cagr_tol))
        & (results["max_drawdown"] >= base_dd - float(scenario.dd_worse))
    ].copy()

    if int(scenario.max_trades) > 0:
        feasible2 = feasible[feasible["trades"] <= int(scenario.max_trades)].copy()
        feasible_pick = feasible2 if not feasible2.empty else feasible
    else:
        feasible_pick = feasible

    if feasible_pick.empty:
        best_row = results.iloc[0].to_dict()
    else:
        if scenario.pick_mode == "max_calmar":
            best_row = feasible_pick.sort_values(["calmar", "trades"], ascending=[False, True]).iloc[0].to_dict()
        elif scenario.pick_mode == "max_cagr":
            best_row = feasible_pick.sort_values(["cagr", "trades"], ascending=[False, True]).iloc[0].to_dict()
        else:
            best_row = feasible_pick.sort_values(["trades", "cagr"], ascending=[True, False]).iloc[0].to_dict()

    best_weights = {f: float(best_row.get(f"w_{f}", 0.0)) for f in ors.FEATURES}
    best_weights = ors.normalize_weights(best_weights)

    best_trial = int(best_row.get("trial", -1))
    best_cagr = float(best_row.get("cagr", np.nan))
    best_dd = float(best_row.get("max_drawdown", np.nan))

    return best_weights, results, {"cagr": best_cagr, "max_drawdown": best_dd}, best_trial, float(best_row.get("trades", np.nan))


def simulate_with_weights(
    *,
    prep: WindowPrep,
    weights: Dict[str, float],
    pool_size: int,
    core_codes: List[str],
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
    score_keep_delta: float = 0.0,
    min_hold_rebalances: int = 0,
    eligible_by_rebalance_override: Optional[Dict[pd.Timestamp, set[str]]] = None,
    portfolio_mode: str = "slot_mtm",  # "slot_mtm" | "eqw_rebalance"
    cash_annual_rate: float = 0.0,
    single_side_fee: float = 0.0001,
    catchup_entry: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float], int, float]:
    eligible = eligible_by_rebalance_override if eligible_by_rebalance_override is not None else prep.eligible_by_decision
    eq0, sel, met0, executed0, turnover, _by_year0 = ors.simulate_periodic_pool_mtm(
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
        eligible_by_rebalance=eligible,
        core_codes=list(core_codes) if core_codes else [],
        core_slots=int(core_slots),
        corr_skip_core=(not bool(corr_with_core)) if int(core_slots) > 0 else False,
        rebalance_map=prep.rebalance_map,
        score_keep_delta=float(score_keep_delta),
        min_hold_rebalances=int(min_hold_rebalances),
        cash_annual_rate=0.0,
    )
    if str(portfolio_mode) == "eqw_rebalance":
        targets_by_date = prs.build_targets_by_date(trading_dates=prep.calendar, selection_df=sel, pool_size=int(pool_size))
        eq_s, executed, _by_year, _stats = prs.simulate_eqw_rebalance_equity(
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
        equity_curve = eq_s.reset_index().rename(columns={"index": "date"})
        met = ors.compute_mtm_metrics(eq_s)
        return equity_curve, sel, met, int(executed), float(turnover)

    return eq0, sel, met0, int(executed0), float(turnover)


def fmt(x: float) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "nan"
    return f"{x*100:.2f}%"


def _load_universe_from_trades(trades_xlsx: str) -> List[str]:
    df = pd.read_excel(trades_xlsx, usecols=["指数代码"])
    codes = df["指数代码"].dropna().map(ors.normalize_index_code)
    codes = [c for c in codes.astype(str).tolist() if str(c).strip()]
    return sorted(dict.fromkeys(codes))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trades", default="交易明细_20260103_211114.xlsx")
    parser.add_argument("--processed-dir", default="指数策略/processed_data")
    parser.add_argument("--universe-trades-all", action="store_true", help="从 trades xlsx 自动提取全部指数代码作为 universe（例如192个）")
    parser.add_argument("--universe", default="", help="直接指定候选池（逗号分隔），优先级高于--universe-xlsx/默认池")
    parser.add_argument("--universe-xlsx", default="", help="从“指数有效性分类”Excel加载候选池（为空则使用默认14池）")
    parser.add_argument("--universe-sheet", default=ors.DEFAULT_CLASSIFICATION_SHEET, help="universe-xlsx 的sheet名（默认：全部指数）")
    parser.add_argument("--universe-expect-min", type=float, default=0.7, help="universe-xlsx筛选：期望值(%%)下限")
    parser.add_argument("--universe-sig", default="有效", help="universe-xlsx筛选：显著性分类标签（默认：有效）")
    parser.add_argument("--exclude", default="", help="从候选池排除（逗号分隔）")
    parser.add_argument("--train-start", default="2019-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--test-start", default="2022-01-01")
    parser.add_argument("--test-end", default="2025-12-31")
    parser.add_argument("--frequency", default="quarterly", choices=["quarterly", "monthly"])
    parser.add_argument("--rebalance-timing", default="period_start", choices=["period_start", "period_end"])
    parser.add_argument("--pool-size", type=int, default=4)
    parser.add_argument("--core", default="", help="固定核心指数代码（逗号分隔）；若为空则核心也随轮动动态选择")
    parser.add_argument("--core-slots", type=int, default=2)
    parser.add_argument("--corr-with-core", action="store_true")
    parser.add_argument("--smooth", type=int, default=20)
    parser.add_argument("--corr-lookback", type=int, default=250)
    parser.add_argument("--corr-threshold", type=float, default=0.90)
    parser.add_argument("--buffer", type=int, default=2)
    parser.add_argument("--score-keep-delta", type=float, default=0.0, help="分差门槛：旧池跌出Top(k+buffer)但分数>=Topk边界-Δ仍可保留（Δ=0关闭）")
    parser.add_argument("--min-hold-rebalances", type=int, default=0, help="每个槽位的最小持有调仓次数（0=关闭）")
    parser.add_argument("--str-lookback-days", type=int, default=504)
    parser.add_argument("--str-shrink-k", type=float, default=10.0)
    parser.add_argument("--str-min-trades", type=int, default=5)
    parser.add_argument("--elig-min-trades", type=int, default=0, help="弱过滤：每期入选指数需满足最近str-lookback-days内交易样本数>=N（0=不启用）")
    parser.add_argument(
        "--poshold-source",
        default="position_opt_hold",
        choices=["position_opt_hold", "position_hold"],
        help="poshold因子来源：position_opt_hold=POSITION_OPT_HOLD；position_hold=基于POSITION阈值的持仓占比",
    )
    parser.add_argument("--position-hold-threshold", type=float, default=50.0, help="poshold-source=position_hold 时的阈值（默认50）")
    parser.add_argument("--trials", type=int, default=1500)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--extra-scenarios", action="store_true", help="追加“放宽基准约束”的场景（更适合大母池/低基准回撤时）")
    parser.add_argument("--candidate-pool-size", type=int, default=0, help=">0 启用：每期先做TopK候选池弱过滤（更像‘动态Uxx’）")
    parser.add_argument(
        "--candidate-method",
        default="effectiveness_rank",
        choices=["effectiveness_rank", "hybrid_eff_mom"],
        help="候选池构造方法：effectiveness_rank=用str_*综合评分TopK；hybrid_eff_mom=有效性+动量混合TopK",
    )
    parser.add_argument("--candidate-min-trades", type=int, default=10, help="candidate-method=effectiveness_rank：最小交易样本数（按卖出日滚动）")
    parser.add_argument("--candidate-max-stale-days", type=int, default=10, help="候选池过滤：指标最后日期距asof超过该天数则剔除（0=不检查）")
    parser.add_argument("--candidate-min-close-obs", type=int, default=252, help="候选池过滤：历史收盘价最小样本数（0=不检查）")
    parser.add_argument("--candidate-w-eff", type=float, default=0.65, help="candidate-method=hybrid_eff_mom：有效性分数权重（0~1）")
    parser.add_argument("--candidate-eff-w-mean", type=float, default=0.4, help="effectiveness_rank：str_mean权重")
    parser.add_argument("--candidate-eff-w-tstat", type=float, default=0.3, help="effectiveness_rank：str_tstat权重")
    parser.add_argument("--candidate-eff-w-win", type=float, default=0.2, help="effectiveness_rank：str_win权重")
    parser.add_argument("--candidate-eff-w-n", type=float, default=0.1, help="effectiveness_rank：str_n权重")
    parser.add_argument("--output", default="", help="输出Excel（可选）")
    args = parser.parse_args()

    if bool(args.universe_trades_all):
        universe = _load_universe_from_trades(str(args.trades))
    elif str(args.universe).strip():
        universe = [ors.normalize_index_code(c) for c in str(args.universe).split(",")]
        universe = [c for c in universe if c]
    elif str(args.universe_xlsx).strip():
        universe = ors.load_universe_from_effectiveness_xlsx(
            str(args.universe_xlsx),
            sheet=str(args.universe_sheet),
            expect_min=float(args.universe_expect_min),
            sig_label=str(args.universe_sig),
        )
    else:
        universe = list(ors.UNIVERSE_14)
    exclude = [c.strip() for c in str(args.exclude).split(",") if c.strip()]
    universe = [c for c in universe if c not in set(exclude)]
    trades_all_global = ors.load_trades(args.trades, universe=universe)
    if not trades_all_global:
        raise RuntimeError("未加载到交易记录")

    indicators = ors.load_indicators(args.processed_dir, universe)
    ors.add_derived_features(
        indicators,
        smooth_window=int(args.smooth),
        poshold_source=str(args.poshold_source),
        position_hold_threshold=float(args.position_hold_threshold),
    )

    core_codes = [ors.normalize_index_code(c) for c in str(args.core).split(",") if str(c).strip()]
    core_codes = [c for c in core_codes if c]
    if core_codes:
        missing = [c for c in core_codes if c not in set(universe)]
        if missing:
            raise ValueError(f"core codes 不在 universe 中: {missing}")
        if int(args.core_slots) <= 0:
            args.core_slots = min(len(core_codes), int(args.pool_size))
        if int(args.core_slots) > len(core_codes):
            raise ValueError("core-slots 不能大于 core 代码数量")
        if int(args.core_slots) > int(args.pool_size):
            raise ValueError("core-slots 不能大于 pool-size")

    train_start = pd.to_datetime(args.train_start)
    train_end = pd.to_datetime(args.train_end)
    test_start = pd.to_datetime(args.test_start)
    test_end = pd.to_datetime(args.test_end)

    scenarios = [
        Scenario(
            name="min_trades",
            description="约束内优先最少交易数",
            cagr_tol=0.0,
            dd_worse=0.03,
            max_trades=0,
            pick_mode="min_trades",
        ),
        Scenario(
            name="max_calmar",
            description="约束内优先最大Calmar",
            cagr_tol=0.0,
            dd_worse=0.03,
            max_trades=0,
            pick_mode="max_calmar",
        ),
        Scenario(
            name="no_sac_cagr",
            description="不恶化回撤 + trades上限内优先最大CAGR",
            cagr_tol=0.0,
            dd_worse=0.0,
            max_trades=420,
            pick_mode="max_cagr",
        ),
    ]
    if bool(args.extra_scenarios):
        scenarios.extend(
            [
                Scenario(
                    name="max_cagr_cap",
                    description="放宽基准约束 + trades上限内优先最大CAGR",
                    cagr_tol=1.0,
                    dd_worse=1.0,
                    max_trades=320,
                    pick_mode="max_cagr",
                ),
                Scenario(
                    name="max_calmar_cap",
                    description="放宽基准约束 + trades上限内优先最大Calmar",
                    cagr_tol=1.0,
                    dd_worse=1.0,
                    max_trades=320,
                    pick_mode="max_calmar",
                ),
            ]
        )

    summary_rows = []
    weights_rows = []
    equity_sheets: Dict[str, pd.DataFrame] = {}
    selection_sheets: Dict[str, pd.DataFrame] = {}

    # 训练窗准备
    prep_train = prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=train_start,
        end_cut=train_end,
        frequency=str(args.frequency),
        rebalance_timing=str(args.rebalance_timing),
        corr_lookback=int(args.corr_lookback),
        smooth_window=int(args.smooth),
        str_lookback_days=int(args.str_lookback_days),
        str_shrink_k=float(args.str_shrink_k),
        str_min_trades=int(args.str_min_trades),
        elig_min_trades=int(args.elig_min_trades),
    )

    # 测试窗准备
    prep_test = prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=test_start,
        end_cut=test_end,
        frequency=str(args.frequency),
        rebalance_timing=str(args.rebalance_timing),
        corr_lookback=int(args.corr_lookback),
        smooth_window=int(args.smooth),
        str_lookback_days=int(args.str_lookback_days),
        str_shrink_k=float(args.str_shrink_k),
        str_min_trades=int(args.str_min_trades),
        elig_min_trades=int(args.elig_min_trades),
    )

    eligible_override_train: Optional[Dict[pd.Timestamp, set[str]]] = None
    eligible_override_test: Optional[Dict[pd.Timestamp, set[str]]] = None
    if int(args.candidate_pool_size) > 0:
        if str(args.candidate_method) == "hybrid_eff_mom":
            eligible_override_train = ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
                indicators=prep_train.indicators,
                ranked_by_rebalance=prep_train.ranked_by_decision,
                universe=prep_train.universe,
                topk=int(args.candidate_pool_size),
                w_eff=float(args.candidate_w_eff),
                min_trades=int(args.candidate_min_trades),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
            eligible_override_test = ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
                indicators=prep_test.indicators,
                ranked_by_rebalance=prep_test.ranked_by_decision,
                universe=prep_test.universe,
                topk=int(args.candidate_pool_size),
                w_eff=float(args.candidate_w_eff),
                min_trades=int(args.candidate_min_trades),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
        elif str(args.candidate_method) == "effectiveness_rank":
            eligible_override_train = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
                indicators=prep_train.indicators,
                strat_feats_by_rebalance=prep_train.strat_feats_by_decision,
                universe=prep_train.universe,
                topk=int(args.candidate_pool_size),
                min_trades=int(args.candidate_min_trades),
                w_mean=float(args.candidate_eff_w_mean),
                w_tstat=float(args.candidate_eff_w_tstat),
                w_win=float(args.candidate_eff_w_win),
                w_n=float(args.candidate_eff_w_n),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
            eligible_override_test = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
                indicators=prep_test.indicators,
                strat_feats_by_rebalance=prep_test.strat_feats_by_decision,
                universe=prep_test.universe,
                topk=int(args.candidate_pool_size),
                min_trades=int(args.candidate_min_trades),
                w_mean=float(args.candidate_eff_w_mean),
                w_tstat=float(args.candidate_eff_w_tstat),
                w_win=float(args.candidate_eff_w_win),
                w_n=float(args.candidate_eff_w_n),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
        else:
            raise ValueError("不支持的 candidate-method")

    for prep, tag in [(prep_train, "train"), (prep_test, "test")]:
        summary_rows.append(
            {
                "scenario": "baseline",
                "window": tag,
                "cagr": float(prep.base_metrics.get("cagr", np.nan)),
                "max_drawdown": float(prep.base_metrics.get("max_drawdown", np.nan)),
                "calmar": float(prep.base_metrics.get("calmar", np.nan)),
                "max_tuw_days": float(prep.base_metrics.get("max_tuw_days", np.nan)),
                "recovery_days_from_trough": float(prep.base_metrics.get("recovery_days_from_trough", np.nan)),
                "trades": int(prep.base_trades),
                "turnover_per_rebalance": np.nan,
            }
        )
        equity_sheets[f"baseline_{tag}"] = prep.base_equity

    for sc in scenarios:
        best_weights, train_results, train_best_met, best_trial, best_trades = search_weights(
            prep=prep_train,
            scenario=sc,
            trials=int(args.trials),
            alpha=float(args.alpha),
            seed=int(args.seed),
            pool_size=int(args.pool_size),
            core_codes=core_codes,
            core_slots=int(args.core_slots),
            corr_with_core=bool(args.corr_with_core),
            corr_lookback=int(args.corr_lookback),
            corr_threshold=float(args.corr_threshold),
            buffer=int(args.buffer),
            score_keep_delta=float(args.score_keep_delta),
            min_hold_rebalances=int(args.min_hold_rebalances),
            eligible_by_rebalance_override=eligible_override_train,
        )

        # 训练窗复跑（固定 best_weights）
        train_eq, train_sel, train_met, train_exec, train_turnover = simulate_with_weights(
            prep=prep_train,
            weights=best_weights,
            pool_size=int(args.pool_size),
            core_codes=core_codes,
            core_slots=int(args.core_slots),
            corr_with_core=bool(args.corr_with_core),
            corr_lookback=int(args.corr_lookback),
            corr_threshold=float(args.corr_threshold),
            buffer=int(args.buffer),
            score_keep_delta=float(args.score_keep_delta),
            min_hold_rebalances=int(args.min_hold_rebalances),
            eligible_by_rebalance_override=eligible_override_train,
        )

        # 测试窗 OOS（冻结 best_weights）
        test_eq, test_sel, test_met, test_exec, test_turnover = simulate_with_weights(
            prep=prep_test,
            weights=best_weights,
            pool_size=int(args.pool_size),
            core_codes=core_codes,
            core_slots=int(args.core_slots),
            corr_with_core=bool(args.corr_with_core),
            corr_lookback=int(args.corr_lookback),
            corr_threshold=float(args.corr_threshold),
            buffer=int(args.buffer),
            score_keep_delta=float(args.score_keep_delta),
            min_hold_rebalances=int(args.min_hold_rebalances),
            eligible_by_rebalance_override=eligible_override_test,
        )

        # 汇总
        for tag, prep, met, exec_cnt, turnover in [
            ("train", prep_train, train_met, train_exec, train_turnover),
            ("test", prep_test, test_met, test_exec, test_turnover),
        ]:
            summary_rows.append(
                {
                    "scenario": sc.name,
                    "window": tag,
                    "cagr": float(met.get("cagr", np.nan)),
                    "max_drawdown": float(met.get("max_drawdown", np.nan)),
                    "calmar": float(met.get("calmar", np.nan)),
                    "max_tuw_days": float(met.get("max_tuw_days", np.nan)),
                    "recovery_days_from_trough": float(met.get("recovery_days_from_trough", np.nan)),
                    "trades": int(exec_cnt),
                    "turnover_per_rebalance": float(turnover),
                }
            )

        weights_rows.append({"scenario": sc.name, **{f: float(best_weights.get(f, 0.0)) for f in ors.FEATURES}})

        equity_sheets[f"{sc.name}_train"] = train_eq
        selection_sheets[f"{sc.name}_train_sel"] = train_sel
        equity_sheets[f"{sc.name}_test"] = test_eq
        selection_sheets[f"{sc.name}_test_sel"] = test_sel

        # 保存训练搜索结果（可选）
        equity_sheets[f"{sc.name}_train_search_top200"] = train_results.head(200)

    summary = pd.DataFrame(summary_rows)
    # 衍生：相对 baseline 的差分
    base_train = summary[(summary["scenario"] == "baseline") & (summary["window"] == "train")].iloc[0]
    base_test = summary[(summary["scenario"] == "baseline") & (summary["window"] == "test")].iloc[0]
    for idx, r in summary.iterrows():
        if r["scenario"] == "baseline":
            summary.loc[idx, "cagr_diff_vs_base"] = 0.0
            summary.loc[idx, "dd_diff_vs_base"] = 0.0
            continue
        base = base_train if r["window"] == "train" else base_test
        summary.loc[idx, "cagr_diff_vs_base"] = float(r["cagr"]) - float(base["cagr"])
        summary.loc[idx, "dd_diff_vs_base"] = float(r["max_drawdown"]) - float(base["max_drawdown"])

    weights_df = pd.DataFrame(weights_rows)

    print("\n=== Walk-forward 结果（训练选权重 -> 测试冻结） ===")
    print(
        f"train={train_start.date()}..{train_end.date()}  test={test_start.date()}..{test_end.date()}  "
        f"freq={args.frequency} timing={args.rebalance_timing} pool={args.pool_size} core_slots={args.core_slots}"
    )
    for tag in ["train", "test"]:
        b = summary[(summary["scenario"] == "baseline") & (summary["window"] == tag)].iloc[0]
        print(
            f"\n[{tag}] baseline: CAGR={fmt(float(b['cagr']))} maxDD={fmt(float(b['max_drawdown']))} "
            f"trades={int(b['trades'])}"
        )
        for sc in scenarios:
            r = summary[(summary["scenario"] == sc.name) & (summary["window"] == tag)].iloc[0]
            print(
                f"  {sc.name}: CAGR={fmt(float(r['cagr']))} (diff {fmt(float(r['cagr_diff_vs_base']))}) "
                f"maxDD={fmt(float(r['max_drawdown']))} (diff {fmt(float(r['dd_diff_vs_base']))}) "
                f"trades={int(r['trades'])} turnover/reb={float(r['turnover_per_rebalance']):.2f}"
            )

    output = args.output
    if not output:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = f"walk_forward_overfit_check_{ts}.xlsx"

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame(
            [
                {
                    "train_start": str(train_start.date()),
                    "train_end": str(train_end.date()),
                    "test_start": str(test_start.date()),
                    "test_end": str(test_end.date()),
                    "frequency": str(args.frequency),
                    "rebalance_timing": str(args.rebalance_timing),
                    "pool_size": int(args.pool_size),
                    "core_slots": int(args.core_slots),
                    "corr_with_core": bool(args.corr_with_core),
                    "smooth": int(args.smooth),
                    "corr_lookback": int(args.corr_lookback),
                    "corr_threshold": float(args.corr_threshold),
                    "buffer": int(args.buffer),
                    "score_keep_delta": float(args.score_keep_delta),
                    "min_hold_rebalances": int(args.min_hold_rebalances),
                    "str_lookback_days": int(args.str_lookback_days),
                    "str_shrink_k": float(args.str_shrink_k),
                    "str_min_trades": int(args.str_min_trades),
                    "trials": int(args.trials),
                    "alpha": float(args.alpha),
                    "seed": int(args.seed),
                    "candidate_pool_size": int(args.candidate_pool_size),
                    "candidate_method": str(args.candidate_method),
                    "candidate_min_trades": int(args.candidate_min_trades),
                    "candidate_max_stale_days": int(args.candidate_max_stale_days),
                    "candidate_min_close_obs": int(args.candidate_min_close_obs),
                    "candidate_w_eff": float(args.candidate_w_eff),
                    "candidate_eff_w_mean": float(args.candidate_eff_w_mean),
                    "candidate_eff_w_tstat": float(args.candidate_eff_w_tstat),
                    "candidate_eff_w_win": float(args.candidate_eff_w_win),
                    "candidate_eff_w_n": float(args.candidate_eff_w_n),
                }
            ]
        ).to_excel(writer, sheet_name="config", index=False)

        summary.to_excel(writer, sheet_name="summary", index=False)
        weights_df.to_excel(writer, sheet_name="weights", index=False)

        for name, df in equity_sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
        for name, df in selection_sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)

    print(f"\n已保存: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
