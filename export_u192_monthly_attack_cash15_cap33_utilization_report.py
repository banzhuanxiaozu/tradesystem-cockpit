"""
报告：baseline（月度period_end选池 + 严格按交易明细 buy/sell）加入现金年化 1.5% 后，
对比“提高资金利用效率”的仓位管理方案（单标的最大 33%，不做中途再平衡/加减仓）。

方案定义（cap33_utilization）：
- 只在“信号开仓日”决定该笔交易的投入金额（之后一直持有到卖出日，不加仓不减仓）
- 每笔新开仓的目标投入 = min( max_weight, 1/n_open_after_today ) * 当前权益（权益=现金+持仓市值）
  - max_weight=33%
  - n_open_after_today：当日开仓完成后的持仓数量（最多4）
- 若现金不足，按“剩余现金/剩余新开仓数”做公平缩放（保证同日多笔不会前面吃完现金）
- 持仓期间：用 close 做 MTM（用于回撤/修复统计）；到卖出日用 trade.factor 结算（与 baseline 一致）
- 现金：自然日年化 1.5% 计息
- 手续费：使用交易明细的 factor（其中已包含 fee=1bp 假设），不重复扣费

输出：Excel（summary + equity + selection）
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

import optimize_rotation_score as ors
import walk_forward_overfit_check as wf
from sweep_u192_monthly_regime_gate import _load_universe_and_names, _merge_eligibility


@dataclass
class OpenPos:
    code: str
    entry_value: float
    entry_price: float
    sell_idx: int
    factor: float


@dataclass
class SharePos:
    code: str
    shares: float
    sell_idx: int


def _parse_date(s: str) -> pd.Timestamp:
    s = str(s).strip()
    if not s:
        raise ValueError("date 为空")
    return pd.to_datetime(s)


def _rf_factor(annual_rate: float, days: int) -> float:
    r = float(annual_rate)
    if (not np.isfinite(r)) or r <= 0 or days <= 0:
        return 1.0
    return float((1.0 + r) ** (float(days) / 365.25))


def _build_pool_by_date(
    trading_dates: List[pd.Timestamp],
    selection_df: pd.DataFrame,
) -> Dict[pd.Timestamp, List[str]]:
    if selection_df.empty or "date" not in selection_df.columns or "selected" not in selection_df.columns:
        raise ValueError("selection_df 缺少必要列: date/selected")
    sel = selection_df.copy()
    sel["date"] = pd.to_datetime(sel["date"])
    sel = sel.sort_values("date")
    by_date = {pd.to_datetime(r["date"]): str(r["selected"]) for _, r in sel.iterrows()}

    out: Dict[pd.Timestamp, List[str]] = {}
    last: List[str] = []
    for d in pd.to_datetime(trading_dates):
        if d in by_date:
            codes = [c.strip() for c in str(by_date[d]).split(",") if c.strip()]
            codes = list(dict.fromkeys([str(c) for c in codes]))
            last = codes
        out[pd.to_datetime(d)] = list(last)
    return out


def simulate_cap33_entry_sizing(
    *,
    trading_dates: List[pd.Timestamp],
    pool_by_date: Dict[pd.Timestamp, List[str]],
    close_matrix: Dict[str, np.ndarray],
    trade_lookup_idx: Dict[Tuple[str, int], Tuple[int, float]],
    date_to_idx: Dict[pd.Timestamp, int],
    pool_size: int,
    max_weight: float,
    cash_annual_rate: float,
) -> Tuple[pd.Series, Dict[str, float]]:
    max_weight = float(np.clip(float(max_weight), 0.0, 1.0))
    cash_rate = float(cash_annual_rate) if np.isfinite(float(cash_annual_rate)) else 0.0

    cash = 1.0
    pos: Dict[str, OpenPos] = {}

    equity_vals: List[float] = []
    cash_vals: List[float] = []
    dates = pd.to_datetime(trading_dates)
    prev_date: Optional[pd.Timestamp] = None

    signal_opens = 0
    signal_closes = 0
    entry_notional_sum = 0.0

    for d in dates:
        t_idx = int(date_to_idx[pd.to_datetime(d)])

        # cash accrual (calendar-day)
        if prev_date is not None and cash_rate > 0:
            gap = int((pd.to_datetime(d) - pd.to_datetime(prev_date)).days)
            cash *= _rf_factor(cash_rate, gap)

        # close
        to_close = [c for c, p in pos.items() if int(p.sell_idx) == t_idx]
        for c in to_close:
            p = pos.pop(c)
            cash += float(p.entry_value) * float(p.factor)
            signal_closes += 1

        # MTM value for equity calc (before opens)
        mv = 0.0
        for c, p in pos.items():
            px = float(close_matrix[c][t_idx])
            if np.isfinite(px) and p.entry_price > 0:
                mv += float(p.entry_value) * px / float(p.entry_price)
        equity_pre = float(cash + mv)

        # open new signals (codes must be in pool for that day)
        pool = pool_by_date.get(pd.to_datetime(d), [])
        pool_set = set(pool)
        candidates: List[Tuple[str, int, float, float]] = []
        for c in pool:
            if c in pos:
                continue
            key = (str(c), int(t_idx))
            tinfo = trade_lookup_idx.get(key)
            if tinfo is None:
                continue
            sell_idx, factor = tinfo
            entry_price = float(close_matrix[str(c)][t_idx])
            if (not np.isfinite(entry_price)) or entry_price <= 0:
                continue
            candidates.append((str(c), int(sell_idx), float(factor), float(entry_price)))

        if candidates:
            equity_now = float(equity_pre)
            open_after_target = int(len(pos) + len(candidates))
            open_after_target = max(1, open_after_target)
            target_w = float(min(max_weight, 1.0 / float(open_after_target)))
            target_value = float(equity_now) * target_w

            # fair allocation across same-day new opens
            remaining = int(len(candidates))
            for c, sell_idx, factor, entry_price in candidates:
                if cash <= 1e-12:
                    break
                cash_cap = float(cash) / float(max(1, remaining))
                alloc = float(min(target_value, cash_cap))
                remaining -= 1
                if alloc <= 1e-12:
                    continue
                pos[str(c)] = OpenPos(
                    code=str(c),
                    entry_value=float(alloc),
                    entry_price=float(entry_price),
                    sell_idx=int(sell_idx),
                    factor=float(factor),
                )
                cash -= float(alloc)
                signal_opens += 1
                entry_notional_sum += float(alloc)

        # equity end-of-day
        mv_end = 0.0
        for c, p in pos.items():
            px = float(close_matrix[c][t_idx])
            if np.isfinite(px) and p.entry_price > 0:
                mv_end += float(p.entry_value) * px / float(p.entry_price)
        equity = float(cash + mv_end)
        equity_vals.append(equity)
        cash_vals.append(float(cash))
        prev_date = pd.to_datetime(d)

    equity_s = pd.Series(equity_vals, index=dates, name="equity").astype(float)
    met = ors.compute_mtm_metrics(equity_s)

    cash_s = pd.Series(cash_vals, index=dates, name="cash").astype(float)
    util = 1.0 - (cash_s / equity_s).replace([np.inf, -np.inf], np.nan)
    met.update(
        {
            "signal_opens": int(signal_opens),
            "signal_closes": int(signal_closes),
            "entry_notional_sum": float(entry_notional_sum),
            "avg_invested_ratio": float(util.mean(skipna=True)),
            "median_invested_ratio": float(util.median(skipna=True)),
        }
    )
    return equity_s, met


def simulate_cap33_rebalance25_when4(
    *,
    trading_dates: List[pd.Timestamp],
    pool_by_date: Dict[pd.Timestamp, List[str]],
    close_matrix: Dict[str, np.ndarray],
    trade_lookup_idx: Dict[Tuple[str, int], Tuple[int, float]],
    date_to_idx: Dict[pd.Timestamp, int],
    pool_size: int,
    max_weight: float,
    cash_annual_rate: float,
    single_side_fee: float,
) -> Tuple[pd.Series, Dict[str, float]]:
    """
    cap33 基础上加入“当持仓数达到4时，腾挪仓位回归到25%等权”的规则。

    约束：
    - 总仓位<=100%（不加杠杆）
    - 单标的开仓时目标不超过 max_weight（默认33%）
    - 仅在“达到4个持仓的开仓日”做一次等权再平衡（不做每日维护）
    - 交易执行价：当日 close
    - 手续费：单边 single_side_fee（买入扣一次，卖出扣一次）
    - 现金：自然日年化 cash_annual_rate 计息
    """

    max_weight = float(np.clip(float(max_weight), 0.0, 1.0))
    fee = float(single_side_fee) if np.isfinite(float(single_side_fee)) else 0.0
    fee = float(np.clip(fee, 0.0, 0.5))
    cash_rate = float(cash_annual_rate) if np.isfinite(float(cash_annual_rate)) else 0.0

    cash = 1.0
    pos: Dict[str, SharePos] = {}

    equity_vals: List[float] = []
    cash_vals: List[float] = []
    dates = pd.to_datetime(trading_dates)
    prev_date: Optional[pd.Timestamp] = None

    signal_opens = 0
    signal_closes = 0
    rebalance_events = 0
    rebalance_buys = 0
    rebalance_sells = 0
    entry_notional_sum = 0.0

    for d in dates:
        t_idx = int(date_to_idx[pd.to_datetime(d)])

        # cash accrual (calendar-day)
        if prev_date is not None and cash_rate > 0:
            gap = int((pd.to_datetime(d) - pd.to_datetime(prev_date)).days)
            cash *= _rf_factor(cash_rate, gap)

        # close
        to_close = [c for c, p in pos.items() if int(p.sell_idx) == t_idx]
        for c in to_close:
            p = pos.pop(c)
            px = float(close_matrix[str(c)][t_idx])
            if np.isfinite(px) and px > 0 and np.isfinite(p.shares) and p.shares > 0:
                cash += float(p.shares) * float(px) * float(1.0 - fee)
            signal_closes += 1

        # value existing positions
        values: Dict[str, float] = {}
        for c, p in pos.items():
            px = float(close_matrix[str(c)][t_idx])
            if np.isfinite(px) and px > 0 and np.isfinite(p.shares) and p.shares > 0:
                values[str(c)] = float(p.shares) * float(px)
            else:
                values[str(c)] = 0.0
        equity_pre = float(cash + float(sum(values.values())))

        # candidates open today (must be in pool)
        pool = pool_by_date.get(pd.to_datetime(d), [])
        candidates: List[Tuple[str, int]] = []
        for c in pool:
            c = str(c)
            if c in pos:
                continue
            key = (c, int(t_idx))
            tinfo = trade_lookup_idx.get(key)
            if tinfo is None:
                continue
            sell_idx, _factor = tinfo
            entry_px = float(close_matrix[c][t_idx])
            if not (np.isfinite(entry_px) and entry_px > 0):
                continue
            candidates.append((c, int(sell_idx)))

        open_after_target = int(len(pos) + len(candidates))

        # rule: when reaching 4 positions today, rebalance to 25% each (once)
        if open_after_target == int(pool_size) and open_after_target == 4 and candidates:
            # add placeholders for new codes
            for c, sell_idx in candidates:
                if c in pos:
                    continue
                pos[c] = SharePos(code=c, shares=0.0, sell_idx=int(sell_idx))

            # recompute equity before rebalance (still at today's close)
            values = {}
            for c, p in pos.items():
                px = float(close_matrix[str(c)][t_idx])
                values[str(c)] = float(p.shares) * float(px) if (np.isfinite(px) and px > 0) else 0.0
            equity_pre = float(cash + float(sum(values.values())))
            target_value = float(equity_pre) / 4.0 if equity_pre > 0 else 0.0

            # sell down winners to target_value to raise cash
            for c, p in list(pos.items()):
                px = float(close_matrix[str(c)][t_idx])
                if not (np.isfinite(px) and px > 0):
                    continue
                cur = float(p.shares) * float(px)
                if cur <= target_value + 1e-12:
                    continue
                excess = float(cur - target_value)
                shares_to_sell = float(excess) / float(px)
                shares_to_sell = float(np.clip(shares_to_sell, 0.0, float(p.shares)))
                if shares_to_sell <= 1e-12:
                    continue
                cash += float(shares_to_sell) * float(px) * float(1.0 - fee)
                p.shares = float(p.shares) - float(shares_to_sell)
                pos[c] = p
                rebalance_sells += 1

            # buy up laggards (including new) towards target_value
            need_cash: Dict[str, float] = {}
            for c, p in pos.items():
                px = float(close_matrix[str(c)][t_idx])
                if not (np.isfinite(px) and px > 0):
                    continue
                cur = float(p.shares) * float(px)
                if cur >= target_value - 1e-12:
                    continue
                need_val = float(target_value - cur)
                # spending X cash -> immediate value increase = X*(1-fee)
                need_cash[c] = float(need_val) / float(max(1e-12, 1.0 - fee))

            total_need = float(sum(need_cash.values()))
            if total_need > 0 and cash > 1e-12:
                scale = float(min(1.0, float(cash) / float(total_need)))
                for c, need in need_cash.items():
                    spend = float(need) * scale
                    if spend <= 1e-12:
                        continue
                    px = float(close_matrix[str(c)][t_idx])
                    if not (np.isfinite(px) and px > 0):
                        continue
                    shares_buy = float(spend) * float(1.0 - fee) / float(px)
                    if shares_buy <= 1e-12:
                        continue
                    p = pos[c]
                    p.shares = float(p.shares) + float(shares_buy)
                    pos[c] = p
                    cash -= float(spend)
                    rebalance_buys += 1

            # count opens for candidates that ended up with a position
            for c, _sell_idx in candidates:
                if c in pos and float(pos[c].shares) > 0:
                    signal_opens += 1
                    entry_notional_sum += float(target_value)

            rebalance_events += 1

        else:
            # default: open using cap33 sizing (no selling)
            if candidates:
                open_n = int(open_after_target) if open_after_target > 0 else 1
                target_w = float(min(max_weight, 1.0 / float(open_n)))
                target_cash = float(equity_pre) * target_w

                remaining = int(len(candidates))
                for c, sell_idx in candidates:
                    if cash <= 1e-12:
                        break
                    cash_cap = float(cash) / float(max(1, remaining))
                    spend = float(min(target_cash, cash_cap))
                    remaining -= 1
                    if spend <= 1e-12:
                        continue
                    px = float(close_matrix[str(c)][t_idx])
                    if not (np.isfinite(px) and px > 0):
                        continue
                    shares = float(spend) * float(1.0 - fee) / float(px)
                    if shares <= 1e-12:
                        continue
                    pos[str(c)] = SharePos(code=str(c), shares=float(shares), sell_idx=int(sell_idx))
                    cash -= float(spend)
                    signal_opens += 1
                    entry_notional_sum += float(spend)

        # equity end-of-day
        mv_end = 0.0
        for c, p in pos.items():
            px = float(close_matrix[str(c)][t_idx])
            if np.isfinite(px) and px > 0 and np.isfinite(p.shares) and p.shares > 0:
                mv_end += float(p.shares) * float(px)
        equity = float(cash + mv_end)
        equity_vals.append(equity)
        cash_vals.append(float(cash))
        prev_date = pd.to_datetime(d)

    equity_s = pd.Series(equity_vals, index=dates, name="equity").astype(float)
    met = ors.compute_mtm_metrics(equity_s)

    cash_s = pd.Series(cash_vals, index=dates, name="cash").astype(float)
    util = 1.0 - (cash_s / equity_s).replace([np.inf, -np.inf], np.nan)
    met.update(
        {
            "signal_opens": int(signal_opens),
            "signal_closes": int(signal_closes),
            "rebalance_events": int(rebalance_events),
            "rebalance_buys": int(rebalance_buys),
            "rebalance_sells": int(rebalance_sells),
            "entry_notional_sum": float(entry_notional_sum),
            "avg_invested_ratio": float(util.mean(skipna=True)),
            "median_invested_ratio": float(util.median(skipna=True)),
        }
    )
    return equity_s, met


def main() -> int:
    p = argparse.ArgumentParser(description="U192 monthly attack: cash 1.5% + cap33 utilization (entry sizing)")
    p.add_argument("--base-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default="2026-01-09")
    p.add_argument("--cash-rate", type=float, default=0.015)
    p.add_argument("--max-weight", type=float, default=0.33)
    p.add_argument("--out", default="")
    args = p.parse_args()

    start = _parse_date(args.start)
    end = _parse_date(args.end)
    if start >= end:
        raise ValueError("start 必须 < end")

    base = json.loads(Path(str(args.base_params)).read_text(encoding="utf-8"))
    fee_assumption = str(base.get("fee_assumption") or "")
    single_side_fee = 0.0001
    try:
        # e.g. "single_side_fee=0.0001 (fee already applied ...)"
        import re

        m = re.search(r"single_side_fee\\s*=\\s*([0-9]*\\.?[0-9]+)", fee_assumption)
        if m:
            single_side_fee = float(m.group(1))
    except Exception:
        single_side_fee = 0.0001

    sel = base.get("selection") or {}
    weights = ors.normalize_weights({str(k): float(v) for k, v in (sel.get("weights") or {}).items()})
    pool_size = int(base.get("pool_size", 4))
    core_slots = int(sel.get("core_slots", 0))
    corr_with_core = bool(sel.get("corr_with_core", True))
    corr_lookback = int(sel.get("corr_lookback", 120))
    corr_threshold = float(sel.get("corr_threshold", 0.95))
    buffer_base = int(sel.get("buffer", 6))
    delta_base = float(sel.get("score_keep_delta", 0.0))
    min_hold_base = int(sel.get("min_hold_rebalances", 2))
    smooth_window = int(sel.get("smooth_window", 20))
    poshold_source = str(sel.get("poshold_source", "position_opt_hold"))
    position_hold_threshold = float(sel.get("position_hold_threshold", 50.0))

    strat = sel.get("strategy_features", {}) if isinstance(sel.get("strategy_features", {}), dict) else {}
    str_lookback_days = int(strat.get("str_lookback_days", 1095))
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades_tstat = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    cp = sel.get("candidate_pool", {}) if isinstance(sel.get("candidate_pool", {}), dict) else {}
    cand_topk = int(cp.get("pool_size", 50))
    cand_min_trades = int(cp.get("min_trades", 10))
    cand_max_stale = int(cp.get("max_stale_days", 10))
    cand_min_close_obs = int(cp.get("min_close_obs", 252))
    eff_w = cp.get("effectiveness_rank_weights", {}) if isinstance(cp.get("effectiveness_rank_weights", {}), dict) else {}
    cand_w_mean = float(eff_w.get("str_mean", 0.4))
    cand_w_tstat = float(eff_w.get("str_tstat", 0.3))
    cand_w_win = float(eff_w.get("str_win", 0.2))
    cand_w_n = float(eff_w.get("str_n", 0.1))

    universe, code_to_name = _load_universe_and_names(str(args.trades))
    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    if not trades_all_global:
        raise RuntimeError("未加载到交易记录（trades为空）")

    indicators = ors.load_indicators(str(args.processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=int(smooth_window),
        poshold_source=str(poshold_source),
        position_hold_threshold=float(position_hold_threshold),
    )

    prep = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=start,
        end_cut=end,
        frequency="monthly",
        rebalance_timing="period_end",
        corr_lookback=int(corr_lookback),
        smooth_window=int(smooth_window),
        str_lookback_days=int(str_lookback_days),
        str_shrink_k=float(str_shrink_k),
        str_min_trades=int(str_min_trades_tstat),
        elig_min_trades=int(elig_min_trades),
    )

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
    elig = _merge_eligibility(base=prep.eligible_by_decision, extra=cand_base, min_needed=int(pool_size))

    # baseline selection history + baseline with cash interest
    eq_base_df, sel_df, met_base, executed_base, turn_base, _ = ors.simulate_periodic_pool_mtm(
        trades=prep.trades_eval,
        indicators=prep.indicators,
        trading_dates=prep.calendar,
        rebalance_dates=prep.rebalance_dates,
        universe=prep.universe,
        pool_size=int(pool_size),
        weights=weights,
        corr_lookback=int(corr_lookback),
        corr_threshold=float(corr_threshold),
        buffer=int(buffer_base),
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        ranked_by_rebalance=prep.ranked_by_decision,
        corr_by_rebalance=prep.corr_by_decision,
        eligible_by_rebalance=elig,
        core_codes=[],
        core_slots=int(core_slots),
        corr_skip_core=(not bool(corr_with_core)) if int(core_slots) > 0 else False,
        rebalance_map=prep.rebalance_map,
        score_keep_delta=float(delta_base),
        min_hold_rebalances=int(min_hold_base),
        cash_annual_rate=float(args.cash_rate),
    )
    eq_base = eq_base_df.set_index("date")["equity"].astype(float).sort_index()

    pool_by_date = _build_pool_by_date(prep.calendar, sel_df)

    cap_name = f"cap33_utilization_entryOnly(maxw={float(args.max_weight):.2f})"
    eq_cap, met_cap = simulate_cap33_entry_sizing(
        trading_dates=prep.calendar,
        pool_by_date=pool_by_date,
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        pool_size=int(pool_size),
        max_weight=float(args.max_weight),
        cash_annual_rate=float(args.cash_rate),
    )

    cap25_name = f"cap33_rebalance25_when4(maxw={float(args.max_weight):.2f})"
    eq_cap25, met_cap25 = simulate_cap33_rebalance25_when4(
        trading_dates=prep.calendar,
        pool_by_date=pool_by_date,
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        pool_size=int(pool_size),
        max_weight=float(args.max_weight),
        cash_annual_rate=float(args.cash_rate),
        single_side_fee=float(single_side_fee),
    )

    summary_raw = pd.DataFrame(
        [
            {
                "name": "baseline_cash1.5",
                "cagr": float(met_base.get("cagr", np.nan)),
                "max_drawdown": float(met_base.get("max_drawdown", np.nan)),
                "calmar": float(met_base.get("calmar", np.nan)),
                "total_return": float(met_base.get("total_return", np.nan)),
                "trades(signal_opens)": int(executed_base),
                "turnover_per_rebalance": float(turn_base),
                "cash_rate": float(args.cash_rate),
            },
            {
                "name": cap_name,
                "cagr": float(met_cap.get("cagr", np.nan)),
                "max_drawdown": float(met_cap.get("max_drawdown", np.nan)),
                "calmar": float(met_cap.get("calmar", np.nan)),
                "total_return": float(met_cap.get("total_return", np.nan)),
                "trades(signal_opens)": int(met_cap.get("signal_opens", np.nan)),
                "avg_invested_ratio": float(met_cap.get("avg_invested_ratio", np.nan)),
                "median_invested_ratio": float(met_cap.get("median_invested_ratio", np.nan)),
                "entry_notional_sum": float(met_cap.get("entry_notional_sum", np.nan)),
                "cash_rate": float(args.cash_rate),
            },
            {
                "name": cap25_name,
                "cagr": float(met_cap25.get("cagr", np.nan)),
                "max_drawdown": float(met_cap25.get("max_drawdown", np.nan)),
                "calmar": float(met_cap25.get("calmar", np.nan)),
                "total_return": float(met_cap25.get("total_return", np.nan)),
                "trades(signal_opens)": int(met_cap25.get("signal_opens", np.nan)),
                "avg_invested_ratio": float(met_cap25.get("avg_invested_ratio", np.nan)),
                "median_invested_ratio": float(met_cap25.get("median_invested_ratio", np.nan)),
                "rebalance_events": int(met_cap25.get("rebalance_events", np.nan)),
                "rebalance_buys": int(met_cap25.get("rebalance_buys", np.nan)),
                "rebalance_sells": int(met_cap25.get("rebalance_sells", np.nan)),
                "entry_notional_sum": float(met_cap25.get("entry_notional_sum", np.nan)),
                "cash_rate": float(args.cash_rate),
                "single_side_fee": float(single_side_fee),
            },
        ]
    )
    summary = summary_raw.sort_values(["calmar", "cagr"], ascending=[False, False])

    equity_df = pd.DataFrame({"date": pd.to_datetime(prep.calendar)})
    equity_df["baseline_cash1.5"] = eq_base.reindex(pd.to_datetime(prep.calendar)).astype(float).values
    equity_df[cap_name] = eq_cap.reindex(pd.to_datetime(prep.calendar)).astype(float).values
    equity_df[cap25_name] = eq_cap25.reindex(pd.to_datetime(prep.calendar)).astype(float).values

    # selection with names
    sel_named = sel_df.copy()
    if not sel_named.empty and "selected" in sel_named.columns:
        def _name_list(s: str) -> str:
            codes = [c.strip() for c in str(s).split(",") if c.strip()]
            names = [code_to_name.get(c, "") for c in codes]
            pairs = [f"{c}:{n}" if n else c for c, n in zip(codes, names)]
            return ",".join(pairs)

        sel_named["selected_named"] = sel_named["selected"].map(_name_list)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = str(args.out).strip()
    if not out:
        out = f"归档_20260106_稳健版/xlsx/eval_u192_monthly_attack_cash15_cap33_util_{start.date()}_to{end.date()}_{ts}.xlsx"

    with pd.ExcelWriter(out) as writer:
        summary.to_excel(writer, index=False, sheet_name="summary")
        equity_df.to_excel(writer, index=False, sheet_name="equity")
        sel_named.to_excel(writer, index=False, sheet_name="selection")

    print("Done:", out)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
