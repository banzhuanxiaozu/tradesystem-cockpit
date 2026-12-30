"""
报告：在 baseline（月度period_end选池+严格按交易明细信号进出）的基础上，
加入“现金年化1.5%”与“事件驱动的现金流再分配（inverse-vol + band + 33% cap）”的对照评估。

用户约束（已确认）：
- 总仓位<=100%（无杠杆）
- 单标的权重上限 33%
- 不允许无信号持仓（只能在交易明细的开仓~平仓期间持有）
- 调仓触发：仅在月度换池生效日/开平仓现金流时检查再分配（非每日）
- 再分配方式：只用现金流“加仓”，不做主动减仓；手续费计入（单边万一）
- 现金收益：自然日年化 1.5%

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
class Position:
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


def _rolling_vol_from_close(close: np.ndarray, end_idx: int, lookback: int) -> float:
    if lookback <= 2:
        return np.nan
    j0 = max(1, int(end_idx) - int(lookback) + 1)
    j1 = int(end_idx)
    if j1 <= j0:
        return np.nan
    px = close[j0 - 1 : j1 + 1].astype(float)
    if px.size < 3:
        return np.nan
    ret = px[1:] / px[:-1] - 1.0
    ret = ret[np.isfinite(ret)]
    if ret.size < 10:
        return np.nan
    v = float(np.std(ret, ddof=1))
    return v if np.isfinite(v) and v > 0 else np.nan


def _invvol_target_weights(
    *,
    close_matrix: Dict[str, np.ndarray],
    asof_idx: int,
    codes: List[str],
    lookback: int,
    invest_frac: float,
    cap: float,
) -> Dict[str, float]:
    invest_frac = float(np.clip(float(invest_frac), 0.0, 1.0))
    cap = float(np.clip(float(cap), 0.0, 1.0))
    if invest_frac <= 0 or cap <= 0 or not codes:
        return {str(c): 0.0 for c in codes}

    vols: Dict[str, float] = {}
    for c in codes:
        arr = close_matrix.get(str(c))
        v = _rolling_vol_from_close(arr, end_idx=int(asof_idx), lookback=int(lookback)) if arr is not None else np.nan
        vols[str(c)] = float(v) if np.isfinite(v) and v > 0 else np.nan

    # fallback for NaN vols: use median of valid
    valid = [v for v in vols.values() if np.isfinite(v) and v > 0]
    med = float(np.median(valid)) if valid else 0.02
    if not np.isfinite(med) or med <= 0:
        med = 0.02

    inv: Dict[str, float] = {}
    for c, v in vols.items():
        vv = float(v) if np.isfinite(v) and v > 0 else med
        inv[c] = 1.0 / vv

    total = float(sum(inv.values()))
    if total <= 0 or not np.isfinite(total):
        w0 = float(invest_frac / len(codes))
        return {str(c): min(cap, w0) for c in codes}

    # iterative capped normalization to reach invest_frac (or cap-binding limit)
    remaining = set(str(c) for c in codes)
    w: Dict[str, float] = {str(c): 0.0 for c in codes}
    remaining_frac = float(invest_frac)

    for _ in range(10):
        if not remaining or remaining_frac <= 0:
            break
        denom = float(sum(inv[c] for c in remaining))
        if denom <= 0 or not np.isfinite(denom):
            break
        hit = []
        for c in list(remaining):
            wc = float(remaining_frac) * float(inv[c]) / denom
            if wc >= cap - 1e-12:
                w[c] = float(cap)
                hit.append(c)
        if not hit:
            for c in list(remaining):
                w[c] = float(remaining_frac) * float(inv[c]) / denom
            remaining_frac = 0.0
            break
        for c in hit:
            remaining.remove(c)
        remaining_frac = float(invest_frac) - float(sum(w.values()))
        if remaining_frac <= 1e-12:
            break

    # numeric clean
    out = {}
    for c in codes:
        out[str(c)] = float(np.clip(float(w.get(str(c), 0.0)), 0.0, cap))
    return out


def _build_pool_by_date(
    trading_dates: List[pd.Timestamp],
    selection_df: pd.DataFrame,
    pool_size: int,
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
            # 去重保持顺序
            codes = list(dict.fromkeys([str(c) for c in codes]))
            if len(codes) < int(pool_size):
                # 兜底：不应发生
                pass
            last = codes
        out[pd.to_datetime(d)] = list(last)
    return out


def simulate_cash_recycle_invvol_buyonly(
    *,
    trading_dates: List[pd.Timestamp],
    pool_by_date: Dict[pd.Timestamp, List[str]],
    close_matrix: Dict[str, np.ndarray],
    trade_lookup_idx: Dict[Tuple[str, int], Tuple[int, float]],
    date_to_idx: Dict[pd.Timestamp, int],
    pool_size: int,
    cash_annual_rate: float,
    fee: float,
    max_weight: float,
    inv_vol_lookback: int,
    band: float,
    reserve_mult: float,
    trigger_on_rebalance_dates: set[pd.Timestamp],
) -> Tuple[pd.Series, Dict[str, float]]:
    fee = float(fee)
    max_weight = float(max_weight)
    band = float(band)
    reserve_mult = float(reserve_mult)

    cash = 1.0
    positions: Dict[str, Position] = {}

    equity_vals: List[float] = []
    dates = pd.to_datetime(trading_dates)
    prev_date: Optional[pd.Timestamp] = None

    signal_opens = 0
    signal_closes = 0
    rebalance_buys = 0
    rebalance_buy_notional = 0.0

    for d in dates:
        t_idx = int(date_to_idx[pd.to_datetime(d)])
        # cash accrual
        if prev_date is not None:
            gap = int((pd.to_datetime(d) - pd.to_datetime(prev_date)).days)
            cash *= _rf_factor(float(cash_annual_rate), gap)

        # prices
        # close positions on sell day
        to_close = [c for c, p in positions.items() if int(p.sell_idx) == t_idx]
        for c in to_close:
            px = float(close_matrix[c][t_idx])
            pos = positions.pop(c)
            cash += float(pos.shares) * px * (1.0 - fee)
            signal_closes += 1

        # open new signal trades for codes in pool
        pool = pool_by_date.get(pd.to_datetime(d), [])
        pool_set = set(pool)
        new_open_codes: List[str] = []
        for c in pool:
            if c in positions:
                continue
            key = (str(c), t_idx)
            tinfo = trade_lookup_idx.get(key)
            if tinfo is None:
                continue
            sell_idx, _factor = tinfo
            positions[str(c)] = Position(code=str(c), shares=0.0, sell_idx=int(sell_idx))
            new_open_codes.append(str(c))
            signal_opens += 1

        # event-driven rebalance: rebalance dates or cashflow (open/close)
        is_rebalance_day = pd.to_datetime(d) in set(pd.to_datetime(list(trigger_on_rebalance_dates)))
        is_cashflow_day = bool(to_close) or bool(new_open_codes)
        do_alloc = bool(is_rebalance_day or is_cashflow_day)

        # allocation: buy-only cash recycling to open positions that are also in current pool
        if do_alloc and positions:
            open_codes = [c for c in positions.keys() if c in pool_set]
            if open_codes:
                px_map = {c: float(close_matrix[c][t_idx]) for c in open_codes}
                mv = {c: float(positions[c].shares) * px_map[c] for c in open_codes}
                equity = float(cash + sum(mv.values()))

                open_n = int(len(open_codes))
                empty_n = int(max(0, int(pool_size) - int(open_n)))
                reserve_frac = float(np.clip(reserve_mult, 0.0, 1.0)) * (float(empty_n) / float(pool_size))
                reserve_cash = float(equity) * float(reserve_frac)
                budget = float(max(0.0, float(cash) - float(reserve_cash)))

                invest_frac = float(max(0.0, 1.0 - reserve_frac))
                targets = _invvol_target_weights(
                    close_matrix=close_matrix,
                    asof_idx=t_idx,
                    codes=open_codes,
                    lookback=int(inv_vol_lookback),
                    invest_frac=float(invest_frac),
                    cap=float(max_weight),
                )

                # compute needs
                needs: Dict[str, float] = {}
                total_need = 0.0
                for c in open_codes:
                    tw = float(targets.get(c, 0.0))
                    tv = float(equity) * tw
                    cur = float(mv.get(c, 0.0))
                    # band on weight deviation
                    if (tv - cur) > float(equity) * float(band):
                        need = max(0.0, tv - cur)
                        needs[c] = need
                        total_need += need

                if budget > 0 and total_need > 0:
                    scale = float(min(1.0, budget / total_need))
                    for c, need in needs.items():
                        spend = float(need) * scale
                        if spend <= 1e-12:
                            continue
                        px = float(px_map[c])
                        # buy shares with entry fee
                        shares_add = float(spend) * (1.0 - fee) / px
                        positions[c].shares = float(positions[c].shares) + shares_add
                        cash -= float(spend)
                        rebalance_buys += 1
                        rebalance_buy_notional += float(spend)

        # equity
        eq = float(cash)
        for c, p in positions.items():
            px = float(close_matrix[c][t_idx])
            eq += float(p.shares) * px
        equity_vals.append(eq)
        prev_date = pd.to_datetime(d)

    equity = pd.Series(equity_vals, index=dates, name="equity").astype(float)
    met = ors.compute_mtm_metrics(equity)
    met.update(
        {
            "signal_opens": int(signal_opens),
            "signal_closes": int(signal_closes),
            "rebalance_buys": int(rebalance_buys),
            "rebalance_buy_notional": float(rebalance_buy_notional),
        }
    )
    return equity, met


def main() -> int:
    p = argparse.ArgumentParser(description="U192 monthly attack: cash 1.5% + invvol cash-recycle report")
    p.add_argument("--base-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default="2026-01-09")
    p.add_argument("--cash-rate", type=float, default=0.015)
    p.add_argument("--fee", type=float, default=0.0001, help="单边手续费（默认万一）")
    p.add_argument("--max-weight", type=float, default=0.33)
    p.add_argument("--invvol-lb", type=int, default=60)
    p.add_argument("--band", type=float, default=0.05, help="权重偏离带宽（绝对值）")
    p.add_argument("--reserve-mults", default="1.0,0.75,0.5", help="空槽位现金保留倍数（相对1/pool_size）")
    p.add_argument("--out", default="")
    args = p.parse_args()

    start = _parse_date(args.start)
    end = _parse_date(args.end)
    if start >= end:
        raise ValueError("start 必须 < end")

    base = json.loads(Path(str(args.base_params)).read_text(encoding="utf-8"))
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

    # baseline selection+equity (no cash interest)
    eq0_df, sel_df, met0, executed0, turn0, byy0 = ors.simulate_periodic_pool_mtm(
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
        cash_annual_rate=0.0,
    )
    eq0 = eq0_df.set_index("date")["equity"].astype(float).sort_index()

    # baseline with cash interest
    eq1_df, sel_df1, met1, executed1, turn1, byy1 = ors.simulate_periodic_pool_mtm(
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
    eq1 = eq1_df.set_index("date")["equity"].astype(float).sort_index()

    # use baseline selection history as pool membership (selection unaffected by cash interest)
    pool_by_date = _build_pool_by_date(prep.calendar, sel_df, pool_size=int(pool_size))
    rebalance_dates = set(pd.to_datetime(prep.rebalance_dates))

    reserve_mults = [float(x) for x in str(args.reserve_mults).split(",") if str(x).strip()]
    rows = []
    equity_cols: Dict[str, pd.Series] = {}

    def _row(name: str, met: Dict[str, float], executed: int, turnover: float, extra: Optional[dict] = None) -> dict:
        out = {
            "name": name,
            "cagr": float(met.get("cagr", np.nan)),
            "max_drawdown": float(met.get("max_drawdown", np.nan)),
            "calmar": float(met.get("calmar", np.nan)),
            "total_return": float(met.get("total_return", np.nan)),
            "trades(signal_opens)": int(executed),
            "turnover_per_rebalance": float(turnover),
        }
        if extra:
            out.update(extra)
        return out

    rows.append(_row("baseline_orig(no_cash)", met0, int(executed0), float(turn0)))
    equity_cols["baseline_orig(no_cash)"] = eq0
    rows.append(_row("baseline_cash1.5", met1, int(executed1), float(turn1), {"cash_rate": float(args.cash_rate)}))
    equity_cols["baseline_cash1.5"] = eq1

    for rm in reserve_mults:
        eq, met = simulate_cash_recycle_invvol_buyonly(
            trading_dates=prep.calendar,
            pool_by_date=pool_by_date,
            close_matrix=prep.close_matrix,
            trade_lookup_idx=prep.trade_lookup_idx,
            date_to_idx=prep.date_to_idx,
            pool_size=int(pool_size),
            cash_annual_rate=float(args.cash_rate),
            fee=float(args.fee),
            max_weight=float(args.max_weight),
            inv_vol_lookback=int(args.invvol_lb),
            band=float(args.band),
            reserve_mult=float(rm),
            trigger_on_rebalance_dates=rebalance_dates,
        )
        name = f"recycle_invvol_lb{int(args.invvol_lb)}_band{float(args.band):.2f}_cap{float(args.max_weight):.2f}_reserve{float(rm):.2f}"
        rows.append(
            {
                "name": name,
                "cagr": float(met.get("cagr", np.nan)),
                "max_drawdown": float(met.get("max_drawdown", np.nan)),
                "calmar": float(met.get("calmar", np.nan)),
                "total_return": float(met.get("total_return", np.nan)),
                "trades(signal_opens)": int(met.get("signal_opens", np.nan)),
                "signal_closes": int(met.get("signal_closes", np.nan)),
                "rebalance_buys": int(met.get("rebalance_buys", np.nan)),
                "rebalance_buy_notional": float(met.get("rebalance_buy_notional", np.nan)),
                "cash_rate": float(args.cash_rate),
                "fee": float(args.fee),
                "invvol_lb": int(args.invvol_lb),
                "band": float(args.band),
                "cap": float(args.max_weight),
                "reserve_mult": float(rm),
            }
        )
        equity_cols[name] = eq

    summary = pd.DataFrame(rows).sort_values(["calmar", "cagr"], ascending=[False, False]).reset_index(drop=True)

    equity_df = pd.DataFrame({"date": pd.to_datetime(prep.calendar)})
    for k, s in equity_cols.items():
        equity_df[k] = s.reindex(pd.to_datetime(prep.calendar)).astype(float).values

    # selection with names for quick check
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
        out = f"归档_20260106_稳健版/xlsx/eval_u192_monthly_attack_cash15_invvol_rebalance_{start.date()}_to{end.date()}_{ts}.xlsx"

    with pd.ExcelWriter(out) as writer:
        summary.to_excel(writer, index=False, sheet_name="summary")
        equity_df.to_excel(writer, index=False, sheet_name="equity")
        sel_named.to_excel(writer, index=False, sheet_name="selection")

    print("Done:", out)
    print(summary.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
