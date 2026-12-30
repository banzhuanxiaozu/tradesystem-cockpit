"""
对比：同一套“选池+信号”下
1) 不做组合层再平衡（slot 资产漂移）
2) 月度等权再平衡（每月第一个交易日收盘后把 4 个 slot 调回等权）

说明
- “信号”来自交易明细 trades.xlsx（买入/卖出日期由 POSITION 规则生成）
- 回测用 close 做 MTM；交易执行价=当日 close
- 手续费：单边 fee（默认万一）；信号开/平仓与再平衡的加/减仓都计入
- 现金：自然日年化 cash_rate 计息（包含跨周末/节假日）
- 贴近实盘：不做“样本末端强制平仓”，最后一天仅做 MTM（若 trades 文件存在 forced-close，会自动识别并忽略）

输出
- Excel：summary + annual_returns + equity 曲线 + 再平衡事件统计
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import optimize_rotation_score as ors
import walk_forward_overfit_check as wf
from sweep_u192_monthly_regime_gate import _load_universe_and_names, _merge_eligibility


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


def _parse_single_side_fee(text: str, default: float = 0.0001) -> float:
    s = str(text or "")
    m = re.search(r"single_side_fee\\s*=\\s*([0-9]*\\.?[0-9]+)", s)
    if not m:
        return float(default)
    try:
        v = float(m.group(1))
        if not np.isfinite(v):
            return float(default)
        return float(max(0.0, min(0.5, v)))
    except Exception:
        return float(default)


def _split_codes(s: object) -> List[str]:
    codes = [c.strip() for c in str(s or "").split(",") if str(c).strip()]
    return [str(c) for c in codes]


def _build_slot_targets(
    *,
    trading_dates: List[pd.Timestamp],
    selection_df: pd.DataFrame,
    pool_size: int,
) -> Dict[pd.Timestamp, List[str]]:
    if selection_df.empty:
        raise ValueError("selection_df 为空")
    if "date" not in selection_df.columns:
        raise ValueError("selection_df 缺少 date 列")
    for col in ("core", "satellite"):
        if col not in selection_df.columns:
            raise ValueError(f"selection_df 缺少 {col} 列（需要 slot 顺序）")

    sel = selection_df.copy()
    sel["date"] = pd.to_datetime(sel["date"])
    sel = sel.sort_values("date")

    slot_by_date: Dict[pd.Timestamp, List[str]] = {}
    for _, r in sel.iterrows():
        d = pd.to_datetime(r["date"])
        core = _split_codes(r.get("core", ""))
        sat = _split_codes(r.get("satellite", ""))
        slot_codes = [*core, *sat]
        if len(slot_codes) != int(pool_size):
            # fallback: 用 selected（去重后顺序），再兜底补齐/截断
            selected = _split_codes(r.get("selected", ""))
            if len(selected) >= int(pool_size):
                slot_codes = selected[: int(pool_size)]
            else:
                # 极端情况：补空
                slot_codes = selected + [""] * int(int(pool_size) - len(selected))
        slot_by_date[d] = [str(c) for c in slot_codes]

    out: Dict[pd.Timestamp, List[str]] = {}
    last: Optional[List[str]] = None
    for d in pd.to_datetime(trading_dates):
        if d in slot_by_date:
            last = slot_by_date[d]
        if last is None:
            last = [""] * int(pool_size)
        out[pd.to_datetime(d)] = list(last)
    return out


def _monthly_rebalance_dates(trading_dates: List[pd.Timestamp]) -> List[pd.Timestamp]:
    dates = pd.to_datetime(trading_dates)
    out: List[pd.Timestamp] = []
    last_key: Optional[Tuple[int, int]] = None
    for d in dates:
        key = (int(d.year), int(d.month))
        if key != last_key:
            out.append(pd.to_datetime(d))
            last_key = key
    return out


@dataclass
class SlotState:
    target_code: str = ""
    holding_code: str = ""
    shares: float = 0.0
    cash: float = 0.0
    sell_idx: Optional[int] = None
    buy_idx: Optional[int] = None

    @property
    def is_open(self) -> bool:
        return bool(self.shares > 0 and self.holding_code)


def _slot_value(slot: SlotState, t_idx: int, close_matrix: Dict[str, np.ndarray]) -> float:
    v = float(slot.cash) if np.isfinite(float(slot.cash)) else 0.0
    if slot.is_open:
        px = float(close_matrix[str(slot.holding_code)][int(t_idx)])
        if np.isfinite(px) and px > 0 and np.isfinite(float(slot.shares)) and float(slot.shares) > 0:
            v += float(slot.shares) * float(px)
    return float(v)


def _detect_forced_end_closes(
    *,
    trades_eval: List[ors.Trade],
    indicators: Dict[str, pd.DataFrame],
    calendar: List[pd.Timestamp],
    trade_lookup_idx: Dict[Tuple[str, int], Tuple[int, float]],
) -> set[Tuple[str, int]]:
    """
    返回 forced-close 的 trade key 集合：(code, buy_idx)

    规则：sell_idx == last_idx 且最后日 POSITION>=50（说明没到卖出条件，属于样本末端强平）
    """
    if not calendar:
        return set()
    last_idx = int(len(calendar) - 1)
    last_date = pd.to_datetime(calendar[last_idx])
    out: set[Tuple[str, int]] = set()

    # 仅扫描 trade_lookup_idx（更快）
    for (code, buy_idx), (sell_idx, _factor) in trade_lookup_idx.items():
        if int(sell_idx) != int(last_idx):
            continue
        df = indicators.get(str(code))
        if df is None or "POSITION" not in df.columns:
            continue
        try:
            pos_last = df["POSITION"]
            if last_date in pos_last.index:
                v = float(pos_last.loc[last_date])
            else:
                v = float(pos_last.loc[:last_date].iloc[-1])
        except Exception:
            continue
        if np.isfinite(v) and float(v) >= 50.0:
            out.add((str(code), int(buy_idx)))
    return out


def simulate_slots_share(
    *,
    trading_dates: List[pd.Timestamp],
    targets_by_date: Dict[pd.Timestamp, List[str]],
    close_matrix: Dict[str, np.ndarray],
    trade_lookup_idx: Dict[Tuple[str, int], Tuple[int, float]],
    date_to_idx: Dict[pd.Timestamp, int],
    pool_size: int,
    cash_annual_rate: float,
    single_side_fee: float,
    monthly_rebalance: bool,
    forced_end_keys: set[Tuple[str, int]],
) -> Tuple[pd.Series, Dict[str, float], pd.DataFrame]:
    fee = float(np.clip(float(single_side_fee), 0.0, 0.5))
    cash_rate = float(cash_annual_rate) if np.isfinite(float(cash_annual_rate)) else 0.0

    slots: List[SlotState] = [SlotState(cash=1.0 / float(pool_size)) for _ in range(int(pool_size))]

    month_reb = set(_monthly_rebalance_dates(trading_dates)) if bool(monthly_rebalance) else set()

    equity_vals: List[float] = []
    dates = pd.to_datetime(trading_dates)
    prev_date: Optional[pd.Timestamp] = None

    signal_opens = 0
    signal_closes = 0
    rebalance_events = 0
    rebalance_buys = 0
    rebalance_sells = 0
    rebalance_sell_notional = 0.0
    rebalance_buy_cash = 0.0

    rebalance_rows: List[dict] = []

    for d in dates:
        t_idx = int(date_to_idx[pd.to_datetime(d)])

        # cash accrual (calendar-day) on each slot cash
        if prev_date is not None and cash_rate > 0:
            gap = int((pd.to_datetime(d) - pd.to_datetime(prev_date)).days)
            if gap > 0:
                rf = _rf_factor(cash_rate, gap)
                for s in slots:
                    s.cash = float(s.cash) * float(rf)

        # update targets for the day (slot-level)
        codes = targets_by_date.get(pd.to_datetime(d))
        if codes is None:
            codes = [""] * int(pool_size)
        for i, c in enumerate(codes[: int(pool_size)]):
            slots[i].target_code = str(c or "").strip()

        # close positions on scheduled sell day
        for s in slots:
            if not s.is_open or s.sell_idx is None:
                continue
            if int(s.sell_idx) != int(t_idx):
                continue
            code = str(s.holding_code)
            px = float(close_matrix[code][t_idx])
            if np.isfinite(px) and px > 0 and np.isfinite(float(s.shares)) and float(s.shares) > 0:
                s.cash += float(s.shares) * float(px) * float(1.0 - fee)
            s.shares = 0.0
            s.holding_code = ""
            s.sell_idx = None
            s.buy_idx = None
            signal_closes += 1

        # open new signal trades for flat slots (all-in with slot cash)
        for s in slots:
            if s.is_open:
                continue
            code = str(s.target_code)
            if not code:
                continue
            key = (code, int(t_idx))
            tinfo = trade_lookup_idx.get(key)
            if tinfo is None:
                continue
            sell_idx, _factor = tinfo
            if (code, int(t_idx)) in forced_end_keys:
                sell_idx = None
            px0 = float(close_matrix[code][t_idx])
            if not (np.isfinite(px0) and px0 > 0):
                continue
            spend = float(s.cash)
            if spend <= 1e-12:
                continue
            shares = float(spend) * float(1.0 - fee) / float(px0)
            if shares <= 1e-12:
                continue
            s.shares = float(shares)
            s.cash = 0.0
            s.holding_code = code
            s.sell_idx = int(sell_idx) if sell_idx is not None else None
            s.buy_idx = int(t_idx)
            signal_opens += 1

        # monthly equal-weight rebalance across 4 slots
        if bool(monthly_rebalance) and pd.to_datetime(d) in month_reb:
            values = []
            for s in slots:
                values.append(_slot_value(s, t_idx, close_matrix))
            equity_pre = float(sum(values))
            if np.isfinite(equity_pre) and equity_pre > 0:
                target = float(equity_pre) / float(pool_size)

                cash_pool = 0.0
                sold_notional = 0.0
                buy_cash = 0.0
                buys_n = 0
                sells_n = 0

                # 1) pull excess into cash_pool (sell shares or move cash)
                for s, v in zip(slots, values):
                    excess = float(v) - float(target)
                    if excess <= 1e-12:
                        continue
                    if s.is_open:
                        code = str(s.holding_code)
                        px = float(close_matrix[code][t_idx])
                        mv = float(s.shares) * float(px) if (np.isfinite(px) and px > 0) else 0.0
                        sell_val = float(min(float(excess), float(mv)))
                        if sell_val <= 1e-12 or not (np.isfinite(px) and px > 0):
                            continue
                        shares_to_sell = float(sell_val) / float(px)
                        shares_to_sell = float(np.clip(shares_to_sell, 0.0, float(s.shares)))
                        if shares_to_sell <= 1e-12:
                            continue
                        s.shares = float(s.shares) - float(shares_to_sell)
                        proceeds = float(sell_val) * float(1.0 - fee)
                        cash_pool += float(proceeds)
                        sold_notional += float(sell_val)
                        sells_n += 1
                    else:
                        move = float(min(float(excess), float(s.cash)))
                        if move <= 1e-12:
                            continue
                        s.cash = float(s.cash) - float(move)
                        cash_pool += float(move)

                # 2) fill deficits: cash-only first (no fee), then open positions (need fee)
                new_values = [_slot_value(s, t_idx, close_matrix) for s in slots]
                deficits_cash: List[Tuple[SlotState, float]] = []
                deficits_open: List[Tuple[SlotState, float]] = []
                for s, v in zip(slots, new_values):
                    need = float(target) - float(v)
                    if need <= 1e-12:
                        continue
                    if s.is_open:
                        deficits_open.append((s, need))
                    else:
                        deficits_cash.append((s, need))

                for s, need in deficits_cash:
                    if cash_pool <= 1e-12:
                        break
                    add = float(min(float(need), float(cash_pool)))
                    s.cash = float(s.cash) + float(add)
                    cash_pool -= float(add)

                # buying X cash -> immediate MV increase = X*(1-fee)
                if deficits_open and cash_pool > 1e-12:
                    total_need_cash = float(sum(float(need) / float(max(1e-12, 1.0 - fee)) for _, need in deficits_open))
                    if total_need_cash > 0:
                        scale = float(min(1.0, float(cash_pool) / float(total_need_cash)))
                        for s, need in deficits_open:
                            if cash_pool <= 1e-12:
                                break
                            spend = float(need) / float(max(1e-12, 1.0 - fee)) * float(scale)
                            if spend <= 1e-12:
                                continue
                            code = str(s.holding_code)
                            px = float(close_matrix[code][t_idx])
                            if not (np.isfinite(px) and px > 0):
                                continue
                            shares_buy = float(spend) * float(1.0 - fee) / float(px)
                            if shares_buy <= 1e-12:
                                continue
                            s.shares = float(s.shares) + float(shares_buy)
                            cash_pool -= float(spend)
                            buy_cash += float(spend)
                            buys_n += 1

                # leftover cash stays in slot1（避免丢失）
                if cash_pool > 1e-12:
                    slots[0].cash = float(slots[0].cash) + float(cash_pool)
                    cash_pool = 0.0

                rebalance_events += 1
                rebalance_sells += int(sells_n)
                rebalance_buys += int(buys_n)
                rebalance_sell_notional += float(sold_notional)
                rebalance_buy_cash += float(buy_cash)
                rebalance_rows.append(
                    {
                        "date": pd.to_datetime(d).date().isoformat(),
                        "equity_pre": float(equity_pre),
                        "target_per_slot": float(target),
                        "sell_notional": float(sold_notional),
                        "buy_cash": float(buy_cash),
                        "sell_ops": int(sells_n),
                        "buy_ops": int(buys_n),
                        "fee": float(fee),
                        "fee_est": float(sold_notional) * float(fee) + float(buy_cash) * float(fee),
                    }
                )

        # equity end-of-day
        equity = float(sum(_slot_value(s, t_idx, close_matrix) for s in slots))
        equity_vals.append(equity)
        prev_date = pd.to_datetime(d)

    equity_s = pd.Series(equity_vals, index=dates, name="equity").astype(float)
    metrics = ors.compute_mtm_metrics(equity_s)
    stats = {
        "signal_opens": int(signal_opens),
        "signal_closes": int(signal_closes),
        "rebalance_events": int(rebalance_events),
        "rebalance_buys": int(rebalance_buys),
        "rebalance_sells": int(rebalance_sells),
        "rebalance_sell_notional": float(rebalance_sell_notional),
        "rebalance_buy_cash": float(rebalance_buy_cash),
    }
    return equity_s, metrics, pd.DataFrame(rebalance_rows), stats


def _equity_frame(equity: pd.Series) -> pd.DataFrame:
    s = pd.to_numeric(equity, errors="coerce").dropna().astype(float)
    if s.empty:
        return pd.DataFrame(columns=["date", "equity", "drawdown"])
    dd = s / s.cummax() - 1.0
    df = pd.DataFrame({"date": s.index.date.astype(str), "equity": s.values, "drawdown": dd.values})
    return df


def _annual_returns(equity: pd.Series) -> pd.DataFrame:
    s = pd.to_numeric(equity, errors="coerce").dropna().astype(float)
    if s.empty:
        return pd.DataFrame(columns=["year", "ret"])
    by = []
    for y, g in s.groupby(s.index.year):
        g = g.sort_index()
        if len(g) < 2:
            continue
        by.append({"year": int(y), "ret": float(g.iloc[-1] / g.iloc[0] - 1.0)})
    return pd.DataFrame(by)


def main() -> int:
    p = argparse.ArgumentParser(description="对比：不再平衡 vs 月度等权再平衡（slot=4）")
    p.add_argument("--base-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default="2026-01-09")
    p.add_argument("--cash-rate", type=float, default=0.015)
    p.add_argument("--fee", type=float, default=np.nan, help="单边手续费；缺省从 base_params.fee_assumption 解析")
    p.add_argument("--out", default="")
    args = p.parse_args()

    start = _parse_date(args.start)
    end = _parse_date(args.end)
    if start >= end:
        raise ValueError("start 必须 < end")

    base = json.loads(Path(str(args.base_params)).read_text(encoding="utf-8"))
    fee_assumption = str(base.get("fee_assumption") or "")
    fee = float(args.fee) if np.isfinite(float(args.fee)) else _parse_single_side_fee(fee_assumption, default=0.0001)

    sel = base.get("selection") or {}
    weights = ors.normalize_weights({str(k): float(v) for k, v in (sel.get("weights") or {}).items()})
    pool_size = int(base.get("pool_size", 4))
    frequency = str(base.get("frequency") or "monthly")
    rebalance_timing = str(base.get("rebalance_timing") or "period_end")

    core_slots = int(sel.get("core_slots", 0))
    corr_with_core = bool(sel.get("corr_with_core", True))
    corr_lookback = int(sel.get("corr_lookback", 120))
    corr_threshold = float(sel.get("corr_threshold", 0.95))
    buffer_base = int(sel.get("buffer", 6))
    score_keep_delta = float(sel.get("score_keep_delta", 0.0))
    min_hold_rebalances = int(sel.get("min_hold_rebalances", 0))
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
        raise RuntimeError("trades 为空（请检查 trades.xlsx 与 universe）")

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
        frequency=str(frequency),
        rebalance_timing=str(rebalance_timing),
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
    eligible = _merge_eligibility(base=prep.eligible_by_decision, extra=cand_base, min_needed=int(pool_size))

    # run selection once (reuse for both sims)
    equity_base, selection_df, _metrics_base, _executed, _turn, _tby = ors.simulate_periodic_pool_mtm(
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
        eligible_by_rebalance=eligible,
        core_codes=[],
        core_slots=int(core_slots),
        corr_skip_core=(not bool(corr_with_core)) if int(core_slots) > 0 else False,
        rebalance_map=prep.rebalance_map,
        score_keep_delta=float(score_keep_delta),
        min_hold_rebalances=int(min_hold_rebalances),
        cash_annual_rate=0.0,  # selection 不依赖现金利息；这里置0以加速
    )

    targets_by_date = _build_slot_targets(trading_dates=prep.calendar, selection_df=selection_df, pool_size=int(pool_size))

    forced_end_keys = _detect_forced_end_closes(
        trades_eval=prep.trades_eval,
        indicators=prep.indicators,
        calendar=prep.calendar,
        trade_lookup_idx=prep.trade_lookup_idx,
    )

    eq_no, met_no, reb_no, stat_no = simulate_slots_share(
        trading_dates=prep.calendar,
        targets_by_date=targets_by_date,
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        pool_size=int(pool_size),
        cash_annual_rate=float(args.cash_rate),
        single_side_fee=float(fee),
        monthly_rebalance=False,
        forced_end_keys=forced_end_keys,
    )
    eq_reb, met_reb, reb_events, stat_reb = simulate_slots_share(
        trading_dates=prep.calendar,
        targets_by_date=targets_by_date,
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        pool_size=int(pool_size),
        cash_annual_rate=float(args.cash_rate),
        single_side_fee=float(fee),
        monthly_rebalance=True,
        forced_end_keys=forced_end_keys,
    )

    # summaries
    def _row(name: str, met: Dict[str, float], st: Dict[str, float]) -> Dict[str, object]:
        return {
            "variant": name,
            "total_return": met.get("total_return", np.nan),
            "cagr": met.get("cagr", np.nan),
            "max_drawdown": met.get("max_drawdown", np.nan),
            "calmar": met.get("calmar", np.nan),
            "ulcer_index": met.get("ulcer_index", np.nan),
            "max_tuw_days": met.get("max_tuw_days", np.nan),
            "recovery_days_from_trough": met.get("recovery_days_from_trough", np.nan),
            **{k: st.get(k, np.nan) for k in sorted(st.keys())},
        }

    summary_df = pd.DataFrame(
        [
            _row("no_rebalance", met_no, stat_no),
            _row("monthly_eqw_rebalance", met_reb, stat_reb),
        ]
    )
    # delta = reb - no
    delta = summary_df.iloc[1].copy()
    delta["variant"] = "delta(reb - no)"
    for c in summary_df.columns:
        if c == "variant":
            continue
        try:
            delta[c] = float(summary_df.loc[1, c]) - float(summary_df.loc[0, c])
        except Exception:
            delta[c] = np.nan
    summary_df = pd.concat([summary_df, pd.DataFrame([delta])], ignore_index=True)

    ann_no = _annual_returns(eq_no).rename(columns={"ret": "no_rebalance"})
    ann_reb = _annual_returns(eq_reb).rename(columns={"ret": "monthly_eqw_rebalance"})
    annual = pd.merge(ann_no, ann_reb, on="year", how="outer").sort_values("year")
    annual["delta(reb-no)"] = annual["monthly_eqw_rebalance"] - annual["no_rebalance"]

    eq_no_df = _equity_frame(eq_no)
    eq_reb_df = _equity_frame(eq_reb)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = str(args.out).strip()
    if not out:
        out_dir = Path("归档_20260106_稳健版/xlsx")
        out_dir.mkdir(parents=True, exist_ok=True)
        out = str(out_dir / f"eval_u192_monthly_attack_monthly_eqw_rebalance_{start.date()}_to{end.date()}_{ts}.xlsx")

    with pd.ExcelWriter(out) as w:
        # meta/info
        info = pd.DataFrame(
            [
                {"k": "base_params", "v": str(args.base_params)},
                {"k": "trades", "v": str(args.trades)},
                {"k": "processed_dir", "v": str(args.processed_dir)},
                {"k": "start", "v": str(start.date())},
                {"k": "end", "v": str(end.date())},
                {"k": "cash_annual_rate", "v": float(args.cash_rate)},
                {"k": "single_side_fee", "v": float(fee)},
                {"k": "frequency", "v": str(frequency)},
                {"k": "rebalance_timing", "v": str(rebalance_timing)},
                {"k": "pool_size", "v": int(pool_size)},
                {"k": "forced_end_trade_keys", "v": int(len(forced_end_keys))},
            ]
        )
        info.to_excel(w, sheet_name="info", index=False)
        summary_df.to_excel(w, sheet_name="summary", index=False)
        annual.to_excel(w, sheet_name="annual_returns", index=False)
        eq_no_df.to_excel(w, sheet_name="equity_no_rebalance", index=False)
        eq_reb_df.to_excel(w, sheet_name="equity_monthly_eqw", index=False)
        selection_df.to_excel(w, sheet_name="selection", index=False)
        reb_events.to_excel(w, sheet_name="rebalance_events", index=False)

    print("输出:", out)
    print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

